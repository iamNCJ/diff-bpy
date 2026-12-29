"""Parameter store: the single, separate home for differentiable parameters.

The Graph IR is frozen and value-free; every optimizable value lives here in a
:class:`ParamStore`. Each :class:`Parameter`:

* stores its optimizer-facing tensor ``raw`` in a normalized space,
* carries a :class:`ParamAddress` (provenance) so it can be written back to the
  exact bpy node socket / property / colorramp element it came from, and
* carries a :class:`ParamTransform` mapping normalized<->Blender value space.

``to_value`` (normalized -> Blender value) is differentiable and is what the
executor feeds into node forwards. ``to_blender`` adds clamping and detaches,
and is used only for write-back.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterator, Optional

import numpy as np
import torch


@dataclass(frozen=True)
class SourceSpan:
    """Location of the literal that produced a parameter, for code write-back."""

    start: tuple[int, int]  # (line, col), 1-based line
    end: tuple[int, int]
    literal_ok: bool        # True only if the RHS was a plain literal we can rewrite


@dataclass(frozen=True)
class ParamAddress:
    """Where a parameter came from, so we can write the optimized value back."""

    node_name: str
    target_kind: str             # 'socket' | 'property' | 'colorramp_elem' | 'curve_pt'
    target: str                  # socket identifier / property name / element path
    component: Optional[int] = None   # vector/color component index, or None for scalar/whole
    source: Optional[SourceSpan] = None  # set for code-input front-end


@dataclass(frozen=True)
class ParamTransform:
    """Maps between Blender value space and the normalized optimizer space.

    With a finite ``[lo, hi]`` and a linear/log space, ``raw`` lives in ``[0, 1]``
    and is unnormalized to a Blender value. An ``identity`` transform keeps
    ``raw`` in Blender value space while still retaining finite projection and
    write-back bounds. With a non-finite range the transform is also the identity
    (``raw`` *is* the Blender value).
    """

    lo: float = float("-inf")
    hi: float = float("inf")
    space: str = "linear"  # 'linear' | 'log' | 'identity'

    @property
    def normalized(self) -> bool:
        return (
            self.space in ("linear", "log")
            and math.isfinite(self.lo)
            and math.isfinite(self.hi)
            and self.hi > self.lo
            and (self.space != "log" or self.lo > 0.0)
        )

    def to_value(self, raw: torch.Tensor) -> torch.Tensor:
        """Normalized raw -> Blender value (differentiable)."""
        if not self.normalized:
            return raw
        if self.space == "log":
            llo, lhi = math.log(self.lo), math.log(self.hi)
            return torch.exp(llo + raw * (lhi - llo))
        return self.lo + raw * (self.hi - self.lo)

    def to_raw(self, value: Any) -> np.ndarray:
        """Blender value -> normalized raw (for initialization). Returns ndarray."""
        arr = np.asarray(value, dtype=np.float64)
        if not self.normalized:
            return arr
        if self.space == "log":
            llo, lhi = math.log(self.lo), math.log(self.hi)
            return (np.log(np.maximum(arr, 1e-12)) - llo) / (lhi - llo)
        return (arr - self.lo) / (self.hi - self.lo)

    def fitted(self, value: Any) -> "ParamTransform":
        """A transform whose ``[lo, hi]`` box contains ``value`` (widened if needed).

        Blender clamps socket assignments to *hard* limits only; a traced initial
        value may legally sit outside the soft ``[lo, hi]`` optimization box (e.g.
        an HDR emission color ``(5,5,5)`` on a socket with soft ``0..1`` and
        ``hard_max=None``). Widening the box keeps ``raw`` in ``[0, 1]`` at init,
        makes ``ParamStore.clamp_`` a no-op there, and lets a zero-step
        write-back return the original value instead of the soft bound. Falls
        back to the identity transform when no widened box can represent the
        value (non-positive values in log space, non-finite values).
        """
        if not self.normalized:
            return self
        arr = np.asarray(value, dtype=np.float64)
        if arr.size == 0:
            return self
        if not np.all(np.isfinite(arr)):
            return ParamTransform()
        vmin, vmax = float(arr.min()), float(arr.max())
        if self.lo <= vmin and vmax <= self.hi:
            return self
        if self.space == "log" and vmin <= 0.0:
            return ParamTransform()
        return ParamTransform(min(self.lo, vmin), max(self.hi, vmax), self.space)

    def clamp_blender(self, arr: np.ndarray) -> np.ndarray:
        lo = self.lo if math.isfinite(self.lo) else -np.inf
        hi = self.hi if math.isfinite(self.hi) else np.inf
        return np.clip(arr, lo, hi)


class Parameter:
    """A single optimizable parameter (scalar or small vector)."""

    def __init__(
        self,
        raw: torch.Tensor,
        address: ParamAddress,
        transform: ParamTransform,
        dtype: str = "float",
    ) -> None:
        # ``raw`` is a leaf tensor in normalized space; the optimizer updates it.
        self.raw: torch.Tensor = raw.detach().clone().to(torch.float32).requires_grad_(True)
        self.address = address
        self.transform = transform
        self.dtype = dtype  # 'float' | 'vec3' | 'rgba' | ...

    @classmethod
    def from_blender_value(
        cls,
        value: Any,
        address: ParamAddress,
        transform: ParamTransform,
        dtype: str = "float",
    ) -> "Parameter":
        # Fit the transform to the initial value: values legally outside the
        # soft [lo, hi] box (soft limits are UI hints; only hard limits clamp in
        # Blender) widen the box instead of landing raw outside [0, 1], where
        # clamp_() / to_blender() would silently corrupt them.
        fitted = transform.fitted(value)
        raw = torch.as_tensor(fitted.to_raw(value), dtype=torch.float32)
        if fitted is not transform and fitted.normalized:
            # Guarantee the bit-exact zero-step round-trip that widening is for:
            # clip endpoint rounding spill.  Some mixed values cannot be
            # reconstructed bit-exactly by a float32 affine map (for example,
            # 0.1 after normalizing [0, 5]).  Keep those values verbatim in
            # Blender space, but retain the fitted finite bounds so projected
            # optimizer steps cannot drift somewhere Blender would clamp.
            raw = raw.clamp_(0.0, 1.0)
            v32 = torch.as_tensor(np.asarray(value, dtype=np.float64), dtype=torch.float32)
            if not torch.equal(fitted.to_value(raw), v32):
                fitted, raw = ParamTransform(fitted.lo, fitted.hi, "identity"), v32
        return cls(raw, address, fitted, dtype)

    def to(self, device: Any) -> "Parameter":
        """Move ``raw`` onto ``device`` in place, re-creating it as a leaf.

        ``.to(device)`` on a tensor that requires grad makes a non-leaf result, so
        rebuild the leaf (detach -> move -> requires_grad_) to keep it valid for the
        optimizer. No-op (same identity-preserving move) when already on ``device``.
        """
        self.raw = self.raw.detach().to(device).requires_grad_(True)
        return self

    def to_value(self) -> torch.Tensor:
        """Differentiable Blender-space value fed into node forwards."""
        return self.transform.to_value(self.raw)

    def to_blender(self) -> Any:
        """Clamped, detached value for write-back. Python scalar or list."""
        v = self.transform.to_value(self.raw).detach().cpu().numpy().astype(np.float64)
        v = self.transform.clamp_blender(v)
        return v.item() if v.ndim == 0 else v.tolist()


class ParamStore:
    """A flat registry of parameters keyed by a stable param id."""

    def __init__(self) -> None:
        self.params: dict[str, Parameter] = {}

    def add(self, param_id: str, param: Parameter) -> None:
        self.params[param_id] = param

    def __contains__(self, param_id: str) -> bool:
        return param_id in self.params

    def __getitem__(self, param_id: str) -> Parameter:
        return self.params[param_id]

    def __len__(self) -> int:
        return len(self.params)

    def tensors(self) -> Iterator[torch.Tensor]:
        """Leaf tensors for ``torch.optim``."""
        return (p.raw for p in self.params.values())

    def to(self, device: Any) -> "ParamStore":
        """Move every parameter's ``raw`` leaf onto ``device`` in place.

        Needed because parameter leaves are created on CPU; moving the store lets
        the forward run on an accelerator. Returns ``self`` for chaining.
        """
        for p in self.params.values():
            p.to(device)
        return self

    @torch.no_grad()
    def clamp_(self) -> None:
        """Projected-GD clamp between optimizer steps, keeping values valid."""
        for p in self.params.values():
            t = p.transform
            if t.normalized:
                p.raw.clamp_(0.0, 1.0)
            else:
                lo = t.lo if math.isfinite(t.lo) else None
                hi = t.hi if math.isfinite(t.hi) else None
                if lo is not None or hi is not None:
                    p.raw.clamp_(min=lo, max=hi)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: p.raw.detach().clone() for k, p in self.params.items()}

    @torch.no_grad()
    def load_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        for k, t in sd.items():
            if k in self.params:
                self.params[k].raw.copy_(t)
