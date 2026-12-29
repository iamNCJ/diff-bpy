"""Node specification dataclasses and the generated/override merge logic.

The differentiability of a parameter is decided by a small default rule (so the
hand-written override layer only lists *exceptions*):

* float / vector / rgba input sockets  -> differentiable by default
* int / bool / shader / string sockets -> non-differentiable by default
* node *properties* (enum/bool/int)    -> always baked as constants

Optimization ranges default to the socket's bpy ``soft_min/soft_max`` (falling
back to hard limits, then to an unbounded identity transform).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any, Optional

# Socket value-types that are differentiable by default.
DIFFERENTIABLE_TYPES = {"float", "vector", "rgba"}

# Maximum span we will normalize to [0, 1]. Blender's generic float sockets use a
# +/-10000 soft range; normalizing that in float32 loses ~1e-3 of precision, so we
# treat anything wider than this as unbounded (identity transform) instead.
_MAX_NORMALIZE_WIDTH = 100.0


@dataclass(frozen=True)
class SocketSpec:
    identifier: str
    name: str
    type: str  # 'float' | 'vector' | 'rgba' | 'shader' | 'int' | 'bool' | 'string'
    default: Any = None
    soft_min: Optional[float] = None
    soft_max: Optional[float] = None
    hard_min: Optional[float] = None
    hard_max: Optional[float] = None


@dataclass(frozen=True)
class PropSpec:
    name: str
    type: str  # 'enum' | 'bool' | 'int' | 'float'
    default: Any = None
    enum_items: Optional[tuple[str, ...]] = None


@dataclass(frozen=True)
class ParamPolicy:
    """Resolved optimization policy for one input socket."""

    differentiable: bool
    space: str = "linear"  # 'linear' | 'log'
    opt_lo: Optional[float] = None  # None -> unbounded (identity transform)
    opt_hi: Optional[float] = None


@dataclass(frozen=True)
class NodeSpec:
    bl_idname: str
    inputs: tuple[SocketSpec, ...] = ()
    outputs: tuple[SocketSpec, ...] = ()
    props: tuple[PropSpec, ...] = ()
    default_output: Optional[str] = None
    # Filled by ``resolve`` (empty in the raw generated specs):
    policies: dict[str, ParamPolicy] = field(default_factory=dict)
    surrogate: Optional[str] = None  # reserved, unused in v1
    notes: str = ""

    def get_input(self, identifier: str) -> Optional[SocketSpec]:
        return next((s for s in self.inputs if s.identifier == identifier), None)

    def get_output(self, identifier: str) -> Optional[SocketSpec]:
        return next((s for s in self.outputs if s.identifier == identifier), None)


def _finite(x: Optional[float]) -> bool:
    return x is not None and math.isfinite(x)


def default_policy(sock: SocketSpec) -> ParamPolicy:
    """The baseline differentiability/range rule for a socket."""
    if sock.type not in DIFFERENTIABLE_TYPES:
        return ParamPolicy(differentiable=False)

    lo = sock.soft_min if sock.soft_min is not None else sock.hard_min
    hi = sock.soft_max if sock.soft_max is not None else sock.hard_max
    # Only normalize tight, intentional ranges (e.g. [0, 1] factors). Wide or
    # degenerate ranges -> identity transform, preserving float32 precision.
    if _finite(lo) and _finite(hi) and 0.0 < (hi - lo) <= _MAX_NORMALIZE_WIDTH:
        return ParamPolicy(True, "linear", float(lo), float(hi))
    return ParamPolicy(True, "linear", None, None)


def resolve(spec: NodeSpec, override: Optional[dict] = None) -> NodeSpec:
    """Fill ``policies`` from the default rule, then apply any override fields.

    ``override`` is a plain dict, e.g.::

        {"policies": {"Scale": ParamPolicy(True, "log", 0.01, 100.0)},
         "surrogate": None, "notes": "..."}
    """
    policies = {s.identifier: default_policy(s) for s in spec.inputs}
    extra: dict[str, Any] = {}
    if override:
        policies.update(override.get("policies", {}))
        if "surrogate" in override:
            extra["surrogate"] = override["surrogate"]
        if "notes" in override:
            extra["notes"] = override["notes"]
        if "default_output" in override:
            extra["default_output"] = override["default_output"]
    return dataclasses.replace(spec, policies=policies, **extra)


def load_specs() -> dict[str, NodeSpec]:
    """Merge generated specs with overrides into resolved NodeSpecs.

    Excludes node types listed in ``overrides.EXCLUDE`` (e.g. Cycles-only nodes).
    """
    from diff_bpy.schema import generated, overrides

    out: dict[str, NodeSpec] = {}
    for bl_idname, spec in generated.NODE_SPECS.items():
        if bl_idname in overrides.EXCLUDE:
            continue
        out[bl_idname] = resolve(spec, overrides.OVERRIDES.get(bl_idname))
    return out
