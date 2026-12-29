"""The runtime value model shared by the executor and node forwards.

Convention: every value tensor carries an explicit trailing channel dimension:

* scalar field  -> ``(..., 1)``
* vector / color -> ``(..., 3)``

Spatial dims (H, W) precede the channel dim. Constants are ``(1,)`` or ``(3,)``.
This removes the (H, W) vs (H, W, 3) ambiguity and gives Blender's implicit
socket type conversions (float<->vector<->color) a consistent tensor shape.
Color-to-float and vector-to-float differ in Blender, so source-aware conversion
is available through ``convert(..., source_type=...)``.
"""

from __future__ import annotations

from typing import Any

import torch


def as_channels(value: Any) -> torch.Tensor:
    """Coerce a python/torch value into a channel-tagged float tensor."""
    if not torch.is_tensor(value):
        value = torch.as_tensor(value, dtype=torch.float32)
    if value.dtype != torch.float32:
        value = value.to(torch.float32)
    if value.dim() == 0:
        value = value.reshape(1)
    if value.shape[-1] == 4:  # RGBA constant -> drop alpha (handled separately)
        value = value[..., :3]
    return value


def to_float(value: Any) -> torch.Tensor:
    """Convert to a scalar field ``(..., 1)`` using Blender vector averaging."""
    v = as_channels(value)
    if v.shape[-1] == 3:
        return v.mean(dim=-1, keepdim=True)
    return v


def color_to_float(value: Any) -> torch.Tensor:
    """Convert an RGB(A) color to Blender's scalar luminance."""
    v = as_channels(value)
    if v.shape[-1] == 3:
        weights = torch.as_tensor((0.2126, 0.7152, 0.0722), dtype=v.dtype, device=v.device)
        return (v * weights).sum(dim=-1, keepdim=True)
    return v


def to_vec3(value: Any) -> torch.Tensor:
    """Convert to a 3-channel field ``(..., 3)`` (scalar -> broadcast)."""
    v = as_channels(value)
    if v.shape[-1] == 1:
        return v.expand(*v.shape[:-1], 3)
    return v


def convert(value: Any, target_type: str, source_type: str | None = None) -> torch.Tensor:
    """Apply Blender's implicit socket conversion toward ``target_type``."""
    if target_type in ("vector", "rgba"):
        return to_vec3(value)
    if target_type == "float":
        if source_type == "rgba":
            return color_to_float(value)
        return to_float(value)
    return as_channels(value)
