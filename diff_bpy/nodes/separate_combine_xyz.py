"""SeparateXYZ and CombineXYZ vector component nodes.

These two converter nodes move between a 3-component vector and its individual
scalar components in the diff-bpy value model. ``SeparateXYZ`` slices a vector
``(..., 3)`` into three scalars ``(..., 1)``; ``CombineXYZ`` concatenates three
scalars ``(..., 1)`` back into a vector ``(..., 3)``. Both are exact, linear and
fully differentiable: they neither break the autograd graph nor introduce any
surrogate.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register


# ---------------------------------------------------------------------------
# SeparateXYZ
# ---------------------------------------------------------------------------
@register("ShaderNodeSeparateXYZ")
def separate_xyz(inputs, props, ctx):
    """Split a vector into its three scalar components.

    The input ``Vector`` is ``(..., 3)`` and each output ``X``/``Y``/``Z`` is a
    scalar ``(..., 1)`` obtained by slicing the corresponding channel (so the
    trailing channel dimension is preserved). Slicing keeps the autograd graph
    intact and does not change the input's dtype, making the operation
    differentiable.

    The executor delivers ``Vector`` already converted to the vector type
    ``(..., 3)``, so no coercion is applied to a supplied tensor; only a missing
    input falls back to the zero vector.
    """
    vec = inputs.get("Vector")
    if vec is None:
        vec = torch.zeros(3)
    return {
        "X": vec[..., 0:1],
        "Y": vec[..., 1:2],
        "Z": vec[..., 2:3],
    }


# ---------------------------------------------------------------------------
# CombineXYZ
# ---------------------------------------------------------------------------
@register("ShaderNodeCombineXYZ")
def combine_xyz(inputs, props, ctx):
    """Combine three scalar components into a vector.

    The inputs ``X``/``Y``/``Z`` are scalars ``(..., 1)`` and the output
    ``Vector`` is ``(..., 3)`` formed by concatenating them on the last
    dimension. Missing inputs default to zero. The components are first
    broadcast to a common spatial shape so that constant and spatially-varying
    inputs can be mixed. Concatenation and broadcasting preserve the autograd
    graph and the inputs' dtype, making the operation differentiable.

    The executor delivers each component already converted to the float type
    ``(..., 1)``, so supplied tensors are used as-is (no dtype coercion); only
    missing inputs fall back to zero.
    """
    x = inputs.get("X")
    y = inputs.get("Y")
    z = inputs.get("Z")
    if x is None:
        x = torch.zeros(1)
    if y is None:
        y = torch.zeros(1)
    if z is None:
        z = torch.zeros(1)
    # Broadcast the leading (spatial) dims so constants mix with varying inputs.
    x, y, z = torch.broadcast_tensors(x, y, z)
    out = torch.cat([x, y, z], dim=-1)
    return {"Vector": out}
