"""Holdout shader node -> pure-black emission closure.

The Cycles/EEVEE ``Holdout`` shader masks the object out of the render: the
surface contributes nothing (pure black, zero alpha in compositing). In the
diff-bpy deferred-shading model we represent "contributes nothing" as an
:class:`EmissionClosure` whose colour and strength are both zero, which renders
as pure black under the generic full-shading model.

The single ``Weight`` input (used by Cycles for closure mixing) carries no
shading meaning on its own and is intentionally ignored here.
"""
from __future__ import annotations

import torch

from diff_bpy.values import to_float
from diff_bpy.nodes.registry import register
from diff_bpy.closure import EmissionClosure


@register("ShaderNodeHoldout")
def holdout(inputs, props, ctx):
    # ``Weight`` is unused for shading, but if it is provided we use it to infer
    # the leading (batch) shape so the constant outputs broadcast consistently
    # with the rest of the graph. Multiplying by ``0`` keeps the tensor on the
    # same device/dtype while guaranteeing a pure-black result.
    weight = inputs.get("Weight")
    if weight is not None and torch.is_tensor(weight):
        w = to_float(weight)
        zero = w * 0.0  # (..., 1)
        color = zero.expand(*zero.shape[:-1], 3)
        strength = zero
    else:
        color = torch.zeros(3, dtype=torch.float32)
        strength = torch.zeros(1, dtype=torch.float32)

    return {"Holdout": EmissionClosure(color=color, strength=strength)}
