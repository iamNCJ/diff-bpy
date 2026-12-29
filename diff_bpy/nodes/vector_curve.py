"""Vector Curves node (``ShaderNodeVectorCurve``).

Applies Blender's auto-handle bezier mapping per component (X/Y/Z curves at
indices 0/1/2), then blends with the input by ``Fac``. Curve control points are
differentiable parameters.
"""

from __future__ import annotations

import torch

from diff_bpy import values
from diff_bpy.nodes.float_curve import eval_float_curve as eval_curve
from diff_bpy.nodes.registry import register


@register("ShaderNodeVectorCurve")
def vector_curve(inputs, props, ctx):
    vec = inputs.get("Vector")
    if vec is None:
        vec = torch.zeros(3)
    vec = values.to_vec3(vec)
    fac = inputs.get("Fac")
    fac = values.to_float(fac) if fac is not None else torch.ones(1)

    x = eval_curve(vec[..., 0:1], props, 0)
    y = eval_curve(vec[..., 1:2], props, 1)
    z = eval_curve(vec[..., 2:3], props, 2)
    mapped = torch.cat([x, y, z], dim=-1)
    return {"Vector": torch.lerp(vec, mapped, fac)}
