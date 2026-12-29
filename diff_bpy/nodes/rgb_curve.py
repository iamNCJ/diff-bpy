"""RGB Curves node (``ShaderNodeRGBCurve``).

Applies Blender's auto-handle bezier curve mapping: the combined "C" curve
(index 3) to all channels first, then the per-channel R/G/B curves (indices
0/1/2), and blends the result with the input by ``Fac``. Curve control points
are differentiable parameters.
"""

from __future__ import annotations

import torch

from diff_bpy import values
from diff_bpy.nodes.float_curve import eval_float_curve as eval_curve
from diff_bpy.nodes.registry import register


@register("ShaderNodeRGBCurve")
def rgb_curve(inputs, props, ctx):
    color = inputs.get("Color")
    if color is None:
        color = torch.zeros(3)
    color = values.to_vec3(color)
    fac = inputs.get("Fac")
    fac = values.to_float(fac) if fac is not None else torch.ones(1)

    r = color[..., 0:1]
    g = color[..., 1:2]
    b = color[..., 2:3]
    # Combined curve first (C = index 3), then per-channel curves.
    r = eval_curve(eval_curve(r, props, 3), props, 0)
    g = eval_curve(eval_curve(g, props, 3), props, 1)
    b = eval_curve(eval_curve(b, props, 3), props, 2)
    mapped = torch.cat([r, g, b], dim=-1)
    return {"Color": torch.lerp(color, mapped, fac)}
