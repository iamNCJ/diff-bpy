"""Invert node.

``ShaderNodeInvert`` inverts a color and blends the result with the original by
a factor, matching Blender's ``node_invert`` / ``invert``::

    inv = 1 - Color
    out = lerp(Color, inv, Fac) = Color + Fac * ((1 - Color) - Color)

With ``Fac = 1`` (the default) the color is fully inverted; with ``Fac = 0`` the
node is the identity. Blender does not clamp the inputs, so values outside
``[0, 1]`` are inverted/blended as-is.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register


@register("ShaderNodeInvert")
def invert(inputs, props, ctx):
    fac = inputs.get("Fac")
    color = inputs.get("Color")
    if fac is None:
        fac = torch.ones(1)        # Blender default Fac = 1 -> full invert.
    if color is None:
        color = torch.zeros(3)     # Blender default Color = black.

    inv = 1.0 - color
    # ``lerp(Color, inv, Fac)``; the scalar Fac (..., 1) broadcasts over the
    # color channels (..., 3).
    out = torch.lerp(color, inv, fac)
    return {"Color": out}
