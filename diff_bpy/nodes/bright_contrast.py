"""Bright/Contrast color node.

Implements Blender's ``ShaderNodeBrightContrast`` exactly as a per-channel affine
remap of the input color, clamped at zero:

    a   = 1 + Contrast
    b   = Bright - Contrast * 0.5
    out = max(a * Color + b, 0)

This matches the Cycles/EEVEE ``node_brightness`` GLSL/OSL implementation, where
``Bright`` and ``Contrast`` are scalars applied uniformly to every color channel.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register


@register("ShaderNodeBrightContrast")
def bright_contrast(inputs, props, ctx):
    color = inputs.get("Color")
    bright = inputs.get("Bright")
    contrast = inputs.get("Contrast")

    if color is None:
        color = torch.ones(3)
    if bright is None:
        bright = torch.zeros(1)
    if contrast is None:
        contrast = torch.zeros(1)

    # Scalar gain/bias broadcast (..., 1) over the (..., 3) color field.
    a = 1.0 + contrast
    b = bright - contrast * 0.5
    out = (a * color + b).clamp(min=0.0)
    return {"Color": out}
