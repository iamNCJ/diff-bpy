"""RGB to BW converter shader node."""
from __future__ import annotations

import torch

from .registry import register

# Rec.709 luma coefficients used by Blender's color management to derive a
# scalar luminance from a (linear) RGB color. Blender computes this via
# ``IMB_colormanagement_get_luminance`` whose default coefficients are the
# Rec.709 / sRGB primaries luminance weights below.
_LUMA_R = 0.2126
_LUMA_G = 0.7152
_LUMA_B = 0.0722


@register("ShaderNodeRGBToBW")
def rgb_to_bw(inputs, props, ctx):
    """Blender RGB to BW node.

    Collapses a color into a single grayscale value using the Rec.709 luma
    weights::

        Val = 0.2126 * R + 0.7152 * G + 0.0722 * B

    The input color arrives in the (..., 3) channel convention; the output is a
    scalar in the (..., 1) convention. The operation is a fixed linear
    combination of the channels, so it is fully differentiable with respect to
    the input color.
    """
    color = inputs.get("Color", torch.tensor([0.5, 0.5, 0.5]))

    weights = torch.tensor(
        [_LUMA_R, _LUMA_G, _LUMA_B],
        dtype=color.dtype,
        device=color.device,
    )
    # Weighted sum over the channel dimension, keeping a trailing channel of
    # size 1 to satisfy the scalar value convention.
    val = (color * weights).sum(dim=-1, keepdim=True)
    return {"Val": val}
