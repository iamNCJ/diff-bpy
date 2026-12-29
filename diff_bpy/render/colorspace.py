"""sRGB transfer functions and 8-bit quantization.

The oracle renders with the *Standard* view transform (plain linear->sRGB, no
AGX/Filmic tone mapping), so our forward only needs the sRGB OETF to compare
against saved PNGs in 8-bit space.
"""

from __future__ import annotations

import torch


def linear_to_srgb(c: torch.Tensor) -> torch.Tensor:
    c = c.clamp(0.0, 1.0)
    low = 12.92 * c
    high = 1.055 * c.clamp(min=1e-12).pow(1.0 / 2.4) - 0.055
    return torch.where(c <= 0.0031308, low, high)


def srgb_to_linear(c: torch.Tensor) -> torch.Tensor:
    c = c.clamp(0.0, 1.0)
    low = c / 12.92
    high = ((c + 0.055) / 1.055).clamp(min=1e-12).pow(2.4)
    return torch.where(c <= 0.04045, low, high)


def to_uint8(srgb: torch.Tensor) -> torch.Tensor:
    """Quantize sRGB [0,1] to uint8, matching Blender's PNG output rounding."""
    return (srgb.clamp(0.0, 1.0) * 255.0 + 0.5).floor().clamp(0, 255).to(torch.uint8)
