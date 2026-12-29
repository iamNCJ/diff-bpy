"""Gaussian supersampling to match EEVEE's pixel reconstruction filter.

The point-sampled forward (1 sample / pixel) matches EEVEE only when EEVEE also
point-samples (``filter_size`` ~0, the box path). To match a **default** EEVEE
render (``filter_size = 1.5``, a Gaussian fit of Blackman-Harris), render the
forward at ``k * res`` and convolve down with the same kernel.

EEVEE's per-sample weight is ``exp(-0.5 * d^2 / (0.284 * filter_size)^2)``
(``eevee_film_shared.hh::film_filter_weight``), i.e. a Gaussian of standard
deviation ``sigma = 0.284 * filter_size`` **output pixels**. So we render at
``k`` sub-samples per pixel, Gaussian-blur with ``sigma * k`` (in supersample
pixels), and take the centre sub-sample of each block.

Pure torch and differentiable: the kernel is a constant, so this is a fixed
linear filter (gradient-friendly). Supersampling also turns the zero gradient at
a texture discontinuity into a usable one (the edge now moves smoothly across
sub-samples as a parameter changes).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

# EEVEE film_filter_weight: weight = exp(-0.5 * (d / (0.284 * filter_size))^2).
AA_SIGMA_PER_FILTER = 0.284


def aa_sigma(filter_size: float) -> float:
    """EEVEE reconstruction-filter sigma (output pixels) for a ``filter_size``."""
    return AA_SIGMA_PER_FILTER * filter_size


def _gaussian_1d(sigma: float, dtype: torch.dtype, device) -> torch.Tensor:
    if sigma <= 0.0:
        # Delta-function limit. ``filter_size = 0`` is Blender's documented
        # "no filtering" value; EEVEE takes the box path with no spatial jitter
        # (every sample at the pixel centre -- see oracle/bpy_render.py), so the
        # kernel degenerates to a single unit centre tap and the downsample
        # reduces to picking the centre sub-sample of each block. Without this
        # branch the kernel computed x/0 (0/0 at the centre tap) and normalized
        # by a NaN sum, returning an all-NaN image.
        return torch.ones(1, dtype=dtype, device=device)
    rad = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-rad, rad + 1, dtype=dtype, device=device)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def gaussian_downsample(hires: torch.Tensor, k: int, filter_size: float) -> torch.Tensor:
    """Downsample a ``(k*H, k*W, C)`` supersampled image to ``(H, W, C)`` with
    EEVEE's Gaussian reconstruction filter (``sigma = 0.284 * filter_size`` output
    pixels).

    ``k`` must be **odd** so the strided centre sub-sample lands exactly on each
    output pixel centre. Differentiable; the kernel is a constant.

    ``filter_size = 0`` (Blender's "no filtering") degenerates to picking the
    centre sub-sample of each block -- point sampling at the pixel centres,
    matching EEVEE's jitter-free box path at that setting.
    """
    if k < 1 or k % 2 == 0:
        raise ValueError(f"supersample factor k must be a positive odd integer (got {k})")
    if hires.shape[0] % k or hires.shape[1] % k:
        raise ValueError(f"hires dims {tuple(hires.shape[:2])} must be divisible by k={k}")
    if k == 1:
        return hires

    chw = hires.permute(2, 0, 1).unsqueeze(0)              # (1, C, kH, kW)
    c = chw.shape[1]
    sigma = aa_sigma(filter_size) * k                      # sigma in supersample pixels
    g = _gaussian_1d(sigma, chw.dtype, chw.device)
    rad = (g.numel() - 1) // 2
    kx = g.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    ky = g.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    t = F.pad(chw, (rad, rad, rad, rad), mode="replicate")
    t = F.conv2d(t, kx, groups=c)
    t = F.conv2d(t, ky, groups=c)
    out = t.squeeze(0).permute(1, 2, 0)                    # (kH, kW, C)
    return out[k // 2::k, k // 2::k]                       # (H, W, C) at pixel centres
