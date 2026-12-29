# Adapted for PyTorch by the diff-bpy authors from Blender shader code and data.
# See THIRD_PARTY_NOTICES.md and LICENSES/ for upstream notices and terms.

"""Wavelength shader node (``ShaderNodeWavelength``).

Maps a visible-light *wavelength* (nanometres, nominally 380-780) to a linear
Rec.709 RGB color, reproducing Blender's EEVEE GPU path
(``gpu_shader_material_wavelength.glsl`` + the ramp built by
``IMB_colormanagement_wavelength_to_rgb_table`` in
``source/blender/imbuf/intern/colormanagement.cc``).

Blender's EEVEE implementation has two parts:

1.  **Ramp bake** (``node_shader_gpu_wavelength`` -> ``IMB_colormanagement_
    wavelength_to_rgb_table``). A 1-D ramp of ``CM_TABLE + 1 = 257`` RGBA texels
    is baked once. Texel ``i`` holds the color of wavelength
    ``380 + 400/257 * i`` nm. Each texel is computed as::

        xyz = wavelength_to_xyz(wl)          # CIE 1931 2-deg table, 5 nm, lerp
        rgb = xyz_to_scene_linear(xyz)       # CIE XYZ(D65) -> scene-linear (Rec.709)
        rgb = max(rgb, 0)

    ``wavelength_to_xyz`` uses ``ii = (wl - 380) / 5``, ``i = int(ii)`` (trunc
    toward zero), linear interpolation between rows ``i`` and ``i + 1`` of the
    81-entry ``cie_color_match`` table; wavelengths outside ``[380, 780)`` map to
    zero XYZ.

2.  **Shading-time lookup** (``node_wavelength`` GLSL)::

        t   = (wavelength - 380) / (780 - 380)
        rgb = texture(spectrummap, vec2(t, layer)).rgb   # GL_LINEAR, clamp-to-edge
        rgb *= 1.0 / 2.52                                # empirical scale, comps <= 1
        color = clamp(rgb, 0, 1)

    The ``1 / 2.52`` factor is an empirical exposure that keeps the brightest
    primary near 1.0; the final ``clamp(0, 1)`` is part of the EEVEE node (the
    Cycles/CPU path does **not** upper-clamp). We reproduce both, because the
    alignment oracle renders with EEVEE.

We reproduce this exactly: we embed Blender's ``cie_color_match`` table and the
``XYZ_TO_REC709`` matrix Blender's default OCIO config uses for scene-linear,
bake the same 257-texel ramp, then apply the same ``t`` remap, ``GL_LINEAR``
sampling (clamp-to-edge), ``1/2.52`` scale and ``clamp(0, 1)``.

The node has no parameters. The output is a piecewise-linear (hence
almost-everywhere differentiable) function of ``Wavelength``; gradients flow
through the ``t`` remap and the linear ramp interpolation, and are zeroed by the
``clamp(0, 1)`` saturation and the ``t``-out-of-range clamp-to-edge tails (which
matches the underlying behaviour). The CIE table and the XYZ->RGB matrix are
constants -- physical / color-management data, not optimisable parameters.
"""

from __future__ import annotations

import torch

from .registry import register


# ---------------------------------------------------------------------------
# CIE 1931 2-degree color-matching functions (xBar, yBar, zBar), tabulated every
# 5 nm from 380 nm (index 0) to 780 nm (index 80) -- 81 entries. Transcribed
# verbatim from Blender's ``cie_color_match`` table
# (source/blender/imbuf/intern/colormanagement.cc).
# ---------------------------------------------------------------------------
_CIE_COLOR_MATCH = (
    (0.0014, 0.0000, 0.0065), (0.0022, 0.0001, 0.0105), (0.0042, 0.0001, 0.0201),
    (0.0076, 0.0002, 0.0362), (0.0143, 0.0004, 0.0679), (0.0232, 0.0006, 0.1102),
    (0.0435, 0.0012, 0.2074), (0.0776, 0.0022, 0.3713), (0.1344, 0.0040, 0.6456),
    (0.2148, 0.0073, 1.0391), (0.2839, 0.0116, 1.3856), (0.3285, 0.0168, 1.6230),
    (0.3483, 0.0230, 1.7471), (0.3481, 0.0298, 1.7826), (0.3362, 0.0380, 1.7721),
    (0.3187, 0.0480, 1.7441), (0.2908, 0.0600, 1.6692), (0.2511, 0.0739, 1.5281),
    (0.1954, 0.0910, 1.2876), (0.1421, 0.1126, 1.0419), (0.0956, 0.1390, 0.8130),
    (0.0580, 0.1693, 0.6162), (0.0320, 0.2080, 0.4652), (0.0147, 0.2586, 0.3533),
    (0.0049, 0.3230, 0.2720), (0.0024, 0.4073, 0.2123), (0.0093, 0.5030, 0.1582),
    (0.0291, 0.6082, 0.1117), (0.0633, 0.7100, 0.0782), (0.1096, 0.7932, 0.0573),
    (0.1655, 0.8620, 0.0422), (0.2257, 0.9149, 0.0298), (0.2904, 0.9540, 0.0203),
    (0.3597, 0.9803, 0.0134), (0.4334, 0.9950, 0.0087), (0.5121, 1.0000, 0.0057),
    (0.5945, 0.9950, 0.0039), (0.6784, 0.9786, 0.0027), (0.7621, 0.9520, 0.0021),
    (0.8425, 0.9154, 0.0018), (0.9163, 0.8700, 0.0017), (0.9786, 0.8163, 0.0014),
    (1.0263, 0.7570, 0.0011), (1.0567, 0.6949, 0.0010), (1.0622, 0.6310, 0.0008),
    (1.0456, 0.5668, 0.0006), (1.0026, 0.5030, 0.0003), (0.9384, 0.4412, 0.0002),
    (0.8544, 0.3810, 0.0002), (0.7514, 0.3210, 0.0001), (0.6424, 0.2650, 0.0000),
    (0.5419, 0.2170, 0.0000), (0.4479, 0.1750, 0.0000), (0.3608, 0.1382, 0.0000),
    (0.2835, 0.1070, 0.0000), (0.2187, 0.0816, 0.0000), (0.1649, 0.0610, 0.0000),
    (0.1212, 0.0446, 0.0000), (0.0874, 0.0320, 0.0000), (0.0636, 0.0232, 0.0000),
    (0.0468, 0.0170, 0.0000), (0.0329, 0.0119, 0.0000), (0.0227, 0.0082, 0.0000),
    (0.0158, 0.0057, 0.0000), (0.0114, 0.0041, 0.0000), (0.0081, 0.0029, 0.0000),
    (0.0058, 0.0021, 0.0000), (0.0041, 0.0015, 0.0000), (0.0029, 0.0010, 0.0000),
    (0.0020, 0.0007, 0.0000), (0.0014, 0.0005, 0.0000), (0.0010, 0.0004, 0.0000),
    (0.0007, 0.0002, 0.0000), (0.0005, 0.0002, 0.0000), (0.0003, 0.0001, 0.0000),
    (0.0002, 0.0001, 0.0000), (0.0002, 0.0001, 0.0000), (0.0001, 0.0000, 0.0000),
    (0.0001, 0.0000, 0.0000), (0.0001, 0.0000, 0.0000), (0.0000, 0.0000, 0.0000),
)

# CIE XYZ (D65) -> linear Rec.709 / scene-linear, row-major so ``rgb = M @ xyz``.
# This is the transpose of Blender's column-major ``ocio::XYZ_TO_REC709``
# (source/blender/imbuf/opencolorio/OCIO_matrix.hh). For Blender's default OCIO
# config scene-linear *is* Linear Rec.709 (D65), so ``xyz_to_scene_linear`` equals
# this matrix.
_XYZ_TO_RGB = (
    (3.2409699, -1.5373832, -0.4986108),
    (-0.9692436, 1.8759675, 0.0415551),
    (0.0556301, -0.2039770, 1.0569715),
)

# Ramp resolution: CM_TABLE + 1 (CM_TABLE = 256, DNA_color_types.h).
_TABLE_WIDTH = 257

# Empirical scale from the GLSL (keeps the brightest component near 1.0).
_SCALE = 1.0 / 2.52

# Cache of baked ramps keyed by (dtype, device).
_RAMP_CACHE: dict = {}


def _wavelength_to_xyz(wl: torch.Tensor, cie: torch.Tensor) -> torch.Tensor:
    """CIE XYZ for wavelengths ``wl`` (..., ) using the 81-entry table.

    Reproduces Blender's ``wavelength_to_xyz``: ``ii = (wl - 380) / 5``,
    ``i = int(ii)`` (truncation toward zero), linear interpolation between rows
    ``i`` and ``i + 1``; wavelengths outside ``[380, 780)`` (``i < 0`` or
    ``i >= 80``) yield zero XYZ. Returns (..., 3).
    """
    ii = (wl - 380.0) * (1.0 / 5.0)
    i = torch.floor(ii).long()
    in_range = (i >= 0) & (i < 80)
    i_cl = torch.clamp(i, 0, 79)
    frac = (ii - i_cl.to(ii.dtype)).unsqueeze(-1)  # (..., 1)

    lo = cie[i_cl]       # (..., 3)
    hi = cie[i_cl + 1]   # (..., 3)
    xyz = lo + frac * (hi - lo)
    return torch.where(in_range.unsqueeze(-1), xyz, torch.zeros_like(xyz))


def _ramp_table(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Bake the (257, 3) wavelength -> scene-linear-RGB ramp (cached).

    Mirrors ``IMB_colormanagement_wavelength_to_rgb_table``: texel ``i`` is the
    color of wavelength ``380 + 400/257 * i``, computed as
    ``max(xyz_to_scene_linear(wavelength_to_xyz(wl)), 0)``.
    """
    key = (dtype, device)
    cached = _RAMP_CACHE.get(key)
    if cached is not None:
        return cached

    cie = torch.tensor(_CIE_COLOR_MATCH, dtype=dtype, device=device)  # (81, 3)
    idx = torch.arange(_TABLE_WIDTH, dtype=dtype, device=device)
    wl = 380.0 + (400.0 / _TABLE_WIDTH) * idx                          # (257,)

    xyz = _wavelength_to_xyz(wl, cie)                                  # (257, 3)
    m = torch.tensor(_XYZ_TO_RGB, dtype=dtype, device=device)          # (3, 3)
    rgb = xyz @ m.transpose(0, 1)                                      # row r = M @ xyz_r
    rgb = torch.clamp(rgb, min=0.0)

    _RAMP_CACHE[key] = rgb
    return rgb


def _sample_ramp(table: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Sample a (N, 3) ramp at normalized coords ``t`` with GL_LINEAR semantics.

    Emulates ``texture(spectrummap, vec2(t, layer))`` with ``GL_LINEAR``
    filtering and ``CLAMP_TO_EDGE``: texel centres sit at ``(j + 0.5) / N``, so
    the continuous index is ``u = t * N - 0.5`` clamped to ``[0, N-1]`` and
    linearly interpolated between neighbours. ``t`` is ``(..., 1)``; the result
    is ``(..., 3)``.
    """
    n = table.shape[0]
    u = t.squeeze(-1) * n - 0.5
    u = torch.clamp(u, 0.0, float(n - 1))
    i0 = torch.floor(u).long()
    i1 = torch.clamp(i0 + 1, max=n - 1)
    frac = (u - i0.to(u.dtype)).unsqueeze(-1)  # (..., 1)

    lo = table[i0]
    hi = table[i1]
    return lo + frac * (hi - lo)


@register("ShaderNodeWavelength")
def wavelength(inputs, props, ctx):
    """Blender Wavelength node: Wavelength (nm) -> linear Rec.709 Color.

    Input
        ``Wavelength`` -- scalar field ``(..., 1)`` in nanometres. Differentiable.

    Output
        ``Color`` -- color field ``(..., 3)`` (linear Rec.709), in ``[0, 1]``.

    Semantics: faithful to the EEVEE GPU path -- see the module docstring. The
    257-texel ramp is baked once from the CIE color-matching table and the
    XYZ->scene-linear matrix, then sampled at ``t = (wl - 380) / 400`` with
    bilinear (clamp-to-edge) filtering, scaled by ``1/2.52`` and clamped to
    ``[0, 1]``.
    """
    wl = inputs.get("Wavelength")
    if wl is None:
        wl = torch.full((1,), 500.0)
    if wl.shape[-1] != 1:
        # Defensive: collapse an accidental multi-channel input to a scalar.
        wl = wl.mean(dim=-1, keepdim=True)

    table = _ramp_table(wl.dtype, wl.device)

    t = (wl - 380.0) / (780.0 - 380.0)   # (..., 1); the sampler clamps to edge
    rgb = _sample_ramp(table, t)         # (..., 3)
    rgb = rgb * _SCALE
    return {"Color": torch.clamp(rgb, 0.0, 1.0)}
