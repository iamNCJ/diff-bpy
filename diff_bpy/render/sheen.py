"""EEVEE Principled "Sheen" lobe (Zeltner 2022 LTC microfiber sheen).

Blender 5.x renders the Principled Sheen with the *Practical Multiple-Scattering
Sheen* model (Zeltner, Burley & Chiang 2022): a Linearly-Transformed-Cosines
(LTC) microfiber lobe whose per-(cos_NI, roughness) transform and directional
albedo come from a precomputed 32x32 lookup table baked into the renderer. That
table is computed in C++ inside EEVEE and is not exposed to Python, so it cannot
be read back. We instead reproduce the lobe *empirically*: the two scalar fields
the model needs --

  * ``A(n_dot_v, sheen_roughness)``  -- the sheen directional albedo (the energy
    the sheen layer reflects, and equivalently the fraction it removes from the
    layers beneath it), and
  * ``Bd(n_dot_v, sheen_roughness)`` -- the point-lit sheen radiance / irradiance
    on the retro-reflective diagonal (view == light == normal), i.e. the LTC BRDF
    times ``N.L`` for the canonical overhead-light geometry,

are measured directly from EEVEE on the canonical scene (a flat dielectric with a
CONSTANT tilted Normal, swept so ``n_dot_v`` runs 1 -> ~0.07, at a grid of sheen
roughnesses) by solving ``render = (1 - w*A)*base + w*L`` from two base colours,
which isolates ``A`` and ``L`` exactly. See ``docs`` / the commit message for the
measurement rig.

How EEVEE composites the sheen (verified by ablation): it is a **top layer**.
Adding sheen attenuates *everything* underneath -- diffuse and the specular
highlight alike -- by ``(1 - w*A)`` (a glossy peak dims by exactly that factor),
and adds the sheen lobe on top. So

    radiance = (1 - w*A) * radiance_under_sheen
             + w * sheen_tint * ( irr * Bd * retro + A * ambient )

The ``retro`` factor re-aims the lobe for off-diagonal light directions. EEVEE
does **not** evaluate the LTC per light: it folds the Principled sheen into a
*scaled diffuse* closure (verified on EEVEE 5.1.2 by isolating the lobe over a
black base: it is Lambert in the light direction within <1% mean relative error
on both the flat plane and constant-tilted normals, and the four plane corners
are bit-identical, i.e. azimuthally symmetric -- any view-tangent LTC frame with
``b != 0`` would be asymmetric and errs 4-8%; consistently, the measured diagonal
satisfies ``Bd = A * nv / pi`` within ~1%). The exact re-aim is therefore
``retro = n_dot_l / n_dot_v``: identically 1 on the calibrated diagonal
(light == view), plain ``n_dot_l`` on the canonical flat plane (view == normal),
and free of the degenerate view-tangent frame a per-light LTC would need there.
Everything is plain differentiable torch with a trailing channel dim, and the
whole contribution is multiplied by ``w`` (Sheen Weight) so it is **exactly
zero** when Sheen Weight == 0.
"""

from __future__ import annotations

import torch

# --- EEVEE-measured sheen tables (Blender 5.1.2, canonical scene) -------------
# Axes: ``_SHEEN_ROUGH`` (Sheen Roughness, ascending) x ``_SHEEN_NV`` (n_dot_v,
# ascending). ``_SHEEN_A`` is the directional albedo, ``_SHEEN_BD`` is the
# diagonal (view==light==normal) BRDF*N.L. Both are 0 in the low-roughness /
# near-normal corner where EEVEE's LTC is degenerate and the closure is skipped.
_SHEEN_NV = (
    0.06976, 0.17365, 0.30902, 0.43837, 0.55919, 0.66913,
    0.76604, 0.84805, 0.91355, 0.96126, 0.99027, 1.0,
)
_SHEEN_ROUGH = (
    0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00,
)
_SHEEN_A = (
    (0.03991, 0.00677, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000),
    (0.12909, 0.03608, 0.00641, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000),
    (0.23475, 0.07901, 0.02368, 0.00207, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000),
    (0.33338, 0.13319, 0.05165, 0.01461, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000),
    (0.42021, 0.19411, 0.08630, 0.03551, 0.00813, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000),
    (0.48810, 0.25515, 0.12499, 0.06075, 0.02467, 0.00207, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000),
    (0.53756, 0.31610, 0.17022, 0.09415, 0.04707, 0.01836, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000),
    (0.57515, 0.37023, 0.21763, 0.12968, 0.07403, 0.03882, 0.01429, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000),
    (0.60563, 0.41991, 0.26502, 0.16944, 0.10494, 0.06332, 0.03462, 0.01218, 0.00000, 0.00000, 0.00000, 0.00000),
    (0.62443, 0.46053, 0.31245, 0.21127, 0.14195, 0.09185, 0.05703, 0.03238, 0.01619, 0.00407, 0.00000, 0.00000),
    (0.64068, 0.49657, 0.35546, 0.25321, 0.17905, 0.12446, 0.08538, 0.05673, 0.03647, 0.02237, 0.01616, 0.01199),
    (0.64789, 0.52603, 0.39653, 0.29521, 0.21805, 0.15918, 0.11586, 0.08509, 0.06080, 0.04470, 0.03638, 0.03231),
    (0.65725, 0.55291, 0.43095, 0.33473, 0.25715, 0.19583, 0.15044, 0.11554, 0.08920, 0.07117, 0.06278, 0.05678),
    (0.66428, 0.57339, 0.46545, 0.37451, 0.29625, 0.23253, 0.18489, 0.14595, 0.11972, 0.10165, 0.08919, 0.08712),
    (0.66670, 0.58927, 0.49355, 0.40796, 0.33326, 0.27145, 0.22149, 0.18248, 0.15215, 0.13200, 0.11955, 0.11751),
    (0.66889, 0.60495, 0.51930, 0.44155, 0.37038, 0.30800, 0.26004, 0.21904, 0.18879, 0.16655, 0.15415, 0.14993),
    (0.66881, 0.61397, 0.54094, 0.47088, 0.40327, 0.34483, 0.29467, 0.25564, 0.22543, 0.20100, 0.18861, 0.18445),
    (0.67130, 0.62524, 0.56047, 0.49602, 0.43620, 0.37948, 0.33129, 0.29221, 0.25983, 0.23748, 0.22505, 0.22117),
    (0.67130, 0.63206, 0.57776, 0.51896, 0.46284, 0.41199, 0.36597, 0.32871, 0.29823, 0.27600, 0.26154, 0.25539),
    (0.67130, 0.63651, 0.59262, 0.53984, 0.48964, 0.44265, 0.40050, 0.36320, 0.33274, 0.31249, 0.29803, 0.29396),
)
_SHEEN_BD = (
    (0.00086, 0.00037, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000),
    (0.00293, 0.00198, 0.00067, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000),
    (0.00528, 0.00439, 0.00238, 0.00027, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000),
    (0.00753, 0.00733, 0.00495, 0.00216, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000),
    (0.00944, 0.01065, 0.00828, 0.00500, 0.00155, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000),
    (0.01096, 0.01402, 0.01219, 0.00851, 0.00448, 0.00062, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000),
    (0.01211, 0.01728, 0.01657, 0.01297, 0.00845, 0.00392, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000),
    (0.01296, 0.02028, 0.02123, 0.01797, 0.01327, 0.00825, 0.00353, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000),
    (0.01360, 0.02295, 0.02580, 0.02351, 0.01879, 0.01340, 0.00825, 0.00337, 0.00000, 0.00000, 0.00000, 0.00000),
    (0.01407, 0.02525, 0.03037, 0.02918, 0.02499, 0.01960, 0.01394, 0.00858, 0.00458, 0.00123, 0.00000, 0.00000),
    (0.01439, 0.02718, 0.03466, 0.03499, 0.03155, 0.02640, 0.02053, 0.01517, 0.01046, 0.00708, 0.00537, 0.00458),
    (0.01462, 0.02884, 0.03856, 0.04080, 0.03844, 0.03362, 0.02809, 0.02249, 0.01749, 0.01383, 0.01157, 0.01074),
    (0.01479, 0.03022, 0.04208, 0.04633, 0.04533, 0.04145, 0.03613, 0.03055, 0.02566, 0.02183, 0.01949, 0.01833),
    (0.01492, 0.03135, 0.04532, 0.05160, 0.05223, 0.04929, 0.04463, 0.03918, 0.03441, 0.03076, 0.02802, 0.02742),
    (0.01499, 0.03226, 0.04808, 0.05647, 0.05895, 0.05734, 0.05359, 0.04861, 0.04400, 0.04028, 0.03788, 0.03714),
    (0.01506, 0.03306, 0.05056, 0.06093, 0.06533, 0.06518, 0.06258, 0.05825, 0.05406, 0.05042, 0.04849, 0.04785),
    (0.01508, 0.03365, 0.05275, 0.06498, 0.07120, 0.07281, 0.07131, 0.06821, 0.06453, 0.06118, 0.05887, 0.05901),
    (0.01510, 0.03418, 0.05456, 0.06863, 0.07688, 0.08023, 0.08005, 0.07790, 0.07498, 0.07225, 0.07045, 0.06959),
    (0.01512, 0.03461, 0.05618, 0.07187, 0.08188, 0.08703, 0.08856, 0.08752, 0.08559, 0.08331, 0.08203, 0.08134),
    (0.01512, 0.03493, 0.05760, 0.07471, 0.08653, 0.09342, 0.09656, 0.09696, 0.09577, 0.09439, 0.09278, 0.09231),
)

# Module-level tensor cache, keyed by (device, dtype). Building the constant grids
# once keeps the per-call cost to a couple of gathers + lerps.
_CACHE: dict = {}


def _grids(device, dtype):
    key = (device, dtype)
    g = _CACHE.get(key)
    if g is None:
        nv = torch.tensor(_SHEEN_NV, device=device, dtype=dtype)
        rough = torch.tensor(_SHEEN_ROUGH, device=device, dtype=dtype)
        a = torch.tensor(_SHEEN_A, device=device, dtype=dtype)
        bd = torch.tensor(_SHEEN_BD, device=device, dtype=dtype)
        g = (nv, rough, a, bd)
        _CACHE[key] = g
    return g


def _axis_frac(coord: torch.Tensor, axis: torch.Tensor):
    """Return (lo_index, weight) so that ``lerp(table[lo], table[lo+1], w)`` is the
    linear interpolation of ``coord`` on the ascending ``axis`` (clamped at ends)."""
    n = axis.numel()
    # index of the first axis node >= coord, then step back one to get the cell.
    idx = torch.searchsorted(axis, coord.clamp(float(axis[0]), float(axis[-1])))
    hi = idx.clamp(1, n - 1)
    lo = hi - 1
    a0 = axis[lo]
    a1 = axis[hi]
    w = ((coord - a0) / (a1 - a0).clamp(min=1e-8)).clamp(0.0, 1.0)
    return lo, hi, w


def _bilerp(table: torch.Tensor, rough_axis, nv_axis, rough: torch.Tensor, nv: torch.Tensor):
    """Differentiable bilinear sample of ``table[rough, nv]`` (shape ``(R, V)``).

    ``rough`` and ``nv`` are ``(..., 1)`` tensors; the result is ``(..., 1)``.
    """
    rl, rh, rw = _axis_frac(rough, rough_axis)
    vl, vh, vw = _axis_frac(nv, nv_axis)
    # Gather the four corners. Indices are (...,1); flatten the table to index it.
    V = nv_axis.numel()
    flat = table.reshape(-1)

    def corner(ri, vi):
        return flat[(ri * V + vi).clamp(0, flat.numel() - 1)]

    c00 = corner(rl, vl)
    c01 = corner(rl, vh)
    c10 = corner(rh, vl)
    c11 = corner(rh, vh)
    top = torch.lerp(c00, c01, vw)
    bot = torch.lerp(c10, c11, vw)
    return torch.lerp(top, bot, rw)


def sheen_layer(
    *,
    sheen_weight,
    sheen_roughness,
    sheen_tint,
    n_dot_v,
    n_dot_l,
    light_dir,
    view,
    normal,
    irr,
    ambient,
):
    """Sheen contribution as ``(attenuation, additive)`` for the BSDF fold.

    Returns ``(one_minus_wA, add)`` where the caller composites the sheen as
    ``radiance * one_minus_wA + add``. ``add`` already carries Sheen Weight and
    Sheen Tint, and is exactly zero where Sheen Weight == 0 (the lobe and albedo
    are multiplied by ``w``), so a weight-0 material is bit-for-bit unchanged.

    All angle tensors are ``(..., 1)``; ``irr``/``ambient`` are ``(..., 3)`` (or
    broadcastable). ``light_dir``/``view``/``normal`` are ``(..., 3)`` and are
    accepted for the caller's stable kwargs but unused: EEVEE's sheen fold is
    Lambert-shaped, so ``n_dot_l``/``n_dot_v`` fully determine the lobe.
    """
    device = n_dot_v.device
    dtype = n_dot_v.dtype
    nv_axis, rough_axis, a_tab, bd_tab = _grids(device, dtype)

    # Blender constrains an unlinked socket value to [0, 1], but linked fields
    # can exceed that range. EEVEE preserves those values (while rejecting
    # negative closure weights), so do not saturate the upper end here.
    w = sheen_weight.clamp(min=0.0)
    rough = sheen_roughness.clamp(float(rough_axis[0]), 1.0)
    nv = n_dot_v.clamp(float(nv_axis[0]), 1.0)

    albedo = _bilerp(a_tab, rough_axis, nv_axis, rough, nv)
    bd = _bilerp(bd_tab, rough_axis, nv_axis, rough, nv)

    # Off-diagonal re-aim: EEVEE renders the Principled sheen as a *scaled
    # diffuse* closure (its GLSL reuses the diffuse lobe, scaled by the sheen
    # directional-albedo LUT), so the direct term is Lambert-shaped in the light
    # direction: ``irr * A(nv) * n_dot_l / pi``. The measured diagonal table
    # already satisfies ``Bd(nv) = A(nv) * nv / pi``, so the exact re-aim is the
    # ratio ``n_dot_l / n_dot_v`` -- identically 1 on the calibrated diagonal
    # (light == view), plain ``n_dot_l`` on the canonical flat plane
    # (view == normal). A per-light LTC evaluation would need a view-tangent
    # frame that *degenerates to the zero vector* exactly there (view parallel
    # to normal, every pixel of the canonical plane) -- and EEVEE's measured
    # lobe is azimuthally symmetric, ruling such a frame out anyway. ``nv`` is
    # clamped to the table's positive floor above, so the division is safe.
    retro = n_dot_l.clamp(min=0.0) / nv

    lobe = irr * bd * retro
    # Sheen Tint colours the lobe per channel (verified: the lobe over black scales
    # exactly as ``tint * white_lobe``). The base attenuation, however, is driven by
    # the sheen layer's overall coverage, which EEVEE keys off the tint's *peak*
    # channel, not per channel (verified: a (1,0,0) tint still dims green by the
    # full albedo, while a (0.5,0.5,0.5) tint dims by half). So the layer occludes
    # what's beneath by ``w * max(tint) * A`` and adds ``w * tint * (lobe + A*amb)``.
    tint_peak = sheen_tint.amax(dim=-1, keepdim=True)
    add = w * sheen_tint * (lobe + albedo * ambient)
    # The running weight of layers beneath sheen cannot become negative even
    # for HDR tints or linked weights greater than one.
    one_minus_wa = (1.0 - w * tint_peak * albedo).clamp(min=0.0)
    return one_minus_wa, add
