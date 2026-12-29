# Adapted for PyTorch by the diff-bpy authors from Blender shader code and data.
# Cycles portions copyright 2024-2025 Blender Authors (Apache-2.0).
# See THIRD_PARTY_NOTICES.md and LICENSES/ for upstream notices and terms.

"""Radial Tiling node (``ShaderNodeRadialTiling``).

A direct, vectorised port of Blender 5.0's shared rounded-polygon implementation
(``intern/cycles/kernel/svm/radial_tiling_shared.h`` / ``node_radial_tiling.osl``
/ the GLSL twin). The node maps a 2D coordinate (only ``Vector.xy`` is used) to a
set of "rounded regular polygon" tiling fields:

* ``Segment Coordinates`` (vec3): ``(r_gon_parameter, l_angle_bisector, 0)``. The
  x channel is the tangential parameter across a segment (in ``[-1, 1]`` raw, or
  ``[0, 1]`` when ``normalize`` is on), the y channel is the radial distance to
  the polygon edge (``l_angle_bisector``; ``- 1`` is applied when not normalized).
* ``Segment ID`` (float): ``floor(sides * (atan2(y, x) / 2pi + [y < 0]))``.
* ``Segment Width`` (float): ``max_unit_parameter`` -- the half-width of a segment
  in the same units as the un-normalized ``r_gon_parameter``.
* ``Segment Rotation`` (float): ``x_axis_A_angle_bisector`` -- the angle of the
  current segment's angle-bisector measured CCW from the +X axis.

Properties:

* ``normalize`` (bool): remaps ``r_gon_parameter`` from ``[-1, 1]`` to ``[0, 1]``
  and divides it by the local segment width; otherwise ``l_angle_bisector`` has
  ``1`` subtracted (so the polygon boundary sits at ``0``).

The reference clamps ``Sides`` to ``>= 2`` and ``Roundness`` to ``[0, 1]`` before
use; we do the same. ``Sides`` controls the polygon's vertex count and may be
fractional (irregular polygon). The reference has three regimes:

* integer ``sides``: regular polygon (with ``roundness == 0``/``== 1`` fast paths),
* fractional ``sides`` with ``roundness == 0``: irregular straight polygon,
* fractional ``sides`` with ``0 < roundness < 1``: irregular rounded polygon.

Because the canonical preview pipeline evaluates one ``(Sides, Roundness)`` per
material, the per-pixel branches in those regimes are selected from the scalar
``Sides``/``Roundness`` values; we still compute everything with ``torch.where``
so the forward is a single broadcasting expression over the ``(H, W)`` field and
stays differentiable in ``Vector`` (and, on the smooth interior of a regime, in
``Sides``/``Roundness``). All divisions and square roots are guarded so that
degenerate inputs (the origin, a zero divisor) do not produce NaNs that would
poison the autograd graph elsewhere in the image.

Differentiability: the output is a continuous, piecewise-smooth function of
``Vector`` (and of ``Sides``/``Roundness`` away from the regime boundaries
``fract(sides) == 0`` and ``roundness in {0, 1}`` where the formula switches
branches). ``Segment ID`` and the branch selection use ``floor``/comparisons and
therefore have zero gradient almost everywhere, exactly like Blender's GPU code.
"""

from __future__ import annotations

import math

import torch

from diff_bpy.nodes.registry import register

_PI = math.pi
_2PI = 2.0 * math.pi


def _safe_div(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a / b`` returning 0 where ``b == 0``, with the graph kept on the live path."""
    safe = torch.where(b == 0, torch.ones_like(b), b)
    return torch.where(b == 0, torch.zeros_like(a + b), a / safe)


def _safe_sqrt(x: torch.Tensor) -> torch.Tensor:
    """``sqrt(max(x, 0))`` -- matches the reference where the radicand is >= 0."""
    return torch.sqrt(x.clamp(min=0.0))


def _sqr(x: torch.Tensor) -> torch.Tensor:
    return x * x


def _calc_out_variables(normalize, sides, roundness, cx, cy):
    """Vectorised port of ``calculate_out_variables`` -> (l_ab, r_gon, max_unit, x_axis_A_ab).

    All arguments are broadcastable ``(...,1)`` tensors. ``sides`` is already
    clamped to ``>= 2`` and ``roundness`` to ``[0, 1]`` by the caller. Branch
    selection is performed with masks; every divisor / square-root radicand is
    guarded so unused branches never emit NaN/Inf.
    """
    l_coord = _safe_sqrt(cx * cx + cy * cy)

    # --- quantities common to every regime ---
    x_axis_A_coord = torch.atan2(cy, cx) + (cy < 0.0).to(cx.dtype) * _2PI
    sd_A_ab = _PI / sides  # segment_divider_A_angle_bisector
    sd_A_nsd = 2.0 * sd_A_ab  # ..._A_next_segment_divider
    seg_id = torch.floor(_safe_div(x_axis_A_coord, sd_A_nsd))
    sd_A_coord = x_axis_A_coord - seg_id * sd_A_nsd

    is_integer = torch.frac(sides) == 0.0
    is_round0 = roundness == 0.0
    is_round1 = roundness == 1.0

    # Defaults; each regime overwrites these where its mask is active.
    out_l = l_coord
    out_r = torch.zeros_like(l_coord)
    out_w = torch.zeros_like(l_coord)
    out_x = seg_id * sd_A_nsd + sd_A_ab

    # ------------------------------------------------------------------ #
    # Regime A: integer sides, roundness == 0 (regular straight polygon)
    # ------------------------------------------------------------------ #
    l_ab_A = l_coord * torch.cos(sd_A_ab - sd_A_coord)
    r_A = l_ab_A * torch.tan(torch.abs(sd_A_ab - sd_A_coord))
    r_A = torch.where(sd_A_coord < sd_A_ab, -r_A, r_A)
    r_A_norm = _safe_div(r_A, l_ab_A * torch.tan(sd_A_ab))
    # normalize only divides when sides != 2.
    r_A_final = torch.where(normalize & (sides != 2.0), r_A_norm, r_A)
    w_A = torch.where(sides != 2.0, torch.tan(sd_A_ab), torch.zeros_like(sd_A_ab))

    # ------------------------------------------------------------------ #
    # Regime B: integer sides, roundness == 1 (regular rounded / circular)
    # ------------------------------------------------------------------ #
    r_B = torch.abs(sd_A_ab - sd_A_coord)
    r_B = torch.where(sd_A_coord < sd_A_ab, -r_B, r_B)
    r_B_final = torch.where(normalize, _safe_div(r_B, sd_A_ab), r_B)
    # l for this regime is l_coord (already the default), width is sd_A_ab.

    # ------------------------------------------------------------------ #
    # Regime C: integer sides, 0 < roundness < 1 (regular rounded polygon)
    # ------------------------------------------------------------------ #
    sd_A_bevel = sd_A_ab - torch.atan((1.0 - roundness) * torch.tan(sd_A_ab))
    bevel_A_ab = sd_A_ab - sd_A_bevel
    ss_bevel = (1.0 - roundness) * sd_A_bevel  # spline_start_A_bevel_start

    # rounded sub-branch (near a corner)
    near_corner = (sd_A_coord >= sd_A_nsd - sd_A_bevel) | (sd_A_coord < sd_A_bevel)
    nearest_sd_SA = sd_A_coord - (sd_A_coord > sd_A_ab).to(cx.dtype) * sd_A_nsd
    l_cc = _safe_div(1.0 - roundness, torch.cos(sd_A_ab))
    l_coord_R_bevel = torch.cos(nearest_sd_SA) * l_cc + _safe_sqrt(
        _sqr(torch.cos(nearest_sd_SA) * l_cc) + _sqr(roundness) - _sqr(l_cc)
    )
    l_ab_Cr = _safe_div(l_coord, l_coord_R_bevel)
    coord_A_bevel_C = sd_A_bevel - torch.abs(nearest_sd_SA)
    cos_bab = torch.cos(bevel_A_ab)
    r_Cr = l_coord * torch.sin(bevel_A_ab)
    r_Cr_lo = r_Cr + l_coord * cos_bab * coord_A_bevel_C + 0.5 * (
        1.0 - l_coord * cos_bab
    ) * _safe_div(_sqr(coord_A_bevel_C), ss_bevel)
    r_Cr_hi = r_Cr + ss_bevel * (0.5 * l_coord * cos_bab - 0.5) + coord_A_bevel_C
    r_Cr = torch.where(coord_A_bevel_C < ss_bevel, r_Cr_lo, r_Cr_hi)
    r_Cr = torch.where(sd_A_coord < sd_A_ab, -r_Cr, r_Cr)
    nb_ab_Cr = l_ab_Cr * torch.tan(bevel_A_ab) + ss_bevel * (0.5 * l_ab_Cr + 0.5) + roundness * sd_A_bevel
    nb_co_Cr = l_coord * torch.sin(bevel_A_ab) + ss_bevel * (0.5 * l_coord * cos_bab + 0.5) + roundness * sd_A_bevel
    t_Cr = _safe_div(coord_A_bevel_C, sd_A_bevel)
    r_Cr_norm = _safe_div(r_Cr, torch.lerp(nb_ab_Cr, nb_co_Cr, t_Cr))
    r_Cr = torch.where(normalize, r_Cr_norm, r_Cr)

    # straight sub-branch (along an edge)
    l_ab_Cs = l_ab_A
    r_Cs = l_ab_Cs * torch.tan(torch.abs(sd_A_ab - sd_A_coord))
    r_Cs = torch.where(sd_A_coord < sd_A_ab, -r_Cs, r_Cs)
    nb_Cs = l_ab_Cs * torch.tan(bevel_A_ab) + ss_bevel * (0.5 * l_ab_Cs + 0.5) + roundness * sd_A_bevel
    r_Cs = torch.where(normalize, _safe_div(r_Cs, nb_Cs), r_Cs)

    w_C = torch.tan(bevel_A_ab) + ss_bevel + roundness * sd_A_bevel
    l_C = torch.where(near_corner, l_ab_Cr, l_ab_Cs)
    r_C = torch.where(near_corner, r_Cr, r_Cs)

    # ------------------------------------------------------------------ #
    # Regime D: fractional sides, roundness == 0 (irregular straight polygon)
    # ------------------------------------------------------------------ #
    last_ab_A_x = _PI - torch.floor(sides) * sd_A_ab  # last_angle_bisector_A_x_axis
    last_sd_A_x = 2.0 * last_ab_A_x
    in_regular_D = x_axis_A_coord < _2PI - last_sd_A_x

    # regular straight
    r_Dr = l_ab_A * torch.tan(torch.abs(sd_A_ab - sd_A_coord))
    r_Dr = torch.where(sd_A_coord < sd_A_ab, -r_Dr, r_Dr)
    r_Dr = torch.where(normalize, _safe_div(r_Dr, l_ab_A * torch.tan(sd_A_ab)), r_Dr)
    w_Dr = torch.tan(sd_A_ab)
    x_Dr = seg_id * sd_A_nsd + sd_A_ab
    l_Dr = l_ab_A

    # irregular straight (last segment)
    l_ab_R = _safe_div(torch.cos(sd_A_ab), torch.cos(last_ab_A_x))
    l_last_ab_D = l_coord * torch.cos(last_ab_A_x - sd_A_coord)
    l_Di = l_ab_R * l_last_ab_D
    r_Di = l_ab_R * l_last_ab_D * torch.tan(torch.abs(last_ab_A_x - sd_A_coord))
    r_Di = torch.where(sd_A_coord < last_ab_A_x, -r_Di, r_Di)
    r_Di = torch.where(normalize, _safe_div(r_Di, l_ab_R * l_last_ab_D * torch.tan(last_ab_A_x)), r_Di)
    w_Di = torch.tan(last_ab_A_x)
    x_Di = seg_id * sd_A_nsd + last_ab_A_x

    l_D = torch.where(in_regular_D, l_Dr, l_Di)
    r_D = torch.where(in_regular_D, r_Dr, r_Di)
    w_D = torch.where(in_regular_D, w_Dr, w_Di)
    x_D = torch.where(in_regular_D, x_Dr, x_Di)

    # ------------------------------------------------------------------ #
    # Regime E: fractional sides, 0 < roundness < 1 (irregular rounded polygon)
    # ------------------------------------------------------------------ #
    l_E, r_E, w_E, x_E = _calc_irregular_circular(
        normalize, sides, roundness, cx, cy, l_coord, x_axis_A_coord,
        sd_A_ab, sd_A_nsd, seg_id, sd_A_coord, sd_A_bevel, bevel_A_ab,
        last_ab_A_x, last_sd_A_x,
    )

    # ------------------------------------------------------------------ #
    # Select the active regime.
    # ------------------------------------------------------------------ #
    # integer-sides choice between A / B / C
    out_l_int = torch.where(is_round0, l_ab_A, torch.where(is_round1, l_coord, l_C))
    out_r_int = torch.where(is_round0, r_A_final, torch.where(is_round1, r_B_final, r_C))
    out_w_int = torch.where(is_round0, w_A, torch.where(is_round1, sd_A_ab, w_C))
    # x_axis_A_ab is the same expression in all integer regimes.
    out_x_int = seg_id * sd_A_nsd + sd_A_ab

    # fractional-sides choice between D / E
    out_l_frac = torch.where(is_round0, l_D, l_E)
    out_r_frac = torch.where(is_round0, r_D, r_E)
    out_w_frac = torch.where(is_round0, w_D, w_E)
    out_x_frac = torch.where(is_round0, x_D, x_E)

    out_l = torch.where(is_integer, out_l_int, out_l_frac)
    out_r = torch.where(is_integer, out_r_int, out_r_frac)
    out_w = torch.where(is_integer, out_w_int, out_w_frac)
    out_x = torch.where(is_integer, out_x_int, out_x_frac)

    # The r_gon_parameter is defined to 0 at the origin (un-normalized case).
    at_origin = (cx == 0.0) & (cy == 0.0)
    out_r = torch.where(at_origin, torch.zeros_like(out_r), out_r)

    # Final normalize remap, matching the shared trailer.
    out_r = torch.where(normalize, 0.5 * out_r + 0.5, out_r)
    out_l = torch.where(normalize, out_l, out_l - 1.0)

    return out_l, out_r, out_w, out_x


def _calc_irregular_circular(
    normalize, sides, roundness, cx, cy, l_coord, x_axis_A_coord,
    sd_A_ab, sd_A_nsd, seg_id, sd_A_coord, sd_A_bevel, bevel_A_ab,
    last_ab_A_x, last_sd_A_x,
):
    """Vectorised port of ``calculate_out_variables_irregular_circular``.

    Returns ``(l_angle_bisector, r_gon_parameter, max_unit_parameter,
    x_axis_A_angle_bisector)``. This branch is only selected for fractional
    ``sides`` with ``0 < roundness < 1``; for any other regime its result is
    discarded by the caller's masks, so guarded divisions/sqrts suffice.
    """
    dt = cx.dtype
    inner_last_bevel_A_x = last_ab_A_x - torch.atan((1.0 - roundness) * torch.tan(last_ab_A_x))
    l_last_circ_r = roundness * torch.tan(last_ab_A_x) / torch.clamp(
        torch.tan(0.5 * (sd_A_ab + last_ab_A_x)).abs(), min=1e-12
    ) * torch.sign(torch.tan(0.5 * (sd_A_ab + last_ab_A_x)) + 1e-30)
    # The denominator tan(0.5*(sd_A_ab+last_ab_A_x)) is strictly positive for the
    # valid parameter range; the guard above only protects degenerate evaluations.
    cos_off = torch.cos(last_ab_A_x - inner_last_bevel_A_x)
    lcc_x = _safe_div(torch.cos(inner_last_bevel_A_x), cos_off) - l_last_circ_r * torch.cos(last_ab_A_x)
    lcc_y = l_last_circ_r * torch.sin(last_ab_A_x) - _safe_div(torch.sin(inner_last_bevel_A_x), cos_off)
    olb_x = lcc_x + l_last_circ_r * torch.cos(sd_A_ab)
    olb_y = lcc_y + l_last_circ_r * torch.sin(sd_A_ab)
    x_axis_A_olb = torch.atan(_safe_div(olb_y, olb_x))
    olb_A_ab = sd_A_ab - x_axis_A_olb

    cond_outer = (x_axis_A_coord >= x_axis_A_olb) & (
        x_axis_A_coord < _2PI - last_sd_A_x - x_axis_A_olb
    )

    # ---- cond_outer == True: regular straight OR regular rounded ----
    straight_mask = (
        ((sd_A_coord >= sd_A_bevel) & (sd_A_coord < sd_A_nsd - sd_A_bevel))
        | (x_axis_A_coord >= _2PI - last_sd_A_x - sd_A_bevel)
        | (x_axis_A_coord < sd_A_bevel)
    )

    # regular straight (within cond_outer)
    l_ab_s = l_coord * torch.cos(sd_A_ab - sd_A_coord)
    ss_bevel = (1.0 - roundness) * sd_A_bevel
    r_s = l_ab_s * torch.tan(torch.abs(sd_A_ab - sd_A_coord))
    r_s = torch.where(sd_A_coord < sd_A_ab, -r_s, r_s)
    # normalize: choose between the "irregular rounded outer" and "regular" denominators
    is_outer_irreg = (x_axis_A_coord >= _2PI - last_sd_A_x - sd_A_ab) | (x_axis_A_coord < sd_A_ab)
    eff = 1.0 - _safe_div(torch.tan(sd_A_ab - x_axis_A_olb), torch.tan(sd_A_ab))
    ss_olb = (1.0 - eff) * x_axis_A_olb
    nb_s_outer = l_ab_s * torch.tan(olb_A_ab) + ss_olb * (0.5 * l_ab_s + 0.5) + eff * x_axis_A_olb
    nb_s_reg = l_ab_s * torch.tan(bevel_A_ab) + ss_bevel * (0.5 * l_ab_s + 0.5) + roundness * sd_A_bevel
    nb_s = torch.where(is_outer_irreg, nb_s_outer, nb_s_reg)
    r_s = torch.where(normalize, _safe_div(r_s, nb_s), r_s)
    w_s = torch.tan(bevel_A_ab) + ss_bevel + roundness * sd_A_bevel
    x_s = seg_id * sd_A_nsd + sd_A_ab

    # regular rounded (within cond_outer)
    nearest_sd_SA = sd_A_coord - (sd_A_coord > sd_A_ab).to(dt) * sd_A_nsd
    l_cc = _safe_div(1.0 - roundness, torch.cos(sd_A_ab))
    l_coord_R = torch.cos(nearest_sd_SA) * l_cc + _safe_sqrt(
        _sqr(torch.cos(nearest_sd_SA) * l_cc) + _sqr(roundness) - _sqr(l_cc)
    )
    l_ab_r = _safe_div(l_coord, l_coord_R)
    coord_A_bevel = sd_A_bevel - torch.abs(nearest_sd_SA)
    cos_bab = torch.cos(bevel_A_ab)
    r_r = l_coord * torch.sin(bevel_A_ab)
    r_r_lo = r_r + l_coord * cos_bab * coord_A_bevel + 0.5 * (1.0 - l_coord * cos_bab) * _safe_div(
        _sqr(coord_A_bevel), ss_bevel
    )
    r_r_hi = r_r + ss_bevel * (0.5 * l_coord * cos_bab - 0.5) + coord_A_bevel
    r_r = torch.where(coord_A_bevel < ss_bevel, r_r_lo, r_r_hi)
    r_r = torch.where(sd_A_coord < sd_A_ab, -r_r, r_r)
    nb_ab_r = l_ab_r * torch.tan(bevel_A_ab) + ss_bevel * (0.5 * l_ab_r + 0.5) + roundness * sd_A_bevel
    nb_co_r = l_coord * torch.sin(bevel_A_ab) + ss_bevel * (0.5 * l_coord * cos_bab + 0.5) + roundness * sd_A_bevel
    t_r = _safe_div(coord_A_bevel, sd_A_bevel)
    r_r = torch.where(normalize, _safe_div(r_r, torch.lerp(nb_ab_r, nb_co_r, t_r)), r_r)
    w_r = torch.tan(bevel_A_ab) + ss_bevel + roundness * sd_A_bevel
    x_r = seg_id * sd_A_nsd + sd_A_ab

    l_outer = torch.where(straight_mask, l_ab_s, l_ab_r)
    r_outer = torch.where(straight_mask, r_s, r_r)
    w_outer = torch.where(straight_mask, w_s, w_r)
    x_outer = torch.where(straight_mask, x_s, x_r)

    # ---- cond_outer == False: irregular straight OR irregular rounded ----
    inner_last_bevel_A_lab = last_ab_A_x - inner_last_bevel_A_x
    irreg_straight_mask = (
        x_axis_A_coord >= _2PI - last_sd_A_x + inner_last_bevel_A_x
    ) & (x_axis_A_coord < _2PI - inner_last_bevel_A_x)

    # irregular straight
    l_ab_R = _safe_div(torch.cos(sd_A_ab), torch.cos(last_ab_A_x))
    l_last_ab_is = l_coord * torch.cos(last_ab_A_x - sd_A_coord)
    l_is = l_ab_R * l_last_ab_is
    ss_bevel_is = (1.0 - roundness) * inner_last_bevel_A_x
    r_is = l_ab_R * l_last_ab_is * torch.tan(torch.abs(last_ab_A_x - sd_A_coord))
    r_is = torch.where(sd_A_coord < last_ab_A_x, -r_is, r_is)
    nb_is = l_ab_R * (
        l_last_ab_is * torch.tan(inner_last_bevel_A_lab)
        + ss_bevel_is * (0.5 * l_last_ab_is + 0.5)
        + roundness * inner_last_bevel_A_x
    )
    r_is = torch.where(normalize, _safe_div(r_is, nb_is), r_is)
    w_is = torch.tan(inner_last_bevel_A_lab) + l_ab_R * (
        ss_bevel_is * (_safe_div(torch.tensor(0.5, dtype=dt), l_ab_R) + 0.5)
        + roundness * inner_last_bevel_A_x
    )
    x_is = seg_id * sd_A_nsd + last_ab_A_x

    # irregular rounded
    nearest_sd_MSA = torch.atan2(cy, cx)
    flip = (x_axis_A_coord >= _2PI - last_sd_A_x - x_axis_A_olb) & (
        x_axis_A_coord < _2PI - last_ab_A_x
    )
    nearest_sd_MSA = torch.where(flip, -(nearest_sd_MSA + last_sd_A_x), nearest_sd_MSA)
    proj = torch.sin(nearest_sd_MSA) * lcc_y + torch.cos(nearest_sd_MSA) * lcc_x
    l_coord_R_last = proj + _safe_sqrt(_sqr(proj) + _sqr(l_last_circ_r) - _sqr(lcc_x) - _sqr(lcc_y))
    l_ab_R2 = _safe_div(torch.cos(sd_A_ab), torch.cos(last_ab_A_x))
    l_last_ab_ir = _safe_div(l_coord, l_coord_R_last)
    l_ir = l_ab_R2 * l_last_ab_ir

    # inner rounded part (nearest_sd_MSA < 0)
    ss_bevel_in = (1.0 - roundness) * inner_last_bevel_A_x
    cab_in = inner_last_bevel_A_x - torch.abs(nearest_sd_MSA)
    cos_ilab = torch.cos(inner_last_bevel_A_lab)
    r_in = l_ab_R2 * l_coord * torch.sin(inner_last_bevel_A_lab)
    r_in_lo = r_in + l_ab_R2 * (
        l_coord * cos_ilab * cab_in
        + 0.5 * (1.0 - l_coord * cos_ilab) * _safe_div(_sqr(cab_in), ss_bevel_in)
    )
    r_in_hi = r_in + l_ab_R2 * (ss_bevel_in * (0.5 * l_coord * cos_ilab - 0.5) + cab_in)
    r_in = torch.where(cab_in < ss_bevel_in, r_in_lo, r_in_hi)
    r_in = torch.where(sd_A_coord < last_ab_A_x, -r_in, r_in)
    nb_ab_in = l_last_ab_ir * torch.tan(inner_last_bevel_A_lab) + ss_bevel_in * (
        0.5 * l_last_ab_ir + 0.5
    ) + roundness * inner_last_bevel_A_x
    nb_co_in = l_coord * torch.sin(inner_last_bevel_A_lab) + ss_bevel_in * (
        0.5 * l_coord * cos_ilab + 0.5
    ) + roundness * inner_last_bevel_A_x
    t_in = _safe_div(cab_in, inner_last_bevel_A_x)
    r_in = torch.where(normalize, _safe_div(r_in, l_ab_R2 * torch.lerp(nb_ab_in, nb_co_in, t_in)), r_in)
    w_in = torch.tan(inner_last_bevel_A_lab) + l_ab_R2 * (
        ss_bevel_in * (_safe_div(torch.tensor(0.5, dtype=dt), l_ab_R2) + 0.5)
        + roundness * inner_last_bevel_A_x
    )
    x_in = seg_id * sd_A_nsd + last_ab_A_x

    # outer rounded part (nearest_sd_MSA >= 0)
    eff_o = 1.0 - _safe_div(torch.tan(sd_A_ab - x_axis_A_olb), torch.tan(sd_A_ab))
    ss_olb_o = (1.0 - eff_o) * x_axis_A_olb
    cab_o = x_axis_A_olb - torch.abs(nearest_sd_MSA)
    cos_oab = torch.cos(olb_A_ab)
    r_o = l_coord * torch.sin(olb_A_ab)
    r_o_lo = r_o + l_coord * cos_oab * cab_o + 0.5 * (1.0 - l_coord * cos_oab) * _safe_div(
        _sqr(cab_o), ss_olb_o
    )
    r_o_hi = r_o + ss_olb_o * (0.5 * l_coord * cos_oab - 0.5) + cab_o
    r_o = torch.where(cab_o < ss_olb_o, r_o_lo, r_o_hi)
    r_o = torch.where(sd_A_coord < sd_A_ab, -r_o, r_o)
    nb_ab_o = l_ir * torch.tan(olb_A_ab) + ss_olb_o * (0.5 * l_ir + 0.5) + eff_o * x_axis_A_olb
    nb_co_o = l_coord * torch.sin(olb_A_ab) + ss_olb_o * (0.5 * l_coord * cos_oab + 0.5) + eff_o * x_axis_A_olb
    t_o = _safe_div(cab_o, x_axis_A_olb)
    r_o = torch.where(normalize, _safe_div(r_o, torch.lerp(nb_ab_o, nb_co_o, t_o)), r_o)
    ss_bevel_o = (1.0 - roundness) * sd_A_bevel
    w_o = torch.tan(bevel_A_ab) + ss_bevel_o + roundness * sd_A_bevel
    x_o = seg_id * sd_A_nsd + sd_A_ab

    inner_mask = nearest_sd_MSA < 0.0
    l_irr = torch.where(inner_mask, l_ir, l_ir)  # l is the same expression for inner/outer
    r_irr = torch.where(inner_mask, r_in, r_o)
    w_irr = torch.where(inner_mask, w_in, w_o)
    x_irr = torch.where(inner_mask, x_in, x_o)

    l_inner_region = torch.where(irreg_straight_mask, l_is, l_irr)
    r_inner_region = torch.where(irreg_straight_mask, r_is, r_irr)
    w_inner_region = torch.where(irreg_straight_mask, w_is, w_irr)
    x_inner_region = torch.where(irreg_straight_mask, x_is, x_irr)

    l = torch.where(cond_outer, l_outer, l_inner_region)
    r = torch.where(cond_outer, r_outer, r_inner_region)
    w = torch.where(cond_outer, w_outer, w_inner_region)
    x = torch.where(cond_outer, x_outer, x_inner_region)
    return l, r, w, x


def _segment_id(sides, cx, cy):
    """``floor(sides * (atan2(y, x) / 2pi + [y < 0]))`` -- ``calculate_out_segment_id``."""
    return torch.floor(sides * (_safe_div(torch.atan2(cy, cx), torch.tensor(_2PI, dtype=cx.dtype)) + (cy < 0.0).to(cx.dtype)))


@register("ShaderNodeRadialTiling")
def radial_tiling(inputs, props, ctx):
    """Blender Radial Tiling node; see module docstring for the full port notes."""
    vector = inputs.get("Vector")
    sides = inputs.get("Sides")
    roundness = inputs.get("Roundness")

    if vector is None:
        vector = torch.zeros(3)
    if sides is None:
        sides = torch.full((1,), 5.0, dtype=vector.dtype)
    if roundness is None:
        roundness = torch.zeros(1, dtype=vector.dtype)

    cx = vector[..., 0:1]
    cy = vector[..., 1:2]

    normalize_flag = bool(props.get("normalize", False))
    sides = torch.clamp(sides, min=2.0)
    roundness = torch.clamp(roundness, 0.0, 1.0)

    # ``normalize`` is a per-material constant; lift it to a boolean tensor so the
    # branch selection below can use ``torch.where`` uniformly with the field.
    normalize = torch.full(cx.shape, normalize_flag, dtype=torch.bool, device=cx.device)

    l_ab, r_gon, max_unit, x_axis_A_ab = _calc_out_variables(normalize, sides, roundness, cx, cy)
    seg_id = _segment_id(sides, cx, cy)

    zero = torch.zeros_like(r_gon)
    segment_coordinates = torch.cat([r_gon, l_ab, zero], dim=-1)

    return {
        "Segment Coordinates": segment_coordinates,
        "Segment ID": seg_id,
        "Segment Width": max_unit,
        "Segment Rotation": x_axis_A_ab,
    }
