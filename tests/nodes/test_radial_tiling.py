"""Tests for ShaderNodeRadialTiling: pure-torch values, gradcheck, EEVEE alignment.

The node is a direct port of Blender 5.0's shared rounded-polygon code. The
known-value tests below check the node against an independent (scalar) numpy
reference that mirrors ``calculate_out_variables`` / ``calculate_out_segment_id``
line-for-line, across every regime (integer / fractional sides, roundness in
{0, (0,1), 1}, normalize on/off). The alignment test renders the value-preview
against real EEVEE.
"""

import math

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.radial_tiling import radial_tiling
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)

_PI = math.pi
_2PI = 2.0 * math.pi


# --------------------------------------------------------------------------- #
# Independent scalar numpy reference (mirrors the Blender shared header).
# --------------------------------------------------------------------------- #
def _sqr(x):
    return x * x


def _ref_irregular_circular(normalize, sides, roundness, cx, cy, l_coord):
    x_axis_A_coord = math.atan2(cy, cx) + (1.0 if cy < 0.0 else 0.0) * _2PI
    sd_A_ab = _PI / sides
    sd_A_nsd = 2.0 * sd_A_ab
    seg_id = math.floor(x_axis_A_coord / sd_A_nsd)
    sd_A_coord = x_axis_A_coord - seg_id * sd_A_nsd
    sd_A_bevel = sd_A_ab - math.atan((1.0 - roundness) * math.tan(sd_A_ab))
    last_ab_A_x = _PI - math.floor(sides) * sd_A_ab
    last_sd_A_x = 2.0 * last_ab_A_x
    inner_last_bevel_A_x = last_ab_A_x - math.atan((1.0 - roundness) * math.tan(last_ab_A_x))
    l_last_circ_r = roundness * math.tan(last_ab_A_x) / math.tan(0.5 * (sd_A_ab + last_ab_A_x))
    lcc_x = (math.cos(inner_last_bevel_A_x) / math.cos(last_ab_A_x - inner_last_bevel_A_x)) - l_last_circ_r * math.cos(last_ab_A_x)
    lcc_y = l_last_circ_r * math.sin(last_ab_A_x) - (math.sin(inner_last_bevel_A_x) / math.cos(last_ab_A_x - inner_last_bevel_A_x))
    olb_x = lcc_x + l_last_circ_r * math.cos(sd_A_ab)
    olb_y = lcc_y + l_last_circ_r * math.sin(sd_A_ab)
    x_axis_A_olb = math.atan(olb_y / olb_x)
    olb_A_ab = sd_A_ab - x_axis_A_olb

    if (x_axis_A_coord >= x_axis_A_olb) and (x_axis_A_coord < _2PI - last_sd_A_x - x_axis_A_olb):
        bevel_A_ab = sd_A_ab - sd_A_bevel
        if (((sd_A_coord >= sd_A_bevel) and (sd_A_coord < sd_A_nsd - sd_A_bevel)) or
                (x_axis_A_coord >= _2PI - last_sd_A_x - sd_A_bevel) or (x_axis_A_coord < sd_A_bevel)):
            l_ab = l_coord * math.cos(sd_A_ab - sd_A_coord)
            spline = (1.0 - roundness) * sd_A_bevel
            r_gon = l_ab * math.tan(abs(sd_A_ab - sd_A_coord))
            if sd_A_coord < sd_A_ab:
                r_gon *= -1.0
            if normalize:
                if (x_axis_A_coord >= _2PI - last_sd_A_x - sd_A_ab) or (x_axis_A_coord < sd_A_ab):
                    eff = 1.0 - math.tan(sd_A_ab - x_axis_A_olb) / math.tan(sd_A_ab)
                    ss_olb = (1.0 - eff) * x_axis_A_olb
                    r_gon /= l_ab * math.tan(olb_A_ab) + ss_olb * (0.5 * l_ab + 0.5) + eff * x_axis_A_olb
                else:
                    r_gon /= l_ab * math.tan(bevel_A_ab) + spline * (0.5 * l_ab + 0.5) + roundness * sd_A_bevel
            max_unit = math.tan(bevel_A_ab) + spline + roundness * sd_A_bevel
            return l_ab, r_gon, max_unit, seg_id * sd_A_nsd + sd_A_ab
        else:
            nearest_sd_SA = sd_A_coord - (1.0 if sd_A_coord > sd_A_ab else 0.0) * sd_A_nsd
            l_cc = (1.0 - roundness) / math.cos(sd_A_ab)
            l_coord_R = math.cos(nearest_sd_SA) * l_cc + math.sqrt(_sqr(math.cos(nearest_sd_SA) * l_cc) + _sqr(roundness) - _sqr(l_cc))
            l_ab = l_coord / l_coord_R
            ss = (1.0 - roundness) * sd_A_bevel
            cab = sd_A_bevel - abs(nearest_sd_SA)
            bevel_A_ab = sd_A_ab - sd_A_bevel
            r_gon = l_coord * math.sin(bevel_A_ab)
            if cab < ss:
                r_gon += l_coord * math.cos(bevel_A_ab) * cab + 0.5 * (1.0 - l_coord * math.cos(bevel_A_ab)) * _sqr(cab) / ss
            else:
                r_gon += ss * (0.5 * l_coord * math.cos(bevel_A_ab) - 0.5) + cab
            if sd_A_coord < sd_A_ab:
                r_gon *= -1.0
            if normalize:
                nb_ab = l_ab * math.tan(bevel_A_ab) + ss * (0.5 * l_ab + 0.5) + roundness * sd_A_bevel
                nb_co = l_coord * math.sin(bevel_A_ab) + ss * (0.5 * l_coord * math.cos(bevel_A_ab) + 0.5) + roundness * sd_A_bevel
                t = cab / sd_A_bevel
                r_gon /= nb_ab * (1.0 - t) + nb_co * t
            max_unit = math.tan(bevel_A_ab) + ss + roundness * sd_A_bevel
            return l_ab, r_gon, max_unit, seg_id * sd_A_nsd + sd_A_ab
    else:
        inner_lab = last_ab_A_x - inner_last_bevel_A_x
        if (x_axis_A_coord >= _2PI - last_sd_A_x + inner_last_bevel_A_x) and (x_axis_A_coord < _2PI - inner_last_bevel_A_x):
            l_ab_R = math.cos(sd_A_ab) / math.cos(last_ab_A_x)
            l_last_ab = l_coord * math.cos(last_ab_A_x - sd_A_coord)
            l_ab = l_ab_R * l_last_ab
            ss = (1.0 - roundness) * inner_last_bevel_A_x
            r_gon = l_ab_R * l_last_ab * math.tan(abs(last_ab_A_x - sd_A_coord))
            if sd_A_coord < last_ab_A_x:
                r_gon *= -1.0
            if normalize:
                r_gon /= l_ab_R * (l_last_ab * math.tan(inner_lab) + ss * (0.5 * l_last_ab + 0.5) + roundness * inner_last_bevel_A_x)
            max_unit = math.tan(inner_lab) + l_ab_R * (ss * ((0.5 / l_ab_R) + 0.5) + roundness * inner_last_bevel_A_x)
            return l_ab, r_gon, max_unit, seg_id * sd_A_nsd + last_ab_A_x
        else:
            nearest_sd_MSA = math.atan2(cy, cx)
            if (x_axis_A_coord >= _2PI - last_sd_A_x - x_axis_A_olb) and (x_axis_A_coord < _2PI - last_ab_A_x):
                nearest_sd_MSA = -(nearest_sd_MSA + last_sd_A_x)
            proj = math.sin(nearest_sd_MSA) * lcc_y + math.cos(nearest_sd_MSA) * lcc_x
            l_coord_R = proj + math.sqrt(_sqr(proj) + _sqr(l_last_circ_r) - _sqr(lcc_x) - _sqr(lcc_y))
            l_ab_R = math.cos(sd_A_ab) / math.cos(last_ab_A_x)
            l_last_ab = l_coord / l_coord_R
            l_ab = l_ab_R * l_last_ab
            if nearest_sd_MSA < 0.0:
                ss = (1.0 - roundness) * inner_last_bevel_A_x
                cab = inner_last_bevel_A_x - abs(nearest_sd_MSA)
                cos_il = math.cos(inner_lab)
                r_gon = l_ab_R * l_coord * math.sin(inner_lab)
                if cab < ss:
                    r_gon += l_ab_R * (l_coord * cos_il * cab + 0.5 * (1.0 - l_coord * cos_il) * _sqr(cab) / ss)
                else:
                    r_gon += l_ab_R * (ss * (0.5 * l_coord * cos_il - 0.5) + cab)
                if sd_A_coord < last_ab_A_x:
                    r_gon *= -1.0
                if normalize:
                    nb_ab = l_last_ab * math.tan(inner_lab) + ss * (0.5 * l_last_ab + 0.5) + roundness * inner_last_bevel_A_x
                    nb_co = l_coord * math.sin(inner_lab) + ss * (0.5 * l_coord * cos_il + 0.5) + roundness * inner_last_bevel_A_x
                    t = cab / inner_last_bevel_A_x
                    r_gon /= l_ab_R * (nb_ab * (1.0 - t) + nb_co * t)
                max_unit = math.tan(inner_lab) + l_ab_R * (ss * ((0.5 / l_ab_R) + 0.5) + roundness * inner_last_bevel_A_x)
                x_ab = seg_id * sd_A_nsd + last_ab_A_x
            else:
                eff = 1.0 - math.tan(sd_A_ab - x_axis_A_olb) / math.tan(sd_A_ab)
                ss_olb = (1.0 - eff) * x_axis_A_olb
                cab = x_axis_A_olb - abs(nearest_sd_MSA)
                cos_o = math.cos(olb_A_ab)
                r_gon = l_coord * math.sin(olb_A_ab)
                if cab < ss_olb:
                    r_gon += l_coord * cos_o * cab + 0.5 * (1.0 - l_coord * cos_o) * _sqr(cab) / ss_olb
                else:
                    r_gon += ss_olb * (0.5 * l_coord * cos_o - 0.5) + cab
                if sd_A_coord < sd_A_ab:
                    r_gon *= -1.0
                if normalize:
                    nb_ab = l_ab * math.tan(olb_A_ab) + ss_olb * (0.5 * l_ab + 0.5) + eff * x_axis_A_olb
                    nb_co = l_coord * math.sin(olb_A_ab) + ss_olb * (0.5 * l_coord * cos_o + 0.5) + eff * x_axis_A_olb
                    t = cab / x_axis_A_olb
                    r_gon /= nb_ab * (1.0 - t) + nb_co * t
                bevel_A_ab = sd_A_ab - sd_A_bevel
                ss_b = (1.0 - roundness) * sd_A_bevel
                max_unit = math.tan(bevel_A_ab) + ss_b + roundness * sd_A_bevel
                x_ab = seg_id * sd_A_nsd + sd_A_ab
            return l_ab, r_gon, max_unit, x_ab


def _ref_out_variables(normalize, sides, roundness, cx, cy):
    l_coord = math.sqrt(cx * cx + cy * cy)
    if (sides - math.floor(sides)) == 0.0:
        x_axis_A_coord = math.atan2(cy, cx) + (1.0 if cy < 0.0 else 0.0) * _2PI
        sd_A_ab = _PI / sides
        sd_A_nsd = 2.0 * sd_A_ab
        seg_id = math.floor(x_axis_A_coord / sd_A_nsd)
        sd_A_coord = x_axis_A_coord - seg_id * sd_A_nsd
        if roundness == 0.0:
            l_ab = l_coord * math.cos(sd_A_ab - sd_A_coord)
            r_gon = l_ab * math.tan(abs(sd_A_ab - sd_A_coord))
            if sd_A_coord < sd_A_ab:
                r_gon *= -1.0
            if normalize and sides != 2.0:
                r_gon /= l_ab * math.tan(sd_A_ab)
            max_unit = math.tan(sd_A_ab) if sides != 2.0 else 0.0
            out = [l_ab, r_gon, max_unit, seg_id * sd_A_nsd + sd_A_ab]
        elif roundness == 1.0:
            r_gon = abs(sd_A_ab - sd_A_coord)
            if sd_A_coord < sd_A_ab:
                r_gon *= -1.0
            if normalize:
                r_gon /= sd_A_ab
            out = [l_coord, r_gon, sd_A_ab, seg_id * sd_A_nsd + sd_A_ab]
        else:
            sd_A_bevel = sd_A_ab - math.atan((1.0 - roundness) * math.tan(sd_A_ab))
            bevel_A_ab = sd_A_ab - sd_A_bevel
            if (sd_A_coord >= sd_A_nsd - sd_A_bevel) or (sd_A_coord < sd_A_bevel):
                nearest_sd_SA = sd_A_coord - (1.0 if sd_A_coord > sd_A_ab else 0.0) * sd_A_nsd
                l_cc = (1.0 - roundness) / math.cos(sd_A_ab)
                l_coord_R = math.cos(nearest_sd_SA) * l_cc + math.sqrt(_sqr(math.cos(nearest_sd_SA) * l_cc) + _sqr(roundness) - _sqr(l_cc))
                l_ab = l_coord / l_coord_R
                ss = (1.0 - roundness) * sd_A_bevel
                cab = sd_A_bevel - abs(nearest_sd_SA)
                r_gon = l_coord * math.sin(bevel_A_ab)
                if cab < ss:
                    r_gon += l_coord * math.cos(bevel_A_ab) * cab + 0.5 * (1.0 - l_coord * math.cos(bevel_A_ab)) * _sqr(cab) / ss
                else:
                    r_gon += ss * (0.5 * l_coord * math.cos(bevel_A_ab) - 0.5) + cab
                if sd_A_coord < sd_A_ab:
                    r_gon *= -1.0
                if normalize:
                    nb_ab = l_ab * math.tan(bevel_A_ab) + ss * (0.5 * l_ab + 0.5) + roundness * sd_A_bevel
                    nb_co = l_coord * math.sin(bevel_A_ab) + ss * (0.5 * l_coord * math.cos(bevel_A_ab) + 0.5) + roundness * sd_A_bevel
                    t = cab / sd_A_bevel
                    r_gon /= nb_ab * (1.0 - t) + nb_co * t
                max_unit = math.tan(bevel_A_ab) + ss + roundness * sd_A_bevel
                out = [l_ab, r_gon, max_unit, seg_id * sd_A_nsd + sd_A_ab]
            else:
                l_ab = l_coord * math.cos(sd_A_ab - sd_A_coord)
                ss = (1.0 - roundness) * sd_A_bevel
                r_gon = l_ab * math.tan(abs(sd_A_ab - sd_A_coord))
                if sd_A_coord < sd_A_ab:
                    r_gon *= -1.0
                if normalize:
                    r_gon /= l_ab * math.tan(bevel_A_ab) + ss * (0.5 * l_ab + 0.5) + roundness * sd_A_bevel
                max_unit = math.tan(bevel_A_ab) + ss + roundness * sd_A_bevel
                out = [l_ab, r_gon, max_unit, seg_id * sd_A_nsd + sd_A_ab]
    else:
        if roundness == 0.0:
            x_axis_A_coord = math.atan2(cy, cx) + (1.0 if cy < 0.0 else 0.0) * _2PI
            sd_A_ab = _PI / sides
            sd_A_nsd = 2.0 * sd_A_ab
            seg_id = math.floor(x_axis_A_coord / sd_A_nsd)
            sd_A_coord = x_axis_A_coord - seg_id * sd_A_nsd
            last_ab_A_x = _PI - math.floor(sides) * sd_A_ab
            last_sd_A_x = 2.0 * last_ab_A_x
            if x_axis_A_coord < _2PI - last_sd_A_x:
                l_ab = l_coord * math.cos(sd_A_ab - sd_A_coord)
                r_gon = l_ab * math.tan(abs(sd_A_ab - sd_A_coord))
                if sd_A_coord < sd_A_ab:
                    r_gon *= -1.0
                if normalize:
                    r_gon /= l_ab * math.tan(sd_A_ab)
                out = [l_ab, r_gon, math.tan(sd_A_ab), seg_id * sd_A_nsd + sd_A_ab]
            else:
                l_ab_R = math.cos(sd_A_ab) / math.cos(last_ab_A_x)
                l_last_ab = l_coord * math.cos(last_ab_A_x - sd_A_coord)
                l_ab = l_ab_R * l_last_ab
                r_gon = l_ab_R * l_last_ab * math.tan(abs(last_ab_A_x - sd_A_coord))
                if sd_A_coord < last_ab_A_x:
                    r_gon *= -1.0
                if normalize:
                    r_gon /= l_ab_R * l_last_ab * math.tan(last_ab_A_x)
                out = [l_ab, r_gon, math.tan(last_ab_A_x), seg_id * sd_A_nsd + last_ab_A_x]
        else:
            out = list(_ref_irregular_circular(normalize, sides, roundness, cx, cy, l_coord))
    if cx == 0.0 and cy == 0.0:
        out[1] = 0.0
    if normalize:
        out[1] = 0.5 * out[1] + 0.5
    else:
        out[0] -= 1.0
    return out


def _ref(cx, cy, sides, roundness, normalize):
    sides = max(sides, 2.0)
    roundness = min(max(roundness, 0.0), 1.0)
    out = _ref_out_variables(normalize, sides, roundness, cx, cy)
    seg_coord = (out[1], out[0], 0.0)
    seg_id = math.floor(sides * ((math.atan2(cy, cx) / _2PI) + (1.0 if cy < 0.0 else 0.0)))
    return seg_coord, seg_id, out[2], out[3]


def _call(cx, cy, sides, roundness, normalize, dtype=torch.float64):
    v = torch.tensor([cx, cy, 0.0], dtype=dtype)
    return radial_tiling(
        {"Vector": v, "Sides": torch.tensor([sides], dtype=dtype),
         "Roundness": torch.tensor([roundness], dtype=dtype)},
        {"normalize": normalize},
        None,
    )


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape asserts
# --------------------------------------------------------------------------- #
def test_outputs_present_and_shapes():
    out = _call(0.5, 0.3, 5.0, 0.0, False)
    assert set(out) == {"Segment Coordinates", "Segment ID", "Segment Width", "Segment Rotation"}
    assert out["Segment Coordinates"].shape == (3,)
    assert out["Segment ID"].shape == (1,)
    assert out["Segment Width"].shape == (1,)
    assert out["Segment Rotation"].shape == (1,)
    # The z channel of Segment Coordinates is always 0.
    assert float(out["Segment Coordinates"][2]) == 0.0


def test_origin_has_zero_parameter():
    # At the origin the r_gon_parameter is defined to 0 (un-normalized) / 0.5 (normalized).
    out = _call(0.0, 0.0, 5.0, 0.3, False)
    assert float(out["Segment Coordinates"][0]) == pytest.approx(0.0, abs=1e-12)
    out_n = _call(0.0, 0.0, 5.0, 0.3, True)
    assert float(out_n["Segment Coordinates"][0]) == pytest.approx(0.5, abs=1e-12)


def test_segment_id_counts_sectors():
    # Segment ID = floor(sides * (angle / 2pi + [y<0])). On +X axis (angle 0) -> 0.
    assert float(_call(1.0, 0.0, 6.0, 0.0, False)["Segment ID"]) == 0.0
    # A point just above +X axis at angle pi/2 with sides=4 -> floor(4 * 0.25) = 1.
    assert float(_call(0.0, 1.0, 4.0, 0.0, False)["Segment ID"]) == 1.0
    # Below the axis (y<0) wraps: angle -pi/2 -> floor(4*(-0.25+1)) = floor(3) = 3.
    assert float(_call(0.0, -1.0, 4.0, 0.0, False)["Segment ID"]) == 3.0


def test_segment_width_constant_for_regular_square():
    # Regular polygon, roundness 0: Segment Width = tan(pi/sides), independent of position.
    expected = math.tan(math.pi / 4.0)
    for cx, cy in [(0.7, 0.1), (0.2, 0.5), (-0.3, 0.4)]:
        w = float(_call(cx, cy, 4.0, 0.0, False)["Segment Width"])
        assert w == pytest.approx(expected, abs=1e-9)


def test_sides_clamped_to_two():
    # Sides < 2 is clamped to 2; sides=2 and sides=1 must give identical results.
    a = _call(0.4, 0.2, 1.0, 0.0, False)["Segment Coordinates"]
    b = _call(0.4, 0.2, 2.0, 0.0, False)["Segment Coordinates"]
    assert torch.allclose(a, b, atol=1e-12)


def test_roundness_clamped_to_unit():
    a = _call(0.4, 0.2, 5.0, 1.5, False)["Segment Coordinates"]
    b = _call(0.4, 0.2, 5.0, 1.0, False)["Segment Coordinates"]
    assert torch.allclose(a, b, atol=1e-12)
    a0 = _call(0.4, 0.2, 5.0, -0.5, False)["Segment Coordinates"]
    b0 = _call(0.4, 0.2, 5.0, 0.0, False)["Segment Coordinates"]
    assert torch.allclose(a0, b0, atol=1e-12)


def test_matches_numpy_reference_all_regimes():
    rng = np.random.default_rng(0)
    worst = 0.0
    for sides in [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 3.5, 4.3, 5.7, 6.2, 7.9]:
        for roundness in [0.0, 0.25, 0.5, 0.75, 1.0]:
            for normalize in [False, True]:
                for _ in range(20):
                    cx = rng.uniform(-1.0, 1.0)
                    cy = rng.uniform(-1.0, 1.0)
                    ref = _ref(cx, cy, sides, roundness, normalize)
                    out = _call(cx, cy, sides, roundness, normalize)
                    got = (
                        out["Segment Coordinates"].tolist()
                        + [float(out["Segment ID"]), float(out["Segment Width"]), float(out["Segment Rotation"])]
                    )
                    exp = list(ref[0]) + [float(ref[1]), float(ref[2]), float(ref[3])]
                    worst = max(worst, max(abs(a - b) for a, b in zip(got, exp)))
    assert worst < 1e-9, f"max abs diff vs numpy reference = {worst}"


def test_channel_convention_spatial_field():
    # (H, W, 3) vector field -> Segment Coordinates (H, W, 3), scalars (H, W, 1).
    v = torch.rand(4, 5, 3, dtype=torch.float64) - 0.5
    out = radial_tiling(
        {"Vector": v, "Sides": torch.tensor([6.0], dtype=torch.float64),
         "Roundness": torch.tensor([0.3], dtype=torch.float64)},
        {"normalize": True},
        None,
    )
    assert out["Segment Coordinates"].shape == (4, 5, 3)
    assert out["Segment ID"].shape == (4, 5, 1)
    assert out["Segment Width"].shape == (4, 5, 1)


def test_no_nan_anywhere_including_origin():
    # A grid that includes the exact origin and the axes must stay finite.
    coords = torch.linspace(-1.0, 1.0, 9, dtype=torch.float64)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    v = torch.stack([xx, yy, torch.zeros_like(xx)], dim=-1)
    for roundness in [0.0, 0.3, 1.0]:
        for sides in [5.0, 5.7]:
            out = radial_tiling(
                {"Vector": v, "Sides": torch.tensor([sides], dtype=torch.float64),
                 "Roundness": torch.tensor([roundness], dtype=torch.float64)},
                {"normalize": False},
                None,
            )
            for key, val in out.items():
                assert torch.isfinite(val).all(), (key, sides, roundness)


def test_missing_inputs_use_defaults():
    # No inputs -> Sides=5, Roundness=0, Vector=0. Origin -> zero parameter.
    out = radial_tiling({}, {"normalize": False}, None)
    assert out["Segment Coordinates"].shape == (3,)
    assert float(out["Segment Coordinates"][0]) == pytest.approx(0.0, abs=1e-12)


# --------------------------------------------------------------------------- #
# (b) gradcheck on a differentiable output (float64, CPU)
# --------------------------------------------------------------------------- #
def test_gradcheck_segment_coordinates_wrt_vector():
    # Keep coordinates inside a single smooth regime (regular rounded square, away
    # from the origin, the bevel seams and the segment dividers) so the gradient
    # of Segment Coordinates is well defined w.r.t. the input vector.
    base = torch.tensor(
        [[0.42, 0.07, 0.0], [0.31, 0.11, 0.0], [0.5, 0.05, 0.0]],
        dtype=torch.float64,
    )
    v = base.clone().requires_grad_(True)

    def f(vec):
        return radial_tiling(
            {"Vector": vec, "Sides": torch.tensor([4.0], dtype=torch.float64),
             "Roundness": torch.tensor([0.5], dtype=torch.float64)},
            {"normalize": True},
            None,
        )["Segment Coordinates"]

    assert torch.autograd.gradcheck(f, (v,), eps=1e-6, atol=1e-4)


def test_gradcheck_wrt_roundness():
    # Differentiable in Roundness on the interior of the rounded regime.
    v = torch.tensor([0.4, 0.08, 0.0], dtype=torch.float64)
    r = torch.tensor([0.5], dtype=torch.float64, requires_grad=True)

    def f(roundness):
        return radial_tiling(
            {"Vector": v, "Sides": torch.tensor([4.0], dtype=torch.float64), "Roundness": roundness},
            {"normalize": True},
            None,
        )["Segment Coordinates"]

    assert torch.autograd.gradcheck(f, (r,), eps=1e-6, atol=1e-4)


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy). Run by the central bpy-marked suite.
# --------------------------------------------------------------------------- #
def _radial_tiling_material(out_name, sides, roundness, normalize, center):
    """TexCoord Generated -> (optional centering) -> RadialTiling -> Emission -> Output.

    Generated varies over [0, 1] across the plane. Optionally centering it to
    [-0.5, 0.5] puts the polygon's centre in the middle of the frame, which is
    the natural way to view the radial pattern.
    """

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        rt = nt.nodes.new("ShaderNodeRadialTiling")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        rt.normalize = normalize
        rt.inputs["Sides"].default_value = sides
        rt.inputs["Roundness"].default_value = roundness

        src = tc.outputs["Generated"]
        if center:
            vm = nt.nodes.new("ShaderNodeVectorMath")
            vm.operation = "SUBTRACT"
            vm.inputs[1].default_value = (0.5, 0.5, 0.5)
            nt.links.new(tc.outputs["Generated"], vm.inputs[0])
            src = vm.outputs["Vector"]
        nt.links.new(src, rt.inputs["Vector"])
        nt.links.new(rt.outputs[out_name], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
@pytest.mark.parametrize(
    "out_name,sides,roundness,normalize,center",
    [
        ("Segment Coordinates", 6.0, 0.3, True, True),
        ("Segment Coordinates", 5.0, 0.5, True, True),
        ("Segment Coordinates", 5.0, 1.0, True, True),
        ("Segment Coordinates", 4.3, 0.0, False, True),   # fractional, straight
        ("Segment Coordinates", 5.7, 0.4, True, True),     # fractional, rounded
        ("Segment Coordinates", 6.0, 0.3, True, False),    # origin at corner
        ("Segment Width", 6.0, 0.4, False, True),
    ],
)
def test_radial_tiling_alignment(out_name, sides, roundness, normalize, center):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_radial_tiling_material(out_name, sides, roundness, normalize, center))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop the AA border (plane fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, (
        f"{out_name} s={sides} r={roundness} n={normalize} center={center}: "
        f"interior max diff {max_diff}"
    )
