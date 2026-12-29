"""Tests for ShaderNodeValToRGB (Color Ramp): forward, gradients, EEVEE alignment.

The pinned constants in the spline / hue / alpha tests are bpy 5.1.2
``ColorRamp.evaluate`` values (the same ``BKE_colorband_evaluate`` EEVEE bakes
its ramp LUT from); the unsorted-band constants (#35) are bpy 5.2.0
``ColorRamp.evaluate`` values. The ``@pytest.mark.bpy`` tests assert the same
behavior against actual EEVEE oracle renders, plus render-free dense-grid
comparisons directly against live ``ColorRamp.evaluate()``. The two deliberate
EEVEE-GPU deviations from ``evaluate()`` (two-stop RGB LINEAR/EASE bands with
coincident or strictly-descending stops — see the node module docstring) are
pinned by dedicated deviation tests instead.
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes.color_ramp import _hue_delta, _spline_ramp, color_ramp

RES = 32


def _props(positions, colors, interp="LINEAR", mode="RGB", hue="NEAR", alphas=None):
    """Build the extracted-props dict the executor would pass in."""
    n = len(positions)
    p = {"__ramp_n__": n, "interpolation": interp, "color_mode": mode,
         "hue_interpolation": hue,
         "__ramp_pos_keys__": [f"ramp_pos_{i}" for i in range(n)],
         "__ramp_col_keys__": [f"ramp_col_{i}" for i in range(n)]}
    for i, (pos, col) in enumerate(zip(positions, colors)):
        p[f"ramp_pos_{i}"] = torch.tensor([float(pos)])
        p[f"ramp_col_{i}"] = torch.tensor([float(c) for c in col])
    if alphas is not None:
        p["__ramp_alpha_keys__"] = [f"ramp_alpha_{i}" for i in range(n)]
        for i, a in enumerate(alphas):
            p[f"ramp_alpha_{i}"] = torch.tensor([float(a)])
    return p


def test_two_stop_linear():
    fac = torch.tensor([[0.0], [0.25], [0.5], [1.0]])
    out = color_ramp({"Fac": fac}, _props([0.0, 1.0], [(0, 0, 0), (1, 1, 1)]), None)
    assert set(out) == {"Color", "Alpha"}
    expected = torch.tensor([[0., 0., 0.], [.25, .25, .25], [.5, .5, .5], [1., 1., 1.]])
    assert torch.allclose(out["Color"], expected, atol=1e-6)
    assert torch.allclose(out["Alpha"], torch.ones(4, 1))


def test_three_stop_matches_blender_evaluate():
    # black@0, red@0.5, white@1 -> the values probed from bpy r.evaluate().
    p = _props([0.0, 0.5, 1.0], [(0, 0, 0), (1, 0, 0), (1, 1, 1)])
    fac = torch.tensor([[0.0], [0.25], [0.5], [0.75], [1.0]])
    out = color_ramp({"Fac": fac}, p, None)["Color"]
    # Values probed from bpy r.evaluate(): black->red over [0,0.5] makes fac=0.25
    # the midpoint (red 0.5); red->white over [0.5,1] makes fac=0.75 = (1,0.5,0.5).
    expected = torch.tensor([[0, 0, 0], [.5, 0, 0], [1, 0, 0], [1, .5, .5], [1, 1, 1]],
                            dtype=torch.float32)
    assert torch.allclose(out, expected, atol=1e-5)


def test_clamps_outside_range():
    p = _props([0.25, 0.75], [(1, 0, 0), (0, 0, 1)])
    out = color_ramp({"Fac": torch.tensor([[0.0], [1.0]])}, p, None)["Color"]
    assert torch.allclose(out[0], torch.tensor([1., 0., 0.]), atol=1e-6)  # below first
    assert torch.allclose(out[1], torch.tensor([0., 0., 1.]), atol=1e-6)  # above last


def test_constant_interpolation():
    p = _props([0.0, 0.5], [(1, 0, 0), (0, 1, 0)], interp="CONSTANT")
    out = color_ramp({"Fac": torch.tensor([[0.4], [0.6]])}, p, None)["Color"]
    assert torch.allclose(out[0], torch.tensor([1., 0., 0.]), atol=1e-6)
    assert torch.allclose(out[1], torch.tensor([0., 1., 0.]), atol=1e-6)


@pytest.mark.parametrize("interp", ["LINEAR", "EASE"])
def test_two_coincident_linear_like_stops_hold_first_color(interp):
    p = _props([0.495, 0.495], [(0, 0, 0), (1, 1, 1)], interp=interp)
    fac = torch.tensor([[0.25], [0.5], [0.75]])
    out = color_ramp({"Fac": fac}, p, None)["Color"]
    assert torch.allclose(out, torch.zeros(3, 3), atol=1e-6)


def test_two_coincident_bspline_stops_match_eevee_boundary_blend():
    p = _props([0.495, 0.495], [(0, 0, 0), (1, 1, 1)], interp="B_SPLINE")
    fac = torch.tensor([[0.25], [0.495], [0.75]])
    out = color_ramp({"Fac": fac}, p, None)["Color"]

    left = (0.25 / 0.495) ** 3 / 6.0
    at_stop = 5.0 / 6.0
    right = 1.0 - ((1.0 - 0.75) / (1.0 - 0.495)) ** 3 / 6.0
    expected = torch.tensor([[left] * 3, [at_stop] * 3, [right] * 3])
    assert torch.allclose(out, expected, atol=1e-6)


@pytest.mark.parametrize("interp", ["LINEAR", "EASE"])
def test_three_coincident_stops_use_lut_split(interp):
    # Blender's special NaN-prone direct GPU path applies only to two stops.
    # A 3+ stop ramp is LUT-baked: first at/below the shared position, last
    # immediately above it (middle coincident stops have zero-width domains).
    p = _props([0.5, 0.5, 0.5], [(1, 0, 0), (0, 1, 0), (0, 0, 1)], interp=interp)
    fac = torch.tensor([[0.499], [0.5], [0.501]])
    out = color_ramp({"Fac": fac}, p, None)["Color"]
    expected = torch.tensor([[1., 0., 0.], [1., 0., 0.], [0., 0., 1.]])
    assert torch.equal(out, expected)


def test_two_stop_bspline_keeps_endpoint_tails():
    p = _props([0.0, 0.395], [(1, 1, 1), (0, 0, 0)], interp="B_SPLINE")
    fac = torch.tensor([[0.0], [0.395], [0.5], [0.75], [1.0]])
    out = color_ramp({"Fac": fac}, p, None)["Color"]

    tail_05 = ((1.0 - 0.5) / (1.0 - 0.395)) ** 3 / 6.0
    tail_075 = ((1.0 - 0.75) / (1.0 - 0.395)) ** 3 / 6.0
    expected = torch.tensor([
        [5.0 / 6.0] * 3,
        [1.0 / 6.0] * 3,
        [tail_05] * 3,
        [tail_075] * 3,
        [0.0, 0.0, 0.0],
    ])
    assert torch.allclose(out, expected, atol=1e-6)


def test_gradient_to_positions_and_colors():
    pos1 = torch.tensor([0.5], requires_grad=True)
    col1 = torch.tensor([1.0, 0.0, 0.0], requires_grad=True)
    p = {"__ramp_n__": 2, "interpolation": "LINEAR", "color_mode": "RGB",
         "__ramp_pos_keys__": ["ramp_pos_0", "ramp_pos_1"],
         "__ramp_col_keys__": ["ramp_col_0", "ramp_col_1"],
         "ramp_pos_0": torch.tensor([0.0]), "ramp_pos_1": pos1,
         "ramp_col_0": torch.tensor([0.0, 0.0, 0.0]), "ramp_col_1": col1}
    out = color_ramp({"Fac": torch.tensor([[0.3]])}, p, None)["Color"]
    out.sum().backward()
    assert pos1.grad is not None and torch.isfinite(pos1.grad).all()
    assert col1.grad is not None and torch.isfinite(col1.grad).all()


# ---------------------------------------------------------------------------
# #30: BKE clamps the CARDINAL/B_SPLINE spline result to [0, 1] per channel.
# ---------------------------------------------------------------------------


def test_cardinal_spline_clamps_to_unit_gamut():
    # bpy 5.1.2 evaluate(): 0.30 -> 0.0 (unclamped spline dips to -0.0998),
    # 0.55 -> 0.7771875 (in gamut, exact spline), 0.733 -> 1.0 (unclamped
    # overshoot 1.1052 is clamped).
    p = _props([0.0, 0.4, 0.6, 1.0],
               [(0, 0, 0), (0, 0, 0), (1, 1, 1), (1, 1, 1)], interp="CARDINAL")
    fac = torch.tensor([[0.30], [0.55], [0.733]])
    out = color_ramp({"Fac": fac}, p, None)["Color"]
    expected = torch.tensor([[0.0] * 3, [0.7771875] * 3, [1.0] * 3])
    assert torch.allclose(out, expected, atol=1e-5)


def test_bspline_spline_matches_bpy_on_step_ramp():
    # Same ramp, B_SPLINE: bpy 5.1.2 evaluate() = 0.070312 / 0.682292 / 0.950432.
    p = _props([0.0, 0.4, 0.6, 1.0],
               [(0, 0, 0), (0, 0, 0), (1, 1, 1), (1, 1, 1)], interp="B_SPLINE")
    fac = torch.tensor([[0.30], [0.55], [0.733]])
    out = color_ramp({"Fac": fac}, p, None)["Color"]
    expected = torch.tensor([[0.070312] * 3, [0.682292] * 3, [0.950432] * 3])
    assert torch.allclose(out, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# #31: outside [first, last], CARDINAL evaluates the spline against a virtual
# endpoint stop (first color at pos 0 / last color at pos 1), not a flat hold.
# ---------------------------------------------------------------------------


def test_cardinal_extends_spline_with_virtual_endpoint_stops():
    # bpy 5.1.2 evaluate() for stops 0.5-gray@0.3 and 0.8-gray@0.7:
    # the extension regions dip below/rise above the endpoint colors.
    p = _props([0.3, 0.7], [(0.5,) * 3, (0.8,) * 3], interp="CARDINAL")
    fac = torch.tensor([[0.0], [0.1], [0.2], [0.3], [0.35], [0.7], [0.9], [1.0]])
    out = color_ramp({"Fac": fac}, p, None)["Color"]
    expected = torch.tensor(
        [0.5, 0.4842222, 0.4684444, 0.5, 0.5303633, 0.8, 0.8157778, 0.8]
    ).unsqueeze(-1).expand(8, 3)
    assert torch.allclose(out, expected, atol=1e-5)


def test_bspline_extension_unchanged_by_cardinal_fix():
    # bpy 5.1.2 evaluate() for the same ramp under B_SPLINE (the extension the
    # torch code already had): 0.501852 / 0.514815 / 0.570898 / 0.798148.
    p = _props([0.3, 0.7], [(0.5,) * 3, (0.8,) * 3], interp="B_SPLINE")
    fac = torch.tensor([[0.1], [0.2], [0.35], [0.9]])
    out = color_ramp({"Fac": fac}, p, None)["Color"]
    expected = torch.tensor(
        [0.501852, 0.514815, 0.570898, 0.798148]).unsqueeze(-1).expand(4, 3)
    assert torch.allclose(out, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# #32: HSV/HSL color modes ignore the interpolation setting entirely (bpy
# 5.1.2: every ipotype is bit-identical to LINEAR there).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["HSV", "HSL"])
@pytest.mark.parametrize("interp", ["LINEAR", "EASE", "CONSTANT", "B_SPLINE", "CARDINAL"])
def test_hsv_hsl_collapse_every_interpolation_to_linear(mode, interp):
    # bpy 5.1.2: red@0 -> blue@1 evaluates to (1, 0, 0.5) at 0.25 and
    # (0.5, 0, 1) at 0.75 for every interpolation in HSV/HSL.
    p = _props([0.0, 1.0], [(1, 0, 0), (0, 0, 1)], interp=interp, mode=mode)
    out = color_ramp({"Fac": torch.tensor([[0.25], [0.75]])}, p, None)["Color"]
    expected = torch.tensor([[1.0, 0.0, 0.5], [0.5, 0.0, 1.0]])
    assert torch.allclose(out, expected, atol=1e-5)


def test_hsv_cardinal_out_of_range_holds_flat():
    # In HSV the (collapsed-to-LINEAR) ramp holds the endpoint colors flat
    # outside [first, last]; bpy 5.1.2: 0.1 -> red, 0.5 -> magenta, 0.9 -> blue.
    p = _props([0.3, 0.7], [(1, 0, 0), (0, 0, 1)], interp="CARDINAL", mode="HSV")
    out = color_ramp({"Fac": torch.tensor([[0.1], [0.5], [0.9]])}, p, None)["Color"]
    expected = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    assert torch.allclose(out, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# #33: hue path boundary cases (colorband_hue_interp).
# ---------------------------------------------------------------------------


def test_hue_far_equal_hues_runs_full_loop():
    # bpy 5.1.2: FAR between (1,0,0) and (0.5,0,0) (equal hue 0) sweeps the
    # whole wheel upward: 0.25 -> (0.4375, 0.875, 0) (through yellow/green),
    # 0.5 -> (0, 0.75, 0.75), 0.75 -> (0.3125, 0, 0.625).
    p = _props([0.0, 1.0], [(1, 0, 0), (0.5, 0, 0)], mode="HSV", hue="FAR")
    out = color_ramp({"Fac": torch.tensor([[0.25], [0.5], [0.75]])}, p, None)["Color"]
    expected = torch.tensor([[0.4375, 0.875, 0.0],
                             [0.0, 0.75, 0.75],
                             [0.3125, 0.0, 0.625]])
    assert torch.allclose(out, expected, atol=1e-5)


def test_hue_near_half_delta_keeps_positive_direction():
    # bpy 5.1.2: NEAR red->cyan (hue delta exactly +0.5) interpolates +0.5
    # (through yellow/green), not -0.5: 0.25 -> (1, 0.75, 0).
    p = _props([0.0, 1.0], [(1, 0, 0), (0, 1, 1)], mode="HSV", hue="NEAR")
    out = color_ramp({"Fac": torch.tensor([[0.25], [0.5], [0.75]])}, p, None)["Color"]
    expected = torch.tensor([[1.0, 0.75, 0.0], [0.5, 1.0, 0.0], [0.0, 1.0, 0.25]])
    assert torch.allclose(out, expected, atol=1e-5)

    # And cyan->red (delta exactly -0.5) keeps the negative direction.
    p = _props([0.0, 1.0], [(0, 1, 1), (1, 0, 0)], mode="HSV", hue="NEAR")
    out = color_ramp({"Fac": torch.tensor([[0.25]])}, p, None)["Color"]
    assert torch.allclose(out, torch.tensor([[0.0, 1.0, 0.25]]), atol=1e-5)


def test_hue_far_half_delta_keeps_raw_direction():
    # bpy 5.1.2: at |delta| == 0.5 exactly, FAR keeps the raw delta (mode 0):
    # red->cyan matches NEAR's +0.5 sweep, cyan->red the -0.5 sweep.
    p = _props([0.0, 1.0], [(1, 0, 0), (0, 1, 1)], mode="HSV", hue="FAR")
    out = color_ramp({"Fac": torch.tensor([[0.25]])}, p, None)["Color"]
    assert torch.allclose(out, torch.tensor([[1.0, 0.75, 0.0]]), atol=1e-5)

    p = _props([0.0, 1.0], [(0, 1, 1), (1, 0, 0)], mode="HSV", hue="FAR")
    out = color_ramp({"Fac": torch.tensor([[0.25]])}, p, None)["Color"]
    assert torch.allclose(out, torch.tensor([[0.0, 1.0, 0.25]]), atol=1e-5)


def test_hue_far_generic_delta_goes_the_long_way():
    # Non-boundary regression guard: FAR red->green (delta +1/3) goes through
    # magenta/blue; bpy 5.1.2: 0.25 -> (1, 0, 1), 0.5 -> (0, 0, 1).
    p = _props([0.0, 1.0], [(1, 0, 0), (0, 1, 0)], mode="HSV", hue="FAR")
    out = color_ramp({"Fac": torch.tensor([[0.25], [0.5]])}, p, None)["Color"]
    expected = torch.tensor([[1.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    assert torch.allclose(out, expected, atol=1e-5)


def test_hue_far_equal_hues_hsl():
    # Same full loop in HSL space; bpy 5.1.2: red->red FAR at 0.25 -> (0.5,1,0),
    # 0.5 -> (0,1,1).
    p = _props([0.0, 1.0], [(1, 0, 0), (1, 0, 0)], mode="HSL", hue="FAR")
    out = color_ramp({"Fac": torch.tensor([[0.25], [0.5]])}, p, None)["Color"]
    expected = torch.tensor([[0.5, 1.0, 0.0], [0.0, 1.0, 1.0]])
    assert torch.allclose(out, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# #34: per-stop alpha is interpolated exactly like the color channels.
# ---------------------------------------------------------------------------


def test_alpha_linear_ease_constant():
    # bpy 5.1.2 with stop alphas 0@0 and 1@1: LINEAR evaluate(0.25)[3] = 0.25,
    # EASE = 0.15625, CONSTANT = 0 (lower stop) and 1 at fac = 1.
    stops = ([0.0, 1.0], [(0, 0, 0), (1, 1, 1)])
    fac = torch.tensor([[0.25]])
    out = color_ramp({"Fac": fac}, _props(*stops, alphas=[0.0, 1.0]), None)
    assert torch.allclose(out["Alpha"], torch.tensor([[0.25]]), atol=1e-6)

    out = color_ramp({"Fac": fac}, _props(*stops, interp="EASE", alphas=[0.0, 1.0]), None)
    assert torch.allclose(out["Alpha"], torch.tensor([[0.15625]]), atol=1e-6)

    p = _props(*stops, interp="CONSTANT", alphas=[0.0, 1.0])
    out = color_ramp({"Fac": torch.tensor([[0.25], [1.0]])}, p, None)
    assert torch.allclose(out["Alpha"], torch.tensor([[0.0], [1.0]]), atol=1e-6)


def test_alpha_cardinal_extension_and_clamp():
    # bpy 5.1.2: alpha rides the spline, virtual-endpoint extension included:
    # alphas 0.5@0.3, 0.8@0.7 -> evaluate(0.1)[3] = 0.484222, (0.9) = 0.815778.
    p = _props([0.3, 0.7], [(0, 0, 0), (1, 1, 1)], interp="CARDINAL",
               alphas=[0.5, 0.8])
    out = color_ramp({"Fac": torch.tensor([[0.1], [0.9]])}, p, None)["Alpha"]
    assert torch.allclose(out, torch.tensor([[0.4842222], [0.8157778]]), atol=1e-5)

    # ... and is clamped with the rest of the spline result (bpy: 1.0 at 0.733).
    p = _props([0.0, 0.4, 0.6, 1.0], [(0, 0, 0)] * 4, interp="CARDINAL",
               alphas=[0.0, 0.0, 1.0, 1.0])
    out = color_ramp({"Fac": torch.tensor([[0.733], [0.30]])}, p, None)["Alpha"]
    assert torch.allclose(out, torch.tensor([[1.0], [0.0]]), atol=1e-5)


def test_alpha_hsv_mode_interpolates_linearly():
    # bpy 5.1.2: HSV mode, alphas 0.2@0 / 0.9@1 -> evaluate(0.25)[3] = 0.375.
    p = _props([0.0, 1.0], [(0, 0, 0), (1, 1, 1)], mode="HSV", alphas=[0.2, 0.9])
    out = color_ramp({"Fac": torch.tensor([[0.25]])}, p, None)["Alpha"]
    assert torch.allclose(out, torch.tensor([[0.375]]), atol=1e-6)


def test_alpha_single_stop_and_out_of_range():
    # A single stop passes its alpha through everywhere (bpy: 0.7); a two-stop
    # ramp holds the endpoint alphas outside [first, last].
    p = _props([0.4], [(0.3, 0.4, 0.5)], alphas=[0.7])
    out = color_ramp({"Fac": torch.tensor([[0.1], [0.9]])}, p, None)
    assert torch.allclose(out["Alpha"], torch.full((2, 1), 0.7), atol=1e-6)
    assert torch.allclose(out["Color"], torch.tensor([0.3, 0.4, 0.5]).expand(2, 3),
                          atol=1e-6)

    p = _props([0.25, 0.75], [(0, 0, 0), (1, 1, 1)], alphas=[0.3, 0.6])
    out = color_ramp({"Fac": torch.tensor([[0.0], [1.0]])}, p, None)["Alpha"]
    assert torch.allclose(out, torch.tensor([[0.3], [0.6]]), atol=1e-6)


def test_alpha_defaults_opaque_without_alpha_props():
    # Props traced before per-stop alpha extraction existed carry no
    # __ramp_alpha_keys__; the Alpha output must stay 1 (back-compat).
    p = _props([0.0, 1.0], [(0, 0, 0), (1, 1, 1)], interp="CARDINAL")
    out = color_ramp({"Fac": torch.tensor([[0.3], [0.8]])}, p, None)["Alpha"]
    assert torch.allclose(out, torch.ones(2, 1), atol=1e-6)


# ---------------------------------------------------------------------------
# Gradients.
# ---------------------------------------------------------------------------


def test_gradient_to_alpha_params_exact():
    a0 = torch.tensor([0.0], requires_grad=True)
    a1 = torch.tensor([1.0], requires_grad=True)
    p = _props([0.0, 1.0], [(0, 0, 0), (1, 1, 1)])
    p["__ramp_alpha_keys__"] = ["ramp_alpha_0", "ramp_alpha_1"]
    p["ramp_alpha_0"], p["ramp_alpha_1"] = a0, a1
    out = color_ramp({"Fac": torch.tensor([[0.3]])}, p, None)["Alpha"]
    out.sum().backward()
    assert torch.allclose(a0.grad, torch.tensor([0.7]), atol=1e-6)
    assert torch.allclose(a1.grad, torch.tensor([0.3]), atol=1e-6)


def test_gradient_flows_through_cardinal_extension():
    pos0 = torch.tensor([0.3], requires_grad=True)
    pos1 = torch.tensor([0.7], requires_grad=True)
    col0 = torch.tensor([0.5, 0.4, 0.3], requires_grad=True)
    col1 = torch.tensor([0.8, 0.7, 0.6], requires_grad=True)
    a0 = torch.tensor([0.2], requires_grad=True)
    a1 = torch.tensor([0.9], requires_grad=True)
    p = {"__ramp_n__": 2, "interpolation": "CARDINAL", "color_mode": "RGB",
         "__ramp_pos_keys__": ["ramp_pos_0", "ramp_pos_1"],
         "__ramp_col_keys__": ["ramp_col_0", "ramp_col_1"],
         "__ramp_alpha_keys__": ["ramp_alpha_0", "ramp_alpha_1"],
         "ramp_pos_0": pos0, "ramp_pos_1": pos1,
         "ramp_col_0": col0, "ramp_col_1": col1,
         "ramp_alpha_0": a0, "ramp_alpha_1": a1}
    # One fac in each region: below-first extension, in-range, above-last tail.
    out = color_ramp({"Fac": torch.tensor([[0.1], [0.5], [0.9]])}, p, None)
    (out["Color"].sum() + out["Alpha"].sum()).backward()
    for leaf in (pos0, pos1, col0, col1, a0, a1):
        assert leaf.grad is not None and torch.isfinite(leaf.grad).all()
    # The extension regions depend on the stop positions -> non-zero grads.
    assert pos0.grad.abs().sum() > 0 and pos1.grad.abs().sum() > 0
    assert a0.grad.abs().sum() > 0 and a1.grad.abs().sum() > 0


@pytest.mark.parametrize("cardinal", [True, False])
def test_gradcheck_spline_ramp_float64(cardinal):
    # _spline_ramp is dtype-preserving, so gradcheck the exact colorband spline
    # (extension + in-range segments) in float64 w.r.t. positions and RGBA
    # stops, at fac points away from stop crossings and clamp boundaries.
    fac = torch.tensor([[0.12], [0.35], [0.62], [0.9]], dtype=torch.float64)
    p0 = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    p1 = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    c0 = torch.tensor([0.5, 0.4, 0.3, 0.2], dtype=torch.float64, requires_grad=True)
    c1 = torch.tensor([0.8, 0.7, 0.6, 0.9], dtype=torch.float64, requires_grad=True)

    def f(p0_, p1_, c0_, c1_):
        return _spline_ramp(fac, [p0_, p1_], [c0_, c1_], cardinal=cardinal)

    assert torch.autograd.gradcheck(f, (p0, p1, c0, c1), eps=1e-6, atol=1e-4)


@pytest.mark.parametrize("mode", ["NEAR", "FAR", "CW", "CCW"])
def test_gradcheck_hue_delta_float64(mode):
    # Slope is 1 w.r.t. both hues in every branch (away from the measure-zero
    # branch boundaries); the wrap constants must not disconnect the graph.
    for h0v, h1v in ((0.1, 0.7), (0.5, 0.2)):
        h0 = torch.tensor([h0v], dtype=torch.float64, requires_grad=True)
        h1 = torch.tensor([h1v], dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda a, b: _hue_delta(a, b, mode), (h0, h1), eps=1e-6, atol=1e-4)


def test_hue_delta_boundary_values():
    # Direct unit pins for the colorband_hue_interp path selection.
    z = torch.tensor([0.0])

    def d(raw, mode):
        return _hue_delta(z, torch.tensor([raw]), mode).item()

    assert d(0.0, "FAR") == pytest.approx(1.0)      # equal hues: full +1 loop
    assert d(0.5, "FAR") == pytest.approx(0.5)      # |raw| >= 0.5 stays raw
    assert d(-0.5, "FAR") == pytest.approx(-0.5)
    assert d(0.25, "FAR") == pytest.approx(-0.75)   # go the long way
    assert d(-0.25, "FAR") == pytest.approx(0.75)
    assert d(0.5, "NEAR") == pytest.approx(0.5)     # boundary keeps raw sign
    assert d(-0.5, "NEAR") == pytest.approx(-0.5)
    assert d(0.75, "NEAR") == pytest.approx(-0.25)
    assert d(0.0, "NEAR") == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# #35: BKE_colorband_evaluate scans the element array in STORED INDEX order and
# breaks at the first element with pos > fac. Writers that call elements.new()
# (which inserts sorted) and then reassign elements[i].position leave the array
# UNSORTED — bpy never re-sorts on RNA position writes — and Blender evaluates
# the band "mangled": elements the scan passes over are dead. The torch forward
# must reproduce that, not the sorted band — except the two-stop RGB
# LINEAR/EASE band, where EEVEE's inline GPU path (no LUT) takes over: see
# test_descending_two_stop_band_renders_reversed_gradient. Pinned constants
# below were captured from bpy 5.2.0 ColorRamp.evaluate().
# ---------------------------------------------------------------------------

# The audit_st_marble_038 idiom: five elements.new() calls between the two
# default stops, then `elements[1].position = 0.62` reassigns what is by then
# the 0.435 stop; the stored order becomes [0.30, 0.62, 0.465, 0.49, 0.508,
# 0.535, 1.0]. Index-order evaluation makes the bright stops at 0.49/0.508
# dead code: fac in (0.30, 0.62) lerps dark->dark (data[0] -> data[1]) and
# fac in [0.62, 1) lerps data[5]@0.535 -> white@1.
MARBLE_POS = [0.30, 0.62, 0.465, 0.49, 0.508, 0.535, 1.0]
MARBLE_COL = [(0.003, 0.002, 0.002), (0.006, 0.004, 0.003),
              (0.115, 0.038, 0.012), (0.53, 0.235, 0.045),
              (0.82, 0.72, 0.57), (0.075, 0.025, 0.009), (1.0, 1.0, 1.0)]


def test_unsorted_marble_band_matches_blender_evaluate():
    # bpy 5.2.0 ColorRamp.evaluate() on the mangled marble band, LINEAR.
    pins = [
        (0.0, (0.00300000, 0.00200000, 0.00200000)),
        (0.15, (0.00300000, 0.00200000, 0.00200000)),
        (0.4, (0.00393750, 0.00262500, 0.00231250)),
        (0.5, (0.00487500, 0.00325000, 0.00262500)),
        (0.508, (0.00495000, 0.00330000, 0.00265000)),  # ON a dead bright stop
        (0.6, (0.00581250, 0.00387500, 0.00293750)),
        (0.62, (0.24408597, 0.20322575, 0.19015048)),   # jump: data[5] -> white seg
        (0.7, (0.40322578, 0.37096772, 0.36064512)),
        (0.85, (0.70161295, 0.68548393, 0.68032265)),
        (1.0, (1.00000000, 1.00000000, 1.00000000)),
    ]
    fac = torch.tensor([[x] for x, _ in pins])
    out = color_ramp({"Fac": fac}, _props(MARBLE_POS, MARBLE_COL), None)
    assert torch.allclose(out["Color"], torch.tensor([c for _, c in pins]), atol=1e-6)
    assert torch.allclose(out["Alpha"], torch.ones(len(pins), 1), atol=1e-6)

    # The bright vein stops (0.53/0.82 at 0.49/0.508) must stay dead across the
    # whole mangled window — the sorted-interval evaluation resurrected them.
    sweep = torch.linspace(0.31, 0.6199, 128).unsqueeze(-1)
    out = color_ramp({"Fac": sweep}, _props(MARBLE_POS, MARBLE_COL), None)["Color"]
    assert float(out.max()) < 0.006


# Unsorted 3-stop band: elements.new(0.5) then `elements[2].position = 0.3`
# leaves stored order [0.0, 0.5, 0.3]. First-match scanning means fac < 0.5
# lerps data[0]@0.0 -> data[1]@0.5 (the 0.3 stop is skipped even at fac = 0.3),
# and fac >= 0.5 hits a == tot -> data[2], the last element BY INDEX (at 0.3!).
MANGLED3_POS = [0.0, 0.5, 0.3]
MANGLED3_COL = [(1.0, 0.1, 0.05), (0.0, 1.0, 0.0), (0.05, 0.2, 0.9)]
MANGLED3_ALPHA = [1.0, 0.5, 0.2]

# bpy 5.2.0 ColorRamp.evaluate() RGBA pins per interpolation mode.
MANGLED3_PINS = {
    "LINEAR": [
        (0.0, (1.00000000, 0.10000000, 0.05000000, 1.00000000)),
        (0.1, (0.80000001, 0.28000000, 0.04000000, 0.89999998)),
        (0.25, (0.50000000, 0.55000001, 0.02500000, 0.75000000)),
        (0.3, (0.39999998, 0.64000005, 0.02000000, 0.69999999)),
        (0.35, (0.30000001, 0.73000002, 0.01500000, 0.64999998)),
        (0.5, (0.05000000, 0.20000000, 0.89999998, 0.20000000)),
        (0.75, (0.05000000, 0.20000000, 0.89999998, 0.20000000)),
        (1.0, (0.05000000, 0.20000000, 0.89999998, 0.20000000)),
    ],
    "EASE": [
        (0.1, (0.89600003, 0.19359997, 0.04480000, 0.94800001)),
        (0.25, (0.50000000, 0.55000001, 0.02500000, 0.75000000)),
        (0.35, (0.21600001, 0.80559999, 0.01080000, 0.60799998)),
        (0.5, (0.05000000, 0.20000000, 0.89999998, 0.20000000)),
        (0.75, (0.05000000, 0.20000000, 0.89999998, 0.20000000)),
    ],
    "CONSTANT": [
        (0.1, (1.00000000, 0.10000000, 0.05000000, 1.00000000)),
        (0.35, (1.00000000, 0.10000000, 0.05000000, 1.00000000)),
        (0.5, (0.05000000, 0.20000000, 0.89999998, 0.20000000)),
        (0.75, (0.05000000, 0.20000000, 0.89999998, 0.20000000)),
    ],
    "B_SPLINE": [
        (0.0, (0.83333325, 0.25000000, 0.04166666, 0.91666663)),
        (0.1, (0.71606666, 0.35453331, 0.03700001, 0.85760003)),
        (0.25, (0.50104165, 0.53333336, 0.04375000, 0.74375004)),
        (0.35, (0.35552499, 0.63686663, 0.06908332, 0.65918332)),
        (0.5, (0.04696307, 0.24859086, 0.84533525, 0.21822158)),
        (0.75, (0.04962039, 0.20607387, 0.89316690, 0.20227771)),
        (1.0, (0.05000000, 0.20000000, 0.89999998, 0.20000000)),
    ],
    "CARDINAL": [
        (0.0, (1.00000000, 0.10000000, 0.05000000, 1.00000000)),
        (0.1, (0.82670403, 0.27311990, 0.02094408, 0.92073601)),
        (0.25, (0.49556249, 0.62099999, 0.00000000, 0.77662498)),  # clamp_v4
        (0.35, (0.27042150, 0.83541995, 0.00000000, 0.66913098)),
        (0.5, (0.05517493, 0.11720121, 0.99314874, 0.16895047)),
        (0.75, (0.05291089, 0.15342566, 0.95239604, 0.18253462)),
        (1.0, (0.05000000, 0.20000000, 0.89999998, 0.20000000)),
    ],
}


@pytest.mark.parametrize("interp", ["LINEAR", "EASE", "CONSTANT", "B_SPLINE", "CARDINAL"])
def test_unsorted_band_each_interpolation_matches_blender_evaluate(interp):
    pins = MANGLED3_PINS[interp]
    fac = torch.tensor([[x] for x, _ in pins])
    p = _props(MANGLED3_POS, MANGLED3_COL, interp=interp, alphas=MANGLED3_ALPHA)
    out = color_ramp({"Fac": fac}, p, None)
    expected = torch.tensor([c for _, c in pins])
    assert torch.allclose(out["Color"], expected[:, :3], atol=1e-6)
    assert torch.allclose(out["Alpha"], expected[:, 3:], atol=1e-6)


def test_unsorted_band_hsv_hue_paths_match_blender_evaluate():
    # bpy 5.2.0: HSV mode on the same unsorted band (interpolation is forced
    # LINEAR outside RGB), hue path NEAR vs FAR.
    pins = {
        "NEAR": [
            (0.1, (1.00000000, 0.46442109, 0.04000002, 0.89999998)),
            (0.25, (0.97434211, 1.00000000, 0.02499998, 0.75000000)),
            (0.35, (0.59044737, 1.00000000, 0.01499999, 0.64999998)),
            (0.75, (0.05000000, 0.20000000, 0.89999998, 0.20000000)),
        ],
        "FAR": [
            (0.1, (1.00000000, 0.04000002, 0.76757920, 0.89999998)),
            (0.25, (0.05065775, 0.02499998, 1.00000000, 0.75000000)),
            (0.35, (0.01499999, 0.78744751, 1.00000000, 0.64999998)),
            (0.75, (0.05000000, 0.20000000, 0.89999998, 0.20000000)),
        ],
    }
    for hue, rows in pins.items():
        fac = torch.tensor([[x] for x, _ in rows])
        p = _props(MANGLED3_POS, MANGLED3_COL, interp="CARDINAL", mode="HSV",
                   hue=hue, alphas=MANGLED3_ALPHA)
        out = color_ramp({"Fac": fac}, p, None)
        expected = torch.tensor([c for _, c in rows])
        assert torch.allclose(out["Color"], expected[:, :3], atol=2e-6), hue
        assert torch.allclose(out["Alpha"], expected[:, 3:], atol=2e-6), hue


def test_descending_two_stop_band_renders_reversed_gradient():
    # Stored order [0.8, 0.2] (both default stops repositioned). EEVEE's
    # inline two-stop GPU path has no sortedness gate: the mulbias math
    # t = clamp((fac - 0.8) / (0.2 - 0.8), 0, 1) renders a smooth REVERSED
    # gradient — c1 at fac <= 0.2, lerping back to c0 by fac >= 0.8. This is
    # a documented deviation: ColorRamp.evaluate() (BKE) and Cycles instead
    # step at data[0].pos = 0.8 with no interpolation at all.
    pins = [
        (0.0, (0.10000000, 0.80000001, 0.40000001, 0.20000000)),   # t = 1 -> c1
        (0.2, (0.10000000, 0.80000001, 0.40000001, 0.20000000)),   # t = 1 -> c1
        (0.5, (0.50000000, 0.55000000, 0.25000000, 0.45000000)),   # t = 0.5: midpoint
        (0.8, (0.89999998, 0.30000001, 0.10000000, 0.69999999)),   # t = 0 -> c0
        (1.0, (0.89999998, 0.30000001, 0.10000000, 0.69999999)),   # clamped -> c0
    ]
    fac = torch.tensor([[x] for x, _ in pins])
    p = _props([0.8, 0.2], [(0.9, 0.3, 0.1), (0.1, 0.8, 0.4)], alphas=[0.7, 0.2])
    out = color_ramp({"Fac": fac}, p, None)
    expected = torch.tensor([c for _, c in pins])
    assert torch.allclose(out["Color"], expected[:, :3], atol=1e-6)
    assert torch.allclose(out["Alpha"], expected[:, 3:], atol=1e-6)


def test_descending_two_stop_ease_applies_easing_after_clamp():
    # valtorgb_opti_ease clamps the mulbias coordinate BEFORE the 3t^2 - 2t^3
    # easing. At fac = 0 the raw t = (0 - 0.8) / (0.2 - 0.8) = 4/3; easing
    # first would leak ease(4/3) = 16/27 instead of the saturated c1.
    p = _props([0.8, 0.2], [(0.9, 0.3, 0.1), (0.1, 0.8, 0.4)], interp="EASE",
               alphas=[0.7, 0.2])
    out = color_ramp({"Fac": torch.tensor([[0.0], [0.5], [1.0]])}, p, None)
    # ease(0.5) = 0.5, so the midpoint matches LINEAR; the endpoints saturate.
    expected_c = torch.tensor([[0.1, 0.8, 0.4], [0.5, 0.55, 0.25], [0.9, 0.3, 0.1]])
    assert torch.allclose(out["Color"], expected_c, atol=1e-6)
    assert torch.allclose(out["Alpha"], torch.tensor([[0.2], [0.45], [0.7]]), atol=1e-6)


def test_descending_two_stop_gradients_flow():
    # t is differentiable in Fac and both stop positions/colors/alphas; only
    # the descending gate itself is piecewise-constant (policy-consistent).
    pos = [torch.tensor([v], requires_grad=True) for v in (0.8, 0.2)]
    col = [torch.tensor(list(c), requires_grad=True)
           for c in ((0.9, 0.3, 0.1), (0.1, 0.8, 0.4))]
    p = {"__ramp_n__": 2, "interpolation": "LINEAR", "color_mode": "RGB",
         "__ramp_pos_keys__": ["ramp_pos_0", "ramp_pos_1"],
         "__ramp_col_keys__": ["ramp_col_0", "ramp_col_1"],
         "ramp_pos_0": pos[0], "ramp_pos_1": pos[1],
         "ramp_col_0": col[0], "ramp_col_1": col[1]}
    fac = torch.tensor([[0.5]], requires_grad=True)
    # Backprop the red channel only (the RGB channel deltas cancel in a sum).
    color_ramp({"Fac": fac}, p, None)["Color"][..., 0].sum().backward()
    for leaf in (fac, *pos, *col):
        assert leaf.grad is not None and torch.isfinite(leaf.grad).all()
    assert fac.grad.abs().sum() > 0
    assert pos[0].grad.abs().sum() > 0 and pos[1].grad.abs().sum() > 0
    assert col[0].grad.abs().sum() > 0 and col[1].grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# Coincident-stop bands must clamp Fac before the first-vs-last split: with
# every stop at position p, evaluate() clamps Fac to [0, 1] first, so the
# split is fac_c > p (NOT raw fac > p). Constants below are bpy 5.2.0
# ColorRamp.evaluate() values (stops built by index so the stored order is
# first = red, middle = green, last = blue).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("interp", ["LINEAR", "EASE"])
def test_coincident_stops_at_one_hold_first_color_above_range(interp):
    # All three stops at position 1.0: bpy 5.2.0 evaluate(0.5) = evaluate(1.0)
    # = evaluate(1.5) = (1, 0, 0, 1), the FIRST stop (fac_c <= 1.0 always).
    # An unclamped comparison (fac > 1.0) would wrongly pick the last stop.
    p = _props([1.0, 1.0, 1.0], [(1, 0, 0), (0, 1, 0), (0, 0, 1)], interp=interp,
               alphas=[1.0, 0.5, 0.2])
    fac = torch.tensor([[0.5], [1.0], [1.5]])
    out = color_ramp({"Fac": fac}, p, None)
    assert torch.equal(out["Color"], torch.tensor([1.0, 0.0, 0.0]).expand(3, 3))
    assert torch.equal(out["Alpha"], torch.ones(3, 1))


@pytest.mark.parametrize("interp", ["LINEAR", "EASE"])
def test_coincident_stops_at_zero_split_first_last_per_evaluate(interp):
    # All three stops at position 0.0: bpy 5.2.0 evaluate(-0.5) = evaluate(0.0)
    # = (1, 0, 0, 1) (first stop), evaluate(0.5) = (0, 0, 1, 0.2) (last stop).
    p = _props([0.0, 0.0, 0.0], [(1, 0, 0), (0, 1, 0), (0, 0, 1)], interp=interp,
               alphas=[1.0, 0.5, 0.2])
    fac = torch.tensor([[-0.5], [0.0], [0.5]])
    out = color_ramp({"Fac": fac}, p, None)
    expected = torch.tensor([[1.0, 0.0, 0.0, 1.0],
                             [1.0, 0.0, 0.0, 1.0],
                             [0.0, 0.0, 1.0, 0.2]])
    assert torch.equal(out["Color"], expected[:, :3])
    assert torch.equal(out["Alpha"], expected[:, 3:])


@pytest.mark.parametrize("cardinal", [True, False])
def test_gradcheck_spline_ramp_unsorted_float64(cardinal):
    # Exact-gradient check of the index-order scan on an UNSORTED band
    # ([0.0, 0.5, 0.3] stored order), at fac points away from the scan
    # boundaries (0.3, 0.5) so the first-match index is locally constant.
    fac = torch.tensor([[0.1], [0.25], [0.42], [0.7]], dtype=torch.float64)
    p = [torch.tensor(v, dtype=torch.float64, requires_grad=True)
         for v in (0.0, 0.5, 0.3)]
    c = [torch.tensor(v, dtype=torch.float64, requires_grad=True)
         for v in ((1.0, 0.1, 0.05, 1.0), (0.0, 1.0, 0.0, 0.5),
                   (0.05, 0.2, 0.9, 0.2))]

    def f(p0, p1, p2, c0, c1, c2):
        return _spline_ramp(fac, [p0, p1, p2], [c0, c1, c2], cardinal=cardinal)

    assert torch.autograd.gradcheck(f, (*p, *c), eps=1e-6, atol=1e-4)


def test_unsorted_band_gradients_flow_only_through_live_stops():
    # On the marble band with fac in the two live segments, the scan-dead stops
    # (indices 2..4) must receive exactly zero gradient — they are unreachable
    # in Blender too — while the live stops and Fac keep the graph connected.
    pos = [torch.tensor([p], requires_grad=True) for p in MARBLE_POS]
    col = [torch.tensor(list(c), requires_grad=True) for c in MARBLE_COL]
    p = {"__ramp_n__": 7, "interpolation": "LINEAR", "color_mode": "RGB",
         "__ramp_pos_keys__": [f"ramp_pos_{i}" for i in range(7)],
         "__ramp_col_keys__": [f"ramp_col_{i}" for i in range(7)]}
    for i in range(7):
        p[f"ramp_pos_{i}"], p[f"ramp_col_{i}"] = pos[i], col[i]
    fac = torch.tensor([[0.45], [0.7]], requires_grad=True)
    out = color_ramp({"Fac": fac}, p, None)["Color"]
    out.sum().backward()
    assert torch.isfinite(fac.grad).all() and (fac.grad.abs() > 0).all()
    for i in (0, 1, 5, 6):  # live: [0.3,0.62) uses 0/1; [0.62,1) uses 5/6
        assert col[i].grad.abs().sum() > 0, f"live stop {i} lost its gradient"
    for i in (2, 3, 4):     # dead: passed over by the index-order scan
        assert torch.all(col[i].grad == 0), f"dead stop {i} color leaked"
        assert torch.all(pos[i].grad == 0), f"dead stop {i} position leaked"


# ---------------------------------------------------------------------------
# bpy alignment (auto-skipped without bpy; EEVEE oracle is the ground truth).
# ---------------------------------------------------------------------------


def _run_ramp_alignment(stops, interp, mode="RGB", hue="NEAR", out_socket="Color"):
    """Render TexCoord.Generated.x -> ColorRamp -> Emission in EEVEE and with
    the torch forward; return interior (ours, ref) crops."""
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        cr = nt.nodes.new("ShaderNodeValToRGB")
        r = cr.color_ramp
        r.interpolation = interp
        r.color_mode = mode
        r.hue_interpolation = hue
        while len(r.elements) > 1:
            r.elements.remove(r.elements[-1])
        r.elements[0].position = stops[0][0]
        r.elements[0].color = stops[0][1]
        for pos, col in stops[1:]:
            e = r.elements.new(pos)
            e.color = col
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], cr.inputs["Fac"])
        nt.links.new(cr.outputs[out_socket], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=RES))
    m = 2
    return ours[m:-m, m:-m], ref[m:-m, m:-m]


@pytest.mark.bpy
def test_color_ramp_alignment():
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        cr = nt.nodes.new("ShaderNodeValToRGB")
        r = cr.color_ramp
        r.elements[0].position = 0.0
        r.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        r.elements.new(0.5)
        r.elements[1].color = (1.0, 0.0, 0.0, 1.0)
        r.elements[2].position = 1.0
        r.elements[2].color = (0.2, 0.4, 1.0, 1.0)
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], cr.inputs["Fac"])
        nt.links.new(cr.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=32)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=32))
    m = 2
    max_diff = float(np.abs(ours[m:-m, m:-m] - ref[m:-m, m:-m]).max())
    assert max_diff < 5e-3, f"interior max diff {max_diff}"


@pytest.mark.bpy
def test_coincident_ease_stops_alignment():
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        cr = nt.nodes.new("ShaderNodeValToRGB")
        cr.color_ramp.interpolation = "EASE"
        cr.color_ramp.elements[0].position = 0.495
        cr.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        cr.color_ramp.elements[1].position = 0.495
        cr.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], cr.inputs["Fac"])
        nt.links.new(cr.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=32)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=32))
    m = 2
    max_diff = float(np.abs(ours[m:-m, m:-m] - ref[m:-m, m:-m]).max())
    assert max_diff < 5e-3, f"interior max diff {max_diff}"


@pytest.mark.bpy
@pytest.mark.parametrize("interp", ["LINEAR", "EASE"])
def test_three_coincident_stops_alignment(interp):
    o, r = _run_ramp_alignment(
        [(0.5, (1, 0, 0, 1)), (0.5, (0, 1, 0, 1)), (0.5, (0, 0, 1, 1))],
        interp=interp,
    )
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 5e-3, f"interior max diff {max_diff}"


@pytest.mark.bpy
def test_coincident_bspline_stops_alignment():
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        cr = nt.nodes.new("ShaderNodeValToRGB")
        cr.color_ramp.interpolation = "B_SPLINE"
        cr.color_ramp.elements[0].position = 0.495
        cr.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        cr.color_ramp.elements[1].position = 0.495
        cr.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], cr.inputs["Fac"])
        nt.links.new(cr.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=32)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=32))
    m = 2
    max_diff = float(np.abs(ours[m:-m, m:-m] - ref[m:-m, m:-m]).max())
    assert max_diff < 5e-3, f"interior max diff {max_diff}"


@pytest.mark.bpy
def test_cardinal_extension_alignment():
    # #31 repro: CARDINAL 0.5-gray@0.3 / 0.8-gray@0.7. Pre-fix (flat endpoint
    # hold) interior mean|d| was 0.0118 (max 0.0315); the virtual-endpoint
    # extension brings it to ~1e-4 (LUT quantization only).
    o, r = _run_ramp_alignment([(0.3, (0.5, 0.5, 0.5, 1)), (0.7, (0.8, 0.8, 0.8, 1))],
                               interp="CARDINAL")
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 2e-3, f"interior max diff {max_diff}"


@pytest.mark.bpy
def test_cardinal_overshoot_clamp_alignment():
    # #30 repro: black@0, black@0.4, white@0.6, white@1. Pre-fix (unclamped
    # spline overshoot) interior mean|d| was 0.0268 (max 0.1052); clamped
    # it is ~2e-5.
    o, r = _run_ramp_alignment([(0.0, (0, 0, 0, 1)), (0.4, (0, 0, 0, 1)),
                                (0.6, (1, 1, 1, 1)), (1.0, (1, 1, 1, 1))],
                               interp="CARDINAL")
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 2e-3, f"interior max diff {max_diff}"


@pytest.mark.bpy
def test_hsv_cardinal_alignment():
    # #32 repro: HSV mode ignores CARDINAL entirely (linear hue blend + flat
    # out-of-range holds). Pre-fix interior mean|d| was 0.0055 (max 0.0556);
    # post-fix it matches the LUT exactly.
    o, r = _run_ramp_alignment([(0.3, (1, 0, 0, 1)), (0.7, (0, 0, 1, 1))],
                               interp="CARDINAL", mode="HSV", hue="NEAR")
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 2e-3, f"interior max diff {max_diff}"


@pytest.mark.bpy
def test_hue_far_equal_hues_alignment():
    # #33 repro: FAR with equal hues must sweep the full wheel upward. Pre-fix
    # the sweep ran the wrong way: interior mean|d| 0.368 (max 0.914); post-fix
    # ~3e-5.
    o, r = _run_ramp_alignment([(0.0, (1, 0, 0, 1)), (1.0, (0.5, 0, 0, 1))],
                               interp="LINEAR", mode="HSV", hue="FAR")
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 2e-3, f"interior max diff {max_diff}"


@pytest.mark.bpy
def test_hue_near_half_delta_alignment():
    # #33 repro: NEAR red->cyan (delta exactly +0.5). Pre-fix the hue ran
    # through violet/blue: interior mean|d| 0.499 (max 1.0); post-fix exact.
    o, r = _run_ramp_alignment([(0.0, (1, 0, 0, 1)), (1.0, (0, 1, 1, 1))],
                               interp="LINEAR", mode="HSV", hue="NEAR")
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 2e-3, f"interior max diff {max_diff}"


@pytest.mark.bpy
def test_alpha_output_alignment():
    # #34 repro: stop alphas 0@0 / 1@1, Alpha socket driving the emission.
    # Pre-fix Alpha was hardcoded 1: interior mean|d| 0.5 (max 0.92); post-fix
    # exact.
    o, r = _run_ramp_alignment([(0.0, (0, 0, 0, 0)), (1.0, (1, 1, 1, 1))],
                               interp="LINEAR", out_socket="Alpha")
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 2e-3, f"interior max diff {max_diff}"


@pytest.mark.bpy
def test_alpha_cardinal_alignment():
    # Alpha through the spline path: extension + clamp semantics on the alpha
    # channel (stop alphas 0.2@0.3, 0.9@0.7). Pre-fix mean|d| 0.45 (max 0.87).
    o, r = _run_ramp_alignment([(0.3, (0.5, 0.5, 0.5, 0.2)), (0.7, (0.8, 0.8, 0.8, 0.9))],
                               interp="CARDINAL", out_socket="Alpha")
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 2e-3, f"interior max diff {max_diff}"


@pytest.mark.bpy
def test_descending_two_stop_render_alignment():
    # EEVEE renders a strictly-descending two-stop RGB LINEAR band through the
    # inline GPU mulbias path — a smooth REVERSED gradient (c1 at/below 0.2,
    # lerping back to c0 by 0.8) — NOT BKE's step at data[0].pos = 0.8. The
    # torch forward must match the render. (_run_ramp_alignment can't build
    # this band: elements.new() inserts sorted, so the descending stored order
    # comes from repositioning both default stops by index, shared with the
    # evaluate()-grid section as _bpy_band_mangled2.)
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        cr = nt.nodes.new("ShaderNodeValToRGB")
        _bpy_band_mangled2(cr.color_ramp)   # stored order [0.8, 0.2]
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], cr.inputs["Fac"])
        nt.links.new(cr.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=32)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=32))
    m = 2
    max_diff = float(np.abs(ours[m:-m, m:-m] - ref[m:-m, m:-m]).max())
    assert max_diff < 5e-3, f"interior max diff {max_diff}"


# ---------------------------------------------------------------------------
# #35 bpy ground truth: render-free comparisons against ColorRamp.evaluate()
# (the exact BKE_colorband_evaluate) on dense grids — sorted, unsorted,
# duplicate-position bands, every interpolation / color mode.
# ---------------------------------------------------------------------------


def _make_bpy_ramp():
    import bpy

    mat = bpy.data.materials.new("diffbpy_ramp_eval_test")
    return mat.node_tree.nodes.new("ShaderNodeValToRGB").color_ramp


def _bpy_band_sorted3(cr):
    cr.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    cr.elements[1].color = (0.2, 0.4, 1.0, 0.9)
    e = cr.elements.new(0.5)
    e.color = (1.0, 0.0, 0.0, 0.3)


def _bpy_band_marble7(cr):
    cr.elements[0].position = 0.30
    cr.elements[0].color = (0.003, 0.002, 0.002, 1.0)
    for pos, col in [(0.435, (0.011, 0.007, 0.005, 1.0)),
                     (0.465, (0.115, 0.038, 0.012, 1.0)),
                     (0.490, (0.53, 0.235, 0.045, 1.0)),
                     (0.508, (0.82, 0.72, 0.57, 1.0)),
                     (0.535, (0.075, 0.025, 0.009, 1.0))]:
        cr.elements.new(pos).color = col
    cr.elements[1].position = 0.62      # by now the 0.435 stop: array unsorted
    cr.elements[1].color = (0.006, 0.004, 0.003, 1.0)


def _bpy_band_mangled3(cr):
    cr.elements[0].color = (1.0, 0.1, 0.05, 1.0)
    cr.elements.new(0.5).color = (0.0, 1.0, 0.0, 0.5)
    cr.elements[2].position = 0.3       # stored order [0.0, 0.5, 0.3]
    cr.elements[2].color = (0.05, 0.2, 0.9, 0.2)


def _bpy_band_mangled2(cr):
    cr.elements[0].position = 0.8
    cr.elements[0].color = (0.9, 0.3, 0.1, 0.7)
    cr.elements[1].position = 0.2       # stored order [0.8, 0.2]
    cr.elements[1].color = (0.1, 0.8, 0.4, 0.2)


def _bpy_band_mangled4(cr):
    cr.elements.new(0.4).color = (0.0, 0.5, 1.0, 0.8)
    cr.elements.new(0.7).color = (1.0, 1.0, 0.0, 0.4)
    cr.elements[0].position = 0.1
    cr.elements[1].position = 0.7       # stored order [0.1, 0.7, 0.4, 1.0]
    cr.elements[1].color = (0.8, 0.0, 0.6, 1.0)
    cr.elements[2].position = 0.4
    cr.elements[2].color = (0.2, 0.9, 0.3, 0.1)
    cr.elements[3].color = (1.0, 0.6, 0.2, 0.6)


def _bpy_band_dup_sorted(cr):
    cr.elements.new(0.5).color = (1.0, 0.0, 0.0, 1.0)
    cr.elements.new(0.5).color = (0.0, 1.0, 0.0, 0.5)


def _bpy_band_coincident3(cr):
    cr.elements.new(0.5).color = (0.0, 1.0, 0.0, 1.0)
    cr.elements[0].position = 0.5
    cr.elements[0].color = (1.0, 0.0, 0.0, 1.0)
    cr.elements[2].position = 0.5
    cr.elements[2].color = (0.0, 0.0, 1.0, 1.0)


def _bpy_band_edges(cr):
    cr.elements.new(0.6).color = (0.9, 0.9, 0.1, 1.0)
    cr.elements[1].position = 0.0       # stored order [0.0, 0.0, 1.0]
    cr.elements[1].color = (0.0, 0.8, 0.8, 0.5)


def _bpy_band_narrow(cr):
    cr.elements[0].position = 0.3
    cr.elements[0].color = (1.0, 0.0, 0.0, 0.4)
    cr.elements[1].position = 0.7
    cr.elements[1].color = (0.0, 0.0, 1.0, 0.9)


_BPY_BANDS = {
    "sorted3": _bpy_band_sorted3,
    "marble7": _bpy_band_marble7,
    "mangled3": _bpy_band_mangled3,
    "mangled2": _bpy_band_mangled2,
    "mangled4": _bpy_band_mangled4,
    "dup_sorted": _bpy_band_dup_sorted,
    "coincident3": _bpy_band_coincident3,
    "edges": _bpy_band_edges,
    "narrow": _bpy_band_narrow,
}


def _props_from_bpy_elements(cr, interp, mode, hue):
    """Build the props dict exactly like trace/extractors.py: element order as
    stored (never sorted), per-stop position/color/alpha tensors."""
    els = list(cr.elements)
    n = len(els)
    p = {"__ramp_n__": n, "interpolation": interp, "color_mode": mode,
         "hue_interpolation": hue,
         "__ramp_pos_keys__": [f"ramp_pos_{i}" for i in range(n)],
         "__ramp_col_keys__": [f"ramp_col_{i}" for i in range(n)],
         "__ramp_alpha_keys__": [f"ramp_alpha_{i}" for i in range(n)]}
    for i, e in enumerate(els):
        p[f"ramp_pos_{i}"] = torch.tensor([float(e.position)])
        p[f"ramp_col_{i}"] = torch.tensor([float(c) for c in e.color[:3]])
        p[f"ramp_alpha_{i}"] = torch.tensor([float(e.color[3])])
    return p


@pytest.mark.bpy
@pytest.mark.parametrize("band", sorted(_BPY_BANDS))
def test_colorband_evaluate_dense_grid_alignment(band):
    """Torch forward vs live ColorRamp.evaluate() on a dense [0, 1] grid plus
    epsilon-neighborhoods of every stop and out-of-range coordinates, for
    every interpolation / color mode (minus the documented two-stop
    descending RGB LINEAR/EASE deviation, asserted separately below).
    No rendering — evaluate() IS BKE_colorband_evaluate."""
    cr = _make_bpy_ramp()
    _BPY_BANDS[band](cr)

    grid = {i / 256.0 for i in range(257)}
    # Out-of-range coordinates too: RNA evaluate() clamps its argument into
    # [0, 1] (probed on bpy 5.2.0), so these exercise the forward's internal
    # clamp — notably the >= 3-coincident-stop first/last split.
    grid.update({-0.5, -0.25, -0.01, 1.01, 1.25, 1.5})
    for e in cr.elements:
        for d in (0.0, 1e-6, 1e-4, 1e-3):
            grid.update(x for x in (e.position - d, e.position + d) if 0.0 <= x <= 1.0)
    grid = sorted(grid)
    fac = torch.tensor(grid, dtype=torch.float32).unsqueeze(-1)

    configs = ([("RGB", ip, "NEAR") for ip in
                ("LINEAR", "EASE", "CONSTANT", "B_SPLINE", "CARDINAL")]
               + [("HSV", "LINEAR", hue) for hue in ("NEAR", "FAR", "CW", "CCW")]
               + [("HSV", "CARDINAL", "NEAR"),   # non-RGB forces LINEAR
                  ("HSL", "LINEAR", "NEAR"), ("HSL", "LINEAR", "FAR")])
    for mode, interp, hue in configs:
        if band == "mangled2" and mode == "RGB" and interp in ("LINEAR", "EASE"):
            # Documented deviation: a strictly-descending two-stop RGB
            # LINEAR/EASE band follows EEVEE's inline GPU mulbias path (smooth
            # reversed gradient), not evaluate()'s index-order step at
            # data[0].pos — asserted explicitly in
            # test_descending_two_stop_band_deviates_from_evaluate below.
            continue
        cr.color_mode = mode
        cr.interpolation = interp
        cr.hue_interpolation = hue
        want = torch.tensor(np.array([cr.evaluate(x) for x in grid], dtype=np.float32))
        out = color_ramp({"Fac": fac}, _props_from_bpy_elements(cr, interp, mode, hue),
                         None)
        got = torch.cat((out["Color"], out["Alpha"]), dim=-1)
        max_diff = float((got - want).abs().max())
        assert max_diff < 2e-6, f"{band} {mode}/{interp}/{hue}: max|d| {max_diff}"


@pytest.mark.bpy
@pytest.mark.parametrize("interp", ["LINEAR", "EASE"])
def test_descending_two_stop_band_deviates_from_evaluate(interp):
    """The documented two-stop deviation, pinned against live evaluate(): on
    the descending [0.8, 0.2] band the torch forward follows EEVEE's inline
    GPU mulbias path (smooth REVERSED gradient) while BKE_colorband_evaluate
    (and Cycles) step at data[0].pos = 0.8. Render-free; the render-alignment
    counterpart is test_descending_two_stop_render_alignment."""
    cr = _make_bpy_ramp()
    _bpy_band_mangled2(cr)
    cr.interpolation = interp

    c0 = torch.tensor(list(cr.elements[0].color))
    c1 = torch.tensor(list(cr.elements[1].color))
    # BKE ground truth (bpy 5.2.0): a hard step — data[0] at/below 0.8,
    # data[1] above it, no interpolation anywhere.
    assert np.allclose(np.asarray(cr.evaluate(0.5)), c0.numpy(), atol=1e-7)
    assert np.allclose(np.asarray(cr.evaluate(0.81)), c1.numpy(), atol=1e-7)

    p = _props_from_bpy_elements(cr, interp, "RGB", "NEAR")
    fac = torch.tensor([[0.0], [0.5], [1.0]])
    out = color_ramp({"Fac": fac}, p, None)
    got = torch.cat((out["Color"], out["Alpha"]), dim=-1)
    # EEVEE's inline path: t = clamp((fac - p0) / (p1 - p0), 0, 1), eased
    # after the clamp for EASE — the gradient runs c1 -> c0 (reversed).
    p0, p1 = p["ramp_pos_0"], p["ramp_pos_1"]
    t = ((fac - p0) / (p1 - p0)).clamp(0.0, 1.0)
    if interp == "EASE":
        t = t * t * (3.0 - 2.0 * t)
    want = torch.lerp(c0, c1, t)
    assert torch.allclose(got, want, atol=1e-6)
    # And it really deviates from evaluate() mid-band: the smooth midpoint
    # sits far from BKE's held first stop.
    assert float((got[1] - c0).abs().max()) > 0.2


@pytest.mark.bpy
def test_unsorted_ramp_end_to_end_trace_matches_evaluate():
    """The whole pipeline (trace_material preserves element order -> executor
    -> forward) reproduces evaluate() on the marble writer idiom. Render-free:
    the expected image is computed from ColorRamp.evaluate() per pixel."""
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    ramp_holder = []

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        cr = nt.nodes.new("ShaderNodeValToRGB")
        _bpy_band_marble7(cr.color_ramp)
        ramp_holder.append(cr.color_ramp)
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], cr.inputs["Fac"])
        nt.links.new(cr.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()

    cr = ramp_holder[0]
    u = ctx.uv[..., 0].cpu().numpy()  # Generated.x on the canonical plane
    expected = np.empty_like(ours)
    for j in range(u.shape[1]):  # u varies along columns only
        expected[:, j, :] = np.asarray(cr.evaluate(float(u[0, j])), dtype=np.float32)[:3]
    max_diff = float(np.abs(ours - expected).max())
    assert max_diff < 1e-5, f"trace round-trip max diff {max_diff}"
