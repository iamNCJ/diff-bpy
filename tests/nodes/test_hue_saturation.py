"""Tests for ShaderNodeHueSaturation.

Covers (a) pure-torch known-value asserts (incl. the rgb<->hsv round trip,
values cross-checked against EEVEE, and negative-input pass-through matching
EEVEE's unclamped GLSL), (b) autograd gradcheck on the full forward in interior
regions (incl. the negative-Value branch), and (c) bpy-marked EEVEE alignment
tests (not run in the non-bpy suite).
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.hue_saturation import (
    hsv_to_rgb,
    hue_saturation,
    rgb_to_hsv,
)
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


def _run(color, hue=0.5, sat=1.0, val=1.0, fac=1.0):
    def s(x):
        return x if torch.is_tensor(x) else torch.full((1,), float(x))

    return hue_saturation(
        {
            "Color": color,
            "Hue": s(hue),
            "Saturation": s(sat),
            "Value": s(val),
            "Fac": s(fac),
        },
        {},
        None,
    )["Color"]


# ----------------------------------------------------------------------------
# rgb <-> hsv helpers
# ----------------------------------------------------------------------------


def test_rgb_to_hsv_known_values():
    # Pure red/green/blue map to hue 0, 1/3, 2/3 with s = v = 1.
    red = rgb_to_hsv(torch.tensor([1.0, 0.0, 0.0]))
    green = rgb_to_hsv(torch.tensor([0.0, 1.0, 0.0]))
    blue = rgb_to_hsv(torch.tensor([0.0, 0.0, 1.0]))
    assert torch.allclose(red, torch.tensor([0.0, 1.0, 1.0]), atol=1e-6)
    assert torch.allclose(green, torch.tensor([1.0 / 3.0, 1.0, 1.0]), atol=1e-6)
    assert torch.allclose(blue, torch.tensor([2.0 / 3.0, 1.0, 1.0]), atol=1e-6)


def test_rgb_to_hsv_achromatic():
    # Gray: hue and saturation are zero, value is the gray level.
    out = rgb_to_hsv(torch.tensor([0.4, 0.4, 0.4]))
    assert torch.allclose(out, torch.tensor([0.0, 0.0, 0.4]), atol=1e-6)
    # Pure black -> all zero (no division blow-up).
    black = rgb_to_hsv(torch.tensor([0.0, 0.0, 0.0]))
    assert torch.allclose(black, torch.zeros(3), atol=1e-6)


def test_hsv_rgb_round_trip():
    # rgb_to_hsv then hsv_to_rgb is the identity on [0, 1]^3 colors.
    torch.manual_seed(0)
    rgb = torch.rand(64, 3)
    back = hsv_to_rgb(rgb_to_hsv(rgb))
    assert torch.allclose(back, rgb, atol=1e-5)


def test_hsv_to_rgb_gray_when_saturation_zero():
    # s == 0 -> (v, v, v) for any hue.
    out = hsv_to_rgb(torch.tensor([0.37, 0.0, 0.6]))
    assert torch.allclose(out, torch.tensor([0.6, 0.6, 0.6]), atol=1e-6)


def test_rgb_to_hsv_negative_inputs_match_glsl():
    # Values from the exact rgb_to_hsv GLSL extracted from bpy 5.1.2 (EEVEE):
    # negative inputs flow through the piecewise formulas unguarded, so s may
    # be negative (cmax < 0) or exceed 1 (negative lobe with cmax > 0).
    out = rgb_to_hsv(torch.tensor([-0.2, -0.5, -0.8]))
    assert torch.allclose(out, torch.tensor([1.0 / 12.0, -3.0, -0.2]), atol=1e-6)
    out = rgb_to_hsv(torch.tensor([0.3, -0.25, 0.1]))
    assert torch.allclose(
        out, torch.tensor([0.8939394, 1.8333334, 0.3]), atol=1e-6
    )
    # cmax == 0 with delta != 0: GLSL's cmax == 0 branch forces s = 0, and the
    # s == 0 branch then forces h = 0 (not the piecewise hue).
    out = rgb_to_hsv(torch.tensor([0.0, 0.0, -0.5]))
    assert torch.allclose(out, torch.tensor([0.0, 0.0, 0.0]), atol=1e-6)
    # Negative gray: delta == 0 -> s == -0.0, h == 0, v = cmax = -0.2.
    out = rgb_to_hsv(torch.tensor([-0.2, -0.2, -0.2]))
    assert torch.allclose(out, torch.tensor([0.0, 0.0, -0.2]), atol=1e-6)


def test_hsv_to_rgb_negative_value_scales_linearly():
    # hsv_to_rgb is linear in v (p, q, t are all v * ...), so negative v just
    # negates the positive-v result — exactly the GLSL formulas on negatives.
    hsv = torch.tensor([0.5833333, 0.5, 0.8])
    pos = hsv_to_rgb(hsv)
    neg = hsv_to_rgb(hsv * torch.tensor([1.0, 1.0, -1.0]))
    assert torch.allclose(neg, -pos, atol=1e-6)


# ----------------------------------------------------------------------------
# node forward known values
# ----------------------------------------------------------------------------


def test_identity_default_params():
    # Hue=0.5, Sat=1, Val=1, Fac=1 -> output equals the input color.
    color = torch.tensor([0.25, 0.5, 0.75])
    out = _run(color)
    assert out.shape == (3,)
    assert torch.allclose(out, color, atol=1e-6)


def test_defaults_when_inputs_absent():
    # Only Color supplied; the other sockets fall back to identity defaults.
    color = torch.tensor([0.25, 0.5, 0.75])
    out = hue_saturation({"Color": color}, {}, None)["Color"]
    assert torch.allclose(out, color, atol=1e-6)


def test_value_scales_all_channels():
    # Value multiplies HSV value; since HSV->RGB preserves ratios, every RGB
    # channel scales by Value (cross-checked vs EEVEE: 0.5 * color).
    color = torch.tensor([0.25, 0.5, 0.75])
    out = _run(color, val=0.5)
    assert torch.allclose(out, color * 0.5, atol=1e-6)


def test_saturation_zero_is_gray_at_value():
    # Sat=0 -> achromatic gray at the max channel (V); EEVEE: (0.75,0.75,0.75).
    color = torch.tensor([0.25, 0.5, 0.75])
    out = _run(color, sat=0.0)
    assert torch.allclose(out, torch.full((3,), 0.75), atol=1e-6)


def test_hue_shift_matches_eevee():
    # Values captured from Blender 5.0 EEVEE for the same node inputs.
    color = torch.tensor([0.8, 0.1, 0.1])
    out_25 = _run(color, hue=0.25)
    out_75 = _run(color, hue=0.75)
    assert torch.allclose(out_25, torch.tensor([0.45, 0.1, 0.8]), atol=2e-3)
    assert torch.allclose(out_75, torch.tensor([0.45, 0.8, 0.1]), atol=2e-3)


def test_fac_blends_toward_original():
    # Fac=0 returns the original color exactly, regardless of the HSV edit.
    color = torch.tensor([0.8, 0.1, 0.1])
    out0 = _run(color, hue=0.25, fac=0.0)
    assert torch.allclose(out0, color, atol=1e-6)
    # Fac=0.5 is the midpoint between the original and the full edit.
    full = _run(color, hue=0.25, fac=1.0)
    half = _run(color, hue=0.25, fac=0.5)
    assert torch.allclose(half, 0.5 * (color + full), atol=1e-6)
    # EEVEE captured the fac=0.5 result directly.
    assert torch.allclose(half, torch.tensor([0.625, 0.1, 0.45]), atol=2e-3)


def test_saturation_boost_clamped():
    # Sat=2 pushes saturation past 1; it clamps, so the dimmest channel hits 0
    # while the brightest stays at V (EEVEE: (0.3, 0.4, 0.5)).
    color = torch.tensor([0.4, 0.45, 0.5])
    out = _run(color, sat=2.0)
    assert torch.allclose(out, torch.tensor([0.3, 0.4, 0.5]), atol=2e-3)


def test_negative_value_negates_color_unclamped():
    # Value=-1 negates the HSV value; EEVEE applies NO output clamp (the GLSL
    # ends with mix(col, hsv_to_rgb(hsv), fac)), and hsv_to_rgb is linear in v,
    # so the full-Fac result is exactly -color. Exact EEVEE GLSL math; the
    # fac=0.5 midpoint (0,0,0) below is also confirmed by an EEVEE render.
    color = torch.tensor([0.4, 0.6, 0.8])
    out = _run(color, val=-1.0)
    assert torch.allclose(out, -color, atol=1e-6)


def test_negative_value_fac_blends_after_not_before():
    # col=(0.4,0.6,0.8), Value=-1, Fac=0.5: EEVEE mixes col with the *unclamped*
    # (-col) result -> exact black (confirmed by an EEVEE oracle render; a
    # pre-mix clamp would instead give 0.5*col). Cycles clamps after the mix
    # and agrees here.
    color = torch.tensor([0.4, 0.6, 0.8])
    out = _run(color, val=-1.0, fac=0.5)
    assert torch.allclose(out, torch.zeros(3), atol=1e-6)


def test_negative_gray_passes_through():
    # (-0.2,-0.2,-0.2) with identity params: s = -0.0 clamps to 0, v stays
    # -0.2, no output clamp -> the negative gray is returned unchanged (EEVEE).
    color = torch.tensor([-0.2, -0.2, -0.2])
    out = _run(color)
    assert torch.allclose(out, color, atol=1e-6)


def test_chromatic_negative_cmax_goes_gray_unclamped():
    # All-negative chromatic color: s = delta/cmax < 0 clamps to 0, so the
    # transform yields the gray (v,v,v) with v = cmax*Value < 0, mixed by Fac.
    # Pinned to the exact bpy 5.1.2 GLSL math (mirror-evaluated).
    color = torch.tensor([-0.2, -0.5, -0.8])
    out = _run(color, hue=0.7, sat=1.3, val=0.8, fac=0.9)
    assert torch.allclose(out, torch.tensor([-0.164, -0.194, -0.224]), atol=1e-6)


def test_spatial_field_and_scalar_broadcast():
    # (H, W, 3) color with scalar (1,) controls -> (H, W, 3) output.
    color = torch.rand(4, 5, 3)
    out = _run(color, hue=0.3, sat=1.1, val=0.9, fac=0.7)
    assert out.shape == (4, 5, 3)


def test_per_pixel_control_fields():
    # (H, W, 1) control fields broadcast over (H, W, 3) color.
    color = torch.rand(3, 3, 3)
    hue = torch.rand(3, 3, 1)
    out = _run(color, hue=hue, sat=torch.rand(3, 3, 1) + 0.5)
    assert out.shape == (3, 3, 3)


# ----------------------------------------------------------------------------
# differentiability
# ----------------------------------------------------------------------------


def test_gradcheck_full_forward():
    # Interior region with distinct channels and controls away from sector /
    # clamp boundaries, so gradients flow through the plain HSV transform.
    color = torch.tensor(
        [[0.2, 0.55, 0.8], [0.7, 0.3, 0.45]], dtype=torch.float64, requires_grad=True
    )
    hue = torch.tensor([0.55], dtype=torch.float64, requires_grad=True)
    sat = torch.tensor([0.8], dtype=torch.float64, requires_grad=True)
    val = torch.tensor([0.9], dtype=torch.float64, requires_grad=True)
    fac = torch.tensor([0.6], dtype=torch.float64, requires_grad=True)

    def f(c, h, s, v, fa):
        return hue_saturation(
            {"Color": c, "Hue": h, "Saturation": s, "Value": v, "Fac": fa}, {}, None
        )["Color"]

    assert torch.autograd.gradcheck(f, (color, hue, sat, val, fac), eps=1e-6, atol=1e-5)


def test_gradcheck_negative_value_region():
    # Interior point of the negative-Value branch (v < 0, sector interior,
    # saturation inside the clamp). Before the unclamped-fix this region was
    # flattened to 0 by the output clamp, killing the Value gradient.
    color = torch.tensor([[0.2, 0.55, 0.8]], dtype=torch.float64, requires_grad=True)
    hue = torch.tensor([0.55], dtype=torch.float64, requires_grad=True)
    sat = torch.tensor([0.8], dtype=torch.float64, requires_grad=True)
    val = torch.tensor([-0.9], dtype=torch.float64, requires_grad=True)
    fac = torch.tensor([0.6], dtype=torch.float64, requires_grad=True)

    def f(c, h, s, v, fa):
        return hue_saturation(
            {"Color": c, "Hue": h, "Saturation": s, "Value": v, "Fac": fa}, {}, None
        )["Color"]

    assert torch.autograd.gradcheck(f, (color, hue, sat, val, fac), eps=1e-6, atol=1e-5)

    # The Value gradient must be alive (nonzero) in the negative-Value region.
    out = f(color, hue, sat, val, fac)
    out.sum().backward()
    assert val.grad is not None
    assert torch.abs(val.grad).sum() > 1e-6


def test_grad_flows_to_all_inputs():
    color = torch.tensor([0.3, 0.55, 0.8], dtype=torch.float64, requires_grad=True)
    hue = torch.tensor([0.4], dtype=torch.float64, requires_grad=True)
    sat = torch.tensor([0.7], dtype=torch.float64, requires_grad=True)
    val = torch.tensor([0.85], dtype=torch.float64, requires_grad=True)
    fac = torch.tensor([0.6], dtype=torch.float64, requires_grad=True)
    out = hue_saturation(
        {"Color": color, "Hue": hue, "Saturation": sat, "Value": val, "Fac": fac},
        {},
        None,
    )["Color"]
    out.sum().backward()
    for t in (color, hue, sat, val, fac):
        assert t.grad is not None
        assert torch.isfinite(t.grad).all()


# ----------------------------------------------------------------------------
# bpy-marked EEVEE alignment test (not run in the non-bpy suite).
# ----------------------------------------------------------------------------


def _hue_saturation_material(hue, sat, val, fac):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        hs = nt.nodes.new("ShaderNodeHueSaturation")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        # Vary the input Color spatially via the Generated coordinate field.
        nt.links.new(tc.outputs["Generated"], hs.inputs["Color"])
        hs.inputs["Hue"].default_value = hue
        hs.inputs["Saturation"].default_value = sat
        hs.inputs["Value"].default_value = val
        hs.inputs["Fac"].default_value = fac
        nt.links.new(hs.outputs["Color"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


def _assert_aligned(mat, tol=3e-3):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA-blended border pixels (render artifact, not node error)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff < tol, (
        f"interior max diff {max_diff}; ours[c]={ours[RES // 2, RES // 2]} "
        f"ref[c]={ref[RES // 2, RES // 2]}"
    )


@pytest.mark.bpy
def test_hue_saturation_alignment():
    from diff_bpy.oracle import make_material

    mat = make_material(
        _hue_saturation_material(hue=0.7, sat=1.3, val=0.8, fac=0.9)
    )
    _assert_aligned(mat)


def _negative_lobe_material(nt):
    # Generated - 0.75 feeds per-pixel negative lobes into the node (z = -0.25
    # everywhere, x/y in [-0.75, 0.25]; cmax < 0 over the lower-left region so
    # EEVEE's unclamped negative gray path is exercised), then a +1 offset
    # keeps the emission positive so film handling cannot mask the result.
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sub = nt.nodes.new("ShaderNodeVectorMath")
    sub.operation = "SUBTRACT"
    sub.inputs[1].default_value = (0.75, 0.75, 0.75)
    hs = nt.nodes.new("ShaderNodeHueSaturation")
    hs.inputs["Hue"].default_value = 0.7
    hs.inputs["Saturation"].default_value = 1.3
    hs.inputs["Value"].default_value = 0.8
    hs.inputs["Fac"].default_value = 0.9
    add = nt.nodes.new("ShaderNodeVectorMath")
    add.operation = "ADD"
    add.inputs[1].default_value = (1.0, 1.0, 1.0)
    emit = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(tc.outputs["Generated"], sub.inputs[0])
    nt.links.new(sub.outputs["Vector"], hs.inputs["Color"])
    nt.links.new(hs.outputs["Color"], add.inputs[0])
    nt.links.new(add.outputs["Vector"], emit.inputs["Color"])
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])


def _negative_value_mix_material(nt):
    # col (0.4,0.6,0.8), Value=-1, Fac=0.5: EEVEE mixes col with the unclamped
    # (-col) -> exact black. A pre-mix clamp would render (0.2,0.3,0.4).
    hs = nt.nodes.new("ShaderNodeHueSaturation")
    hs.inputs["Color"].default_value = (0.4, 0.6, 0.8, 1.0)
    hs.inputs["Value"].default_value = -1.0
    hs.inputs["Fac"].default_value = 0.5
    emit = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(hs.outputs["Color"], emit.inputs["Color"])
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])


@pytest.mark.bpy
def test_hue_saturation_negative_lobe_alignment():
    # Finding #39 repro: negative input colors must pass through unclamped.
    # Before the fix this material measured mean-abs 0.0759 / max 0.180 vs
    # EEVEE; after, max < 1e-3.
    from diff_bpy.oracle import make_material

    _assert_aligned(make_material(_negative_lobe_material))


@pytest.mark.bpy
def test_hue_saturation_negative_value_mix_alignment():
    # Finding #39 repro: no clamp between hsv_to_rgb and the Fac mix. Before
    # the fix this material measured mean-abs 0.300 vs EEVEE's exact black.
    from diff_bpy.oracle import make_material

    _assert_aligned(make_material(_negative_value_mix_material))
