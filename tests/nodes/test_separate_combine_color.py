"""Tests for ShaderNodeSeparateColor / ShaderNodeCombineColor.

Covers:
  (a) pure-torch known-value assertions for RGB/HSV/HSL in both directions;
  (b) torch.autograd.gradcheck on the differentiable color-space helpers and on
      the registered node forwards (float64 CPU tensors);
  (c) a @pytest.mark.bpy alignment test against the Blender oracle.
"""
from __future__ import annotations

import colorsys

import numpy as np
import pytest
import torch

from diff_bpy.nodes.separate_combine_color import (
    rgb_to_hsv,
    hsv_to_rgb,
    rgb_to_hsl,
    hsl_to_rgb,
    separate_color,
    combine_color,
)


# --------------------------------------------------------------------------
# (a) pure-torch known-value assertions
# --------------------------------------------------------------------------
def _c(*xs):
    """Build a (1,3) float64 color row."""
    return torch.tensor([list(xs)], dtype=torch.float64)


def _s(x):
    """Build a (1,1) float64 scalar."""
    return torch.tensor([[x]], dtype=torch.float64)


def test_separate_rgb_known_values():
    color = _c(0.1, 0.2, 0.3)
    out = separate_color({"Color": color}, {"mode": "RGB"}, None)
    assert set(out) == {"Red", "Green", "Blue"}
    # Channel convention: each output is (...,1).
    assert out["Red"].shape == (1, 1)
    assert out["Green"].shape == (1, 1)
    assert out["Blue"].shape == (1, 1)
    assert torch.allclose(out["Red"], _s(0.1))
    assert torch.allclose(out["Green"], _s(0.2))
    assert torch.allclose(out["Blue"], _s(0.3))


def test_combine_rgb_known_values():
    out = combine_color(
        {"Red": _s(0.1), "Green": _s(0.2), "Blue": _s(0.3)},
        {"mode": "RGB"},
        None,
    )
    assert set(out) == {"Color"}
    assert out["Color"].shape == (1, 3)
    assert torch.allclose(out["Color"], _c(0.1, 0.2, 0.3))


def test_combine_rgb_missing_channels_default_zero():
    # Unconnected channels default to 0 (Blender socket default).
    out = combine_color({"Green": _s(0.5)}, {"mode": "RGB"}, None)
    assert torch.allclose(out["Color"], _c(0.0, 0.5, 0.0))


def test_separate_hsv_matches_colorsys():
    rgb = (0.2, 0.6, 0.4)
    out = separate_color({"Color": _c(*rgb)}, {"mode": "HSV"}, None)
    h, s, v = colorsys.rgb_to_hsv(*rgb)
    assert torch.allclose(out["Red"], _s(h), atol=1e-12)
    assert torch.allclose(out["Green"], _s(s), atol=1e-12)
    assert torch.allclose(out["Blue"], _s(v), atol=1e-12)


def test_combine_hsv_matches_colorsys():
    hsv = (0.3, 0.7, 0.8)
    out = combine_color(
        {"Red": _s(hsv[0]), "Green": _s(hsv[1]), "Blue": _s(hsv[2])},
        {"mode": "HSV"},
        None,
    )
    r, g, b = colorsys.hsv_to_rgb(*hsv)
    assert torch.allclose(out["Color"], _c(r, g, b), atol=1e-12)


def test_separate_hsl_matches_colorsys():
    rgb = (0.2, 0.6, 0.4)
    out = separate_color({"Color": _c(*rgb)}, {"mode": "HSL"}, None)
    # colorsys uses HLS ordering: (h, l, s).
    h, l, s = colorsys.rgb_to_hls(*rgb)
    assert torch.allclose(out["Red"], _s(h), atol=1e-12)
    assert torch.allclose(out["Green"], _s(s), atol=1e-12)
    assert torch.allclose(out["Blue"], _s(l), atol=1e-12)


def test_combine_hsl_matches_colorsys():
    hsl = (0.3, 0.7, 0.4)  # h, s, l
    out = combine_color(
        {"Red": _s(hsl[0]), "Green": _s(hsl[1]), "Blue": _s(hsl[2])},
        {"mode": "HSL"},
        None,
    )
    r, g, b = colorsys.hls_to_rgb(hsl[0], hsl[2], hsl[1])  # h, l, s
    assert torch.allclose(out["Color"], _c(r, g, b), atol=1e-12)


@pytest.mark.parametrize("mode", ["RGB", "HSV", "HSL"])
def test_separate_combine_round_trip(mode):
    # Separate then Combine in the same mode reconstructs the color.
    color = _c(0.13, 0.57, 0.42)
    sep = separate_color({"Color": color}, {"mode": mode}, None)
    comb = combine_color(
        {"Red": sep["Red"], "Green": sep["Green"], "Blue": sep["Blue"]},
        {"mode": mode},
        None,
    )
    assert torch.allclose(comb["Color"], color, atol=1e-10)


@pytest.mark.parametrize("mode", ["RGB", "HSV", "HSL"])
def test_separate_preserves_spatial_dims(mode):
    # A spatial (H,W,3) color separates into (H,W,1) scalars.
    color = torch.rand(4, 5, 3, dtype=torch.float64)
    out = separate_color({"Color": color}, {"mode": mode}, None)
    for k in ("Red", "Green", "Blue"):
        assert out[k].shape == (4, 5, 1)
    comb = combine_color(out, {"mode": mode}, None)
    assert comb["Color"].shape == (4, 5, 3)
    assert torch.allclose(comb["Color"], color, atol=1e-10)


def test_combine_mixed_scalar_and_spatial_channels():
    # A constant channel arrives as a (1,) scalar while a linked channel is a
    # spatial (H,W,1) tensor. Combine must broadcast these shapes.
    red = torch.tensor([0.25], dtype=torch.float64)        # (1,) constant
    green = torch.rand(4, 5, 1, dtype=torch.float64)       # (H,W,1) spatial
    blue = torch.tensor([0.75], dtype=torch.float64)       # (1,) constant
    out = combine_color({"Red": red, "Green": green, "Blue": blue},
                        {"mode": "RGB"}, None)
    assert out["Color"].shape == (4, 5, 3)
    assert torch.allclose(out["Color"][..., 0], torch.full((4, 5), 0.25, dtype=torch.float64))
    assert torch.allclose(out["Color"][..., 1], green[..., 0])
    assert torch.allclose(out["Color"][..., 2], torch.full((4, 5), 0.75, dtype=torch.float64))


def test_hsv_achromatic_hue_zero():
    # Grey has zero chroma -> hue and saturation are 0, value = the grey level.
    out = separate_color({"Color": _c(0.4, 0.4, 0.4)}, {"mode": "HSV"}, None)
    assert torch.allclose(out["Red"], _s(0.0))
    assert torch.allclose(out["Green"], _s(0.0))
    assert torch.allclose(out["Blue"], _s(0.4))


def test_hsl_achromatic_hue_zero():
    out = separate_color({"Color": _c(0.4, 0.4, 0.4)}, {"mode": "HSL"}, None)
    assert torch.allclose(out["Red"], _s(0.0))
    assert torch.allclose(out["Green"], _s(0.0))
    assert torch.allclose(out["Blue"], _s(0.4))


def test_separate_hsl_hdr_lightness_clamped():
    # Blender clamps HSL lightness: l = min(1, (cmax+cmin)/2) (BLI math_color,
    # EEVEE gpu_shader_common_color_utils.glsl). HDR grey (2,2,2) -> (0,0,1).
    out = separate_color({"Color": _c(2.0, 2.0, 2.0)}, {"mode": "HSL"}, None)
    assert torch.allclose(out["Red"], _s(0.0))
    assert torch.allclose(out["Green"], _s(0.0))
    assert torch.allclose(out["Blue"], _s(1.0))
    # Chromatic HDR (1.5,1.8,2.0): only L is clamped; H and S keep Blender's
    # unclamped cmax/cmin formulas (d=0.5, cmax=b): h = ((r-g)/d + 4)/6 = 3.4/6,
    # s = d/(2 - cmax - cmin) = 0.5/-1.5 = -1/3 (negative for HDR, as Blender).
    hsl = rgb_to_hsl(_c(1.5, 1.8, 2.0))
    assert torch.allclose(hsl, _c(3.4 / 6.0, -1.0 / 3.0, 1.0), atol=1e-12)


def test_hsl_hdr_round_trip_matches_blender():
    # Round-trip consequence of the clamp (verified against the EEVEE oracle):
    # HDR colors with cmax+cmin > 2 collapse — achromatic HDR becomes white
    # (l=1 -> chroma 0) — while HDR colors below the clamp threshold still
    # round-trip exactly.
    white = hsl_to_rgb(rgb_to_hsl(_c(2.0, 2.0, 2.0)))
    assert torch.allclose(white, _c(1.0, 1.0, 1.0), atol=1e-12)
    below = _c(1.6, 1.6, 0.0)  # cmax+cmin = 1.6 < 2 -> unclamped, exact
    assert torch.allclose(hsl_to_rgb(rgb_to_hsl(below)), below, atol=1e-10)


def test_hsv_to_rgb_primary_red():
    # h=0, s=1, v=1 -> pure red.
    out = combine_color(
        {"Red": _s(0.0), "Green": _s(1.0), "Blue": _s(1.0)},
        {"mode": "HSV"},
        None,
    )
    assert torch.allclose(out["Color"], _c(1.0, 0.0, 0.0), atol=1e-12)


def test_default_mode_is_rgb():
    # Missing 'mode' prop defaults to RGB pass-through.
    color = _c(0.11, 0.22, 0.33)
    out = separate_color({"Color": color}, {}, None)
    assert torch.allclose(out["Red"], _s(0.11))
    comb = combine_color(
        {"Red": _s(0.11), "Green": _s(0.22), "Blue": _s(0.33)}, {}, None
    )
    assert torch.allclose(comb["Color"], color)


def test_registry_lookup():
    # Both forwards register under their bl_idname. The registry auto-imports
    # the whole nodes package (pkgutil discovery) on first lookup, so no manual
    # import is required here.
    from diff_bpy.nodes.registry import get

    assert get("ShaderNodeSeparateColor") is separate_color
    assert get("ShaderNodeCombineColor") is combine_color


# --------------------------------------------------------------------------
# (b) gradcheck on the differentiable path (float64 CPU)
# --------------------------------------------------------------------------
def test_gradcheck_rgb_to_hsv():
    # Generic asymmetric in-gamut color: no channel ties, nonzero chroma.
    x = torch.tensor([[0.2, 0.55, 0.8]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(rgb_to_hsv, (x,), eps=1e-6, atol=1e-6)


def test_gradcheck_hsv_to_rgb():
    # h avoids sector kinks (h*6 not near an integer); s, v interior.
    x = torch.tensor([[0.123, 0.6, 0.7]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(hsv_to_rgb, (x,), eps=1e-6, atol=1e-6)


def test_gradcheck_rgb_to_hsl():
    # Pick a point off the HSL saturation-branch boundary (l != 0.5, i.e.
    # cmax + cmin != 1) and with distinct channels (no max/min ties), so the
    # conversion is differentiable here.  cmax+cmin = 0.9 -> l = 0.45.
    x = torch.tensor([[0.2, 0.5, 0.7]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(rgb_to_hsl, (x,), eps=1e-6, atol=1e-6)


def test_gradcheck_rgb_to_hsl_hdr_clamped():
    # HDR point strictly inside the lightness-clamp region (cmax+cmin = 3.5 > 2,
    # away from the clamp kink at 2): dL/dc is legitimately 0 there while H and
    # S keep nonzero gradients, so gradcheck also proves the graph stays
    # connected through the clamp.
    x = torch.tensor([[1.5, 1.8, 2.0]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(rgb_to_hsl, (x,), eps=1e-6, atol=1e-6)


def test_gradcheck_hsl_to_rgb():
    # l != 0.5 to avoid the saturation-branch boundary; h avoids kinks.
    x = torch.tensor([[0.123, 0.6, 0.4]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(hsl_to_rgb, (x,), eps=1e-6, atol=1e-6)


@pytest.mark.parametrize("mode", ["RGB", "HSV", "HSL"])
def test_gradcheck_separate_forward(mode):
    # Differentiable point for all modes: distinct channels (no max/min ties),
    # cmax + cmin != 1 (off the HSL saturation-branch kink), and h*6 not near an
    # integer (off the HSV/HSL hue sector kinks).
    color = torch.tensor(
        [[0.2, 0.5, 0.7]], dtype=torch.float64, requires_grad=True
    )

    def fn(c):
        out = separate_color({"Color": c}, {"mode": mode}, None)
        # Concatenate outputs so gradcheck sees a single tensor.
        return torch.cat((out["Red"], out["Green"], out["Blue"]), dim=-1)

    assert torch.autograd.gradcheck(fn, (color,), eps=1e-6, atol=1e-6)


@pytest.mark.parametrize("mode", ["RGB", "HSV", "HSL"])
def test_gradcheck_combine_forward(mode):
    r = torch.tensor([[0.123]], dtype=torch.float64, requires_grad=True)
    g = torch.tensor([[0.6]], dtype=torch.float64, requires_grad=True)
    b = torch.tensor([[0.4]], dtype=torch.float64, requires_grad=True)

    def fn(rr, gg, bb):
        return combine_color(
            {"Red": rr, "Green": gg, "Blue": bb}, {"mode": mode}, None
        )["Color"]

    assert torch.autograd.gradcheck(fn, (r, g, b), eps=1e-6, atol=1e-6)


# --------------------------------------------------------------------------
# (c) Blender alignment test (bpy required; not run here)
# --------------------------------------------------------------------------
def _build_emission_material(node_setup):
    """Create a material, run node_setup(nt), link result into Emission->Output."""
    import bpy

    mat = bpy.data.materials.new("test_mat")
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    socket = node_setup(nt)
    nt.links.new(socket, emit.inputs["Color"])
    return mat


def _render_and_compare(mat, atol=5e-3):
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    res = 32
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=res)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=res))
    crop = 2
    a = ref[crop:-crop, crop:-crop, :3]
    b = ours[crop:-crop, crop:-crop, :3]
    np.testing.assert_allclose(b, a, atol=atol)


@pytest.mark.bpy
@pytest.mark.parametrize("mode", ["RGB", "HSV", "HSL"])
def test_alignment_separate_combine_round_trip(mode):
    """Separate(mode) -> Combine(mode) should reproduce the input color.

    The color is driven spatially from the Generated texture coordinate so the
    test exercises a range of values across the swatch.
    """

    def setup(nt):
        texco = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.mode = mode
        comb = nt.nodes.new("ShaderNodeCombineColor")
        comb.mode = mode
        nt.links.new(texco.outputs["Generated"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Red"], comb.inputs["Red"])
        nt.links.new(sep.outputs["Green"], comb.inputs["Green"])
        nt.links.new(sep.outputs["Blue"], comb.inputs["Blue"])
        return comb.outputs["Color"]

    mat = _build_emission_material(setup)
    _render_and_compare(mat)


@pytest.mark.bpy
@pytest.mark.parametrize("mode", ["RGB", "HSV", "HSL"])
def test_alignment_combine_constant(mode):
    """Combine three constant channels and compare the resulting color."""

    def setup(nt):
        comb = nt.nodes.new("ShaderNodeCombineColor")
        comb.mode = mode
        vals = (0.2, 0.6, 0.8)
        for ident, v in zip(("Red", "Green", "Blue"), vals):
            comb.inputs[ident].default_value = v
        return comb.outputs["Color"]

    mat = _build_emission_material(setup)
    _render_and_compare(mat)


def _scaled_generated(nt, scale=3.0):
    """Generated texco scaled into HDR range: (3u, 3v, 0) across the plane."""
    texco = nt.nodes.new("ShaderNodeTexCoord")
    vm = nt.nodes.new("ShaderNodeVectorMath")
    vm.operation = "SCALE"
    vm.inputs["Scale"].default_value = scale
    nt.links.new(texco.outputs["Generated"], vm.inputs[0])
    return vm.outputs["Vector"]


@pytest.mark.bpy
def test_alignment_separate_hsl_hdr_lightness():
    """HDR color through Separate HSL: L must clamp at 1 exactly as EEVEE does.

    Generated*3 sweeps cmax+cmin across the clamp threshold 2, so part of the
    plane is clamped (L=1) and part is not — regression for finding #38.
    """

    def setup(nt):
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.mode = "HSL"
        nt.links.new(_scaled_generated(nt), sep.inputs["Color"])
        # L (Blue socket) -> emission color via implicit float->color.
        return sep.outputs["Blue"]

    mat = _build_emission_material(setup)
    _render_and_compare(mat)


@pytest.mark.bpy
def test_alignment_separate_combine_hsl_hdr_round_trip():
    """HDR Separate(HSL) -> Combine(HSL) reproduces EEVEE's clamp collapse.

    EEVEE keeps HDR colors below the clamp threshold intact but collapses the
    clamped region toward (1,1,1); the torch forward must do the same.
    """

    def setup(nt):
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.mode = "HSL"
        comb = nt.nodes.new("ShaderNodeCombineColor")
        comb.mode = "HSL"
        nt.links.new(_scaled_generated(nt), sep.inputs["Color"])
        for ident in ("Red", "Green", "Blue"):
            nt.links.new(sep.outputs[ident], comb.inputs[ident])
        return comb.outputs["Color"]

    mat = _build_emission_material(setup)
    _render_and_compare(mat)


@pytest.mark.bpy
def test_alignment_separate_hsv_value_channel():
    """Separate in HSV mode and feed the Value (Blue) channel as a grey color."""

    def setup(nt):
        texco = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.mode = "HSV"
        comb = nt.nodes.new("ShaderNodeCombineColor")
        comb.mode = "RGB"
        nt.links.new(texco.outputs["Generated"], sep.inputs["Color"])
        # Route V into all RGB channels -> grey proportional to brightness.
        nt.links.new(sep.outputs["Blue"], comb.inputs["Red"])
        nt.links.new(sep.outputs["Blue"], comb.inputs["Green"])
        nt.links.new(sep.outputs["Blue"], comb.inputs["Blue"])
        return comb.outputs["Color"]

    mat = _build_emission_material(setup)
    _render_and_compare(mat)
