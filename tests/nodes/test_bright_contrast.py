"""Tests for ShaderNodeBrightContrast.

Covers (a) pure-torch known-value asserts, (b) autograd gradcheck on the affine
remap, and (c) a bpy-marked EEVEE alignment test (not run here).
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.bright_contrast import bright_contrast
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


def _run(color, bright, contrast):
    return bright_contrast(
        {"Color": color, "Bright": bright, "Contrast": contrast}, {}, None
    )["Color"]


def test_identity_when_zero_params():
    # Bright=0, Contrast=0 -> a=1, b=0 -> out == color.
    color = torch.tensor([0.1, 0.5, 0.9])
    out = _run(color, torch.zeros(1), torch.zeros(1))
    assert torch.allclose(out, color, atol=1e-6)
    assert out.shape == (3,)


def test_brightness_offset():
    # Bright shifts every channel by +Bright; Contrast=0 keeps gain at 1.
    color = torch.tensor([0.2, 0.4, 0.6])
    out = _run(color, torch.full((1,), 0.25), torch.zeros(1))
    assert torch.allclose(out, color + 0.25, atol=1e-6)


def test_contrast_gain_and_bias():
    # a = 1 + Contrast; b = Bright - Contrast*0.5.
    color = torch.tensor([0.2, 0.5, 0.8])
    bright = torch.full((1,), 0.1)
    contrast = torch.full((1,), 0.5)
    a = 1.0 + 0.5
    b = 0.1 - 0.5 * 0.5
    expected = a * color + b
    out = _run(color, bright, contrast)
    assert torch.allclose(out, expected, atol=1e-6)


def test_clamp_at_zero():
    # Strong negative brightness drives the affine result below zero -> clamped.
    color = torch.tensor([0.2, 0.5, 0.8])
    out = _run(color, torch.full((1,), -2.0), torch.zeros(1))
    assert torch.all(out >= 0.0)
    assert torch.allclose(out, torch.zeros(3), atol=1e-6)


def test_negative_contrast_reduces_gain():
    # Contrast=-1 -> a=0, so out depends only on the bias b = Bright + 0.5.
    color = torch.tensor([0.0, 0.5, 1.0])
    out = _run(color, torch.zeros(1), torch.full((1,), -1.0))
    expected = torch.full((3,), 0.5)  # 0*color + (0 - (-1)*0.5)
    assert torch.allclose(out, expected, atol=1e-6)


def test_spatial_field_broadcasting():
    # (H, W, 3) color with scalar (1,) bright/contrast broadcasts cleanly.
    color = torch.rand(4, 5, 3)
    out = _run(color, torch.full((1,), 0.1), torch.full((1,), 0.2))
    a = 1.0 + 0.2
    b = 0.1 - 0.2 * 0.5
    assert torch.allclose(out, (a * color + b).clamp(min=0.0), atol=1e-6)
    assert out.shape == (4, 5, 3)


def test_per_pixel_scalar_fields():
    # (H, W, 1) bright/contrast fields broadcast over (H, W, 3) color.
    color = torch.rand(3, 3, 3)
    bright = torch.rand(3, 3, 1)
    contrast = torch.rand(3, 3, 1)
    out = _run(color, bright, contrast)
    a = 1.0 + contrast
    b = bright - contrast * 0.5
    assert torch.allclose(out, (a * color + b).clamp(min=0.0), atol=1e-6)
    assert out.shape == (3, 3, 3)


def test_gradcheck_affine_region():
    # Keep the affine output strictly positive so the clamp kink is not hit;
    # gradients then flow through the plain affine remap.
    color = 0.5 + 0.3 * torch.rand(6, 3, dtype=torch.float64, requires_grad=True)
    bright = torch.full((1,), 0.2, dtype=torch.float64, requires_grad=True)
    contrast = torch.full((1,), 0.1, dtype=torch.float64, requires_grad=True)

    def f(c, br, ct):
        return bright_contrast({"Color": c, "Bright": br, "Contrast": ct}, {}, None)["Color"]

    assert torch.autograd.gradcheck(f, (color, bright, contrast), eps=1e-6, atol=1e-4)


# ----------------------------------------------------------------------------
# bpy-marked EEVEE alignment test (not run in the non-bpy suite).
# ----------------------------------------------------------------------------


def _bright_contrast_material(bright, contrast):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        bc = nt.nodes.new("ShaderNodeBrightContrast")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        # Vary Color spatially via the Generated coordinate field.
        nt.links.new(tc.outputs["Generated"], bc.inputs["Color"])
        bc.inputs["Bright"].default_value = bright
        bc.inputs["Contrast"].default_value = contrast
        nt.links.new(bc.outputs["Color"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
def test_bright_contrast_alignment():
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_bright_contrast_material(bright=0.15, contrast=0.4))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA-blended border pixels (render artifact, not node error)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 3e-3, (
        f"interior max diff {max_diff}; ours[c]={ours[RES // 2, RES // 2]} "
        f"ref[c]={ref[RES // 2, RES // 2]}"
    )
