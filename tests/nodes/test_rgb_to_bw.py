"""Tests for the ShaderNodeRGBToBW forward.

Covers (a) pure-torch known-value asserts, (b) an autograd ``gradcheck`` on the
differentiable color input, and (c) a bpy alignment test against EEVEE modeled
on ``tests/test_alignment.py`` (marked ``bpy``; not run in the non-bpy suite).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from diff_bpy.schema import load_specs
from diff_bpy.nodes.registry import _REGISTRY
from diff_bpy.nodes.rgb_to_bw import rgb_to_bw

# Rec.709 luma weights (R, G, B); these sum to 1.0.
_LUMA = (0.2126, 0.7152, 0.0722)


def _expected(r, g, b):
    return _LUMA[0] * r + _LUMA[1] * g + _LUMA[2] * b


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value asserts
# --------------------------------------------------------------------------- #
def test_schema_identifiers():
    """The node exposes exactly the expected socket identifiers and no props."""
    spec = load_specs()["ShaderNodeRGBToBW"]
    assert [i.identifier for i in spec.inputs] == ["Color"]
    assert [o.identifier for o in spec.outputs] == ["Val"]
    assert spec.props == ()


def test_registered():
    """The forward is registered under its bl_idname in the node registry."""
    assert _REGISTRY.get("ShaderNodeRGBToBW") is rgb_to_bw


def test_pure_white():
    """White maps to 1.0 since the luma weights sum to one."""
    out = rgb_to_bw({"Color": torch.tensor([1.0, 1.0, 1.0])}, {}, None)["Val"]
    assert out.shape == (1,)
    assert torch.allclose(out, torch.tensor([1.0]), atol=1e-6)


def test_pure_black():
    out = rgb_to_bw({"Color": torch.zeros(3)}, {}, None)["Val"]
    assert out.shape == (1,)
    assert torch.allclose(out, torch.tensor([0.0]), atol=1e-6)


def test_primaries():
    """Each pure primary returns exactly its luma weight."""
    r = rgb_to_bw({"Color": torch.tensor([1.0, 0.0, 0.0])}, {}, None)["Val"]
    g = rgb_to_bw({"Color": torch.tensor([0.0, 1.0, 0.0])}, {}, None)["Val"]
    b = rgb_to_bw({"Color": torch.tensor([0.0, 0.0, 1.0])}, {}, None)["Val"]
    assert torch.allclose(r, torch.tensor([_LUMA[0]]), atol=1e-6)
    assert torch.allclose(g, torch.tensor([_LUMA[1]]), atol=1e-6)
    assert torch.allclose(b, torch.tensor([_LUMA[2]]), atol=1e-6)


def test_arbitrary_value():
    color = torch.tensor([0.2, 0.5, 0.9])
    out = rgb_to_bw({"Color": color}, {}, None)["Val"]
    assert torch.allclose(out, torch.tensor([_expected(0.2, 0.5, 0.9)]), atol=1e-6)


def test_spatial_shape_and_channel_convention():
    """A (H, W, 3) color collapses to (H, W, 1)."""
    h, w = 4, 5
    color = torch.rand(h, w, 3)
    out = rgb_to_bw({"Color": color}, {}, None)["Val"]
    assert out.shape == (h, w, 1)
    exp = (
        _LUMA[0] * color[..., 0]
        + _LUMA[1] * color[..., 1]
        + _LUMA[2] * color[..., 2]
    ).unsqueeze(-1)
    assert torch.allclose(out, exp, atol=1e-6)


def test_batched_shape():
    """An extra leading batch dim is preserved: (N, 3) -> (N, 1)."""
    color = torch.rand(8, 3)
    out = rgb_to_bw({"Color": color}, {}, None)["Val"]
    assert out.shape == (8, 1)


def test_default_color_when_absent():
    """With no Color input the node falls back to mid-grey (0.5)."""
    out = rgb_to_bw({}, {}, None)["Val"]
    assert out.shape == (1,)
    assert torch.allclose(out, torch.tensor([0.5]), atol=1e-6)


def test_dtype_and_device_preserved():
    """Output dtype matches the input (the weights adopt the input dtype)."""
    color = torch.rand(2, 3, dtype=torch.float64)
    out = rgb_to_bw({"Color": color}, {}, None)["Val"]
    assert out.dtype == torch.float64
    assert out.shape == (2, 1)


# --------------------------------------------------------------------------- #
# (b) autograd gradcheck (float64, CPU)
# --------------------------------------------------------------------------- #
def test_gradcheck():
    color = torch.rand(3, 7, 3, dtype=torch.float64, requires_grad=True)

    def fn(c):
        return rgb_to_bw({"Color": c}, {}, None)["Val"]

    assert torch.autograd.gradcheck(fn, (color,), eps=1e-6, atol=1e-6)


def test_gradient_values():
    """The analytic gradient of Val w.r.t. each channel equals its luma weight."""
    color = torch.tensor([0.3, 0.6, 0.1], requires_grad=True)
    rgb_to_bw({"Color": color}, {}, None)["Val"].sum().backward()
    assert torch.allclose(color.grad, torch.tensor(list(_LUMA)), atol=1e-6)


# --------------------------------------------------------------------------- #
# (c) bpy alignment test -- not run here (central run handles @pytest.mark.bpy)
# --------------------------------------------------------------------------- #
RES = 32
_LUMA_T = torch.tensor(_LUMA)


def _rgb_to_bw_material():
    """Build a material: TexCoord.Generated -> RGBToBW -> Emission -> Output.

    Driving the Color input from the 'Generated' coordinate makes the grayscale
    output vary spatially across the preview so the comparison is non-trivial.
    """

    def build(nt):
        tex = nt.nodes.new("ShaderNodeTexCoord")
        bw = nt.nodes.new("ShaderNodeRGBToBW")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tex.outputs["Generated"], bw.inputs["Color"])
        # Val is a scalar; Blender broadcasts it to the (RGB) Emission color.
        nt.links.new(bw.outputs["Val"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
def test_rgb_to_bw_alignment():
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.scene import CanonicalScene

    cfg = CanonicalScene(resolution=RES)
    mat = make_material(_rgb_to_bw_material())
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, cfg)

    assert ref.shape == ours.shape == (RES, RES, 3)
    # Crop a 2px border (boundary pixels are AA-blended with the background).
    m = 2
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    assert np.allclose(o, r, atol=3e-3), float(np.abs(o - r).max())
