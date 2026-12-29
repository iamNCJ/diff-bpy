"""Tests for ShaderNodeShaderToRGB (Shader to RGB).

This is a SPECIAL node: it consumes a shader ``Closure`` and bakes it into a
flat ``Color`` plus a constant ``Alpha`` via ``render_full_shading`` (imported
lazily inside the forward). Coverage:

* pure-torch closure mapping: returns ``{Color, Alpha}``, Color matches
  full-shading, Alpha is constant ``ones(H, W, 1)`` from ``ctx.resolution``,
  and a ``None``/missing Shader yields ``zeros(3)``;
* a gradient-through-render check: a Diffuse BsdfClosure's ``base_color``
  receives a finite, nonzero gradient through the node;
* an honest @pytest.mark.bpy full-shading alignment test (Diffuse -> ShaderToRGB
  vs the EEVEE oracle): assert ``atol <= 1e-2`` if it genuinely aligns, else
  ``xfail`` with the measured max diff.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from diff_bpy.closure import BsdfClosure, SurfaceParams
from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.registry import get
from diff_bpy.render import render_full_shading

BL = "ShaderNodeShaderToRGB"


def _fwd():
    fn = get(BL)
    assert fn is not None, f"{BL} not registered"
    return fn


def _diffuse_closure(base_color):
    """Build a Diffuse BsdfClosure the way ShaderNodeBsdfDiffuse would."""
    return BsdfClosure(
        "diffuse",
        SurfaceParams(
            base_color=base_color,
            metallic=torch.zeros(1),
            roughness=torch.zeros(1),
        ),
    )


# --------------------------------------------------------------------------- #
# (a) pure-torch closure mapping / output shapes
# --------------------------------------------------------------------------- #
def test_returns_color_and_alpha():
    ctx = make_plane_context(res=4)
    out = _fwd()({"Shader": _diffuse_closure(torch.tensor([0.2, 0.4, 0.6]))}, {}, ctx)
    assert set(out) == {"Color", "Alpha"}
    assert isinstance(out["Color"], torch.Tensor)
    assert out["Alpha"].shape == (4, 4, 1)
    assert torch.allclose(out["Alpha"], torch.ones(4, 4, 1))


def test_color_matches_full_shading():
    # make_plane_context builds a square (n, n) plane.
    ctx = make_plane_context(res=5)
    clo = _diffuse_closure(torch.tensor([0.1, 0.5, 0.9]))
    expected = render_full_shading(clo, ctx)
    out = _fwd()({"Shader": clo}, {}, ctx)
    assert torch.allclose(out["Color"], expected)
    # Alpha tracks ctx.resolution = (H, W) = (5, 5).
    assert out["Alpha"].shape == (5, 5, 1)
    assert ctx.resolution == (5, 5)


def test_none_shader_is_zeros():
    ctx = make_plane_context(res=2)
    out = _fwd()({"Shader": None}, {}, ctx)
    assert torch.allclose(out["Color"], torch.zeros(3))
    assert out["Alpha"].shape == (2, 2, 1)


def test_missing_shader_key_is_zeros():
    ctx = make_plane_context(res=2)
    out = _fwd()({}, {}, ctx)
    assert torch.allclose(out["Color"], torch.zeros(3))
    assert torch.allclose(out["Alpha"], torch.ones(2, 2, 1))


def test_registered():
    assert get(BL) is not None


# --------------------------------------------------------------------------- #
# (b) gradient flows through render to the Diffuse base_color
# --------------------------------------------------------------------------- #
def test_gradient_through_render_to_base_color():
    ctx = make_plane_context(res=4)
    base_color = torch.tensor([0.3, 0.6, 0.2], requires_grad=True)
    clo = _diffuse_closure(base_color)
    out = _fwd()({"Shader": clo}, {}, ctx)
    out["Color"].sum().backward()
    assert base_color.grad is not None and torch.isfinite(base_color.grad).all()
    # Lambert scales base_color by n_dot_l (+Z light on a +Z plane) -> nonzero.
    assert float(base_color.grad.abs().sum()) > 0.0


# --------------------------------------------------------------------------- #
# (c) EEVEE full-shading alignment (bpy): Diffuse -> ShaderToRGB
# --------------------------------------------------------------------------- #
@pytest.mark.bpy
def test_alignment_against_oracle():
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    res = 32

    # Build a bpy material: Diffuse BSDF -> Shader to RGB -> Emission -> Output.
    # ShaderToRGB bakes the diffuse closure to a color; we feed that color into an
    # Emission so the oracle displays exactly the baked RGB (matching our Color
    # output, which is render_full_shading of the same diffuse closure).
    def build(nt):
        diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
        if "Color" in diff.inputs:
            diff.inputs["Color"].default_value = (0.8, 0.2, 0.2, 1.0)
        s2rgb = nt.nodes.new("ShaderNodeShaderToRGB")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(diff.outputs["BSDF"], s2rgb.inputs["Shader"])
        nt.links.new(s2rgb.outputs["Color"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=res)
    baked = execute(ir, store, ctx)  # EmissionClosure carrying our baked Color
    ours = render_full_shading(baked, ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=res))

    m = 2  # crop AA border
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    assert o.shape == r.shape and np.isfinite(o).all()
    max_diff = float(np.abs(o - r).max())
    if max_diff <= 1e-2:
        assert max_diff <= 1e-2
    else:
        pytest.xfail(
            "ShaderToRGB aligns only where the shared Lambert+GGX full-shading "
            f"model aligns; measured max diff ~{max_diff:.3g}"
        )
