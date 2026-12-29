"""Gaussian supersampling: unit correctness + an EEVEE AA-alignment test.

The default oracle/forward point-sample (filter_size=0, box). This module covers
the optional render-realism mode: render the forward at k*res and Gaussian-
downsample to match a *default* EEVEE render (filter_size=1.5).
"""

import math

import numpy as np
import pytest
import torch

from diff_bpy.render import aa_sigma, gaussian_downsample

RES = 64


def test_gaussian_downsample_shape_and_constant_preserving():
    k = 3
    hi = torch.full((k * RES, k * RES, 3), 0.37)
    out = gaussian_downsample(hi, k, filter_size=1.5)
    assert out.shape == (RES, RES, 3)
    # A flat image is unchanged by any normalized filter.
    assert torch.allclose(out, torch.full((RES, RES, 3), 0.37), atol=1e-6)


def test_gaussian_downsample_k1_identity():
    img = torch.rand(RES, RES, 3)
    assert torch.equal(gaussian_downsample(img, 1, filter_size=1.5), img)


def test_gaussian_downsample_rejects_even_k():
    with pytest.raises(ValueError):
        gaussian_downsample(torch.zeros(8, 8, 3), 2, filter_size=1.5)


def test_aa_sigma_matches_eevee_formula():
    # eevee_film_shared.hh: weight = exp(-0.5 (d/(0.284*filter_size))^2)
    assert aa_sigma(1.5) == pytest.approx(0.284 * 1.5)


def test_gaussian_downsample_filter_size_zero_is_center_subsample():
    # filter_size = 0 is Blender's documented "no filtering" value (EEVEE's
    # jitter-free box path: every sample at the pixel centre). The Gaussian
    # degenerates to a unit centre tap, so the downsample must pick the centre
    # sub-sample of each k x k block. Regression: this used to return an
    # all-NaN image (0/0 at the centre tap, normalized by a NaN sum).
    k = 3
    hi = torch.rand(k * 8, k * 8, 3)
    out = gaussian_downsample(hi, k, filter_size=0.0)
    assert torch.isfinite(out).all()
    assert out.shape == (8, 8, 3)
    assert torch.equal(out, hi[k // 2::k, k // 2::k])


def test_gaussian_downsample_filter_size_zero_is_differentiable():
    k = 3
    hi = torch.rand(k * 4, k * 4, 2, dtype=torch.float64, requires_grad=True)
    out = gaussian_downsample(hi, k, filter_size=0.0)
    out.sum().backward()
    assert hi.grad is not None and torch.isfinite(hi.grad).all()
    assert torch.autograd.gradcheck(
        lambda x: gaussian_downsample(x, k, 0.0), (hi.detach().requires_grad_(True),))


def test_gaussian_downsample_is_differentiable():
    k = 3
    hi = (torch.rand(k * 8, k * 8, 3, dtype=torch.float64)).requires_grad_(True)
    out = gaussian_downsample(hi, k, filter_size=1.5)
    out.sum().backward()
    assert hi.grad is not None and torch.isfinite(hi.grad).all()
    # Fixed linear filter -> gradcheck passes exactly.
    assert torch.autograd.gradcheck(
        lambda x: gaussian_downsample(x, k, 1.5), (hi.detach().requires_grad_(True),))


# ---------------------------------------------------------------------------
# render_full_shading's opt-in ``supersample`` knob (pure torch): default stays
# bit-identical; >1 is exactly the manual render-hi-then-downsample recipe.
# ---------------------------------------------------------------------------


def _shaded_closure(res):
    """A tiny Principled closure on a ``res`` x ``res`` context. The point light
    makes the radiance spatially varying (falloff + highlight), so the
    downsample in the supersample tests is non-trivial."""
    from diff_bpy.engine import execute
    from diff_bpy.ir import GraphIR, InputBinding, NodeInstance
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.params import ParamStore

    ctx = make_plane_context(res=res)
    nodes = {
        "bsdf": NodeInstance("bsdf", "ShaderNodeBsdfPrincipled", {
            "Base Color": InputBinding.from_const([0.8, 0.2, 0.2, 1.0]),
            "Metallic": InputBinding.from_const(0.0),
            "Roughness": InputBinding.from_const(0.5),
        }),
        "out": NodeInstance("out", "ShaderNodeOutputMaterial", {
            "Surface": InputBinding.from_link(("bsdf", "BSDF")),
        }),
    }
    ir = GraphIR(nodes=nodes, output=("bsdf", "BSDF"))
    return execute(ir, ParamStore(), ctx), ctx


def test_render_full_shading_supersample_1_is_bit_identical():
    from diff_bpy.render import render_full_shading

    closure, ctx = _shaded_closure(8)
    base = render_full_shading(closure, ctx)
    assert torch.equal(render_full_shading(closure, ctx, supersample=1), base)


def test_render_full_shading_supersample_equals_manual_downsample():
    from diff_bpy.render import render_full_shading

    k, res = 3, 8
    closure, ctx_hi = _shaded_closure(k * res)
    fused = render_full_shading(closure, ctx_hi, supersample=k)
    manual = gaussian_downsample(render_full_shading(closure, ctx_hi), k, 1.5)
    assert fused.shape == (res, res, 3)
    assert torch.equal(fused, manual)


def test_render_full_shading_rejects_even_supersample():
    from diff_bpy.render import render_full_shading

    closure, ctx = _shaded_closure(8)
    with pytest.raises(ValueError):
        render_full_shading(closure, ctx, supersample=2)


# ---------------------------------------------------------------------------
# bpy: the AA mode aligns the forward to a default (filter_size=1.5) EEVEE render
# on a sharp-edged texture, where point sampling cannot.
# ---------------------------------------------------------------------------


@pytest.mark.bpy
def test_supersample_aligns_to_antialiased_eevee():
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        chk = nt.nodes.new("ShaderNodeTexChecker")
        chk.inputs["Scale"].default_value = 6.0
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], chk.inputs["Vector"])
        nt.links.new(chk.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)

    # Default EEVEE render WITH spatial AA (filter_size=1.5).
    ref_aa = render_material(mat, CanonicalScene(resolution=RES, filter_size=1.5))

    # Point-sampled forward (1 sample/pixel) cannot match the AA-blurred edges.
    pt = render_value_preview(
        execute(ir, store, make_plane_context(res=RES)),
        make_plane_context(res=RES)).detach().cpu().numpy()

    # Gaussian supersample: render at 3*res, downsample with EEVEE's kernel.
    k = 3
    ctx_hi = make_plane_context(res=k * RES)
    hi = render_value_preview(execute(ir, store, ctx_hi), ctx_hi)
    aa = gaussian_downsample(hi, k, filter_size=1.5).detach().cpu().numpy()

    m = 2  # crop the plane-edge border
    pt_err = float(np.abs(pt[m:-m, m:-m] - ref_aa[m:-m, m:-m]).max())
    aa_err = float(np.abs(aa[m:-m, m:-m] - ref_aa[m:-m, m:-m]).max())

    assert pt_err > 0.15, f"point error unexpectedly small ({pt_err})"
    assert aa_err < 0.06, f"AA error {aa_err} (point was {pt_err})"
    assert aa_err < pt_err / 4, f"AA ({aa_err}) should be >>4x better than point ({pt_err})"


@pytest.mark.bpy
def test_downsample_filter_size_zero_matches_point_sampled_eevee():
    """filter_size=0 downsample == point-sampled forward == EEVEE's box path.

    EEVEE at filter_size=0 takes the jitter-free box filter (every sample at
    the pixel centre; see oracle/bpy_render.py), so the degenerate downsample
    must agree with both the 1-sample-per-pixel forward and the oracle.
    """
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        chk = nt.nodes.new("ShaderNodeTexChecker")
        chk.inputs["Scale"].default_value = 6.0
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], chk.inputs["Vector"])
        nt.links.new(chk.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)

    # EEVEE render WITHOUT filtering (filter_size=0 -> box path, no jitter).
    ref = render_material(mat, CanonicalScene(resolution=RES))  # filter_size=0.0

    pt = render_value_preview(
        execute(ir, store, make_plane_context(res=RES)),
        make_plane_context(res=RES)).detach().cpu().numpy()

    k = 3
    ctx_hi = make_plane_context(res=k * RES)
    hi = render_value_preview(execute(ir, store, ctx_hi), ctx_hi)
    box = gaussian_downsample(hi, k, filter_size=0.0).detach().cpu().numpy()

    # Odd k: the centre sub-sample lands exactly on each pixel centre, so the
    # degenerate downsample reproduces the point-sampled forward.
    assert np.isfinite(box).all()
    assert np.allclose(box, pt, atol=1e-5), float(np.abs(box - pt).max())

    m = 2  # crop the plane-edge border
    box_err = float(np.abs(box[m:-m, m:-m] - ref[m:-m, m:-m]).max())
    # Measured 1.95e-4 (EXR quantization); 1e-3 leaves 5x headroom.
    assert box_err <= 1e-3, f"filter_size=0 downsample vs box-EEVEE: {box_err}"
