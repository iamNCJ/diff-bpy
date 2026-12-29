"""Tests for the Subsurface Scattering node (``ShaderNodeSubsurfaceScattering``).

Pure-torch tests assert the returned closure type, ``kind`` and ``SurfaceParams``
field values (the BSSRDF is approximated as a fully diffuse dielectric); a
gradient-through-render check verifies gradients reach the differentiable Color
input via ``render_full_shading``; and a ``bpy``-gated alignment test compares the
forward render against the EEVEE oracle. In Blender 5.0 EEVEE the subsurface
closure (``CLOSURE_BSSRDF_BURLEY_ID``) is evaluated for *direct* lighting with the
exact same Lambertian diffuse BRDF as ``CLOSURE_BSDF_DIFFUSE_ID``; the only extra
step is a screen-space diffusion convolution that just blurs the diffuse
irradiance by the radius. On the canonical uniform-albedo flat plane that blur is
a near-no-op (blurring an already near-uniform signal), so SSS == diffuse here and
the forward aligns to the oracle within a tight tolerance.
"""

from __future__ import annotations

import pytest
import torch

from diff_bpy import values
from diff_bpy.closure import BsdfClosure, SurfaceParams
from diff_bpy.nodes.registry import get as get_node
from diff_bpy.nodes._context import make_plane_context
from diff_bpy.render.eevee_forward import render_full_shading
from diff_bpy.scene import DEFAULT


def _color_input(rgb=(0.2, 0.4, 0.6)):
    return torch.tensor(rgb, dtype=torch.float32)


def test_returns_bsdf_closure_on_bssrdf_socket():
    node = get_node("ShaderNodeSubsurfaceScattering")
    color = _color_input()
    out = node({"Color": color}, {}, make_plane_context())
    assert "BSSRDF" in out
    assert "BSDF" not in out
    closure = out["BSSRDF"]
    assert isinstance(closure, BsdfClosure)
    assert closure.kind == "sss"
    params = closure.params
    assert torch.allclose(params.base_color, values.to_vec3(color))
    assert torch.allclose(params.roughness, torch.ones(1))   # diffuse approx
    assert torch.allclose(params.metallic, torch.zeros(1))   # dielectric


def test_color_default_is_grey():
    node = get_node("ShaderNodeSubsurfaceScattering")
    out = node({}, {}, make_plane_context())
    params = out["BSSRDF"].params
    assert torch.allclose(params.base_color, torch.full((3,), 0.8))


def test_normal_is_passed_through():
    node = get_node("ShaderNodeSubsurfaceScattering")
    normal = torch.tensor([0.0, 1.0, 0.0])
    out = node({"Color": _color_input(), "Normal": normal}, {}, make_plane_context())
    assert out["BSSRDF"].params.normal is normal


def test_no_normal_leaves_params_normal_none():
    node = get_node("ShaderNodeSubsurfaceScattering")
    out = node({"Color": _color_input()}, {}, make_plane_context())
    assert out["BSSRDF"].params.normal is None


def test_diffusion_profile_inputs_are_not_threaded():
    """Scale/Radius/IOR/Roughness/Anisotropy are dropped (not in shared BRDF)."""
    node = get_node("ShaderNodeSubsurfaceScattering")
    out = node(
        {
            "Color": _color_input(),
            "Scale": torch.tensor([2.0]),
            "Radius": torch.tensor([1.0, 0.2, 0.1]),
            "IOR": torch.tensor([1.4]),
            "Roughness": torch.tensor([0.5]),
            "Anisotropy": torch.tensor([0.3]),
        },
        {},
        make_plane_context(),
    )
    params = out["BSSRDF"].params
    # The closure stays a fully diffuse dielectric regardless of those inputs.
    assert torch.allclose(params.roughness, torch.ones(1))
    assert torch.allclose(params.metallic, torch.zeros(1))
    assert params.ior is None


def test_gradient_through_render_reaches_color():
    """Gradients must reach the Color input through ``render_full_shading``.

    The node wires Color straight into ``base_color``; we build the same closure
    and backprop the rendered image sum to the Color tensor, asserting a non-zero
    gradient flows through the full-shading BRDF without breaking autograd.
    """
    node = get_node("ShaderNodeSubsurfaceScattering")
    ctx = make_plane_context()

    # (1) The node wires Color directly to base_color.
    probe = torch.tensor([0.3, 0.5, 0.7])
    assert torch.allclose(
        node({"Color": probe}, {}, ctx)["BSSRDF"].params.base_color,
        values.to_vec3(probe),
    )

    # (2) Backprop the rendered closure w.r.t. the Color tensor.
    color = torch.tensor([0.3, 0.5, 0.7], requires_grad=True)
    params = SurfaceParams(
        base_color=values.to_vec3(color),
        metallic=torch.zeros(1),
        roughness=torch.ones(1),
    )
    img = render_full_shading(BsdfClosure("sss", params), ctx, scene=DEFAULT)
    img.sum().backward()
    assert color.grad is not None
    assert torch.isfinite(color.grad).all()
    assert color.grad.abs().sum() > 0


def test_gradcheck_color_through_full_shading():
    """float64 finite-difference gradcheck of the rendered SSS closure."""
    ctx = make_plane_context()
    metallic = torch.zeros(1, dtype=torch.float64)
    roughness = torch.ones(1, dtype=torch.float64)

    def f(color):
        params = SurfaceParams(base_color=color, metallic=metallic, roughness=roughness)
        return render_full_shading(BsdfClosure("sss", params), ctx, scene=DEFAULT)

    color = torch.rand(3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(f, (color,), eps=1e-6, atol=1e-4)


@pytest.mark.bpy
def test_alignment_against_oracle():
    """Forward render vs EEVEE oracle for SSS -> Material Output.

    EEVEE evaluates the subsurface closure's *direct* lighting with the same
    Lambertian diffuse BRDF as the diffuse closure (Blender 5.0,
    ``eevee_closure_lib.glsl``: ``CLOSURE_BSSRDF_BURLEY_ID`` falls through to the
    same ``bxdf_diffuse_eval`` / ``bxdf_diffuse_light`` as
    ``CLOSURE_BSDF_DIFFUSE_ID``). The extra screen-space diffusion convolution
    only blurs the diffuse irradiance by the radius, which is a near-no-op on the
    uniform-albedo flat plane. So SSS == diffuse here and the forward aligns to
    the oracle within a tight tolerance -- it is *not* an unmodeled term.

    Measured on this scene (Blender 5.0.1, MPS): max abs ~0.020, mean abs ~0.006,
    p95 rel ~0.019 over the inner crop. We assert with margin over those. The
    outer 2px are cropped to avoid plane-edge AA (the screen-space blur leaks a
    little across the plane boundary there).
    """
    import bpy

    import diff_bpy.oracle as oracle
    from diff_bpy.engine import execute
    from diff_bpy.trace import trace_material

    color = (0.2, 0.4, 0.6)

    mat = bpy.data.materials.new("sss_test")
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    bsdf = nt.nodes.new("ShaderNodeSubsurfaceScattering")
    bsdf.inputs["Color"].default_value = (*color, 1.0)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(bsdf.outputs["BSSRDF"], out.inputs["Surface"])

    graph, store = trace_material(mat)
    ctx = make_plane_context(scene=DEFAULT)
    closure = execute(graph, store, ctx)
    img = render_full_shading(closure, ctx, scene=DEFAULT)
    ref = torch.as_tensor(oracle.render_material(mat, DEFAULT), dtype=img.dtype)

    # Crop the outer 2px to avoid plane-edge AA.
    o = img.detach()[2:-2, 2:-2]
    r = ref[2:-2, 2:-2]
    abs_err = (o - r).abs()
    rel_err = abs_err / (r.abs() + 1e-2)

    # SSS folds to the diffuse BRDF on a uniform surface; bounds carry ~1.5x
    # margin over the measured gap (max ~0.020, mean ~0.006, p95 rel ~0.019).
    assert float(abs_err.max()) < 0.03, f"max abs {float(abs_err.max()):.4f}"
    assert float(abs_err.mean()) < 0.01, f"mean abs {float(abs_err.mean()):.4f}"
    assert (
        float(torch.quantile(rel_err.flatten(), 0.95)) < 0.03
    ), f"p95 rel {float(torch.quantile(rel_err.flatten(), 0.95)):.4f}"
