"""Tests for ShaderNodeBsdfToon (diffuse-like placeholder closure; ramp xfail).

Pure-torch tests assert the returned closure type, ``kind`` and the mapped
``SurfaceParams`` fields; a gradient check verifies gradients reach the Color
input through ``render_full_shading``; and a ``bpy``-gated alignment test
compares the forward render against the EEVEE oracle. The Toon DIFFUSE lobe at
default ``Size`` / ``Smooth`` on the flat-plane scene lands in the smooth part
of the cel ramp and coincides with plain Lambert, so the alignment test asserts
closeness (the ``Size`` / ``Smooth`` / ``component`` ramp is still not threaded
into the closure and only diverges at non-default settings).
"""

import numpy as np
import pytest
import torch

from diff_bpy.closure import BsdfClosure, SurfaceParams
from diff_bpy.nodes.bsdf_toon import toon


def test_returns_toon_closure():
    out = toon({"Color": torch.tensor([0.1, 0.5, 0.9])}, {"component": "DIFFUSE"}, None)
    assert set(out) == {"BSDF"}
    c = out["BSDF"]
    assert isinstance(c, BsdfClosure) and c.kind == "toon"
    assert isinstance(c.params, SurfaceParams)
    assert torch.allclose(c.params.base_color, torch.tensor([0.1, 0.5, 0.9]))
    assert float(c.params.metallic) == pytest.approx(0.0)  # diffuse-like placeholder
    assert float(c.params.roughness) == pytest.approx(1.0)


def test_default_color_is_grey():
    c = toon({}, {}, None)["BSDF"]
    assert torch.allclose(c.params.base_color, torch.full((3,), 0.8))


def test_normal_is_passed_through():
    normal = torch.tensor([0.0, 1.0, 0.0])
    out = toon({"Color": torch.tensor([0.2, 0.4, 0.6]), "Normal": normal}, {}, None)
    assert out["BSDF"].params.normal is normal


def test_no_normal_leaves_params_normal_none():
    out = toon({"Color": torch.tensor([0.2, 0.4, 0.6])}, {}, None)
    assert out["BSDF"].params.normal is None


def test_glossy_component_same_closure_mapping():
    # component is not threaded into the closure (toon ramp not modeled), so the
    # GLOSSY lobe maps to the same diffuse-like placeholder as DIFFUSE.
    c = toon({"Color": torch.tensor([0.3, 0.3, 0.3])}, {"component": "GLOSSY"}, None)["BSDF"]
    assert c.kind == "toon"
    assert float(c.params.metallic) == pytest.approx(0.0)
    assert float(c.params.roughness) == pytest.approx(1.0)


def test_gradient_through_render():
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.render import render_full_shading

    ctx = make_plane_context(res=3)
    base = torch.tensor([0.6, 0.3, 0.2], requires_grad=True)
    img = render_full_shading(toon({"Color": base}, {}, ctx)["BSDF"], ctx)
    img.mean().backward()
    assert base.grad is not None and torch.isfinite(base.grad).all()


@pytest.mark.bpy
def test_alignment():
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_full_shading
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfToon")
        n.inputs["Color"].default_value = (0.2, 0.4, 0.6, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=32)
    ours = render_full_shading(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=32))
    gap = float(np.abs(ours[2:-2, 2:-2] - ref[2:-2, 2:-2]).max())
    # The Toon DIFFUSE lobe at default Size/Smooth on the flat-plane scene (a
    # single point light at a nearly uniform incidence angle) sits within the
    # smooth part of the cel ramp, so EEVEE's toon response coincides with the
    # plain Lambert diffuse the shared full-shading fold uses. Measured max diff
    # ~0.0017; bound at 5e-3 to leave headroom while still catching any real
    # ramp divergence. (The Size/Smooth/component ramp itself is still not
    # threaded into the closure -- that only shows up at non-default settings.)
    assert gap < 5e-3, f"toon vs EEVEE max diff {gap:.4g} exceeds 5e-3"
