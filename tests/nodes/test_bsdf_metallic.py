"""Tests for ShaderNodeBsdfMetallic (pure conductor closure; EEVEE-aligned)."""

import numpy as np
import pytest
import torch

from diff_bpy.closure import BsdfClosure
from diff_bpy.nodes.bsdf_metallic import metallic


def test_returns_metallic_closure():
    out = metallic({"Base Color": torch.tensor([0.9, 0.7, 0.3]),
                    "Roughness": torch.tensor([0.3])}, {}, None)
    assert set(out) == {"BSDF"}
    c = out["BSDF"]
    assert isinstance(c, BsdfClosure) and c.kind == "metallic"
    assert torch.allclose(c.params.base_color, torch.tensor([0.9, 0.7, 0.3]))
    assert float(c.params.metallic) == pytest.approx(1.0)  # pure conductor
    assert float(c.params.roughness) == pytest.approx(0.3)


def test_defaults():
    c = metallic({}, {}, None)["BSDF"]
    assert c.params.base_color.shape == (3,)
    assert float(c.params.metallic) == pytest.approx(1.0)


def test_gradient_through_render():
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.render import render_full_shading

    ctx = make_plane_context(res=3)
    base = torch.tensor([0.8, 0.8, 0.8], requires_grad=True)
    img = render_full_shading(metallic({"Base Color": base}, {}, ctx)["BSDF"], ctx)
    img.mean().backward()
    assert base.grad is not None and torch.isfinite(base.grad).all()


@pytest.mark.bpy
def test_alignment_against_oracle():
    """EEVEE-derived conductor (multiscatter GGX + F82) aligns to the oracle.

    The conductor highlight is HDR (peak ~50 units), so alignment is asserted on
    *relative* error -- a small relative error still leaves a large absolute max
    at the peak pixel. The outer 2px are cropped to avoid plane-edge AA.
    """
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_full_shading
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfMetallic")
        n.inputs["Base Color"].default_value = (0.9, 0.7, 0.3, 1.0)
        n.inputs["Roughness"].default_value = 0.3
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=32)
    ours = render_full_shading(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=32))
    o, r = ours[2:-2, 2:-2], ref[2:-2, 2:-2]
    abs_err = np.abs(o - r)
    rel_err = abs_err / (np.abs(r) + 1e-2)
    assert float(abs_err.mean()) < 0.15, f"mean abs {abs_err.mean():.4f}"
    assert float(rel_err.mean()) < 0.05, f"mean rel {rel_err.mean():.4f}"
    assert float(np.percentile(rel_err, 95)) < 0.12, f"p95 rel {np.percentile(rel_err, 95):.4f}"
