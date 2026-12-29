"""Tests for the Color Attribute node (``ShaderNodeVertexColor``).

Pure-torch known-value/shape tests plus a bpy value-preview alignment test.

The node has no differentiable output on the canonical plane (a missing color
attribute resolves to constants), so there is no gradcheck: the Jacobian is
identically zero and a finite-difference check would be vacuous. This is noted
explicitly below.
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.vertex_color import vertex_color
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


def _forward(props=None):
    ctx = make_plane_context(res=8)
    return vertex_color({}, props or {}, ctx)


def test_outputs_present_and_shapes():
    out = _forward()
    assert set(out) == {"Color", "Alpha"}
    assert out["Color"].shape[-1] == 3      # color -> (..., 3)
    assert out["Alpha"].shape[-1] == 1      # scalar -> (..., 1)


def test_default_missing_attribute_is_opaque_black():
    """No named color attribute -> Blender default: black color, alpha 1."""
    out = _forward()
    assert torch.allclose(out["Color"], torch.zeros_like(out["Color"]))
    assert torch.allclose(out["Alpha"], torch.ones_like(out["Alpha"]))


def test_ignores_inputs_and_ctx_geometry():
    """The node returns constants regardless of any wired input dict."""
    ctx = make_plane_context(res=8)
    bogus = {"Whatever": torch.rand(8, 8, 3)}
    out = vertex_color(bogus, {}, ctx)
    assert torch.allclose(out["Color"], torch.zeros(3))
    assert torch.allclose(out["Alpha"], torch.ones(1))


def test_honours_provided_constant_data():
    """If the tracer surfaces attribute data as constants, they are used."""
    out = _forward({"__color__": [0.25, 0.5, 0.75], "__alpha__": 0.4})
    assert torch.allclose(out["Color"], torch.tensor([0.25, 0.5, 0.75]))
    assert torch.allclose(out["Alpha"], torch.tensor([0.4]))


def test_dtype_is_float32():
    out = _forward()
    assert out["Color"].dtype == torch.float32
    assert out["Alpha"].dtype == torch.float32


# No gradcheck: the canonical-plane outputs are constants (zero Jacobian); a
# float64 finite-difference check would be vacuous. Documented intentionally.


def _vertex_color_to_emission(layer_name=""):
    """Wire VertexColor.Color -> Emission.Color -> Output (Surface)."""

    def build(nt):
        vc = nt.nodes.new("ShaderNodeVertexColor")
        if layer_name:
            vc.layer_name = layer_name
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(vc.outputs["Color"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
def test_vertex_color_alignment():
    # A ShaderNodeVertexColor with an empty/unbound layer_name falls back to the
    # active render color attribute (Blender source: node_shader_vertex_color.cc
    # -> GPU_attribute_default_color). The canonical plane carries no color
    # attribute at all, so EEVEE samples a missing attribute and renders opaque
    # black (0,0,0,1). Our forward returns that same renderer default, so the two
    # images match exactly (measured interior/full max diff == 0.0). The tight
    # bound below reflects that exact match with a small margin for EXR rounding.
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_vertex_color_to_emission())
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 1e-4, (
        f"interior max diff {max_diff}; ours[c]={ours[RES // 2, RES // 2]} "
        f"ref[c]={ref[RES // 2, RES // 2]}"
    )
