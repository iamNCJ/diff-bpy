"""Tests for ShaderNodeGroup inlining in the tracer (requires bpy)."""

import numpy as np
import pytest


def _make_group():
    import bpy

    grp = bpy.data.node_groups.new("MulGroup", "ShaderNodeTree")
    grp.interface.new_socket("InColor", in_out="INPUT", socket_type="NodeSocketColor")
    grp.interface.new_socket("OutColor", in_out="OUTPUT", socket_type="NodeSocketColor")
    gin = grp.nodes.new("NodeGroupInput")
    gout = grp.nodes.new("NodeGroupOutput")
    mul = grp.nodes.new("ShaderNodeMixRGB")
    mul.blend_type = "MULTIPLY"
    mul.inputs["Fac"].default_value = 1.0
    mul.inputs["Color2"].default_value = (0.5, 0.5, 0.5, 1.0)
    grp.links.new(gin.outputs[0], mul.inputs["Color1"])
    grp.links.new(mul.outputs["Color"], gout.inputs[0])
    return grp


@pytest.mark.bpy
def test_group_inlines_and_traces():
    from diff_bpy.oracle import make_material
    from diff_bpy.trace import trace_material

    grp = _make_group()

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        g = nt.nodes.new("ShaderNodeGroup")
        g.node_tree = grp
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], g.inputs["InColor"])
        nt.links.new(g.outputs["OutColor"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    # The group's inner MixRGB was inlined (prefixed name), no Group node remains.
    assert not any(n.bl_idname == "ShaderNodeGroup" for n in ir.nodes.values())
    assert any(n.bl_idname == "ShaderNodeMixRGB" for n in ir.nodes.values())
    # The inner node name is prefixed by the group instance name.
    assert any("/" in name for name in ir.nodes)


@pytest.mark.bpy
def test_group_render_matches_eevee():
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    grp = _make_group()

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        g = nt.nodes.new("ShaderNodeGroup")
        g.node_tree = grp
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], g.inputs["InColor"])
        nt.links.new(g.outputs["OutColor"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=32)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=32))
    m = 2
    max_diff = float(np.abs(ours[m:-m, m:-m] - ref[m:-m, m:-m]).max())
    assert max_diff < 5e-3, f"grouped material interior max diff {max_diff}"
