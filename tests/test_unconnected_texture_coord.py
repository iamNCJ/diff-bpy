"""An unconnected texture coordinate (``Vector``) must fall back to the Generated
coordinate, the way EEVEE does at shading time -- NOT the ``[0,0,0]`` socket
default. Baking the default makes the texture evaluate at the origin, i.e. a
spatially-constant 'missing' layer.

Coverage note: the param contract calls each forward directly with the tested
axis, so it never exercises the *tracer's* handling of an unconnected coordinate.
This file closes that gap for every texture node, and the meta-test below fails
if a new ``ShaderNodeTex*`` with a ``Vector`` input is added without coverage.
"""

import numpy as np
import pytest

# Every ShaderNodeTex* whose forward reads an unconnected "Vector" as the
# Generated coordinate -> a representative output socket.
TEXTURE_COORD_NODES = {
    "ShaderNodeTexNoise": "Fac",
    "ShaderNodeTexWave": "Color",
    "ShaderNodeTexChecker": "Color",
    "ShaderNodeTexVoronoi": "Color",
    "ShaderNodeTexGradient": "Color",
    "ShaderNodeTexMagic": "Color",
    "ShaderNodeTexBrick": "Color",
    "ShaderNodeTexGabor": "Value",
    "ShaderNodeTexWhiteNoise": "Color",
}


def test_texture_coord_coverage_has_no_silent_gaps():
    """Every registered ShaderNodeTex* with a 'Vector' input must be covered."""
    from diff_bpy.nodes import registry
    from diff_bpy.schema import load_specs

    specs = load_specs()
    have_vector = {
        bl for bl in registry.registered()
        if bl.startswith("ShaderNodeTex")
        and specs.get(bl) is not None and specs[bl].get_input("Vector") is not None
    }
    assert have_vector == set(TEXTURE_COORD_NODES), (
        "texture-coord coverage gap (add to TEXTURE_COORD_NODES): "
        f"{have_vector ^ set(TEXTURE_COORD_NODES)}")


def _preview(build_fn, res=48):
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    ir, store = trace_material(make_material(build_fn))
    ctx = make_plane_context(res=res)
    return render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()


def _tex(bl_idname, out_socket, *, connect):
    def build(nt):
        t = nt.nodes.new(bl_idname)
        if "Scale" in t.inputs:
            t.inputs["Scale"].default_value = 5.0
        if connect:
            tc = nt.nodes.new("ShaderNodeTexCoord")
            nt.links.new(tc.outputs["Generated"], t.inputs["Vector"])
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(t.outputs[out_socket], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


@pytest.mark.bpy
@pytest.mark.parametrize("bl_idname,out_socket", list(TEXTURE_COORD_NODES.items()))
def test_unconnected_vector_uses_generated_coord(bl_idname, out_socket):
    connected = _preview(_tex(bl_idname, out_socket, connect=True))
    unconnected = _preview(_tex(bl_idname, out_socket, connect=False))

    # Unconnected must NOT be spatially constant (the bug: it collapsed to the
    # origin value, std == 0).
    assert unconnected.std() > 1e-3, (
        f"{bl_idname} unconnected Vector is spatially constant (std="
        f"{unconnected.std():.5f}) -- baked [0,0,0] instead of Generated")
    # An unconnected Vector must equal an explicit Generated coordinate.
    assert np.abs(connected - unconnected).max() < 1e-4
