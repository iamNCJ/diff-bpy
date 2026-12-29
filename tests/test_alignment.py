"""End-to-end alignment of the forward against real Blender 5.1 EEVEE.

These tests require bpy (run in the ``dev`` conda env). They build a material,
trace it to IR, run the forward, and compare to an EEVEE render of the same
material on the canonical scene.
"""

import numpy as np
import pytest

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


def _emission(color, strength=1.0):
    def build(nt):
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        emit.inputs["Color"].default_value = color
        emit.inputs["Strength"].default_value = strength
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
def test_trace_emission_material():
    from diff_bpy.oracle import make_material
    from diff_bpy.trace import trace_material

    mat = make_material(_emission((0.2, 0.5, 0.8, 1.0)))
    ir, store = trace_material(mat)
    assert any(n.bl_idname == "ShaderNodeEmission" for n in ir.nodes.values())
    assert ir.output[1] == "Emission"
    # Emission Color + Strength are differentiable -> became parameters.
    assert len(store) >= 1


@pytest.mark.bpy
def test_emission_constant_alignment():
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    color = (0.2, 0.5, 0.8, 1.0)
    mat = make_material(_emission(color, 1.0))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    # Crop a 2px border: the plane exactly fills the frame, so boundary pixels
    # have partial coverage (AA-blended with the black background). That edge
    # effect is a render artifact, not a node-correctness issue.
    m = 2
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 2e-3, (
        f"interior max diff {max_diff}; ours[c]={ours[RES // 2, RES // 2]} "
        f"ref[c]={ref[RES // 2, RES // 2]}"
    )
