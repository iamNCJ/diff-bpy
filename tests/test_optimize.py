"""Optimization loop + parameter write-back.

Proves the headline workflow: trace -> optimize parameters with autograd ->
write the optimized values back into the shader.
"""

import pytest
import torch

from diff_bpy.coverage import summary
from diff_bpy.engine import execute
from diff_bpy.ir import GraphIR, InputBinding, NodeInstance
from diff_bpy.nodes._context import make_plane_context
from diff_bpy.params import Parameter, ParamAddress, ParamStore, ParamTransform
from diff_bpy.render import render_value_preview


def test_optimize_recovers_target_color():
    """Adam over the ParamStore recovers a known Emission color from a target."""
    ctx = make_plane_context(res=8)
    store = ParamStore()
    store.add("c", Parameter.from_blender_value(
        [0.2, 0.5, 0.8], ParamAddress("emit", "socket", "Color"),
        ParamTransform(0.0, 1.0), "rgba"))
    nodes = {
        "emit": NodeInstance("emit", "ShaderNodeEmission", {
            "Color": InputBinding.from_param("c"),
            "Strength": InputBinding.from_const(1.0),
        }),
    }
    ir = GraphIR(nodes=nodes, output=("emit", "Emission"))

    target = render_value_preview(execute(ir, store, ctx), ctx).detach().clone()

    with torch.no_grad():  # perturb away from the solution
        store["c"].raw.add_(0.3)

    opt = torch.optim.Adam(list(store.tensors()), lr=0.1)
    init_loss = None
    for _ in range(200):
        opt.zero_grad()
        loss = (render_value_preview(execute(ir, store, ctx), ctx) - target).pow(2).mean()
        if init_loss is None:
            init_loss = loss.item()
        loss.backward()
        opt.step()
        store.clamp_()

    assert loss.item() < init_loss * 0.01
    assert torch.allclose(store["c"].to_value(), torch.tensor([0.2, 0.5, 0.8]), atol=1e-2)


def test_coverage_summary_reports_implemented_nodes():
    implemented, target, excluded = summary()
    assert implemented >= 30  # essential + filter + texture nodes
    assert target >= 70
    assert excluded >= 0
    assert implemented <= target


@pytest.mark.bpy
def test_write_back_updates_node_tree():
    from diff_bpy.oracle import make_material
    from diff_bpy.trace import trace_material, write_back

    def build(nt):
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        emit.inputs["Color"].default_value = (0.2, 0.5, 0.8, 1.0)
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)

    color_pid = next(k for k in store.params if k.endswith("/Color"))
    with torch.no_grad():
        store[color_pid].raw.copy_(torch.tensor([0.9, 0.1, 0.15]))

    warnings = write_back(store, mat.node_tree)
    assert warnings == []

    emit = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeEmission")
    dv = emit.inputs["Color"].default_value
    assert abs(dv[0] - 0.9) < 1e-4
    assert abs(dv[1] - 0.1) < 1e-4
    assert abs(dv[2] - 0.15) < 1e-4
    assert abs(dv[3] - 1.0) < 1e-4  # alpha preserved


@pytest.mark.bpy
def test_write_back_updates_color_ramp_elements():
    from diff_bpy.oracle import make_material
    from diff_bpy.trace import trace_material, write_back

    def build(nt):
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        ramp.color_ramp.elements[0].position = 0.2
        ramp.color_ramp.elements[0].color = (0.1, 0.2, 0.3, 0.4)
        ramp.color_ramp.elements[1].position = 0.8
        ramp.color_ramp.elements[1].color = (0.5, 0.6, 0.7, 0.8)
        nt.links.new(ramp.outputs["Color"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)

    pos_pid = next(k for k in store.params if k.endswith("/ramp/0/position"))
    color_pid = next(k for k in store.params if k.endswith("/ramp/0/color"))
    with torch.no_grad():
        store[pos_pid].raw.copy_(torch.tensor(0.35))
        store[color_pid].raw.copy_(torch.tensor([0.9, 0.1, 0.15]))

    warnings = write_back(store, mat.node_tree)
    assert warnings == []

    ramp = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeValToRGB")
    elem = ramp.color_ramp.elements[0]
    assert abs(elem.position - 0.35) < 1e-4
    assert abs(elem.color[0] - 0.9) < 1e-4
    assert abs(elem.color[1] - 0.1) < 1e-4
    assert abs(elem.color[2] - 0.15) < 1e-4
    assert abs(elem.color[3] - 0.4) < 1e-4  # alpha preserved
