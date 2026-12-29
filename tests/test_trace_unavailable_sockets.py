"""Links touching unavailable sockets (``socket.enabled == False``) are ignored.

Blender exposes every socket of a node regardless of its current mode -- a
``ShaderNodeMix`` with ``data_type='FLOAT'`` still carries ``Result_Vector`` /
``Result_Color`` / ``Result_Rotation`` outputs, just deactivated. bpy happily
*creates* links from/to such sockets (marking them ``is_valid == False``), and
at evaluation time Blender ignores them: the destination input behaves as
unlinked and uses its own default value. One way to trigger this is to index
outputs positionally (MixRGB-style ``outputs[2]`` on the unified Mix node).

The tracer must therefore drop these links so the destination falls into the
normal unconnected policy (const / optimizable Parameter), and the executor
must raise a diagnosable error -- not a bare ``KeyError`` -- if a stale IR
still carries one. The bpy tests build materials and trace + execute only
(no rendering); the executor tests are pure torch.
"""

import pytest
import torch

from diff_bpy.engine import execute
from diff_bpy.ir import GraphIR, InputBinding, NodeInstance
from diff_bpy.nodes._context import make_plane_context
from diff_bpy.params import ParamStore

RES = 8


# ------------------------------------------------- trace-time link filtering


@pytest.mark.bpy
def test_link_from_unavailable_mix_output_uses_destination_default():
    """Mix(FLOAT).Result_Color -> Math: Blender ignores the invalid link, so
    Math's first input keeps its default (0.5) and stays an optimizable
    Parameter; trace + execute must not crash on the missing cache entry."""
    from diff_bpy.oracle import make_material
    from diff_bpy.trace import trace_material

    names = {}

    def build(nt):
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "FLOAT"
        mix.inputs[2].default_value = 0.25  # A_Float
        mix.inputs[3].default_value = 0.75  # B_Float
        add = nt.nodes.new("ShaderNodeMath")
        add.operation = "ADD"
        add.inputs[1].default_value = 0.125
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        # outputs[2] is Result_Color: unavailable while data_type='FLOAT', but
        # bpy still creates the link (and marks it invalid).
        lnk = nt.links.new(mix.outputs[2], add.inputs[0])
        assert not lnk.from_socket.enabled and not lnk.is_valid
        nt.links.new(add.outputs[0], out.inputs["Surface"])
        names.update(mix=mix.name, add=add.name)

    mat = make_material(build)
    ir, store = trace_material(mat)

    binding = ir.nodes[names["add"]].inputs["Value"]
    assert binding.kind == "param", f"invalid link traced as {binding.kind}"
    pid = f"{names['add']}/Value"
    assert pid in store.params
    assert float(store[pid].to_value().detach()) == pytest.approx(0.5)

    # Execute (no rendering): 0.5 (destination default) + 0.125 everywhere.
    val = execute(ir, store, make_plane_context(res=RES))
    assert torch.allclose(val, torch.full_like(val, 0.625), atol=1e-6)


@pytest.mark.bpy
def test_link_into_unavailable_mix_input_is_ignored():
    """Value -> Mix(FLOAT).B_Color: a link *to* an unavailable input is equally
    invalid; the socket keeps its own default binding and the (unused) source
    branch must not become an ancestor of the output."""
    from diff_bpy.oracle import make_material
    from diff_bpy.trace import trace_material

    names = {}

    def build(nt):
        val = nt.nodes.new("ShaderNodeValue")
        val.outputs[0].default_value = 0.9
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "FLOAT"
        mix.inputs[2].default_value = 0.25  # A_Float
        mix.inputs[3].default_value = 0.75  # B_Float
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        lnk = nt.links.new(val.outputs[0], mix.inputs[7])  # B_Color: unavailable
        assert not lnk.to_socket.enabled and not lnk.is_valid
        nt.links.new(mix.outputs[0], out.inputs["Surface"])  # Result_Float
        names.update(val=val.name, mix=mix.name)

    mat = make_material(build)
    ir, store = trace_material(mat)

    binding = ir.nodes[names["mix"]].inputs["B_Color"]
    assert binding.kind != "link", "link into an unavailable input was kept"
    assert names["val"] not in ir.ancestors(ir.output[0])

    # Factor_Float defaults to 1.0: lerp(0.25, 0.75, 1.0) = 0.75 everywhere.
    val = execute(ir, store, make_plane_context(res=RES))
    assert torch.allclose(val, torch.full_like(val, 0.75), atol=1e-6)


# ------------------------------------- executor diagnosability on a stale IR


def _stale_mix_ir():
    """IR as an older tracer produced it: a link from Mix's inactive
    Result_Color output while data_type='FLOAT' (the forward only ever emits
    Result_Float)."""
    nodes = {
        "Mix": NodeInstance("Mix", "ShaderNodeMix", {
            "Factor_Float": InputBinding.from_const(1.0),
            "A_Float": InputBinding.from_const(0.25),
            "B_Float": InputBinding.from_const(0.75),
        }, props={"data_type": "FLOAT"}),
        "Math": NodeInstance("Math", "ShaderNodeMath", {
            "Value": InputBinding.from_link(("Mix", "Result_Color")),
            "Value_001": InputBinding.from_const(0.125),
        }, props={"operation": "ADD"}),
    }
    return GraphIR(nodes=nodes, output=("Math", "Value"))


def test_stale_link_from_unproduced_output_raises_informative_error():
    """A stale IR linking from an output the forward never emits must fail with
    a message naming the node, the socket, and the likely cause -- not the bare
    ``KeyError: ('Mix', 'Result_Color')``."""
    ctx = make_plane_context(res=4)
    with pytest.raises(KeyError, match=r"'Mix'.*produced no output.*'Result_Color'"):
        execute(_stale_mix_ir(), ParamStore(), ctx)


def test_dangling_link_source_raises_informative_error():
    """A link whose source node is absent from the graph entirely is the other
    cache-miss cause and must be named as such."""
    nodes = {
        "Math": NodeInstance("Math", "ShaderNodeMath", {
            "Value": InputBinding.from_link(("Ghost", "Value")),
        }, props={"operation": "ADD"}),
    }
    ir = GraphIR(nodes=nodes, output=("Math", "Value"))
    ctx = make_plane_context(res=4)
    with pytest.raises(KeyError, match=r"'Ghost'.*never\s+evaluated"):
        execute(ir, ParamStore(), ctx)
