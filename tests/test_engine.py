"""Tests for the executor, node forwards, and value-preview render.

Pure torch (graphs built by hand from IR + ParamStore), except one bpy-marked
end-to-end test for output-reachability (auto-skipped when bpy is absent).
"""

import pytest
import torch

from diff_bpy.engine import UnsupportedNodeError, execute
from diff_bpy.ir import GraphIR, InputBinding, NodeInstance
from diff_bpy.nodes._context import make_plane_context
from diff_bpy.params import Parameter, ParamAddress, ParamStore, ParamTransform
from diff_bpy.render import render_value_preview


def test_emission_constant_color():
    ctx = make_plane_context(res=8)
    nodes = {
        "emit": NodeInstance("emit", "ShaderNodeEmission", {
            "Color": InputBinding.from_const([0.2, 0.5, 0.8, 1.0]),
            "Strength": InputBinding.from_const(1.0),
        }),
        "out": NodeInstance("out", "ShaderNodeOutputMaterial", {
            "Surface": InputBinding.from_link(("emit", "Emission")),
        }),
    }
    ir = GraphIR(nodes=nodes, output=("emit", "Emission"))
    img = render_value_preview(execute(ir, ParamStore(), ctx), ctx)
    assert img.shape == (8, 8, 3)
    assert torch.allclose(img[0, 0], torch.tensor([0.2, 0.5, 0.8]), atol=1e-6)


def test_texcoord_generated_preview():
    ctx = make_plane_context(res=8)
    nodes = {
        "tc": NodeInstance("tc", "ShaderNodeTexCoord", {}),
        "emit": NodeInstance("emit", "ShaderNodeEmission", {
            "Color": InputBinding.from_link(("tc", "Generated")),
            "Strength": InputBinding.from_const(1.0),
        }),
    }
    ir = GraphIR(nodes=nodes, output=("emit", "Emission"))
    img = render_value_preview(execute(ir, ParamStore(), ctx), ctx)
    assert torch.allclose(img, ctx.generated, atol=1e-6)


def test_param_grad_flows_through_executor():
    ctx = make_plane_context(res=4)
    store = ParamStore()
    store.add("s", Parameter.from_blender_value(
        0.5, ParamAddress("emit", "socket", "Strength"), ParamTransform(0.0, 2.0)))
    nodes = {
        "emit": NodeInstance("emit", "ShaderNodeEmission", {
            "Color": InputBinding.from_const([1.0, 1.0, 1.0, 1.0]),
            "Strength": InputBinding.from_param("s"),
        }),
    }
    ir = GraphIR(nodes=nodes, output=("emit", "Emission"))
    img = render_value_preview(execute(ir, store, ctx), ctx)
    img.mean().backward()
    g = store["s"].raw.grad
    assert g is not None and torch.isfinite(g).all() and float(g) != 0.0


def test_math_gradcheck_multiply():
    from diff_bpy.nodes.converter import math_node

    a = torch.rand(5, 1, dtype=torch.float64, requires_grad=True)
    b = torch.rand(5, 1, dtype=torch.float64, requires_grad=True)

    def f(x, y):
        return math_node({"Value": x, "Value_001": y}, {"operation": "MULTIPLY"}, None)["Value"]

    assert torch.autograd.gradcheck(f, (a, b), eps=1e-6, atol=1e-4)


def test_math_operations_values():
    from diff_bpy.nodes.converter import math_node

    a = torch.tensor([2.0]).reshape(1)
    b = torch.tensor([3.0]).reshape(1)
    cases = {"ADD": 5.0, "SUBTRACT": -1.0, "MULTIPLY": 6.0, "DIVIDE": 2.0 / 3.0}
    for op, expected in cases.items():
        out = math_node({"Value": a, "Value_001": b}, {"operation": op}, None)["Value"]
        assert float(out) == pytest.approx(expected, abs=1e-6)
    # clamp
    out = math_node({"Value": torch.tensor([5.0]), "Value_001": torch.tensor([5.0])},
                    {"operation": "ADD", "use_clamp": True}, None)["Value"]
    assert float(out) == pytest.approx(1.0)


def test_mixrgb_mix_and_add():
    from diff_bpy.nodes.color import mix_rgb

    a = torch.tensor([0.0, 0.0, 0.0])
    b = torch.tensor([1.0, 1.0, 1.0])
    half = torch.full((1,), 0.5)
    out = mix_rgb({"Fac": half, "Color1": a, "Color2": b}, {"blend_type": "MIX"}, None)["Color"]
    assert torch.allclose(out, torch.full((3,), 0.5), atol=1e-6)
    # ADD with fac=1 -> a + b
    one = torch.ones(1)
    out = mix_rgb({"Fac": one, "Color1": a, "Color2": b}, {"blend_type": "ADD"}, None)["Color"]
    assert torch.allclose(out, torch.ones(3), atol=1e-6)


def test_unsupported_node_raises():
    ir = GraphIR(nodes={"x": NodeInstance("x", "ShaderNodeDoesNotExist", {})},
                 output=("x", "Out"))
    with pytest.raises(UnsupportedNodeError):
        execute(ir, ParamStore(), make_plane_context(res=2))


# ---------------------------------------------------------------------------
# Output reachability: execute() evaluates only the ancestors of ir.output.
# ---------------------------------------------------------------------------


def _emission_nodes():
    return {
        "emit": NodeInstance("emit", "ShaderNodeEmission", {
            "Color": InputBinding.from_const([0.2, 0.5, 0.8, 1.0]),
            "Strength": InputBinding.from_const(1.0),
        }),
    }


def test_dangling_unsupported_node_is_ignored():
    """A traced-but-unreachable unsupported node must not abort the forward.

    Real materials keep dead branches from the exclusion list (an unconnected
    ShaderNodeTexImage, a volume shader wired only into Material Output's
    Volume socket); EEVEE never evaluates them for the surface pass.
    """
    ctx = make_plane_context(res=8)
    clean = GraphIR(nodes=_emission_nodes(), output=("emit", "Emission"))

    dirty_nodes = _emission_nodes()
    # Name sorts before "emit" so the old full-topo walk hit it first.
    dirty_nodes["dead"] = NodeInstance("dead", "ShaderNodeDoesNotExist", {})
    dirty = GraphIR(nodes=dirty_nodes, output=("emit", "Emission"))

    ref = render_value_preview(execute(clean, ParamStore(), ctx), ctx)
    img = render_value_preview(execute(dirty, ParamStore(), ctx), ctx)
    assert torch.equal(img, ref)
    assert torch.allclose(img[0, 0], torch.tensor([0.2, 0.5, 0.8]), atol=1e-6)


def test_unsupported_node_reachable_from_output_still_raises():
    # Interior (non-output) unsupported ancestor: must still fail loudly.
    nodes = {
        "dead": NodeInstance("dead", "ShaderNodeDoesNotExist", {}),
        "gam": NodeInstance("gam", "ShaderNodeGamma", {
            "Color": InputBinding.from_link(("dead", "Color")),
            "Gamma": InputBinding.from_const(2.0),
        }),
    }
    ir = GraphIR(nodes=nodes, output=("gam", "Color"))
    with pytest.raises(UnsupportedNodeError):
        execute(ir, ParamStore(), make_plane_context(res=2))


def test_missing_output_node_still_keyerrors():
    ir = GraphIR(nodes=_emission_nodes(), output=("ghost", "Emission"))
    with pytest.raises(KeyError):
        execute(ir, ParamStore(), make_plane_context(res=2))


def _diamond_nodes():
    """src fans out to two branches that re-join: each node distinct bl_idname."""
    return {
        "src": NodeInstance("src", "ShaderNodeValue", {}, {"__value__": 0.3}),
        "a": NodeInstance("a", "ShaderNodeGamma", {
            "Color": InputBinding.from_link(("src", "Value")),
            "Gamma": InputBinding.from_const(2.0),
        }),
        "b": NodeInstance("b", "ShaderNodeMath", {
            "Value": InputBinding.from_link(("src", "Value")),
            "Value_001": InputBinding.from_const(2.0),
        }, {"operation": "MULTIPLY"}),
        "mix": NodeInstance("mix", "ShaderNodeMixRGB", {
            "Fac": InputBinding.from_const(0.5),
            "Color1": InputBinding.from_link(("a", "Color")),
            "Color2": InputBinding.from_link(("b", "Value")),
        }, {"blend_type": "MIX"}),
    }


def test_diamond_graph_evaluates_each_node_once(monkeypatch):
    from diff_bpy.nodes import registry

    registry.ensure_loaded()
    calls: dict[str, int] = {}
    real_get = registry.get

    def counting_get(bl_idname):
        fn = real_get(bl_idname)
        if fn is None:
            return None

        def wrapped(inputs, props, ctx, _fn=fn, _id=bl_idname):
            calls[_id] = calls.get(_id, 0) + 1
            return _fn(inputs, props, ctx)

        return wrapped

    monkeypatch.setattr(registry, "get", counting_get)

    nodes = _diamond_nodes()
    nodes["zdead"] = NodeInstance("zdead", "ShaderNodeDoesNotExist", {})
    ir = GraphIR(nodes=nodes, output=("mix", "Color"))
    out = execute(ir, ParamStore(), make_plane_context(res=4))

    # Each diamond node ran exactly once; the dead branch never ran at all.
    assert calls == {
        "ShaderNodeValue": 1,
        "ShaderNodeGamma": 1,
        "ShaderNodeMath": 1,
        "ShaderNodeMixRGB": 1,
    }
    # Known value: 0.5 * gamma(0.3, 2.0) + 0.5 * (0.3 * 2.0) = 0.5*0.09 + 0.5*0.6
    assert torch.allclose(out, torch.full_like(out, 0.345), atol=1e-6)
    assert out.shape[-1] == 3


def test_topo_from_and_ancestors():
    nodes = _diamond_nodes()
    nodes["zdead"] = NodeInstance("zdead", "ShaderNodeDoesNotExist", {})
    ir = GraphIR(nodes=nodes, output=("mix", "Color"))
    assert ir.ancestors("mix") == {"src", "a", "b", "mix"}
    order = ir.topo_from("mix")
    assert set(order) == {"src", "a", "b", "mix"}
    assert order.index("src") < order.index("a") < order.index("mix")
    assert order.index("src") < order.index("b") < order.index("mix")
    # Unknown root: empty, no raise (execute() then KeyErrors on the output).
    assert ir.topo_from("ghost") == ()

    # Full topo still covers every traced node, dead ones included.
    assert set(ir.topo()) == set(nodes)


def test_topo_from_ignores_unreachable_cycle():
    # A malformed dead branch must not defeat output-reachability. Blender
    # normally rejects link cycles, but hand-built/deserialized IR may contain
    # one; execute only needs to validate the requested ancestor subgraph.
    nodes = {
        "out": NodeInstance("out", "ShaderNodeValue"),
        "dead_a": NodeInstance(
            "dead_a", "UnsupportedA", {"X": InputBinding.from_link(("dead_b", "X"))}),
        "dead_b": NodeInstance(
            "dead_b", "UnsupportedB", {"X": InputBinding.from_link(("dead_a", "X"))}),
    }
    ir = GraphIR(nodes=nodes, output=("out", "Value"))
    assert ir.topo_from("out") == ("out",)
    with pytest.raises(ValueError, match="cycle"):
        ir.topo()


def test_param_grad_flows_with_dead_branch():
    """The optimize path (autograd through execute) survives dead side branches."""
    ctx = make_plane_context(res=4)
    store = ParamStore()
    store.add("s", Parameter.from_blender_value(
        0.5, ParamAddress("emit", "socket", "Strength"), ParamTransform(0.0, 2.0)))
    nodes = {
        "emit": NodeInstance("emit", "ShaderNodeEmission", {
            "Color": InputBinding.from_const([1.0, 1.0, 1.0, 1.0]),
            "Strength": InputBinding.from_param("s"),
        }),
        "dead": NodeInstance("dead", "ShaderNodeDoesNotExist", {}),
    }
    ir = GraphIR(nodes=nodes, output=("emit", "Emission"))
    img = render_value_preview(execute(ir, store, ctx), ctx)
    img.mean().backward()
    g = store["s"].raw.grad
    assert g is not None and torch.isfinite(g).all() and float(g) != 0.0


# ---------------------------------------------------------------------------
# bpy end-to-end (auto-skipped without bpy): the audit's real-world scenario.
# ---------------------------------------------------------------------------


@pytest.mark.bpy
def test_dead_branch_material_executes_and_aligns():
    """Material with an unconnected TexImage and a Volume-socket shader.

    Both are on the documented exclusion list; EEVEE renders the surface
    identically with or without them, and execute() must not abort on them.
    """
    import numpy as np

    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    res = 24
    cfg = CanonicalScene(resolution=res)

    def build(nt):
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        emit.inputs["Color"].default_value = (0.2, 0.5, 0.8, 1.0)
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
        # Dead branches: a dangling excluded node + a volume-only shader.
        nt.nodes.new("ShaderNodeTexImage")
        vol = nt.nodes.new("ShaderNodeVolumeScatter")
        nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    traced = {n.bl_idname for n in ir.nodes.values()}
    assert {"ShaderNodeTexImage", "ShaderNodeVolumeScatter"} <= traced

    ctx = make_plane_context(res=res)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, cfg)

    assert ref.shape == ours.shape == (res, res, 3)
    m = 2  # crop AA-blended border pixels
    max_diff = float(np.abs(ours[m:-m, m:-m] - ref[m:-m, m:-m]).max())
    assert max_diff < 3e-3, f"interior max diff {max_diff}"
