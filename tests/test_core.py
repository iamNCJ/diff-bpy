"""Pure-torch unit tests for the Graph IR and ParamStore (no bpy required)."""

import math

import pytest
import torch

from diff_bpy.ir import GraphIR, InputBinding, NodeInstance, topological_order
from diff_bpy.params import (
    Parameter,
    ParamAddress,
    ParamStore,
    ParamTransform,
)


# --------------------------------------------------------------------------- IR


def test_input_binding_constructors():
    assert InputBinding.from_link(("a", "Color")).kind == "link"
    assert InputBinding.from_const(0.5).kind == "const"
    assert InputBinding.from_const(None).kind == "const"  # None constant is unambiguous
    assert InputBinding.from_param("p0").kind == "param"


def test_input_binding_validation():
    with pytest.raises(ValueError):
        InputBinding(kind="weird")
    with pytest.raises(ValueError):
        InputBinding(kind="link", link=None)
    with pytest.raises(ValueError):
        InputBinding(kind="param", param_id=None)


def _chain_graph():
    # a -> b -> out
    nodes = {
        "a": NodeInstance("a", "ShaderNodeValue", {}),
        "b": NodeInstance(
            "b", "ShaderNodeMath", {"Value": InputBinding.from_link(("a", "Value"))}
        ),
    }
    return GraphIR(nodes=nodes, output=("b", "Value"))


def test_topological_order_chain():
    g = _chain_graph()
    order = list(topological_order(g.nodes))
    assert order.index("a") < order.index("b")
    assert g.topo() == tuple(order)


def test_topological_order_detects_cycle():
    nodes = {
        "a": NodeInstance("a", "X", {"in": InputBinding.from_link(("b", "out"))}),
        "b": NodeInstance("b", "X", {"in": InputBinding.from_link(("a", "out"))}),
    }
    with pytest.raises(ValueError, match="cycle"):
        topological_order(nodes)


def test_with_order_caches():
    g = _chain_graph().with_order()
    assert g.order == ("a", "b")


# ----------------------------------------------------------------- transforms


def test_transform_linear_roundtrip():
    t = ParamTransform(lo=0.0, hi=10.0, space="linear")
    assert t.normalized
    raw = torch.as_tensor(t.to_raw(2.5), dtype=torch.float32)
    assert torch.allclose(t.to_value(raw), torch.tensor(2.5), atol=1e-5)
    # normalized space is [0, 1]
    assert abs(float(raw) - 0.25) < 1e-5


def test_transform_log_roundtrip():
    t = ParamTransform(lo=0.1, hi=100.0, space="log")
    assert t.normalized
    raw = torch.as_tensor(t.to_raw(1.0), dtype=torch.float32)
    assert torch.allclose(t.to_value(raw), torch.tensor(1.0), atol=1e-4)


def test_transform_identity_when_unbounded():
    t = ParamTransform()  # (-inf, inf)
    assert not t.normalized
    raw = torch.tensor(3.7)
    assert torch.allclose(t.to_value(raw), raw)
    assert float(t.to_raw(3.7)) == pytest.approx(3.7)


# ------------------------------------------------------------------ parameter


def test_parameter_grad_flows_through_to_value():
    t = ParamTransform(lo=0.0, hi=1.0)
    p = Parameter.from_blender_value(0.5, ParamAddress("n", "socket", "Roughness"), t)
    assert p.raw.requires_grad
    loss = (p.to_value() ** 2).sum()
    loss.backward()
    assert p.raw.grad is not None and torch.isfinite(p.raw.grad).all()


def test_parameter_to_blender_clamps():
    t = ParamTransform(lo=0.0, hi=1.0)
    p = Parameter.from_blender_value(0.5, ParamAddress("n", "socket", "Roughness"), t)
    with torch.no_grad():
        p.raw.fill_(5.0)  # out of normalized range
    assert p.to_blender() == pytest.approx(1.0)  # clamped to hi


def test_transform_fitted_widens_and_preserves_value():
    t = ParamTransform(lo=0.0, hi=1.0)
    w = t.fitted([5.0, 5.0, 5.0])
    assert (w.lo, w.hi) == (0.0, 5.0) and w.normalized
    assert t.fitted(0.5) is t                # in-range: transform untouched
    assert t.fitted(-2.0).lo == -2.0         # widens below lo too
    lg = ParamTransform(0.01, 100.0, "log")
    assert not lg.fitted(0.0).normalized     # log space cannot hold 0 -> identity
    assert not ParamTransform(0.0, 1.0).fitted(float("nan")).normalized


def test_parameter_hdr_init_roundtrip_exact():
    """Initial values legally outside the soft box (e.g. HDR emission color
    (5,5,5) with hard_max=None) must survive trace -> zero-step write-back
    exactly: raw in [0,1], clamp_ a no-op, to_blender bit-for-bit."""
    t = ParamTransform(lo=0.0, hi=1.0)
    p = Parameter.from_blender_value(
        [5.0, 5.0, 5.0], ParamAddress("Emission", "socket", "Color"), t, "rgba")
    raw = p.raw.detach()
    assert float(raw.min()) >= 0.0 and float(raw.max()) <= 1.0     # raw in [0, 1]
    assert p.to_blender() == [5.0, 5.0, 5.0]                       # bit-for-bit
    assert torch.equal(p.to_value().detach(), torch.full((3,), 5.0))

    store = ParamStore()
    store.add("p", p)
    store.clamp_()                                                 # no-op at init
    assert torch.equal(p.raw.detach(), raw)
    assert p.to_blender() == [5.0, 5.0, 5.0]

    # The optimizer can still move the value inside the widened box.
    opt = torch.optim.SGD([p.raw], lr=0.05)
    (p.to_value() ** 2).sum().backward()
    assert p.raw.grad is not None and (p.raw.grad != 0).all()
    opt.step()
    store.clamp_()
    moved = p.to_value().detach()
    assert (moved < 5.0).all() and (moved >= 0.0).all()


def test_parameter_mixed_hdr_roundtrip_keeps_finite_bounds():
    """Float32 affine roundoff must not turn a mixed HDR color unbounded."""
    p = Parameter.from_blender_value(
        [5.0, 2.0, 0.1],
        ParamAddress("Emission", "socket", "Color"),
        ParamTransform(lo=0.0, hi=1.0),
        "rgba",
    )

    # 0.1 cannot round-trip bit-exactly through float32 (0.1 / 5) * 5, so this
    # parameter uses Blender-value space.  It must nevertheless retain the
    # widened finite box rather than becoming a fully unbounded identity map.
    assert not p.transform.normalized
    assert p.transform.space == "identity"
    assert (p.transform.lo, p.transform.hi) == (0.0, 5.0)
    assert torch.equal(
        p.to_value().detach(), torch.tensor([5.0, 2.0, 0.1], dtype=torch.float32)
    )
    assert p.to_blender() == torch.tensor(
        [5.0, 2.0, 0.1], dtype=torch.float32
    ).tolist()

    store = ParamStore()
    store.add("p", p)
    initial_raw = p.raw.detach().clone()
    store.clamp_()
    assert torch.equal(p.raw.detach(), initial_raw)

    # Forward and write-back use the same projected Blender-space value after
    # an optimizer overshoot; Blender will not silently clamp something else.
    with torch.no_grad():
        p.raw.copy_(torch.tensor([-1.0, 7.0, 0.25]))
    store.clamp_()
    assert torch.equal(p.to_value().detach(), torch.tensor([0.0, 5.0, 0.25]))
    assert p.to_blender() == [0.0, 5.0, 0.25]


def test_parameter_out_of_range_scalar_and_log():
    p = Parameter.from_blender_value(
        -2.0, ParamAddress("n", "socket", "X"), ParamTransform(0.0, 1.0))
    assert p.to_blender() == -2.0
    assert 0.0 <= float(p.raw.detach()) <= 1.0
    # Log space cannot widen to non-positive values: identity keeps them exact.
    p = Parameter.from_blender_value(
        0.0, ParamAddress("n", "socket", "Scale"), ParamTransform(0.01, 100.0, "log"))
    assert p.to_blender() == 0.0
    p = Parameter.from_blender_value(
        1000.0, ParamAddress("n", "socket", "Scale"), ParamTransform(0.01, 100.0, "log"))
    assert p.to_blender() == 1000.0


def test_widened_transform_gradcheck():
    t = ParamTransform(lo=0.0, hi=1.0).fitted([5.0, 5.0, 5.0])
    raw = torch.rand(3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(t.to_value, (raw,), eps=1e-6, atol=1e-8)


def test_parameter_vector():
    t = ParamTransform(lo=-10.0, hi=10.0)
    p = Parameter.from_blender_value([1.0, 2.0, 3.0],
                                     ParamAddress("m", "socket", "Scale"), t, dtype="vec3")
    val = p.to_value()
    assert val.shape == (3,)
    assert torch.allclose(val, torch.tensor([1.0, 2.0, 3.0]), atol=1e-4)


# ------------------------------------------------------------------ store


def test_param_store_roundtrip_and_clamp():
    store = ParamStore()
    t = ParamTransform(lo=0.0, hi=1.0)
    store.add("p0", Parameter.from_blender_value(0.5, ParamAddress("n", "socket", "R"), t))
    assert "p0" in store and len(store) == 1
    assert len(list(store.tensors())) == 1

    sd = store.state_dict()
    with torch.no_grad():
        store["p0"].raw.fill_(2.0)
    store.clamp_()
    assert float(store["p0"].raw) == pytest.approx(1.0)  # clamped to [0,1]

    store.load_state_dict(sd)
    assert float(store["p0"].raw) == pytest.approx(0.5)
