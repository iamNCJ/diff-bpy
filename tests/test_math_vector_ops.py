"""Known-value + gradient tests for the newly-added Math / Vector Math operations.

Domain-guard semantics (POWER / LOGARITHM / ARCSINE / ARCCOSINE / COMPARE)
follow EEVEE's GLSL, which only runs for spatially varying inputs: EEVEE
constant-folds all-constant node graphs on the CPU with *different* semantics
(e.g. folded ``asin(2)`` is pi/2, GLSL gives 0). The bpy alignment tests below
therefore route every probed value through ``floor(Generated.x) + value`` so
the GPU path is exercised, matching what this package implements.
"""

import math

import numpy as np
import pytest
import torch

from diff_bpy.nodes.converter import math_node
from diff_bpy.nodes.vector_math import vector_math


def _m(op, a, b=0.0, c=0.0):
    out = math_node(
        {"Value": torch.tensor([float(a)]),
         "Value_001": torch.tensor([float(b)]),
         "Value_002": torch.tensor([float(c)])},
        {"operation": op}, None)["Value"]
    return float(out)


def test_new_math_ops_values():
    assert _m("COMPARE", 1.0, 1.05, 0.1) == 1.0
    assert _m("COMPARE", 1.0, 1.5, 0.1) == 0.0
    assert _m("TRUNC", 1.7) == 1.0
    assert _m("TRUNC", -1.7) == -1.0
    assert _m("FLOORED_MODULO", -1.0, 3.0) == pytest.approx(2.0)
    assert _m("FLOORED_MODULO", 1.0, 0.0) == 0.0  # divide-by-zero guard
    assert _m("SNAP", 1.3, 0.5) == pytest.approx(1.0)
    assert _m("WRAP", 7.0, 5.0, 1.0) == pytest.approx(3.0)  # wrap 7 into [1,5)
    assert _m("PINGPONG", 0.5, 1.0) == pytest.approx(0.5)
    assert _m("ARCSINE", 1.0) == pytest.approx(math.pi / 2)
    assert _m("ARCCOSINE", 1.0) == pytest.approx(0.0, abs=1e-6)
    assert _m("ARCTANGENT", 1.0) == pytest.approx(math.pi / 4)
    assert _m("SINH", 0.0) == pytest.approx(0.0)
    assert _m("COSH", 0.0) == pytest.approx(1.0)
    assert _m("TANH", 0.0) == pytest.approx(0.0)
    assert _m("RADIANS", 180.0) == pytest.approx(math.pi)
    assert _m("DEGREES", math.pi) == pytest.approx(180.0)
    # SMOOTH_MIN/MAX collapse to min/max when c == 0.
    assert _m("SMOOTH_MIN", 2.0, 3.0, 0.0) == pytest.approx(2.0)
    assert _m("SMOOTH_MAX", 2.0, 3.0, 0.0) == pytest.approx(3.0)


def test_new_math_ops_gradcheck():
    a = torch.rand(4, 1, dtype=torch.float64, requires_grad=True) + 0.1
    for op in ("SINH", "TANH", "RADIANS", "ARCTANGENT", "COSH"):
        f = lambda x, op=op: math_node({"Value": x}, {"operation": op}, None)["Value"]
        assert torch.autograd.gradcheck(f, (a,), eps=1e-6, atol=1e-4)


# ---------------------------------------------------------------------------
# EEVEE GLSL domain-guard semantics (audit findings #42-#45).
# Every pinned value below was verified against a varying-input EEVEE 5.1.2
# oracle render (constant inputs are folded on the CPU with other semantics).
# ---------------------------------------------------------------------------


def test_math_power_glsl_compatible_pow():
    # GLSL math_power: a >= 0 -> compatible_pow(a, b); a < 0 -> exponents
    # within 0.001 of an integer are rounded, everything else returns 0.
    assert _m("POWER", 2.0, 3.0) == pytest.approx(8.0)
    assert _m("POWER", 2.0, -3.0) == pytest.approx(0.125)
    assert _m("POWER", -2.0, 3.0) == pytest.approx(-8.0)   # odd int: sign kept
    assert _m("POWER", -2.0, 2.0) == pytest.approx(4.0)    # even int: positive
    assert _m("POWER", -2.0, -3.0) == pytest.approx(-0.125)
    assert _m("POWER", -2.0, 2.5) == 0.0                   # non-integer -> 0
    assert _m("POWER", -2.0, 2.0004) == pytest.approx(4.0)  # near-int band rounds
    assert _m("POWER", 0.0, -1.0) == 0.0   # finding #44: 0^negative -> 0
    assert _m("POWER", 0.0, 0.5) == 0.0    # 0^positive -> 0
    assert _m("POWER", 0.0, 0.0) == 1.0    # 0^0 -> 1
    assert _m("POWER", -2.0, 0.0) == 1.0   # b == 0 -> 1 for any base


def test_math_power_edge_gradients_finite():
    # 0^negative is the discarded branch; its grads must be 0, never NaN/inf.
    a = torch.tensor([0.0], requires_grad=True)
    b = torch.tensor([-4.0], requires_grad=True)
    math_node({"Value": a, "Value_001": b}, {"operation": "POWER"}, None)["Value"].backward()
    assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()


def test_math_power_gradcheck():
    # Positive-base region: smooth in both a and b.
    a = torch.rand(4, 1, dtype=torch.float64, requires_grad=True) + 0.5
    b = torch.rand(4, 1, dtype=torch.float64, requires_grad=True) * 1.5 + 0.2
    f = lambda x, y: math_node({"Value": x, "Value_001": y}, {"operation": "POWER"}, None)["Value"]
    assert torch.autograd.gradcheck(f, (a, b), eps=1e-6, atol=1e-4)
    # Negative-base / integer-exponent region: smooth in a (b held fixed).
    an = -(torch.rand(4, 1, dtype=torch.float64, requires_grad=True) + 1.0)
    bn = torch.full((4, 1), 3.0, dtype=torch.float64)
    g = lambda x: math_node({"Value": x, "Value_001": bn}, {"operation": "POWER"}, None)["Value"]
    assert torch.autograd.gradcheck(g, (an,), eps=1e-6, atol=1e-4)


def test_math_logarithm_domain_guard():
    # GLSL math_logarithm: 0 unless a > 0 and b > 0 (finding #42).
    assert _m("LOGARITHM", 8.0, 2.0) == pytest.approx(3.0, abs=1e-6)
    assert _m("LOGARITHM", -1.0, 2.0) == 0.0
    assert _m("LOGARITHM", 0.0, 2.0) == 0.0
    assert _m("LOGARITHM", 8.0, -2.0) == 0.0
    assert _m("LOGARITHM", 8.0, 0.0) == 0.0


def test_math_logarithm_guard_gradients_finite():
    a = torch.tensor([-1.0], requires_grad=True)
    b = torch.tensor([2.0], requires_grad=True)
    math_node({"Value": a, "Value_001": b}, {"operation": "LOGARITHM"}, None)["Value"].backward()
    assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()


def test_math_logarithm_gradcheck():
    a = torch.rand(4, 1, dtype=torch.float64, requires_grad=True) + 1.5
    b = torch.rand(4, 1, dtype=torch.float64, requires_grad=True) + 1.5
    f = lambda x, y: math_node({"Value": x, "Value_001": y}, {"operation": "LOGARITHM"}, None)["Value"]
    assert torch.autograd.gradcheck(f, (a, b), eps=1e-6, atol=1e-4)


def test_math_arcsine_arccosine_out_of_domain():
    # GLSL returns 0 for |a| > 1 (finding #43; Cycles clamps instead).
    assert _m("ARCSINE", 2.0) == 0.0
    assert _m("ARCSINE", -2.0) == 0.0
    assert _m("ARCCOSINE", 2.0) == 0.0
    assert _m("ARCCOSINE", -2.0) == 0.0
    # In-domain values are untouched, including the +/-1 endpoints.
    assert _m("ARCSINE", 0.5) == pytest.approx(math.asin(0.5))
    assert _m("ARCCOSINE", -1.0) == pytest.approx(math.pi)
    a = torch.tensor([2.0], requires_grad=True)
    math_node({"Value": a}, {"operation": "ARCSINE"}, None)["Value"].backward()
    assert torch.isfinite(a.grad).all()


def test_math_arcsine_arccosine_gradcheck():
    a = torch.rand(4, 1, dtype=torch.float64, requires_grad=True) * 1.6 - 0.8
    for op in ("ARCSINE", "ARCCOSINE"):
        f = lambda x, op=op: math_node({"Value": x}, {"operation": op}, None)["Value"]
        assert torch.autograd.gradcheck(f, (a,), eps=1e-6, atol=1e-4)


def test_math_compare_epsilon_floor():
    # GLSL math_compare: abs(a - b) <= max(c, 1e-5) (finding #45).
    assert _m("COMPARE", 1.0, 1.000001, 0.0) == 1.0  # inside the 1e-5 floor
    assert _m("COMPARE", 1.0, 1.00002, 0.0) == 0.0   # outside the floor
    assert _m("COMPARE", 1.0, 1.000001, -5.0) == 1.0  # negative eps floors too


# ---------------------------------------------------------------------------
# bpy EEVEE alignment for the domain-guard semantics.
#
# Two traps these tests are engineered around:
#  * EEVEE constant-folds all-constant graphs on the CPU, whose math
#    (safe_powf / clamped asin / FLT_EPSILON compare / safe_divide map range)
#    differs from the GLSL. Inputs are therefore routed through
#    floor(Generated.x) + value so the GLSL runs per pixel.
#  * The tracer normalizes unconnected socket constants into [0,1] raws over
#    the +/-10000 soft range, quantizing them by up to ~1e-3. All
#    branch-critical constants below are chosen from the exactly
#    round-tripping set (0, +/-1, +/-2, 1.5, 2.5, 0.25, 0.125, -20, ...).
# ---------------------------------------------------------------------------


def _varying_scalar(nt, value):
    """A per-pixel scalar equal to ``value`` over the whole plane interior."""
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    fl = nt.nodes.new("ShaderNodeMath")
    fl.operation = "FLOOR"
    nt.links.new(sep.outputs["X"], fl.inputs[0])
    add = nt.nodes.new("ShaderNodeMath")
    add.operation = "ADD"
    nt.links.new(fl.outputs["Value"], add.inputs[0])
    add.inputs[1].default_value = value
    return add.outputs["Value"]


def _scalar_ramp(nt, scale, offset):
    """Generated.x remapped to [offset, scale + offset): a wide varying ramp.

    Use exactly round-tripping scale/offset so the forward and EEVEE evaluate
    the identical ramp (no parameter-quantization branch flips).
    """
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    mad = nt.nodes.new("ShaderNodeMath")
    mad.operation = "MULTIPLY_ADD"
    nt.links.new(sep.outputs["X"], mad.inputs[0])
    mad.inputs[1].default_value = scale
    mad.inputs[2].default_value = offset
    return mad.outputs["Value"]


def _run_math_alignment(op, a_socket_fn, b=None, c=None, remap=None):
    """Render Math(op) of a varying input vs the forward; assert closeness."""
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    res = 32

    def build(nt):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation = op
        nt.links.new(a_socket_fn(nt), n.inputs[0])
        if b is not None:
            n.inputs[1].default_value = b
        if c is not None:
            n.inputs[2].default_value = c
        src = n.outputs["Value"]
        if remap is not None:
            mul, add = remap
            r = nt.nodes.new("ShaderNodeMath")
            r.operation = "MULTIPLY_ADD"
            nt.links.new(src, r.inputs[0])
            r.inputs[1].default_value = mul
            r.inputs[2].default_value = add
            src = r.outputs["Value"]
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(src, em.inputs["Color"])
        em.inputs["Strength"].default_value = 1.0
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ref = render_material(mat, CanonicalScene(resolution=res))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=res)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    gap = float(np.abs(ours[2:-2, 2:-2] - ref[2:-2, 2:-2]).max())
    assert gap < 3e-3, f"Math {op}: interior max diff {gap}"


@pytest.mark.bpy
def test_math_power_zero_base_negative_exponent_alignment():
    """#44: POWER 0^-1 must render 0 on the EEVEE GLSL path (was 1e12)."""
    _run_math_alignment("POWER", lambda nt: _varying_scalar(nt, 0.0), b=-1.0)


@pytest.mark.bpy
def test_math_power_negative_base_alignment():
    """POWER over a [-1, 1) ramp with exponent 2.5: the negative-base region
    is 0 (non-integer exponent), the positive region is a^2.5 (continuous)."""
    _run_math_alignment("POWER", lambda nt: _scalar_ramp(nt, 2.0, -1.0), b=2.5)


@pytest.mark.bpy
def test_math_logarithm_domain_alignment():
    """#42: LOGARITHM of a [-1, 1) ramp (base 0.25) is 0 on a <= 0 and
    -log2(a)/2 > 0 on a > 0 (so no remap is needed)."""
    _run_math_alignment("LOGARITHM", lambda nt: _scalar_ramp(nt, 2.0, -1.0), b=0.25)


@pytest.mark.bpy
def test_math_arcsine_out_of_domain_alignment():
    """#43: ARCSINE over [-1, 1.5) is 0 above 1, asin inside the domain."""
    _run_math_alignment("ARCSINE", lambda nt: _scalar_ramp(nt, 2.5, -1.0),
                        remap=(0.25, 1.0))


@pytest.mark.bpy
def test_math_arccosine_out_of_domain_alignment():
    """#43: ARCCOSINE over [-1.5, 1) is 0 below -1 (where the old clamp gave
    pi, so this range discriminates), acos in [0, pi] inside the domain."""
    _run_math_alignment("ARCCOSINE", lambda nt: _scalar_ramp(nt, 2.5, -1.5))


@pytest.mark.bpy
def test_math_compare_epsilon_floor_alignment():
    """#45: COMPARE(a, a + 2^-20, Epsilon=0) renders 1 via the 1e-5 GLSL floor.

    The 2^-20 delta is *computed in the graph* from exactly-representable
    params (POWER(2, -20)) and added to the shared varying ``a``, so the
    forward sees the same sub-1e-5 difference EEVEE does; without the epsilon
    floor the forward would output 0 and the render 1.
    """
    def build_a_and_compare(nt):
        a = _varying_scalar(nt, 1.0)
        delta = nt.nodes.new("ShaderNodeMath")
        delta.operation = "POWER"
        delta.inputs[0].default_value = 2.0
        delta.inputs[1].default_value = -20.0
        b = nt.nodes.new("ShaderNodeMath")
        b.operation = "ADD"
        nt.links.new(a, b.inputs[0])
        nt.links.new(delta.outputs["Value"], b.inputs[1])
        cmp_node = nt.nodes.new("ShaderNodeMath")
        cmp_node.operation = "COMPARE"
        nt.links.new(a, cmp_node.inputs[0])
        nt.links.new(b.outputs["Value"], cmp_node.inputs[1])
        cmp_node.inputs[2].default_value = 0.0
        return cmp_node.outputs["Value"]

    _run_math_alignment_custom(build_a_and_compare)


def _run_math_alignment_custom(socket_fn):
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    res = 32

    def build(nt):
        src = socket_fn(nt)
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(src, em.inputs["Color"])
        em.inputs["Strength"].default_value = 1.0
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ref = render_material(mat, CanonicalScene(resolution=res))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=res)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    gap = float(np.abs(ours[2:-2, 2:-2] - ref[2:-2, 2:-2]).max())
    assert gap < 3e-3, f"interior max diff {gap}"


@pytest.mark.bpy
def test_vector_math_power_glsl_alignment():
    """#40: VectorMath POWER is componentwise compatible_pow on the GLSL path.

    Base ramps over [-1, 1) per component (z pinned at -1); exponents
    (2, 0.5, 3) cover the even-integer, non-integer (sign-flipping -sqrt|a|)
    and odd-integer branches. Output remapped by 0.25 then +1 to stay positive.
    """
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        ramp = nt.nodes.new("ShaderNodeVectorMath")
        ramp.operation = "MULTIPLY_ADD"
        nt.links.new(tc.outputs["Generated"], ramp.inputs[0])
        ramp.inputs[1].default_value = (2.0, 2.0, 2.0)
        ramp.inputs[2].default_value = (-1.0, -1.0, -1.0)
        p = nt.nodes.new("ShaderNodeVectorMath")
        p.operation = "POWER"
        nt.links.new(ramp.outputs["Vector"], p.inputs[0])
        p.inputs[1].default_value = (2.0, 0.5, 3.0)
        r = nt.nodes.new("ShaderNodeVectorMath")
        r.operation = "MULTIPLY_ADD"
        nt.links.new(p.outputs["Vector"], r.inputs[0])
        r.inputs[1].default_value = (0.25, 0.25, 0.25)
        r.inputs[2].default_value = (1.0, 1.0, 1.0)
        return r.outputs["Vector"]

    _run_math_alignment_custom(build)


@pytest.mark.bpy
def test_vector_math_modulo_zero_divisor_alignment():
    """#41: VectorMath MODULO with a zero z-divisor renders 0 on z."""
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        ramp = nt.nodes.new("ShaderNodeVectorMath")
        ramp.operation = "MULTIPLY_ADD"
        nt.links.new(tc.outputs["Generated"], ramp.inputs[0])
        ramp.inputs[1].default_value = (2.0, 2.0, 2.0)
        ramp.inputs[2].default_value = (-1.0, -1.0, -1.0)
        m = nt.nodes.new("ShaderNodeVectorMath")
        m.operation = "MODULO"
        nt.links.new(ramp.outputs["Vector"], m.inputs[0])
        m.inputs[1].default_value = (0.7, 0.4, 0.0)
        r = nt.nodes.new("ShaderNodeVectorMath")
        r.operation = "MULTIPLY_ADD"
        nt.links.new(m.outputs["Vector"], r.inputs[0])
        r.inputs[1].default_value = (0.25, 0.25, 0.25)
        r.inputs[2].default_value = (1.0, 1.0, 1.0)
        return r.outputs["Vector"]

    _run_math_alignment_custom(build)


def _vm(op, a, b=(0, 0, 0), c=(0, 0, 0), scale=1.0):
    return vector_math(
        {"Vector": torch.tensor([a], dtype=torch.float32),
         "Vector_001": torch.tensor([b], dtype=torch.float32),
         "Vector_002": torch.tensor([c], dtype=torch.float32),
         "Scale": torch.tensor([[scale]], dtype=torch.float32)},
        {"operation": op}, None)


def test_new_vector_ops_values():
    assert torch.allclose(_vm("MULTIPLY_ADD", (2, 3, 4), (2, 2, 2), (1, 1, 1))["Vector"],
                          torch.tensor([[5.0, 7.0, 9.0]]))
    assert torch.allclose(_vm("SIGN", (-2, 0, 3))["Vector"],
                          torch.tensor([[-1.0, 0.0, 1.0]]))
    assert torch.allclose(_vm("POWER", (2, 3, 4), (2, 2, 2))["Vector"],
                          torch.tensor([[4.0, 9.0, 16.0]]))
    # faceforward: dot(reference, incident) >= 0 -> flip the vector.
    assert torch.allclose(_vm("FACEFORWARD", (0, 0, 1), (0, 0, 1), (0, 0, 1))["Vector"],
                          torch.tensor([[0.0, 0.0, -1.0]]))


def test_vector_power_compatible_pow():
    """VectorMath POWER is componentwise GLSL compatible_pow (finding #40).

    Unlike the scalar Math node it has no negative-base/non-integer-exponent
    zeroing: EEVEE renders (-2)^0.5 = -sqrt(2) (verified with a varying-input
    oracle render; the audit's CPU-API expectation of 0 does not match EEVEE).
    """
    assert torch.allclose(_vm("POWER", (-2, -3, -2), (2, 2, -3))["Vector"],
                          torch.tensor([[4.0, 9.0, -0.125]]))
    assert torch.allclose(_vm("POWER", (-2, -2, 4), (3, 0.5, 0.5))["Vector"],
                          torch.tensor([[-8.0, -math.sqrt(2.0), 2.0]]))
    # x == 0 -> 0 (even for negative exponents); y == 0 -> 1 for any base.
    assert torch.allclose(_vm("POWER", (0, 0, -2), (-1, 0, 0))["Vector"],
                          torch.tensor([[0.0, 1.0, 1.0]]))
    out = _vm("POWER", (-2, -2, -2), (0.5, 2.5, -1.5))["Vector"]
    expected = torch.tensor([[-math.sqrt(2.0), -2.0 ** 2.5, -2.0 ** -1.5]])
    assert torch.allclose(out, expected)


def test_vector_power_gradcheck():
    # Positive-base region: smooth in both a and b.
    a = torch.rand(2, 3, dtype=torch.float64, requires_grad=True) + 0.5
    b = torch.rand(2, 3, dtype=torch.float64, requires_grad=True) * 1.5 + 0.2
    f = lambda x, y: vector_math({"Vector": x, "Vector_001": y}, {"operation": "POWER"}, None)["Vector"]
    assert torch.autograd.gradcheck(f, (a, b), eps=1e-6, atol=1e-4)
    # Negative-base region with a fixed non-integer exponent: the GLSL value
    # is -|a|^b there, smooth in a.
    an = -(torch.rand(2, 3, dtype=torch.float64, requires_grad=True) + 1.0)
    bn = torch.full((2, 3), 2.5, dtype=torch.float64)
    g = lambda x: vector_math({"Vector": x, "Vector_001": bn}, {"operation": "POWER"}, None)["Vector"]
    assert torch.autograd.gradcheck(g, (an,), eps=1e-6, atol=1e-4)


def test_vector_power_zero_base_gradients_finite():
    a = torch.tensor([[0.0, 0.0, 2.0]], requires_grad=True)
    b = torch.tensor([[-4.0, 0.5, 2.0]], requires_grad=True)
    out = _run_grad_power(a, b)
    out.sum().backward()
    assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()


def _run_grad_power(a, b):
    return vector_math({"Vector": a, "Vector_001": b}, {"operation": "POWER"}, None)["Vector"]


def test_vector_modulo_zero_divisor_gradients_finite():
    """Finding #41: a zero divisor component must not poison b.grad with NaN."""
    a = torch.tensor([[1.0, 2.0, 3.0]])
    b = torch.tensor([[2.0, 0.0, 2.0]], requires_grad=True)
    out = vector_math({"Vector": a, "Vector_001": b}, {"operation": "MODULO"}, None)["Vector"]
    assert torch.allclose(out, torch.tensor([[1.0, 0.0, 1.0]]))
    out.sum().backward()
    assert torch.isfinite(b.grad).all(), b.grad
    # d fmod(a,b)/db = -trunc(a/b) on the active components, 0 on the guarded one.
    assert torch.allclose(b.grad, torch.tensor([[0.0, 0.0, -1.0]]))
