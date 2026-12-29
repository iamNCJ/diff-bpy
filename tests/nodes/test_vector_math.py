"""Tests for the ShaderNodeVectorMath forward.

Covers:
  (a) pure-torch known-value assertions for every supported operation,
  (b) ``torch.autograd.gradcheck`` on differentiable ops (float64, CPU),
  (c) a bpy-marked alignment test against the Blender oracle.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from diff_bpy.nodes.vector_math import vector_math


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(op, a=None, b=None, c=None, scale=None):
    """Invoke the forward with optional inputs and the given operation."""
    ins = {}
    if a is not None:
        ins["Vector"] = a
    if b is not None:
        ins["Vector_001"] = b
    if c is not None:
        ins["Vector_002"] = c
    if scale is not None:
        ins["Scale"] = scale
    return vector_math(ins, {"operation": op}, None)


A = torch.tensor([[1.0, 2.0, 3.0]])
B = torch.tensor([[4.0, 5.0, 6.0]])


# ---------------------------------------------------------------------------
# (a) Pure-torch known-value assertions
# ---------------------------------------------------------------------------

def test_output_keys_and_shapes():
    out = _run("ADD", A, B)
    assert set(out.keys()) == {"Vector", "Value"}
    assert out["Vector"].shape == (1, 3)
    assert out["Value"].shape == (1, 1)


def test_add_subtract_multiply():
    assert torch.allclose(_run("ADD", A, B)["Vector"], torch.tensor([[5.0, 7.0, 9.0]]))
    assert torch.allclose(_run("SUBTRACT", A, B)["Vector"], torch.tensor([[-3.0, -3.0, -3.0]]))
    assert torch.allclose(_run("MULTIPLY", A, B)["Vector"], torch.tensor([[4.0, 10.0, 18.0]]))


def test_vector_ops_zero_value_output():
    # Vector-producing ops keep the scalar Value output at 0.
    for op in ("ADD", "SUBTRACT", "MULTIPLY", "CROSS_PRODUCT", "NORMALIZE", "ABSOLUTE"):
        out = _run(op, A, B)
        assert torch.allclose(out["Value"], torch.zeros(1, 1)), op


def test_scalar_ops_zero_vector_output():
    # Scalar-producing ops keep the Vector output at (0,0,0).
    for op in ("DOT_PRODUCT", "DISTANCE", "LENGTH"):
        out = _run(op, A, B)
        assert torch.allclose(out["Vector"], torch.zeros(1, 3)), op


def test_divide_guarded():
    b = torch.tensor([[0.0, 2.0, 0.0]])
    out = _run("DIVIDE", A, b)["Vector"]
    # Division by zero yields 0 componentwise (Blender safe_divide).
    assert torch.allclose(out, torch.tensor([[0.0, 1.0, 0.0]]))


def test_cross_product():
    out = _run("CROSS_PRODUCT", A, B)["Vector"]
    assert torch.allclose(out, torch.tensor([[-3.0, 6.0, -3.0]]))


def _manual_cross(a, b):
    """Componentwise cross product of two already-broadcast (...,3) tensors."""
    return torch.stack(
        (
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ),
        dim=-1,
    )


def test_cross_product_mixed_ndim_broadcast():
    # Regression: torch.linalg.cross refuses mixed-ndim inputs, which is
    # exactly what a linked per-pixel field (H,W,3) crossed with an unlinked
    # (3,) socket default produces. The forward must broadcast first.
    torch.manual_seed(0)
    field = torch.randn(4, 5, 3)
    const = torch.tensor([0.2, -0.7, 0.4])
    fe, ce = torch.broadcast_tensors(field, const)

    out = _run("CROSS_PRODUCT", field, const)["Vector"]
    assert out.shape == (4, 5, 3)
    assert torch.allclose(out, _manual_cross(fe, ce))

    # Mirrored orientation: (3,) constant crossed with the per-pixel field.
    rout = _run("CROSS_PRODUCT", const, field)["Vector"]
    assert rout.shape == (4, 5, 3)
    assert torch.allclose(rout, _manual_cross(ce, fe))


def test_dot_product():
    out = _run("DOT_PRODUCT", A, B)["Value"]
    assert torch.allclose(out, torch.tensor([[32.0]]))


def test_distance_and_length():
    assert torch.allclose(_run("LENGTH", A)["Value"], torch.tensor([[math.sqrt(14.0)]]))
    assert torch.allclose(_run("DISTANCE", A, B)["Value"], torch.tensor([[math.sqrt(27.0)]]))


def test_scale():
    out = _run("SCALE", A, scale=torch.tensor([[2.0]]))["Vector"]
    assert torch.allclose(out, torch.tensor([[2.0, 4.0, 6.0]]))


def test_scale_default_is_one():
    # When Scale is absent it defaults to 1.0 -> identity.
    out = _run("SCALE", A)["Vector"]
    assert torch.allclose(out, A)


def test_normalize_and_zero_safe():
    out = _run("NORMALIZE", A)["Vector"]
    assert torch.allclose(out, A / math.sqrt(14.0))
    # Zero vector normalizes to zero (no NaN).
    zout = _run("NORMALIZE", torch.zeros(1, 3))["Vector"]
    assert torch.allclose(zout, torch.zeros(1, 3))
    assert not torch.isnan(zout).any()


def test_absolute_min_max():
    a = torch.tensor([[-1.0, 2.0, -3.0]])
    b = torch.tensor([[0.0, 5.0, -1.0]])
    assert torch.allclose(_run("ABSOLUTE", a)["Vector"], torch.tensor([[1.0, 2.0, 3.0]]))
    assert torch.allclose(_run("MINIMUM", a, b)["Vector"], torch.tensor([[-1.0, 2.0, -3.0]]))
    assert torch.allclose(_run("MAXIMUM", a, b)["Vector"], torch.tensor([[0.0, 5.0, -1.0]]))


def test_floor_ceil_fraction():
    a = torch.tensor([[1.7, -1.3, 2.0]])
    assert torch.allclose(_run("FLOOR", a)["Vector"], torch.tensor([[1.0, -2.0, 2.0]]))
    assert torch.allclose(_run("CEIL", a)["Vector"], torch.tensor([[2.0, -1.0, 2.0]]))
    # FRACTION = a - floor(a), always in [0,1).
    assert torch.allclose(_run("FRACTION", a)["Vector"], a - torch.floor(a))


def test_round():
    # ROUND is new in Blender 5.1; dispatches to torch.round (half-to-even, the
    # same choice the Math node makes in converter.py).
    a = torch.tensor([[1.7, -1.3, 2.4]])
    assert torch.allclose(_run("ROUND", a)["Vector"], torch.tensor([[2.0, -1.0, 2.0]]))
    assert torch.allclose(_run("ROUND", a)["Vector"], torch.round(a))


def test_modulo_guarded():
    a = torch.tensor([[5.0, -5.0, 5.0]])
    b = torch.tensor([[3.0, 3.0, 0.0]])
    out = _run("MODULO", a, b)["Vector"]
    # fmod keeps the sign of the dividend; divisor 0 -> 0.
    assert torch.allclose(out, torch.tensor([[2.0, -2.0, 0.0]]))


def test_snap():
    a = torch.tensor([[5.3, -5.3, 1.0]])
    b = torch.tensor([[2.0, 2.0, 0.0]])
    out = _run("SNAP", a, b)["Vector"]
    # floor(a/b)*b componentwise; divisor 0 -> 0.
    assert torch.allclose(out, torch.tensor([[4.0, -6.0, 0.0]]))


def test_wrap():
    a = torch.tensor([[5.5, -0.5, 3.0]])
    b = torch.tensor([[3.0, 3.0, 3.0]])  # max
    c = torch.tensor([[1.0, 1.0, 3.0]])  # min (last range is zero)
    out = _run("WRAP", a, b, c)["Vector"]
    rng = b - c
    expected = a - rng * torch.floor((a - c) / torch.where(rng == 0, torch.ones_like(rng), rng))
    expected = torch.where(rng == 0, c, expected)
    assert torch.allclose(out, expected)
    # The last component had zero range -> equals c.
    assert torch.allclose(out[..., 2], c[..., 2])


def test_project():
    out = _run("PROJECT", A, B)["Vector"]
    expected = (torch.dot(A[0], B[0]) / torch.dot(B[0], B[0])) * B[0]
    assert torch.allclose(out, expected.unsqueeze(0))
    # Zero second vector -> zero projection (guarded).
    zout = _run("PROJECT", A, torch.zeros(1, 3))["Vector"]
    assert torch.allclose(zout, torch.zeros(1, 3))


def test_reflect_normalizes_second_vector():
    # Blender reflects A about the *normalized* B.
    av = np.array([1.0, 2.0, 3.0])
    bv = np.array([4.0, 5.0, 6.0])
    n = bv / np.linalg.norm(bv)
    expected = av - 2.0 * np.dot(av, n) * n
    out = _run("REFLECT", A, B)["Vector"]
    assert torch.allclose(out, torch.tensor([expected], dtype=torch.float32), atol=1e-6)


def test_reflect_about_axis():
    # Reflecting about a unit axis flips that component's sign.
    a = torch.tensor([[1.0, 2.0, 3.0]])
    axis = torch.tensor([[1.0, 0.0, 0.0]])
    out = _run("REFLECT", a, axis)["Vector"]
    assert torch.allclose(out, torch.tensor([[-1.0, 2.0, 3.0]]))


def test_trig_ops():
    a = torch.tensor([[0.0, math.pi / 2.0, math.pi / 4.0]])
    assert torch.allclose(_run("SINE", a)["Vector"], torch.sin(a))
    assert torch.allclose(_run("COSINE", a)["Vector"], torch.cos(a))
    assert torch.allclose(_run("TANGENT", a)["Vector"], torch.tan(a))


def test_broadcasting_spatial_dims():
    # The forward must respect leading spatial dims (H,W,3) and (H,W,1).
    a = torch.randn(4, 5, 3)
    b = torch.randn(4, 5, 3)
    out = _run("ADD", a, b)
    assert out["Vector"].shape == (4, 5, 3)
    assert out["Value"].shape == (4, 5, 1)
    assert torch.allclose(out["Vector"], a + b)
    sc = torch.randn(4, 5, 1)
    sout = _run("SCALE", a, scale=sc)["Vector"]
    assert sout.shape == (4, 5, 3)
    assert torch.allclose(sout, a * sc)


# ---------------------------------------------------------------------------
# (b) Autograd gradcheck on differentiable operations
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "op,scalar_out,with_scale,nargs",
    [
        ("ADD", False, False, 2),
        ("SUBTRACT", False, False, 2),
        ("MULTIPLY", False, False, 2),
        ("DIVIDE", False, False, 2),
        ("CROSS_PRODUCT", False, False, 2),
        ("PROJECT", False, False, 2),
        ("REFLECT", False, False, 2),
        ("DOT_PRODUCT", True, False, 2),
        ("DISTANCE", True, False, 2),
        ("LENGTH", True, False, 1),
        ("SCALE", False, True, 1),
        ("NORMALIZE", False, False, 1),
        ("SINE", False, False, 1),
        ("COSINE", False, False, 1),
        ("TANGENT", False, False, 1),
    ],
)
def test_gradcheck(op, scalar_out, with_scale, nargs):
    torch.manual_seed(0)
    # Use a non-degenerate base point (positive second vector) so guarded
    # branches stay on the smooth path.
    a = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    b = torch.randn(2, 3, dtype=torch.float64).abs() + 1.0
    b.requires_grad_(True)
    scale = torch.randn(2, 1, dtype=torch.float64, requires_grad=True)

    def f(*args):
        if with_scale:
            ins = {"Vector": args[0], "Scale": args[1]}
        elif nargs == 2:
            ins = {"Vector": args[0], "Vector_001": args[1]}
        else:
            ins = {"Vector": args[0]}
        out = vector_math(ins, {"operation": op}, None)
        return out["Value"] if scalar_out else out["Vector"]

    if with_scale:
        args = (a, scale)
    elif nargs == 2:
        args = (a, b)
    else:
        args = (a,)

    assert torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-5)


def test_gradcheck_cross_product_broadcast():
    # Gradients must flow through the mixed-ndim CROSS_PRODUCT path, including
    # the reduction of the broadcast back onto the smaller (3,) operand.
    torch.manual_seed(0)
    a = torch.randn(2, 2, 3, dtype=torch.float64, requires_grad=True)
    b = torch.randn(3, dtype=torch.float64, requires_grad=True)

    def f(x, y):
        ins = {"Vector": x, "Vector_001": y}
        return vector_math(ins, {"operation": "CROSS_PRODUCT"}, None)["Vector"]

    assert torch.autograd.gradcheck(f, (a, b), eps=1e-6, atol=1e-5)


# ---------------------------------------------------------------------------
# (c) bpy alignment test (skipped unless bpy is importable)
# ---------------------------------------------------------------------------

bpy = pytest.importorskip("bpy")


def _make_emission_material(node_builder):
    """Build a material whose emission color is driven by ``node_builder``."""
    import bpy as _bpy

    mat = _bpy.data.materials.new("TestMat")
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emis = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])

    src = node_builder(nt)
    nt.links.new(src, emis.inputs["Color"])
    return mat


def _render_and_compare(mat, atol=5e-3):
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    res = 64
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=res)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=res))
    a = ref[2:-2, 2:-2, :]
    b = ours[2:-2, 2:-2, :]
    np.testing.assert_allclose(b, a, atol=atol)


@pytest.mark.bpy
def test_vector_math_add_alignment():
    """VectorMath ADD with a spatially varying Generated input aligns."""

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n = nt.nodes.new("ShaderNodeVectorMath")
        n.operation = "ADD"
        nt.links.new(tc.outputs["Generated"], n.inputs[0])
        n.inputs[1].default_value = (0.1, 0.2, 0.3)
        return n.outputs["Vector"]

    mat = _make_emission_material(build)
    _render_and_compare(mat)


@pytest.mark.bpy
def test_vector_math_scale_alignment():
    """VectorMath SCALE of the Generated coordinate by a constant aligns."""

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n = nt.nodes.new("ShaderNodeVectorMath")
        n.operation = "SCALE"
        nt.links.new(tc.outputs["Generated"], n.inputs[0])
        n.inputs["Scale"].default_value = 0.5
        return n.outputs["Vector"]

    mat = _make_emission_material(build)
    _render_and_compare(mat)


@pytest.mark.bpy
def test_vector_math_fraction_alignment():
    """VectorMath FRACTION of a scaled Generated coordinate aligns."""

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        scale = nt.nodes.new("ShaderNodeVectorMath")
        scale.operation = "SCALE"
        nt.links.new(tc.outputs["Generated"], scale.inputs[0])
        scale.inputs["Scale"].default_value = 3.0
        frac = nt.nodes.new("ShaderNodeVectorMath")
        frac.operation = "FRACTION"
        nt.links.new(scale.outputs["Vector"], frac.inputs[0])
        return frac.outputs["Vector"]

    mat = _make_emission_material(build)
    _render_and_compare(mat)


@pytest.mark.bpy
def test_vector_math_distance_alignment():
    """VectorMath DISTANCE (scalar Value output) aligns; fed as a gray color."""

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n = nt.nodes.new("ShaderNodeVectorMath")
        n.operation = "DISTANCE"
        nt.links.new(tc.outputs["Generated"], n.inputs[0])
        n.inputs[1].default_value = (0.5, 0.5, 0.0)
        return n.outputs["Value"]

    mat = _make_emission_material(build)
    _render_and_compare(mat)


# ---------------------------------------------------------------------------
# (c2) Oracle alignment for the ops the enum-coverage probe flags as silent
#      fallbacks. The probe only inspects the *first* output socket ("Vector")
#      under a Generated input in [0,1), where ABSOLUTE/FRACTION coincide,
#      SIGN/CEIL coincide, and the three scalar ops (DOT_PRODUCT/DISTANCE/
#      LENGTH) all leave the Vector output at (0,0,0). These tests feed a
#      *wide* coordinate (negatives, fractions and values > 1) so each op is
#      genuinely distinguished and validated against EEVEE.
# ---------------------------------------------------------------------------

def _wide_coord(nt):
    """Generated coordinate remapped to roughly [-1.2, 1.8): negatives + >1.

    This separates the probe-twins: with this input ABSOLUTE != FRACTION,
    SIGN != CEIL, and the scalar ops produce distinct, non-zero fields.
    """
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sc = nt.nodes.new("ShaderNodeVectorMath")
    sc.operation = "SCALE"
    nt.links.new(tc.outputs["Generated"], sc.inputs[0])
    sc.inputs["Scale"].default_value = 3.0
    off = nt.nodes.new("ShaderNodeVectorMath")
    off.operation = "SUBTRACT"
    nt.links.new(sc.outputs["Vector"], off.inputs[0])
    off.inputs[1].default_value = (1.2, 1.2, 1.2)
    return off.outputs["Vector"]


@pytest.mark.parametrize("op", ["ABSOLUTE", "SIGN", "FLOOR", "CEIL", "ROUND"])
@pytest.mark.bpy
def test_vector_math_componentwise_alignment(op):
    """Per-component VectorMath ops (Vector output) align over a wide input."""

    def build(nt):
        n = nt.nodes.new("ShaderNodeVectorMath")
        n.operation = op
        nt.links.new(_wide_coord(nt), n.inputs[0])
        return n.outputs["Vector"]

    mat = _make_emission_material(build)
    _render_and_compare(mat)


@pytest.mark.bpy
def test_vector_math_length_alignment():
    """VectorMath LENGTH (scalar Value output) aligns over a wide input."""

    def build(nt):
        n = nt.nodes.new("ShaderNodeVectorMath")
        n.operation = "LENGTH"
        nt.links.new(_wide_coord(nt), n.inputs[0])
        return n.outputs["Value"]

    mat = _make_emission_material(build)
    _render_and_compare(mat)


@pytest.mark.bpy
def test_vector_math_dot_product_alignment():
    """VectorMath DOT_PRODUCT (scalar Value output) aligns over a wide input."""

    def build(nt):
        n = nt.nodes.new("ShaderNodeVectorMath")
        n.operation = "DOT_PRODUCT"
        nt.links.new(_wide_coord(nt), n.inputs[0])
        n.inputs[1].default_value = (0.3, 0.5, 0.2)
        return n.outputs["Value"]

    mat = _make_emission_material(build)
    _render_and_compare(mat)
