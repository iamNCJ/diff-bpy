"""Tests for ShaderNodeNormal: pure-torch values, gradcheck, EEVEE alignment.

The Normal node carries a stored direction (the ``Normal`` output socket
default) and emits it verbatim on ``Normal``; ``Dot`` is
``dot(normalize(input Normal), stored)``. See ``diff_bpy/nodes/normal_node.py``.
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.normal_node import normal_node
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


def _np_normalize(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else np.zeros_like(v)


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape asserts
# --------------------------------------------------------------------------- #
def test_default_direction_passthrough():
    # No props -> stored direction defaults to (0,0,1); Normal output is that.
    out = normal_node({"Normal": torch.tensor([0.0, 0.0, 1.0])}, {}, None)
    assert torch.allclose(out["Normal"], torch.tensor([0.0, 0.0, 1.0]))
    # dot((0,0,1) normalized, (0,0,1)) == 1.
    assert torch.allclose(out["Dot"], torch.tensor([1.0]))


def test_normal_output_is_raw_stored_direction():
    # A non-unit stored direction is emitted un-normalized (matches Blender).
    stored = [0.3, 0.4, 0.5]
    out = normal_node({}, {"__direction__": stored}, None)
    assert torch.allclose(out["Normal"], torch.tensor(stored), atol=1e-7)


def test_dot_normalizes_input_not_stored():
    # input (0,0,1) (unit), stored (0.3,0.4,0.5) raw -> raw dot = 0.5.
    out = normal_node({"Normal": torch.tensor([0.0, 0.0, 1.0])}, {"__direction__": [0.3, 0.4, 0.5]}, None)
    assert float(out["Dot"]) == pytest.approx(0.5, abs=1e-6)


def test_dot_input_normalization():
    # Non-unit input: only the input is normalized before the dot.
    v = [0.0, 0.0, 2.0]
    stored = [0.3, 0.4, 0.5]
    out = normal_node({"Normal": torch.tensor(v)}, {"__direction__": stored}, None)
    expected = float(np.dot(_np_normalize(v), np.asarray(stored)))  # = 0.5
    assert float(out["Dot"]) == pytest.approx(expected, abs=1e-6)


def test_dot_matches_numpy_reference_random():
    rng = np.random.default_rng(3)
    for _ in range(50):
        v = rng.uniform(-3, 3, 3)
        stored = rng.uniform(-2, 2, 3)
        out = normal_node(
            {"Normal": torch.tensor(v, dtype=torch.float64)},
            {"__direction__": stored.tolist()},
            None,
        )
        ref = float(np.dot(_np_normalize(v), stored))
        # The stored direction is baked through float32 (props are constants),
        # so compare at float32 precision.
        assert float(out["Dot"]) == pytest.approx(ref, abs=1e-6)


def test_zero_input_safe():
    # Zero-length input -> safe_normalize returns zero -> dot is 0, no NaN.
    out = normal_node({"Normal": torch.zeros(3)}, {"__direction__": [1.0, 2.0, 3.0]}, None)
    assert torch.isfinite(out["Dot"]).all()
    assert float(out["Dot"]) == pytest.approx(0.0, abs=1e-12)


def test_shapes_scalar_and_field():
    # Constant input -> (3,) Normal, (1,) Dot.
    out = normal_node({"Normal": torch.tensor([0.0, 1.0, 0.0])}, {"__direction__": [0.0, 1.0, 0.0]}, None)
    assert out["Normal"].shape == (3,)
    assert out["Dot"].shape == (1,)
    # Spatial field input -> (H,W,3) Normal, (H,W,1) Dot.
    field = torch.rand(4, 5, 3)
    out = normal_node({"Normal": field}, {"__direction__": [0.0, 0.0, 1.0]}, None)
    assert out["Normal"].shape == (4, 5, 3)
    assert out["Dot"].shape == (4, 5, 1)


def test_missing_input_uses_default():
    # No input at all -> input defaults to (0,0,1); dot with default stored = 1.
    out = normal_node({}, {}, None)
    assert out["Normal"].shape == (3,)
    assert float(out["Dot"]) == pytest.approx(1.0, abs=1e-6)


def test_dot_invariant_to_input_scale():
    # dot output depends only on input direction, not magnitude.
    stored = [0.1, -0.2, 0.9]
    base = torch.tensor([0.5, -0.3, 0.8])
    a = normal_node({"Normal": base}, {"__direction__": stored}, None)["Dot"]
    b = normal_node({"Normal": base * 7.0}, {"__direction__": stored}, None)["Dot"]
    assert torch.allclose(a, b, atol=1e-6)


# --------------------------------------------------------------------------- #
# (b) gradcheck on the differentiable Dot output (float64, CPU)
# --------------------------------------------------------------------------- #
def test_gradcheck_dot():
    # Keep input away from the zero-length cusp so the gradient is well defined.
    v = (torch.rand(6, 3, dtype=torch.float64) + 0.5).requires_grad_(True)

    def f(vector):
        return normal_node({"Normal": vector}, {"__direction__": [0.2, 0.5, 0.8]}, None)["Dot"]

    assert torch.autograd.gradcheck(f, (v,), eps=1e-6, atol=1e-4)


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy). Central run handles bpy-marked tests.
# --------------------------------------------------------------------------- #
def _normal_dot_material(stored):
    """TexCoord.Generated -> Normal input; Normal.Dot -> Emission.Color -> Output.

    The Generated coordinate varies spatially, so the rendered image is the Dot
    output as a (clamped) scalar field broadcast to grey, exercising the input
    normalization and the dot against the stored direction across pixels.
    """

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n = nt.nodes.new("ShaderNodeNormal")
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        n.outputs["Normal"].default_value = stored  # the stored direction
        nt.links.new(tc.outputs["Generated"], n.inputs["Normal"])
        nt.links.new(n.outputs["Dot"], em.inputs["Color"])
        em.inputs["Strength"].default_value = 1.0
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    return build, stored


@pytest.mark.bpy
@pytest.mark.parametrize(
    "stored",
    [
        (0.2, 0.5, 0.8),
        (0.0, 0.0, 1.0),
        (0.6, -0.3, 0.7),
        (0.9, 0.1, 0.2),
    ],
)
def test_normal_dot_alignment(stored):
    """Value-preview Dot vs EEVEE.

    The tracer does not yet bake the Normal node's stored direction (it lives in
    the output socket default; only Value/RGB are special-cased). We inject it
    into props post-trace so the forward sees the same stored direction the
    EEVEE material uses.
    """
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    build, _ = _normal_dot_material(stored)
    mat = make_material(build)
    ir, store = trace_material(mat)

    # Inject the stored direction (known tracer limitation: see docstring).
    for node in ir.nodes.values():
        if node.bl_idname == "ShaderNodeNormal":
            node.props["__direction__"] = [float(x) for x in stored]

    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border (plane fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, (
        f"stored={stored}: interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )
