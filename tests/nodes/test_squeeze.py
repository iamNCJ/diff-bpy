"""Tests for ShaderNodeSqueeze: pure-torch values, gradcheck, EEVEE alignment.

Groups:
  (a) pure-torch known-value / shape tests,
  (b) float64 CPU gradcheck on the differentiable output,
  (c) a @pytest.mark.bpy value-preview alignment test vs the Blender oracle.
"""

import math

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.squeeze import squeeze
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


def _ref(val, width, center):
    """Reference scalar formula: Blender squeeze 1/(1+exp(-((val-center)*width)))."""
    return 1.0 / (1.0 + math.exp(-((val - center) * width)))


def _call(value, width, center, dtype=torch.float64):
    def t(x):
        return torch.as_tensor(x, dtype=dtype)

    return squeeze(
        {"Value": t(value), "Width": t(width), "Center": t(center)},
        {},
        None,
    )["Value"]


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape asserts
# --------------------------------------------------------------------------- #
def test_schema_identifiers():
    """Document the exact socket/output identifiers and the absence of props."""
    from diff_bpy.schema import load_specs

    spec = load_specs()["ShaderNodeSqueeze"]
    assert [i.identifier for i in spec.inputs] == ["Value", "Width", "Center"]
    assert [o.identifier for o in spec.outputs] == ["Value"]
    assert [p.name for p in spec.props] == []


def test_registered_under_bl_idname():
    """The forward auto-registers via the package import mechanism."""
    from diff_bpy.nodes.registry import get

    assert get("ShaderNodeSqueeze") is squeeze


def test_known_values():
    """Forward matches the reference logistic at several sample points."""
    cases = [
        (0.0, 1.0, 0.0),
        (1.0, 1.0, 0.5),
        (2.0, 2.0, 1.0),
        (-3.0, 0.5, -1.0),
        (0.7, 6.0, 0.5),
    ]
    for v, w, c in cases:
        out = _call([v], [w], [c])
        assert torch.allclose(
            out, torch.tensor([_ref(v, w, c)], dtype=torch.float64), atol=1e-12
        ), (v, w, c, out)


def test_center_is_inflection_point():
    """At Value == Center the output is exactly 0.5 for any width."""
    out = _call([0.3, -2.0, 5.0], [4.0, 0.1, 100.0], [0.3, -2.0, 5.0])
    assert torch.allclose(out, torch.full((3,), 0.5, dtype=torch.float64), atol=1e-12)


def test_monotonic_and_bounded_for_positive_width():
    """Output strictly increases in Value (width > 0) and stays in (0, 1)."""
    val = torch.linspace(-5, 5, 50, dtype=torch.float64)
    out = _call(val, torch.full_like(val, 2.0), torch.zeros_like(val))
    assert torch.all(out[1:] - out[:-1] > 0)
    assert torch.all((out > 0) & (out < 1))


def test_zero_width_is_constant_half():
    """Width == 0 collapses the logistic to a constant 0.5."""
    out = _call([-3.0, 0.0, 7.0], [0.0, 0.0, 0.0], [1.0, -1.0, 2.0])
    assert torch.allclose(out, torch.full((3,), 0.5, dtype=torch.float64), atol=1e-12)


def test_negative_width_flips_response():
    """Negative width mirrors the response about Center (logistic symmetry)."""
    out_pos = _call([2.0], [3.0], [0.0])
    out_neg = _call([-2.0], [3.0], [0.0])
    # squeeze(v) + squeeze(-v) == 1 about a zero center.
    assert torch.allclose(out_pos + out_neg, torch.ones(1, dtype=torch.float64), atol=1e-12)


def test_matches_numpy_reference_random():
    rng = np.random.default_rng(11)
    for _ in range(200):
        v = float(rng.uniform(-5, 5))
        w = float(rng.uniform(-5, 5))
        c = float(rng.uniform(-5, 5))
        out = float(_call([v], [w], [c])[0])
        assert out == pytest.approx(_ref(v, w, c), abs=1e-10)


def test_output_shape_and_channel_convention():
    """Output keeps the (...,1) scalar channel convention for spatial fields."""
    shape = (4, 5, 1)
    out = squeeze(
        {
            "Value": torch.rand(shape),
            "Width": torch.rand(shape),
            "Center": torch.rand(shape),
        },
        {},
        None,
    )["Value"]
    assert out.shape == shape


def test_broadcasting_constant_width_center():
    """Per-pixel Value with broadcast constant width/center works."""
    val = torch.rand(4, 4, 1)
    out = squeeze(
        {"Value": val, "Width": torch.tensor([2.0]), "Center": torch.tensor([0.5])},
        {},
        None,
    )["Value"]
    assert out.shape == (4, 4, 1)
    exp = torch.sigmoid((val - 0.5) * 2.0)
    assert torch.allclose(out, exp, atol=1e-6)


def test_missing_inputs_use_defaults():
    """Missing inputs fall back to Blender defaults: width 1.0, center 0.0."""
    out = squeeze({"Value": torch.tensor([0.0, 2.0])}, {}, None)["Value"]
    exp = torch.tensor([_ref(0.0, 1.0, 0.0), _ref(2.0, 1.0, 0.0)])
    assert torch.allclose(out, exp, atol=1e-6)


# --------------------------------------------------------------------------- #
# (b) gradcheck on the differentiable output (float64, CPU)
# --------------------------------------------------------------------------- #
def test_gradcheck():
    val = torch.randn(2, 3, 1, dtype=torch.float64, requires_grad=True)
    width = torch.randn(2, 3, 1, dtype=torch.float64, requires_grad=True)
    center = torch.randn(2, 3, 1, dtype=torch.float64, requires_grad=True)

    def f(v, w, c):
        return squeeze({"Value": v, "Width": w, "Center": c}, {}, None)["Value"]

    assert torch.autograd.gradcheck(f, (val, width, center), eps=1e-6, atol=1e-6)


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy). Not run in the non-bpy suite; the central run
#     handles bpy-marked tests.
# --------------------------------------------------------------------------- #
def _squeeze_material(width, center):
    """Feed TexCoord.Generated -> Squeeze -> Emission.Color -> Output.

    The Generated coordinate varies spatially over the plane, so the rendered
    image sweeps the squeeze logistic response across pixels. Generated (a
    vector) is implicitly converted to the scalar Value socket by averaging its
    components, matching Blender's vector->value socket conversion.
    """

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sq = nt.nodes.new("ShaderNodeSqueeze")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        sq.inputs["Width"].default_value = width
        sq.inputs["Center"].default_value = center

        nt.links.new(tc.outputs["Generated"], sq.inputs["Value"])
        nt.links.new(sq.outputs["Value"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
@pytest.mark.parametrize(
    "width,center",
    [
        (1.0, 0.5),
        (6.0, 0.5),
        (12.0, 0.3),
        (-6.0, 0.5),
    ],
)
def test_squeeze_alignment(width, center):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_squeeze_material(width, center))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border (plane fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    # Squeeze is an exact analytic logistic identical in EEVEE and Cycles, so
    # the value preview should match tightly.
    assert max_diff <= 5e-3, (
        f"width={width} center={center}: interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )
