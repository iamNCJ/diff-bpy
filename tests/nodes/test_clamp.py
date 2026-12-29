"""Tests for ShaderNodeClamp.

Three layers:

1. Pure-torch known-value asserts (both clamp_type modes).
2. ``torch.autograd.gradcheck`` on the differentiable clamp (float64 CPU).
3. A bpy-marked alignment test vs an EEVEE render of the same material.
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.registry import get
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


# --------------------------------------------------------------------------- #
# 1. Pure-torch known-value asserts
# --------------------------------------------------------------------------- #
def _run(value, lo, hi, clamp_type):
    fn = get("ShaderNodeClamp")
    inputs = {
        "Value": torch.as_tensor(value, dtype=torch.float32),
        "Min": torch.as_tensor(lo, dtype=torch.float32),
        "Max": torch.as_tensor(hi, dtype=torch.float32),
    }
    return fn(inputs, {"clamp_type": clamp_type}, None)["Result"]


def test_registered():
    assert get("ShaderNodeClamp") is not None


def test_minmax_basic():
    # below, inside, above the [0.2, 0.8] interval.
    out = _run([[-1.0], [0.5], [2.0]], [0.2], [0.8], "MINMAX")
    expected = torch.tensor([[0.2], [0.5], [0.8]])
    assert torch.allclose(out, expected)
    # value model: trailing channel dim preserved.
    assert out.shape == (3, 1)


def test_minmax_inverted_bounds_collapse_to_max():
    # Blender MINMAX is min(max(v, Min), Max); with Min>Max the max wins, so the
    # result collapses to Max for any input.
    out = _run([[-5.0], [0.5], [5.0]], [0.8], [0.2], "MINMAX")
    expected = torch.tensor([[0.2], [0.2], [0.2]])
    assert torch.allclose(out, expected)


def test_range_sorts_bounds():
    # RANGE sorts the bounds, so inverted Min/Max still yields [0.2, 0.8].
    out = _run([[-5.0], [0.5], [5.0]], [0.8], [0.2], "RANGE")
    expected = torch.tensor([[0.2], [0.5], [0.8]])
    assert torch.allclose(out, expected)


def test_range_equals_minmax_when_ordered():
    v = [[-1.0], [0.3], [0.5], [0.9], [2.0]]
    a = _run(v, [0.25], [0.75], "MINMAX")
    b = _run(v, [0.25], [0.75], "RANGE")
    assert torch.allclose(a, b)


def test_broadcasting_scalar_constants():
    # Constant (1,) bounds broadcast against an (H, W, 1) value field.
    value = torch.linspace(-1.0, 2.0, steps=6).reshape(2, 3, 1)
    fn = get("ShaderNodeClamp")
    out = fn(
        {"Value": value, "Min": torch.tensor([0.0]), "Max": torch.tensor([1.0])},
        {"clamp_type": "MINMAX"},
        None,
    )["Result"]
    assert out.shape == (2, 3, 1)
    assert torch.allclose(out, value.clamp(0.0, 1.0))


def test_defaults_when_inputs_absent():
    # No inputs at all -> Value=0, Min=0, Max=1 (socket defaults) -> 0.
    fn = get("ShaderNodeClamp")
    out = fn({}, {"clamp_type": "MINMAX"}, None)["Result"]
    assert torch.allclose(out, torch.zeros(1))
    # default clamp_type is MINMAX when the prop is missing.
    out2 = fn({"Value": torch.tensor([0.5])}, {}, None)["Result"]
    assert torch.allclose(out2, torch.tensor([0.5]))


def test_tensor_bounds_per_element():
    # Per-element Min/Max tensors clamp independently.
    value = torch.tensor([[0.5], [0.5], [0.5]])
    lo = torch.tensor([[0.0], [0.6], [0.0]])
    hi = torch.tensor([[1.0], [1.0], [0.4]])
    fn = get("ShaderNodeClamp")
    out = fn({"Value": value, "Min": lo, "Max": hi}, {"clamp_type": "MINMAX"}, None)[
        "Result"
    ]
    assert torch.allclose(out, torch.tensor([[0.5], [0.6], [0.4]]))


# --------------------------------------------------------------------------- #
# 2. gradcheck on the differentiable path
# --------------------------------------------------------------------------- #
def test_gradcheck_minmax():
    fn = get("ShaderNodeClamp")

    # Keep test points strictly off the clamp kinks so finite-diff matches the
    # analytic subgradient (clamp is non-differentiable exactly at the bounds).
    value = torch.tensor(
        [[-0.3], [0.45], [1.7]], dtype=torch.float64, requires_grad=True
    )
    lo = torch.tensor([[0.0]], dtype=torch.float64, requires_grad=True)
    hi = torch.tensor([[1.0]], dtype=torch.float64, requires_grad=True)

    def f(v, mn, mx):
        return fn({"Value": v, "Min": mn, "Max": mx}, {"clamp_type": "MINMAX"}, None)[
            "Result"
        ]

    assert torch.autograd.gradcheck(f, (value, lo, hi), eps=1e-6, atol=1e-6)


def test_gradcheck_range():
    fn = get("ShaderNodeClamp")

    value = torch.tensor(
        [[-0.3], [0.45], [1.7]], dtype=torch.float64, requires_grad=True
    )
    # Use inverted bounds to exercise the minimum/maximum sort on the grad path.
    lo = torch.tensor([[0.8]], dtype=torch.float64, requires_grad=True)
    hi = torch.tensor([[0.2]], dtype=torch.float64, requires_grad=True)

    def f(v, mn, mx):
        return fn({"Value": v, "Min": mn, "Max": mx}, {"clamp_type": "RANGE"}, None)[
            "Result"
        ]

    assert torch.autograd.gradcheck(f, (value, lo, hi), eps=1e-6, atol=1e-6)


# --------------------------------------------------------------------------- #
# 3. bpy alignment test vs EEVEE
# --------------------------------------------------------------------------- #
def _clamp_material(clamp_type, lo, hi):
    """Drive Clamp.Value spatially from the Generated coord (X channel)."""

    def build(nt):
        texco = nt.nodes.new("ShaderNodeTexCoord")
        # Separate the Generated vector so a single scalar channel feeds Value;
        # the X channel sweeps 0..1 across the plane, crossing the clamp bounds.
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        clamp = nt.nodes.new("ShaderNodeClamp")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        clamp.clamp_type = clamp_type
        clamp.inputs["Min"].default_value = lo
        clamp.inputs["Max"].default_value = hi

        nt.links.new(texco.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], clamp.inputs["Value"])
        nt.links.new(clamp.outputs["Result"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


def _run_alignment(clamp_type, lo, hi):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_clamp_material(clamp_type, lo, hi))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop the AA border (plane exactly fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 3e-3, (
        f"{clamp_type} interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )


@pytest.mark.bpy
def test_clamp_minmax_alignment():
    _run_alignment("MINMAX", 0.3, 0.7)


@pytest.mark.bpy
def test_clamp_range_alignment():
    # Inverted bounds: exercises the RANGE sort against EEVEE.
    _run_alignment("RANGE", 0.7, 0.3)
