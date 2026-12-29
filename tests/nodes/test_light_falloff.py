"""Tests for ShaderNodeLightFalloff: pure-torch values, gradcheck, EEVEE alignment.

The Light Falloff node is a light-path utility node. In a *surface* shader there
is no light distance, so Blender's GPU code returns the ``Strength`` unchanged on
all three outputs (``Quadratic``, ``Linear``, ``Constant``); the ``Smooth`` input
has no effect. The tests below pin that behaviour and the alignment test is
honest about the value-preview path (see the xfail note).
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.light_falloff import light_falloff
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape asserts
# --------------------------------------------------------------------------- #
def test_all_outputs_equal_strength_scalar():
    out = light_falloff(
        {"Strength": torch.tensor([7.0]), "Smooth": torch.tensor([0.0])},
        {},
        None,
    )
    for key in ("Quadratic", "Linear", "Constant"):
        assert torch.allclose(out[key], torch.tensor([7.0]))


def test_smooth_has_no_effect():
    # Surface shader: Smooth must not change the result (no light distance).
    a = light_falloff({"Strength": torch.tensor([3.5]), "Smooth": torch.tensor([0.0])}, {}, None)
    b = light_falloff({"Strength": torch.tensor([3.5]), "Smooth": torch.tensor([42.0])}, {}, None)
    for key in ("Quadratic", "Linear", "Constant"):
        assert torch.allclose(a[key], b[key])


def test_three_outputs_identical():
    out = light_falloff({"Strength": torch.tensor([2.0]), "Smooth": torch.tensor([1.0])}, {}, None)
    assert torch.allclose(out["Quadratic"], out["Linear"])
    assert torch.allclose(out["Linear"], out["Constant"])


def test_default_strength():
    # Missing Strength -> Blender's default of 100.0.
    out = light_falloff({}, {}, None)
    assert torch.allclose(out["Quadratic"], torch.tensor([100.0]))


def test_outputs_present():
    out = light_falloff({"Strength": torch.tensor([1.0])}, {}, None)
    assert set(out.keys()) == {"Quadratic", "Linear", "Constant"}


def test_spatial_field_shape():
    s = torch.rand(4, 5, 1)
    out = light_falloff({"Strength": s, "Smooth": torch.zeros(4, 5, 1)}, {}, None)
    for key in ("Quadratic", "Linear", "Constant"):
        assert out[key].shape == (4, 5, 1)
        assert torch.allclose(out[key], s)


def test_negative_strength_passthrough():
    # No clamping: negative strength passes through unchanged.
    out = light_falloff({"Strength": torch.tensor([-2.0])}, {}, None)
    assert torch.allclose(out["Constant"], torch.tensor([-2.0]))


def test_missing_smooth_defaults_to_zero_noop():
    out = light_falloff({"Strength": torch.tensor([9.0])}, {}, None)
    assert torch.allclose(out["Linear"], torch.tensor([9.0]))


# --------------------------------------------------------------------------- #
# (b) gradcheck on a differentiable output (float64, CPU)
# --------------------------------------------------------------------------- #
def test_gradcheck_strength():
    strength = torch.rand(5, 1, dtype=torch.float64, requires_grad=True)
    smooth = torch.rand(5, 1, dtype=torch.float64, requires_grad=True)

    def f(s, b):
        out = light_falloff({"Strength": s, "Smooth": b}, {}, None)
        # Stack all three outputs so the check covers every output socket.
        return torch.cat([out["Quadratic"], out["Linear"], out["Constant"]], dim=-1)

    assert torch.autograd.gradcheck(f, (strength, smooth), eps=1e-6, atol=1e-6)


def test_strength_grad_is_identity():
    # d(output)/d(strength) should be 1 (pass-through); d/d(smooth) should be 0.
    strength = torch.tensor([4.0], dtype=torch.float64, requires_grad=True)
    smooth = torch.tensor([2.0], dtype=torch.float64, requires_grad=True)
    out = light_falloff({"Strength": strength, "Smooth": smooth}, {}, None)["Quadratic"]
    out.sum().backward()
    assert torch.allclose(strength.grad, torch.tensor([1.0], dtype=torch.float64))
    assert torch.allclose(smooth.grad, torch.tensor([0.0], dtype=torch.float64))


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy). The Light Falloff node is a light-path utility node:
# with no light distance available in a surface shader, Blender's GPU code
# (node_light_falloff) returns Strength unchanged on every output. Empirically,
# EEVEE renders exactly that when the Quadratic output is fed into Emission.Color
# on the canonical plane, so the match is TIGHT (measured max diff ~1e-4, well
# under 5e-3). We therefore assert the tight bound rather than xfail.
# --------------------------------------------------------------------------- #
def _falloff_material(strength, smooth):
    """Light Falloff Quadratic -> Emission.Color (constant surface preview).

    With a constant ``Strength`` the rendered plane is a flat color equal to the
    pass-through strength; this directly exercises the surface-shader semantics.
    """

    def build(nt):
        lf = nt.nodes.new("ShaderNodeLightFalloff")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        lf.inputs["Strength"].default_value = strength
        lf.inputs["Smooth"].default_value = smooth

        nt.links.new(lf.outputs["Quadratic"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
@pytest.mark.parametrize("strength,smooth", [(0.5, 0.0), (1.0, 0.5), (2.0, 1.0)])
def test_falloff_alignment(strength, smooth):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_falloff_material(strength, smooth))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border (plane fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 5e-3, (
        f"strength={strength} smooth={smooth}: interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )
