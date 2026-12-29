"""Tests for ``ShaderNodeGamma``.

* pure-torch known-value asserts,
* ``torch.autograd.gradcheck`` on both differentiable inputs (Color, Gamma),
* a bpy-marked alignment test vs an EEVEE render (not run here).
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes.gamma import gamma

RES = 32


def test_gamma_known_values():
    color = torch.tensor([0.25, 0.5, 1.0])
    g = torch.tensor([2.0])
    out = gamma({"Color": color, "Gamma": g}, {}, None)["Color"]
    assert torch.allclose(out, torch.tensor([0.0625, 0.25, 1.0]), atol=1e-6)


def test_gamma_one_is_identity():
    color = torch.tensor([0.1, 0.42, 0.93])
    out = gamma({"Color": color, "Gamma": torch.tensor([1.0])}, {}, None)["Color"]
    assert torch.allclose(out, color, atol=1e-6)


def test_gamma_passes_nonpositive_channels_through():
    # EEVEE's node_gamma applies pow only to channels > 0; non-positive
    # channels pass through UNCHANGED (verified vs a bpy 5.1.2 EEVEE render:
    # a -0.5 channel survives gamma=2, it is not clamped to 0).
    color = torch.tensor([-0.5, 0.0, 0.5])
    out = gamma({"Color": color, "Gamma": torch.tensor([2.0])}, {}, None)["Color"]
    assert torch.allclose(out, torch.tensor([-0.5, 0.0, 0.25]), atol=1e-6)


def test_gamma_zero_exponent():
    # EEVEE-verified: gamma=0 -> positive channels become 1 (x**0), a zero
    # channel stays 0 (guard skips it; unlike Cycles SVM, EEVEE does NOT
    # special-case gamma==0 to pure white).
    color = torch.tensor([0.0, 0.25, 2.0])
    out = gamma({"Color": color, "Gamma": torch.tensor([0.0])}, {}, None)["Color"]
    assert torch.allclose(out, torch.tensor([0.0, 1.0, 1.0]), atol=1e-6)


def test_gamma_negative_exponent_zero_channel_stays_finite():
    # EEVEE-verified: gamma=-1 on (0, 0.25, 2) -> (0, 4, 0.5); the 0 channel
    # must not blow up to inf (0**-1) and must not poison gradients.
    color = torch.tensor([0.0, 0.25, 2.0], requires_grad=True)
    g = torch.tensor([-1.0], requires_grad=True)
    out = gamma({"Color": color, "Gamma": g}, {}, None)["Color"]
    assert torch.allclose(out, torch.tensor([0.0, 4.0, 0.5]), atol=1e-6)
    out.sum().backward()
    assert torch.isfinite(color.grad).all()
    assert torch.isfinite(g.grad).all()
    # Pass-through channel: identity gradient w.r.t. color, zero w.r.t. gamma.
    assert torch.allclose(color.grad[0], torch.tensor(1.0), atol=1e-6)


def test_gamma_scalar_broadcasts_over_channels():
    color = torch.tensor([4.0, 9.0, 16.0])
    out = gamma({"Color": color, "Gamma": torch.tensor([0.5])}, {}, None)["Color"]
    assert torch.allclose(out, torch.tensor([2.0, 3.0, 4.0]), atol=1e-6)


def test_gamma_defaults():
    # No inputs -> Color defaults to white, Gamma to 1 -> white out.
    out = gamma({}, {}, None)["Color"]
    assert torch.allclose(out, torch.ones(3), atol=1e-6)


def test_gamma_spatial_shapes():
    color = torch.rand(5, 6, 3) * 2.0 - 0.5  # mixed signs
    g = torch.rand(5, 6, 1) + 0.5
    out = gamma({"Color": color, "Gamma": g}, {}, None)["Color"]
    assert out.shape == (5, 6, 3)
    ref = torch.where(color > 0.0, color.clamp(min=1e-20).pow(g), color)
    assert torch.allclose(out, ref)


def test_gamma_gradcheck_color():
    # Strictly positive base, exponent away from 0/1 -> smooth, no clamp boundary.
    color = (torch.rand(4, 3, dtype=torch.float64) * 0.8 + 0.1).requires_grad_(True)
    g = torch.full((4, 1), 1.5, dtype=torch.float64)

    def f(c):
        return gamma({"Color": c, "Gamma": g}, {}, None)["Color"]

    assert torch.autograd.gradcheck(f, (color,), eps=1e-6, atol=1e-4)


def test_gamma_gradcheck_gamma():
    # d/dgamma (x**g) = x**g * log(x); needs x > 0.
    color = torch.rand(4, 3, dtype=torch.float64) * 0.8 + 0.1
    g = (torch.rand(4, 1, dtype=torch.float64) * 0.5 + 1.0).requires_grad_(True)

    def f(gm):
        return gamma({"Color": color, "Gamma": gm}, {}, None)["Color"]

    assert torch.autograd.gradcheck(f, (g,), eps=1e-6, atol=1e-4)


def test_gamma_gradcheck_color_mixed_signs():
    # Non-positive channels take the pass-through branch (identity gradient).
    # Without the double-where, pow's NaN on e.g. (-0.7)**1.5 in the discarded
    # branch would poison the backward pass and this gradcheck would fail.
    color = torch.tensor(
        [[-0.7, 0.4, 0.9], [-0.2, -1.3, 0.6]], dtype=torch.float64
    ).requires_grad_(True)
    g = torch.full((2, 1), 1.5, dtype=torch.float64)

    def f(c):
        return gamma({"Color": c, "Gamma": g}, {}, None)["Color"]

    assert torch.autograd.gradcheck(f, (color,), eps=1e-6, atol=1e-4)


def test_gamma_gradcheck_gamma_mixed_sign_color():
    # Pass-through channels contribute zero gradient to Gamma; the positive
    # channels keep the autograd graph to Gamma connected and NaN-free.
    color = torch.tensor([[-0.5, 0.3, 2.0]], dtype=torch.float64)
    g = torch.tensor([[1.5]], dtype=torch.float64, requires_grad=True)

    def f(gm):
        return gamma({"Color": color, "Gamma": gm}, {}, None)["Color"]

    assert torch.autograd.gradcheck(f, (g,), eps=1e-6, atol=1e-4)


# ---------------------------------------------------------------------------
# bpy alignment (not run in the non-bpy suite; central run handles bpy tests).
# ---------------------------------------------------------------------------


@pytest.mark.bpy
def test_gamma_alignment():
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    cfg = CanonicalScene(resolution=RES)

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        gam = nt.nodes.new("ShaderNodeGamma")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        # Vary Color spatially via the Generated coordinate (in [0, 1]^3).
        nt.links.new(tc.outputs["Generated"], gam.inputs["Color"])
        gam.inputs["Gamma"].default_value = 2.2
        nt.links.new(gam.outputs["Color"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, cfg)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA-blended border pixels (partial plane coverage)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 3e-3, f"interior max diff {max_diff}"


def _run_alignment(build):
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    cfg = CanonicalScene(resolution=RES)
    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, cfg)
    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA-blended border pixels (partial plane coverage)
    return ours[m:-m, m:-m], ref[m:-m, m:-m]


@pytest.mark.bpy
def test_gamma_alignment_negative_passthrough():
    # A -0.5 channel must survive gamma=2 unchanged (EEVEE applies pow only to
    # channels > 0). The +0.6 shift after Gamma keeps the emitted color >= 0
    # while the negative value exists only on the node link. EEVEE oracle:
    # center pixel ~(0.1, 0.6625, 0.85); the old clamp-to-zero forward gave
    # red = 0.6 (interior mean|d| 0.167).
    def build(nt):
        comb = nt.nodes.new("ShaderNodeCombineXYZ")
        comb.inputs["X"].default_value = -0.5
        comb.inputs["Y"].default_value = 0.25
        comb.inputs["Z"].default_value = 0.5
        gam = nt.nodes.new("ShaderNodeGamma")
        gam.inputs["Gamma"].default_value = 2.0
        vm = nt.nodes.new("ShaderNodeVectorMath")
        vm.operation = "ADD"
        vm.inputs[1].default_value = (0.6, 0.6, 0.6)
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(comb.outputs["Vector"], gam.inputs["Color"])
        nt.links.new(gam.outputs["Color"], vm.inputs[0])
        nt.links.new(vm.outputs["Vector"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    o, r = _run_alignment(build)
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 3e-3, f"interior max diff {max_diff}"


@pytest.mark.bpy
def test_gamma_alignment_zero_exponent():
    # Gamma=0 (driven by a Value node; the socket clamps below 0.001): EEVEE
    # outputs 1 for positive channels and leaves a 0 channel at 0 — it does
    # NOT special-case gamma==0 to pure white the way Cycles SVM does. EEVEE
    # oracle: center pixel (0, 1, 1); the old forward gave (1, 1, 1)
    # (interior mean|d| 0.333).
    def build(nt):
        comb = nt.nodes.new("ShaderNodeCombineXYZ")
        comb.inputs["X"].default_value = 0.0
        comb.inputs["Y"].default_value = 0.25
        comb.inputs["Z"].default_value = 2.0
        val = nt.nodes.new("ShaderNodeValue")
        val.outputs[0].default_value = 0.0
        gam = nt.nodes.new("ShaderNodeGamma")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(comb.outputs["Vector"], gam.inputs["Color"])
        nt.links.new(val.outputs[0], gam.inputs["Gamma"])
        nt.links.new(gam.outputs["Color"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    o, r = _run_alignment(build)
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 3e-3, f"interior max diff {max_diff}"
