"""Tests for ``ShaderNodeInvert``.

* pure-torch known-value asserts,
* ``torch.autograd.gradcheck`` on both differentiable inputs (Fac, Color),
* a bpy-marked alignment test vs an EEVEE render (not run here).
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes.invert import invert

RES = 32


def test_invert_full_fac():
    # Fac = 1 -> out = 1 - Color.
    color = torch.tensor([0.2, 0.5, 0.8])
    out = invert({"Fac": torch.tensor([1.0]), "Color": color}, {}, None)["Color"]
    assert torch.allclose(out, torch.tensor([0.8, 0.5, 0.2]), atol=1e-6)


def test_invert_zero_fac_is_identity():
    # Fac = 0 -> out = Color.
    color = torch.tensor([0.1, 0.42, 0.93])
    out = invert({"Fac": torch.tensor([0.0]), "Color": color}, {}, None)["Color"]
    assert torch.allclose(out, color, atol=1e-6)


def test_invert_half_fac():
    # Fac = 0.5 -> midpoint between Color and (1 - Color) is always 0.5.
    color = torch.tensor([0.2, 0.5, 0.8])
    out = invert({"Fac": torch.tensor([0.5]), "Color": color}, {}, None)["Color"]
    assert torch.allclose(out, torch.full((3,), 0.5), atol=1e-6)


def test_invert_default_fac_is_full_invert():
    # No Fac given -> defaults to 1 -> full invert.
    color = torch.tensor([0.0, 0.25, 1.0])
    out = invert({"Color": color}, {}, None)["Color"]
    assert torch.allclose(out, torch.tensor([1.0, 0.75, 0.0]), atol=1e-6)


def test_invert_defaults():
    # No inputs -> Color defaults to black, Fac to 1 -> white out.
    out = invert({}, {}, None)["Color"]
    assert torch.allclose(out, torch.ones(3), atol=1e-6)


def test_invert_no_clamp_out_of_range():
    # Blender does not clamp; values outside [0, 1] are inverted as-is.
    color = torch.tensor([-0.5, 1.5, 2.0])
    out = invert({"Fac": torch.tensor([1.0]), "Color": color}, {}, None)["Color"]
    assert torch.allclose(out, torch.tensor([1.5, -0.5, -1.0]), atol=1e-6)


def test_invert_fac_lerp_formula():
    # Explicitly check out = lerp(Color, 1 - Color, Fac) for an arbitrary Fac.
    color = torch.tensor([0.1, 0.6, 0.9])
    fac = torch.tensor([0.3])
    out = invert({"Fac": fac, "Color": color}, {}, None)["Color"]
    expected = color + fac * ((1.0 - color) - color)
    assert torch.allclose(out, expected, atol=1e-6)


def test_invert_spatial_shapes():
    color = torch.rand(5, 6, 3)
    fac = torch.rand(5, 6, 1)
    out = invert({"Fac": fac, "Color": color}, {}, None)["Color"]
    assert out.shape == (5, 6, 3)
    assert torch.allclose(out, torch.lerp(color, 1.0 - color, fac))


def test_invert_scalar_fac_broadcasts_over_channels():
    # A single-channel Fac (..., 1) broadcasts over the (..., 3) color.
    color = torch.rand(4, 3)
    fac = torch.rand(4, 1)
    out = invert({"Fac": fac, "Color": color}, {}, None)["Color"]
    assert out.shape == (4, 3)
    assert torch.allclose(out, color + fac * (1.0 - 2.0 * color))


def test_invert_gradcheck_color():
    # out = lerp(Color, 1 - Color, Fac) is linear in Color (smooth everywhere).
    color = torch.rand(4, 3, dtype=torch.float64).requires_grad_(True)
    fac = torch.rand(4, 1, dtype=torch.float64)

    def f(c):
        return invert({"Fac": fac, "Color": c}, {}, None)["Color"]

    assert torch.autograd.gradcheck(f, (color,), eps=1e-6, atol=1e-4)


def test_invert_gradcheck_fac():
    # d/dFac lerp(Color, 1 - Color, Fac) = (1 - 2*Color); smooth everywhere.
    color = torch.rand(4, 3, dtype=torch.float64)
    fac = torch.rand(4, 1, dtype=torch.float64).requires_grad_(True)

    def f(fc):
        return invert({"Fac": fc, "Color": color}, {}, None)["Color"]

    assert torch.autograd.gradcheck(f, (fac,), eps=1e-6, atol=1e-4)


# ---------------------------------------------------------------------------
# bpy alignment (not run in the non-bpy suite; central run handles bpy tests).
# ---------------------------------------------------------------------------


@pytest.mark.bpy
def test_invert_alignment():
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    cfg = CanonicalScene(resolution=RES)

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        inv = nt.nodes.new("ShaderNodeInvert")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        # Vary Color spatially via the Generated coordinate (in [0, 1]^3).
        nt.links.new(tc.outputs["Generated"], inv.inputs["Color"])
        inv.inputs["Fac"].default_value = 0.75
        nt.links.new(inv.outputs["Color"], emit.inputs["Color"])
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
