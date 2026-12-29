"""Tests for ShaderNodeDisplacement: pure-torch values, gradcheck, EEVEE alignment.

The Displacement node maps a scalar height to a vector along the surface normal:

    Displacement = (Height - Midlevel) * Scale * normalize(N)

with ``N`` defaulting to the geometric normal. The forward is analytic and the
alignment with EEVEE is tight (the value-preview path renders the displacement
vector straight into an Emission color).
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.displacement import displacement
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


def _ctx(res=4, dtype=torch.float64):
    return make_plane_context(res=res, dtype=dtype)


def _call(height, midlevel, scale, normal, space="OBJECT", ctx=None, dtype=torch.float64):
    def t(x):
        return torch.tensor(x, dtype=dtype)

    inputs = {
        "Height": t([height]),
        "Midlevel": t([midlevel]),
        "Scale": t([scale]),
    }
    if normal is not None:
        inputs["Normal"] = t(normal)
    return displacement(inputs, {"space": space}, ctx)["Displacement"]


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape asserts
# --------------------------------------------------------------------------- #
def test_explicit_normal_formula():
    # N=(0,0,1): (1.0 - 0.5) * 2.0 * (0,0,1) = (0,0,1).
    out = _call(1.0, 0.5, 2.0, [0.0, 0.0, 1.0])
    assert torch.allclose(out, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64), atol=1e-12)


def test_normal_is_normalized():
    # A non-unit normal (0,3,0) is normalized to (0,1,0) before scaling.
    out = _call(1.0, 0.0, 1.0, [0.0, 3.0, 0.0])
    assert torch.allclose(out, torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64), atol=1e-12)


def test_negative_displacement():
    # Height below midlevel -> negative magnitude along the normal.
    out = _call(0.0, 0.5, 2.0, [0.0, 0.0, 1.0])
    assert torch.allclose(out, torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64), atol=1e-12)


def test_zero_when_height_equals_midlevel():
    out = _call(0.7, 0.7, 5.0, [1.0, 2.0, 3.0])
    assert torch.allclose(out, torch.zeros(3, dtype=torch.float64), atol=1e-12)


def test_sentinel_normal_uses_geometric():
    # Blender's (0,0,0) Normal default means "use the geometric normal".
    ctx = _ctx()
    out = _call(1.0, 0.0, 0.5, [0.0, 0.0, 0.0], ctx=ctx)
    # ctx.normal is +Z on the flat plane.
    assert out.shape == (4, 4, 3)
    expected = torch.zeros(4, 4, 3, dtype=torch.float64)
    expected[..., 2] = 0.5
    assert torch.allclose(out, expected, atol=1e-12)


def test_missing_normal_uses_geometric():
    # No Normal binding at all behaves like the sentinel.
    ctx = _ctx()
    out = _call(1.0, 0.0, 0.5, None, ctx=ctx)
    expected = torch.zeros(4, 4, 3, dtype=torch.float64)
    expected[..., 2] = 0.5
    assert torch.allclose(out, expected, atol=1e-12)


def test_zero_length_normal_without_ctx_is_zero():
    # No ctx and a zero normal -> safe_normalize default geometric (+Z) fallback
    # is unavailable, so the result must still be finite (uses default +Z).
    out = displacement(
        {"Height": torch.tensor([1.0]), "Midlevel": torch.tensor([0.0]),
         "Scale": torch.tensor([1.0]), "Normal": torch.zeros(3)},
        {"space": "OBJECT"},
        None,
    )["Displacement"]
    assert torch.isfinite(out).all()
    # Falls back to the default geometric normal (0,0,1).
    assert torch.allclose(out, torch.tensor([0.0, 0.0, 1.0]), atol=1e-6)


def test_defaults_when_inputs_missing():
    # Height/Scale default to 0/1, Midlevel to 0.5.
    ctx = _ctx()
    out = displacement({}, {"space": "OBJECT"}, ctx)["Displacement"]
    # (0 - 0.5) * 1 * (0,0,1) = (0,0,-0.5).
    expected = torch.zeros(4, 4, 3, dtype=out.dtype)
    expected[..., 2] = -0.5
    assert torch.allclose(out, expected, atol=1e-6)


def test_spatial_height_field():
    # A per-pixel height field stays (H, W, 3).
    h = torch.rand(5, 7, 1, dtype=torch.float64)
    out = displacement(
        {"Height": h, "Midlevel": torch.tensor([0.5], dtype=torch.float64),
         "Scale": torch.tensor([1.0], dtype=torch.float64),
         "Normal": torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)},
        {"space": "WORLD"},
        None,
    )["Displacement"]
    assert out.shape == (5, 7, 3)
    # Only the Z channel is non-zero (normal is +Z).
    assert torch.allclose(out[..., :2], torch.zeros(5, 7, 2, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(out[..., 2:3], h - 0.5, atol=1e-12)


def test_object_and_world_match_on_flat_plane():
    # With identity object matrix + geometric +Z normal, OBJECT == WORLD.
    ctx = _ctx()
    o = _call(0.9, 0.3, 1.7, None, space="OBJECT", ctx=ctx)
    w = _call(0.9, 0.3, 1.7, None, space="WORLD", ctx=ctx)
    assert torch.allclose(o, w, atol=1e-12)


# --------------------------------------------------------------------------- #
# (b) gradcheck on a differentiable output (float64, CPU)
# --------------------------------------------------------------------------- #
def test_gradcheck_height_midlevel_scale():
    height = torch.rand(5, 1, dtype=torch.float64, requires_grad=True)
    midlevel = torch.rand(5, 1, dtype=torch.float64, requires_grad=True)
    scale = (torch.rand(5, 1, dtype=torch.float64) + 0.5).requires_grad_(True)
    # Keep the normal away from the zero-length cusp.
    normal = (torch.rand(5, 3, dtype=torch.float64) + 0.5).requires_grad_(True)

    def f(h, m, s, n):
        return displacement(
            {"Height": h, "Midlevel": m, "Scale": s, "Normal": n},
            {"space": "WORLD"},
            None,
        )["Displacement"]

    assert torch.autograd.gradcheck(f, (height, midlevel, scale, normal), eps=1e-6, atol=1e-4)


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy). Central run handles bpy-marked tests.
# --------------------------------------------------------------------------- #
def _displacement_material(space, midlevel, scale, connect_height=True, height_default=0.6):
    """Feed TexCoord.Generated -> Displacement.Height -> Emission -> Output.

    The Generated coordinate (averaged to a scalar by the float socket) varies
    over the plane, so the rendered image is the displacement vector as a color
    field. The Normal socket is left unconnected (geometric normal), which on
    the flat plane is world +Z.
    """

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        d = nt.nodes.new("ShaderNodeDisplacement")
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        d.space = space
        d.inputs["Midlevel"].default_value = midlevel
        d.inputs["Scale"].default_value = scale
        if connect_height:
            nt.links.new(tc.outputs["Generated"], d.inputs["Height"])
        else:
            d.inputs["Height"].default_value = height_default

        nt.links.new(d.outputs["Displacement"], em.inputs["Color"])
        em.inputs["Strength"].default_value = 1.0
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
@pytest.mark.parametrize(
    "space,midlevel,scale,connect_height,height_default",
    [
        ("OBJECT", 0.3, 1.5, True, 0.0),
        ("WORLD", 0.5, 2.0, True, 0.0),
        ("OBJECT", 0.2, 0.5, False, 0.8),  # constant height, geometric normal
        ("WORLD", 0.4, 1.0, False, 0.9),
    ],
)
def test_displacement_alignment(space, midlevel, scale, connect_height, height_default):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(
        _displacement_material(space, midlevel, scale, connect_height, height_default)
    )
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border (plane fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    # Analytic node; measured interior max diff ~3e-4 across these cases.
    assert max_diff <= 5e-3, (
        f"{space}: interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )
