"""Tests for ShaderNodeVectorDisplacement: pure-torch values, gradcheck, EEVEE.

The node maps a displacement vector into world space:

    offset = (Vector - Midlevel) * Scale
    TANGENT : result = offset.x*T + offset.y*B + offset.z*N
              EEVEE-measured basis: T=+X, B=+Z, N=+Y -> world = (ox, oz, oy)
    OBJECT  : result = transform_direction(obmat, offset)   (identity on the plane)
    WORLD   : result = offset

OBJECT/WORLD reduce to ``offset`` on the plane (identity object matrix), and the
TANGENT basis was measured directly against EEVEE 5.0, so a tight match is
achievable for all three spaces.
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.vector_displacement import vector_displacement
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


def _call(space, vector, midlevel, scale, ctx=None, dtype=torch.float64):
    def t(x):
        return torch.tensor(x, dtype=dtype)

    return vector_displacement(
        {"Vector": t(vector), "Midlevel": t([midlevel]), "Scale": t([scale])},
        {"space": space},
        ctx,
    )["Displacement"]


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape asserts
# --------------------------------------------------------------------------- #
def test_world_is_affine_recenter_scale():
    # WORLD: result = (vector - midlevel) * scale, no basis rotation.
    out = _call("WORLD", [0.7, 0.2, 0.9], 0.5, 2.0)
    assert torch.allclose(out, torch.tensor([0.4, -0.6, 0.8], dtype=torch.float64))


def test_object_equals_world_on_canonical_plane():
    # Object axes coincide with world axes on the canonical plane.
    args = ([0.1, -0.4, 0.8], 0.3, 1.7)
    assert torch.allclose(_call("OBJECT", *args), _call("WORLD", *args))


def test_tangent_swaps_y_and_z_vs_world():
    # EEVEE basis T=+X, B=+Z, N=+Y -> world = (ox, oz, oy): the Y and Z
    # components of the world result are swapped relative to WORLD space.
    out_t = _call("TANGENT", [0.9, 0.1, 0.5], 0.25, 1.3)
    out_w = _call("WORLD", [0.9, 0.1, 0.5], 0.25, 1.3)
    expected = out_w[[0, 2, 1]]  # (x, z, y)
    assert torch.allclose(out_t, expected, atol=1e-12)


def test_tangent_maps_axes_to_TBN():
    # offset.x -> +X (T), offset.y -> +Z (B), offset.z -> +Y (N), as EEVEE renders.
    x = _call("TANGENT", [1.0, 0.0, 0.0], 0.0, 1.0)
    y = _call("TANGENT", [0.0, 1.0, 0.0], 0.0, 1.0)
    z = _call("TANGENT", [0.0, 0.0, 1.0], 0.0, 1.0)
    assert torch.allclose(x, torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))  # T
    assert torch.allclose(y, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64))  # B
    assert torch.allclose(z, torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64))  # N


def test_zero_displacement_when_vector_equals_midlevel():
    out = _call("TANGENT", [0.5, 0.5, 0.5], 0.5, 4.0)
    assert torch.allclose(out, torch.zeros(3, dtype=torch.float64), atol=1e-12)


def test_scale_is_linear():
    base = _call("WORLD", [0.8, 0.2, 0.6], 0.1, 1.0)
    scaled = _call("WORLD", [0.8, 0.2, 0.6], 0.1, 3.0)
    assert torch.allclose(scaled, base * 3.0)


def test_tangent_spatial_field_applies_basis_per_pixel():
    # TANGENT on a spatial field: each pixel's (x, y, z) offset maps to (x, z, y).
    ctx = make_plane_context(res=4)
    v = torch.rand(4, 4, 3, dtype=torch.float64)
    out = vector_displacement(
        {"Vector": v, "Midlevel": torch.tensor([0.3]), "Scale": torch.tensor([1.5])},
        {"space": "TANGENT"},
        ctx,
    )["Displacement"]
    offset = (v - 0.3) * 1.5
    ref = offset[..., [0, 2, 1]]  # T=+X, B=+Z, N=+Y
    assert out.shape == (4, 4, 3)
    assert torch.allclose(out, ref, atol=1e-6)


def test_spatial_field_shape_preserved():
    v = torch.rand(5, 7, 3)
    out = vector_displacement(
        {"Vector": v, "Midlevel": torch.tensor([0.5]), "Scale": torch.tensor([2.0])},
        {"space": "WORLD"},
        None,
    )["Displacement"]
    assert out.shape == (5, 7, 3)


def test_missing_inputs_use_defaults():
    # No inputs -> Vector=0, Midlevel=0, Scale=1 -> zero displacement.
    out = vector_displacement({}, {"space": "TANGENT"}, None)["Displacement"]
    assert out.shape == (3,)
    assert torch.allclose(out, torch.zeros(3))


def test_per_pixel_midlevel_and_scale_broadcast():
    # Midlevel/Scale may be spatial scalar fields (..., 1) and broadcast over RGB.
    v = torch.rand(3, 3, 3, dtype=torch.float64)
    mid = torch.rand(3, 3, 1, dtype=torch.float64)
    sc = torch.rand(3, 3, 1, dtype=torch.float64) + 0.5
    out = vector_displacement(
        {"Vector": v, "Midlevel": mid, "Scale": sc},
        {"space": "WORLD"},
        None,
    )["Displacement"]
    assert torch.allclose(out, (v - mid) * sc)


# --------------------------------------------------------------------------- #
# (b) gradcheck on a differentiable output (float64, CPU)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("space", ["TANGENT", "OBJECT", "WORLD"])
def test_gradcheck(space):
    vector = torch.rand(5, 3, dtype=torch.float64, requires_grad=True)
    midlevel = torch.rand(5, 1, dtype=torch.float64, requires_grad=True)
    scale = (torch.rand(5, 1, dtype=torch.float64) + 0.5).requires_grad_(True)

    def f(vec, mid, sc):
        return vector_displacement(
            {"Vector": vec, "Midlevel": mid, "Scale": sc},
            {"space": space},
            None,
        )["Displacement"]

    assert torch.autograd.gradcheck(f, (vector, midlevel, scale), eps=1e-6, atol=1e-4)


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy). Central run handles bpy-marked tests.
# --------------------------------------------------------------------------- #
def _vd_material(space, midlevel, scale):
    """TexCoord.Generated -> VectorDisplacement -> Emission.Color -> Output.

    Generated varies as (u, v, 0.5) over the plane, so the displacement output is
    a spatial color field that exercises the recenter/scale and the TBN mapping.
    midlevel/scale are picked so the result stays in [0, 1] (Emission clamps).
    """

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        vd = nt.nodes.new("ShaderNodeVectorDisplacement")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        vd.space = space
        vd.inputs["Midlevel"].default_value = midlevel
        vd.inputs["Scale"].default_value = scale

        nt.links.new(tc.outputs["Generated"], vd.inputs["Vector"])
        nt.links.new(vd.outputs["Displacement"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
@pytest.mark.parametrize(
    "space,midlevel,scale",
    [
        ("TANGENT", 0.0, 1.0),
        ("TANGENT", 0.2, 0.8),
        ("OBJECT", 0.1, 0.9),
        ("WORLD", 0.3, 0.7),
    ],
)
def test_vector_displacement_alignment(space, midlevel, scale):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_vd_material(space, midlevel, scale))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border (plane fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, (
        f"{space}: interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )
