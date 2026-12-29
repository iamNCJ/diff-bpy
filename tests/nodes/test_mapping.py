"""Tests for ShaderNodeMapping: pure-torch values, gradcheck, EEVEE alignment."""

import math

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.mapping import mapping
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


def _np_rot_xyz(rx, ry, rz):
    """Reference Euler-XYZ rotation matrix R = Rz @ Ry @ Rx (numpy, double)."""
    def rotx(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    def roty(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    def rotz(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    return rotz(rz) @ roty(ry) @ rotx(rx)


def _ref(mode, v, loc, rot, sc):
    """Independent numpy reference for the four mapping modes."""
    R = _np_rot_xyz(*rot)
    v, loc, sc = np.asarray(v, float), np.asarray(loc, float), np.asarray(sc, float)

    def safe_div(a, b):
        return np.array([a[i] / b[i] if b[i] != 0 else 0.0 for i in range(3)])

    if mode == "POINT":
        return R @ (v * sc) + loc
    if mode == "VECTOR":
        return R @ (v * sc)
    if mode == "TEXTURE":
        return safe_div(R.T @ (v - loc), sc)
    if mode == "NORMAL":
        r = R @ safe_div(v, sc)
        n = np.linalg.norm(r)
        return r / n if n > 0 else np.zeros(3)
    raise ValueError(mode)


def _call(mode, v, loc, rot, sc, dtype=torch.float64):
    def t(x):
        return torch.tensor(x, dtype=dtype)

    return mapping(
        {"Vector": t(v), "Location": t(loc), "Rotation": t(rot), "Scale": t(sc)},
        {"vector_type": mode},
        None,
    )["Vector"]


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value asserts
# --------------------------------------------------------------------------- #
def test_identity_point():
    # rot=0, scale=1, loc=0 -> output equals input.
    v = [0.3, -0.7, 1.2]
    out = _call("POINT", v, [0, 0, 0], [0, 0, 0], [1, 1, 1])
    assert torch.allclose(out, torch.tensor(v, dtype=torch.float64), atol=1e-12)


def test_point_translation_and_scale_no_rotation():
    # No rotation: out = vector*scale + location.
    out = _call("POINT", [1, 2, 3], [10, 20, 30], [0, 0, 0], [2, 3, 4])
    assert torch.allclose(out, torch.tensor([12.0, 26.0, 42.0], dtype=torch.float64))


def test_vector_ignores_location():
    # VECTOR mode drops translation; differs from POINT only by the location.
    args = ([1.0, -2.0, 0.5], [5.0, 6.0, 7.0], [0.3, 0.4, 0.5], [1.2, 0.8, 1.5])
    pt = _call("POINT", *args)
    vec = _call("VECTOR", *args)
    assert torch.allclose(pt - vec, torch.tensor([5.0, 6.0, 7.0], dtype=torch.float64), atol=1e-12)


def test_rotation_90deg_z_point():
    # Rz(90deg) maps (1,0,0) -> (0,1,0).
    out = _call("POINT", [1, 0, 0], [0, 0, 0], [0, 0, math.pi / 2], [1, 1, 1])
    assert torch.allclose(out, torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64), atol=1e-9)


def test_texture_is_inverse_of_point_when_invertible():
    # TEXTURE undoes POINT for the same params (rotation orthogonal, scale != 0).
    loc, rot, sc = [0.5, -1.0, 2.0], [0.3, -0.6, 1.1], [2.0, 0.5, 1.5]
    v = [0.7, 1.3, -0.4]
    pt = _call("POINT", v, loc, rot, sc)
    back = _call("TEXTURE", pt.tolist(), loc, rot, sc)
    assert torch.allclose(back, torch.tensor(v, dtype=torch.float64), atol=1e-9)


def test_normal_is_unit_length():
    out = _call("NORMAL", [1.0, 2.0, -0.5], [0, 0, 0], [0.3, 0.4, 0.5], [0.5, 2.0, 1.0])
    assert float(torch.linalg.vector_norm(out)) == pytest.approx(1.0, abs=1e-9)


def test_all_modes_match_numpy_reference():
    rng = np.random.default_rng(7)
    for _ in range(50):
        v = rng.uniform(-3, 3, 3)
        loc = rng.uniform(-2, 2, 3)
        rot = rng.uniform(-3.2, 3.2, 3)
        sc = rng.uniform(-2, 2, 3)
        for mode in ("POINT", "TEXTURE", "VECTOR", "NORMAL"):
            out = _call(mode, v, loc, rot, sc).numpy()
            ref = _ref(mode, v, loc, rot, sc)
            assert np.allclose(out, ref, atol=1e-10), (mode, out, ref)


def test_zero_scale_guarded():
    # safe_divide -> 0 where scale component is 0 (no NaN/inf).
    tex = _call("TEXTURE", [1, 2, 3], [0, 0, 0], [0, 0, 0], [0, 2, 0])
    assert torch.isfinite(tex).all()
    assert tex.tolist() == [0.0, 1.0, 0.0]
    nrm = _call("NORMAL", [1, 2, 3], [0, 0, 0], [0, 0, 0], [0, 0, 0])
    assert torch.isfinite(nrm).all()
    assert nrm.tolist() == [0.0, 0.0, 0.0]


def test_missing_inputs_use_defaults():
    # No inputs at all -> POINT default (0,0,0).
    out = mapping({}, {"vector_type": "POINT"}, None)["Vector"]
    assert out.shape == (3,)
    assert torch.allclose(out, torch.zeros(3))


def test_channel_convention_spatial_field():
    # (H, W, 3) vector field stays (H, W, 3).
    v = torch.rand(4, 5, 3)
    out = mapping(
        {"Vector": v, "Rotation": torch.tensor([0.1, 0.2, 0.3]), "Scale": torch.tensor([1.0, 2.0, 3.0])},
        {"vector_type": "VECTOR"},
        None,
    )["Vector"]
    assert out.shape == (4, 5, 3)


def test_per_pixel_rotation_field():
    # Rotation may itself be a spatial field; matrix is built per pixel.
    rot = torch.rand(3, 3, 3)
    out = mapping(
        {"Vector": torch.tensor([1.0, 0.0, 0.0]), "Rotation": rot},
        {"vector_type": "VECTOR"},
        None,
    )["Vector"]
    assert out.shape == (3, 3, 3)
    # Each pixel is a rotation of a unit vector -> unit length preserved.
    lens = torch.linalg.vector_norm(out, dim=-1)
    assert torch.allclose(lens, torch.ones(3, 3), atol=1e-6)


# --------------------------------------------------------------------------- #
# (b) gradcheck on a differentiable op (float64, CPU)
# --------------------------------------------------------------------------- #
def test_gradcheck_point():
    v = torch.rand(5, 3, dtype=torch.float64, requires_grad=True)
    loc = torch.rand(5, 3, dtype=torch.float64, requires_grad=True)
    rot = (torch.rand(5, 3, dtype=torch.float64) * 2 - 1).requires_grad_(True)
    sc = (torch.rand(5, 3, dtype=torch.float64) + 0.5).requires_grad_(True)

    def f(vector, location, rotation, scale):
        return mapping(
            {"Vector": vector, "Location": location, "Rotation": rotation, "Scale": scale},
            {"vector_type": "POINT"},
            None,
        )["Vector"]

    assert torch.autograd.gradcheck(f, (v, loc, rot, sc), eps=1e-6, atol=1e-4)


def test_gradcheck_normal():
    # Keep inputs away from the zero-length cusp so the gradient is well defined.
    v = (torch.rand(5, 3, dtype=torch.float64) + 0.5).requires_grad_(True)
    rot = (torch.rand(5, 3, dtype=torch.float64) * 2 - 1).requires_grad_(True)
    sc = (torch.rand(5, 3, dtype=torch.float64) + 0.5).requires_grad_(True)

    def f(vector, rotation, scale):
        return mapping(
            {"Vector": vector, "Rotation": rotation, "Scale": scale},
            {"vector_type": "NORMAL"},
            None,
        )["Vector"]

    assert torch.autograd.gradcheck(f, (v, rot, sc), eps=1e-6, atol=1e-4)


def test_gradcheck_texture():
    v = torch.rand(5, 3, dtype=torch.float64, requires_grad=True)
    loc = torch.rand(5, 3, dtype=torch.float64, requires_grad=True)
    rot = (torch.rand(5, 3, dtype=torch.float64) * 2 - 1).requires_grad_(True)
    sc = (torch.rand(5, 3, dtype=torch.float64) + 0.5).requires_grad_(True)

    def f(vector, location, rotation, scale):
        return mapping(
            {"Vector": vector, "Location": location, "Rotation": rotation, "Scale": scale},
            {"vector_type": "TEXTURE"},
            None,
        )["Vector"]

    assert torch.autograd.gradcheck(f, (v, loc, rot, sc), eps=1e-6, atol=1e-4)


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy). Not run here; central run handles bpy-marked tests.
# --------------------------------------------------------------------------- #
def _mapping_material(vector_type, location, rotation, scale):
    """Feed TexCoord.Generated -> Mapping -> Emission -> Output.

    The Generated coordinate varies spatially over the plane, so the rendered
    image is the mapping output as a (clamped) color field, exercising the
    rotation/scale/location math across pixels.
    """

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        mp.vector_type = vector_type
        # Location is removed for VECTOR/NORMAL modes (translation does not apply).
        if "Location" in mp.inputs:
            mp.inputs["Location"].default_value = location
        mp.inputs["Rotation"].default_value = rotation
        mp.inputs["Scale"].default_value = scale

        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
@pytest.mark.parametrize(
    "vector_type,location,rotation,scale",
    [
        ("POINT", (0.1, 0.2, 0.0), (0.0, 0.0, 0.6), (0.8, 1.2, 1.0)),
        ("VECTOR", (0.0, 0.0, 0.0), (0.2, 0.3, 0.4), (1.5, 0.7, 1.0)),
        ("TEXTURE", (0.3, 0.1, 0.0), (0.0, 0.0, 0.5), (1.3, 0.9, 1.0)),
        ("NORMAL", (0.0, 0.0, 0.0), (0.3, 0.4, 0.5), (0.6, 1.4, 1.0)),
    ],
)
def test_mapping_alignment(vector_type, location, rotation, scale):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_mapping_material(vector_type, location, rotation, scale))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border (plane fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 3e-3, (
        f"{vector_type}: interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )
