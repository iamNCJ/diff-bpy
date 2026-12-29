"""Tests for ShaderNodeVectorRotate: pure-torch values, gradcheck, EEVEE alignment."""

import math

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.vector_rotate import vector_rotate
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


# --------------------------------------------------------------------------- #
# numpy references (independent of the implementation)
# --------------------------------------------------------------------------- #
def _np_rotate_axis(p, axis, angle):
    """Rodrigues rotation of p about a unit axis by angle (numpy double)."""
    p = np.asarray(p, float)
    axis = np.asarray(axis, float)
    c, s = math.cos(angle), math.sin(angle)
    return p * c + np.cross(axis, p) * s + axis * np.dot(axis, p) * (1.0 - c)


def _np_eul_xyz(rot):
    rx, ry, rz = rot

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


def _ref(rotation_type, invert, vector, center, axis, angle, rotation):
    v = np.asarray(vector, float)
    c = np.asarray(center, float)
    offset = v - c
    if rotation_type == "EULER_XYZ":
        R = _np_eul_xyz(rotation)
        if invert:
            R = R.T
        return R @ offset + c
    fixed = {"X_AXIS": [1, 0, 0], "Y_AXIS": [0, 1, 0], "Z_AXIS": [0, 0, 1]}
    ang = -angle if invert else angle
    if rotation_type in fixed:
        return _np_rotate_axis(offset, fixed[rotation_type], ang) + c
    # AXIS_ANGLE
    ax = np.asarray(axis, float)
    n = np.linalg.norm(ax)
    if n == 0:
        return offset + c
    return _np_rotate_axis(offset, ax / n, ang) + c


def _call(rotation_type, invert, vector, center, axis, angle, rotation, dtype=torch.float64):
    def t(x):
        return torch.tensor(x, dtype=dtype)

    return vector_rotate(
        {
            "Vector": t(vector),
            "Center": t(center),
            "Axis": t(axis),
            "Angle": t([angle]),
            "Rotation": t(rotation),
        },
        {"rotation_type": rotation_type, "invert": invert},
        None,
    )["Vector"]


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape asserts
# --------------------------------------------------------------------------- #
def test_zero_angle_is_identity():
    v = [0.3, -0.7, 1.2]
    out = _call("AXIS_ANGLE", False, v, [0, 0, 0], [0, 0, 1], 0.0, [0, 0, 0])
    assert torch.allclose(out, torch.tensor(v, dtype=torch.float64), atol=1e-12)


def test_z_axis_90deg():
    # Rz(90deg) maps (1,0,0) -> (0,1,0).
    out = _call("Z_AXIS", False, [1, 0, 0], [0, 0, 0], [0, 0, 0], math.pi / 2, [0, 0, 0])
    assert torch.allclose(out, torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64), atol=1e-12)


def test_axis_angle_matches_fixed_z():
    # AXIS_ANGLE with explicit Z axis == Z_AXIS mode.
    a = _call("AXIS_ANGLE", False, [0.5, -0.2, 0.9], [0, 0, 0], [0, 0, 1], 1.1, [0, 0, 0])
    b = _call("Z_AXIS", False, [0.5, -0.2, 0.9], [0, 0, 0], [0, 0, 0], 1.1, [0, 0, 0])
    assert torch.allclose(a, b, atol=1e-12)


def test_axis_is_normalized():
    # A non-unit axis must be normalized before rotation (X axis, scaled by 3).
    out = _call("AXIS_ANGLE", False, [0, 1, 0], [0, 0, 0], [3, 0, 0], math.pi / 2, [0, 0, 0])
    assert torch.allclose(out, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64), atol=1e-12)


def test_center_is_pivot():
    # Rotating about Center leaves Center fixed and rotates the offset.
    c = [2.0, 3.0, 1.0]
    out = _call("Z_AXIS", False, [3.0, 3.0, 1.0], c, [0, 0, 0], math.pi / 2, [0, 0, 0])
    # offset (1,0,0) -> (0,1,0); plus center.
    assert torch.allclose(out, torch.tensor([2.0, 4.0, 1.0], dtype=torch.float64), atol=1e-12)


def test_center_fixed_point():
    # The center itself is invariant under any rotation.
    c = [1.5, -2.0, 0.7]
    out = _call("AXIS_ANGLE", False, c, c, [0.2, 0.5, -0.3], 1.3, [0, 0, 0])
    assert torch.allclose(out, torch.tensor(c, dtype=torch.float64), atol=1e-12)


def test_invert_undoes_rotation_axis_angle():
    args = ([0.7, 1.3, -0.4], [0.1, 0.2, 0.3], [0.4, -0.5, 0.6], 0.9, [0, 0, 0])
    fwd = _call("AXIS_ANGLE", False, *args)
    back = vector_rotate(
        {
            "Vector": fwd.clone(),
            "Center": torch.tensor(args[1], dtype=torch.float64),
            "Axis": torch.tensor(args[2], dtype=torch.float64),
            "Angle": torch.tensor([args[3]], dtype=torch.float64),
            "Rotation": torch.zeros(3, dtype=torch.float64),
        },
        {"rotation_type": "AXIS_ANGLE", "invert": True},
        None,
    )["Vector"]
    assert torch.allclose(back, torch.tensor(args[0], dtype=torch.float64), atol=1e-9)


def test_invert_undoes_rotation_euler():
    args = ([0.7, 1.3, -0.4], [0.1, 0.2, 0.3], [0, 0, 0], 0.0, [0.3, -0.6, 1.1])
    fwd = _call("EULER_XYZ", False, *args)
    back = vector_rotate(
        {
            "Vector": fwd.clone(),
            "Center": torch.tensor(args[1], dtype=torch.float64),
            "Rotation": torch.tensor(args[4], dtype=torch.float64),
        },
        {"rotation_type": "EULER_XYZ", "invert": True},
        None,
    )["Vector"]
    assert torch.allclose(back, torch.tensor(args[0], dtype=torch.float64), atol=1e-9)


def test_zero_axis_no_rotation():
    # Degenerate axis -> output equals input (Blender safe_normalize guard).
    v = [0.5, -0.2, 0.9]
    out = _call("AXIS_ANGLE", False, v, [0, 0, 0], [0, 0, 0], 1.7, [0, 0, 0])
    assert torch.isfinite(out).all()
    assert torch.allclose(out, torch.tensor(v, dtype=torch.float64), atol=1e-12)


def test_all_cases_match_numpy_reference():
    rng = np.random.default_rng(11)
    for _ in range(80):
        vector = rng.uniform(-3, 3, 3)
        center = rng.uniform(-2, 2, 3)
        axis = rng.uniform(-2, 2, 3)
        angle = float(rng.uniform(-3.2, 3.2))
        rotation = rng.uniform(-3.2, 3.2, 3)
        for rt in ("AXIS_ANGLE", "X_AXIS", "Y_AXIS", "Z_AXIS", "EULER_XYZ"):
            for inv in (False, True):
                out = _call(rt, inv, vector, center, axis, angle, rotation).numpy()
                ref = _ref(rt, inv, vector, center, axis, angle, rotation)
                assert np.allclose(out, ref, atol=1e-10), (rt, inv, out, ref)


def test_channel_convention_spatial_field():
    v = torch.rand(4, 5, 3)
    out = vector_rotate(
        {
            "Vector": v,
            "Axis": torch.tensor([0.0, 0.0, 1.0]),
            "Angle": torch.tensor([0.6]),
        },
        {"rotation_type": "AXIS_ANGLE", "invert": False},
        None,
    )["Vector"]
    assert out.shape == (4, 5, 3)


def test_per_pixel_angle_field():
    # Angle may itself be a spatial scalar field.
    angle = torch.rand(3, 3, 1)
    out = vector_rotate(
        {
            "Vector": torch.tensor([1.0, 0.0, 0.0]),
            "Axis": torch.tensor([0.0, 0.0, 1.0]),
            "Angle": angle,
        },
        {"rotation_type": "AXIS_ANGLE", "invert": False},
        None,
    )["Vector"]
    assert out.shape == (3, 3, 3)
    # Rotating a unit vector about an axis preserves length.
    lens = torch.linalg.vector_norm(out, dim=-1)
    assert torch.allclose(lens, torch.ones(3, 3), atol=1e-6)


def test_missing_inputs_use_defaults():
    out = vector_rotate({}, {"rotation_type": "AXIS_ANGLE", "invert": False}, None)["Vector"]
    assert out.shape == (3,)
    assert torch.allclose(out, torch.zeros(3))


# --------------------------------------------------------------------------- #
# (b) gradcheck on differentiable outputs (float64, CPU)
# --------------------------------------------------------------------------- #
def test_gradcheck_axis_angle():
    v = torch.rand(5, 3, dtype=torch.float64, requires_grad=True)
    c = torch.rand(5, 3, dtype=torch.float64, requires_grad=True)
    # Keep axis away from zero so the safe-normalize cusp is not hit.
    axis = (torch.rand(5, 3, dtype=torch.float64) + 0.5).requires_grad_(True)
    angle = (torch.rand(5, 1, dtype=torch.float64) * 2 - 1).requires_grad_(True)

    def f(vector, center, ax, ang):
        return vector_rotate(
            {"Vector": vector, "Center": center, "Axis": ax, "Angle": ang},
            {"rotation_type": "AXIS_ANGLE", "invert": False},
            None,
        )["Vector"]

    assert torch.autograd.gradcheck(f, (v, c, axis, angle), eps=1e-6, atol=1e-4)


def test_gradcheck_euler():
    v = torch.rand(5, 3, dtype=torch.float64, requires_grad=True)
    c = torch.rand(5, 3, dtype=torch.float64, requires_grad=True)
    rot = (torch.rand(5, 3, dtype=torch.float64) * 2 - 1).requires_grad_(True)

    def f(vector, center, rotation):
        return vector_rotate(
            {"Vector": vector, "Center": center, "Rotation": rotation},
            {"rotation_type": "EULER_XYZ", "invert": True},
            None,
        )["Vector"]

    assert torch.autograd.gradcheck(f, (v, c, rot), eps=1e-6, atol=1e-4)


def test_gradcheck_z_axis():
    v = torch.rand(5, 3, dtype=torch.float64, requires_grad=True)
    angle = (torch.rand(5, 1, dtype=torch.float64) * 2 - 1).requires_grad_(True)

    def f(vector, ang):
        return vector_rotate(
            {"Vector": vector, "Angle": ang},
            {"rotation_type": "Z_AXIS", "invert": False},
            None,
        )["Vector"]

    assert torch.autograd.gradcheck(f, (v, angle), eps=1e-6, atol=1e-4)


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy). Central run handles bpy-marked tests.
# --------------------------------------------------------------------------- #
def _rotate_material(rotation_type, invert, center, axis, angle, rotation):
    """Feed TexCoord.Generated -> VectorRotate -> Emission -> Output.

    Generated varies spatially over the plane, so the rendered image is the
    rotated coordinate field as a (clamped) color, exercising the rotation math
    across pixels.
    """

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        vr = nt.nodes.new("ShaderNodeVectorRotate")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        vr.rotation_type = rotation_type
        vr.invert = invert
        vr.inputs["Center"].default_value = center
        if rotation_type == "AXIS_ANGLE":
            vr.inputs["Axis"].default_value = axis
        if rotation_type == "EULER_XYZ":
            vr.inputs["Rotation"].default_value = rotation
        else:
            vr.inputs["Angle"].default_value = angle

        nt.links.new(tc.outputs["Generated"], vr.inputs["Vector"])
        nt.links.new(vr.outputs["Vector"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
@pytest.mark.parametrize(
    "rotation_type,invert,center,axis,angle,rotation",
    [
        ("AXIS_ANGLE", False, (0.5, 0.5, 0.5), (0.0, 0.0, 1.0), 0.6, (0.0, 0.0, 0.0)),
        ("Z_AXIS", False, (0.5, 0.5, 0.5), (0.0, 0.0, 0.0), 0.9, (0.0, 0.0, 0.0)),
        ("Z_AXIS", True, (0.5, 0.5, 0.5), (0.0, 0.0, 0.0), 0.9, (0.0, 0.0, 0.0)),
        ("EULER_XYZ", False, (0.5, 0.5, 0.5), (0.0, 0.0, 0.0), 0.0, (0.2, 0.3, 0.7)),
    ],
)
def test_vector_rotate_alignment(rotation_type, invert, center, axis, angle, rotation):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_rotate_material(rotation_type, invert, center, axis, angle, rotation))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border (plane fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 5e-3, (
        f"{rotation_type} invert={invert}: interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )
