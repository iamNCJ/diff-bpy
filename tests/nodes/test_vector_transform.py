"""Tests for ShaderNodeVectorTransform: pure-torch values, gradcheck, EEVEE alignment."""

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.vector_transform import vector_transform
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)
CAM_Z = CanonicalScene().camera_z  # 3.0


def _call(v, vtype, vfrom, vto, dtype=torch.float64):
    return vector_transform(
        {"Vector": torch.tensor(v, dtype=dtype)},
        {"vector_type": vtype, "convert_from": vfrom, "convert_to": vto},
        None,
    )["Vector"]


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape asserts
# --------------------------------------------------------------------------- #
def test_identity_spaces_point():
    # WORLD/OBJECT have identity matrices -> POINT is unchanged among them.
    v = [0.3, -0.7, 1.2]
    for vfrom, vto in [("WORLD", "WORLD"), ("OBJECT", "OBJECT"),
                       ("WORLD", "OBJECT"), ("OBJECT", "WORLD")]:
        out = _call(v, "POINT", vfrom, vto)
        assert torch.allclose(out, torch.tensor(v, dtype=torch.float64), atol=1e-12), (vfrom, vto)


def test_point_world_to_camera_matches_view_matrix():
    # View matrix diag(1,1,-1) @ T(0,0,-CAM_Z): world (x,y,z) -> (x, y, CAM_Z - z).
    out = _call([1.0, 2.0, 0.5], "POINT", "WORLD", "CAMERA")
    assert torch.allclose(out, torch.tensor([1.0, 2.0, CAM_Z - 0.5], dtype=torch.float64), atol=1e-12)


def test_point_camera_to_world_matches_inverse_view():
    # camera->world is the inverse: (x, y, c) -> (x, y, CAM_Z - c).
    out = _call([1.0, 2.0, 2.5], "POINT", "CAMERA", "WORLD")
    assert torch.allclose(out, torch.tensor([1.0, 2.0, CAM_Z - 2.5], dtype=torch.float64), atol=1e-12)


def test_point_camera_roundtrip():
    # WORLD->CAMERA then CAMERA->WORLD recovers the original point.
    v = [0.4, -1.1, 0.7]
    mid = _call(v, "POINT", "WORLD", "CAMERA")
    back = _call(mid.tolist(), "POINT", "CAMERA", "WORLD")
    assert torch.allclose(back, torch.tensor(v, dtype=torch.float64), atol=1e-12)


def test_vector_ignores_translation_identity_spaces():
    # Among WORLD/OBJECT (identity linear part) VECTOR is unchanged.
    v = [1.0, 2.0, 0.5]
    for vfrom, vto in [("WORLD", "OBJECT"), ("OBJECT", "WORLD"), ("WORLD", "WORLD")]:
        out = _call(v, "VECTOR", vfrom, vto)
        assert torch.allclose(out, torch.tensor(v, dtype=torch.float64), atol=1e-12), (vfrom, vto)


def test_vector_world_to_camera_flips_z_only():
    # VECTOR drops translation but keeps the linear z-flip of the view matrix.
    v = [1.0, 2.0, 0.5]
    out = _call(v, "VECTOR", "WORLD", "CAMERA")
    assert torch.allclose(out, torch.tensor([1.0, 2.0, -0.5], dtype=torch.float64), atol=1e-12)


def test_point_vs_vector_differ_by_translation():
    # POINT minus VECTOR equals the net space translation only (same linear part).
    v = [0.2, 0.3, 0.4]
    pt = _call(v, "POINT", "CAMERA", "WORLD")
    vec = _call(v, "VECTOR", "CAMERA", "WORLD")
    # camera->world translation is (0,0,CAM_Z).
    assert torch.allclose(pt - vec, torch.tensor([0.0, 0.0, CAM_Z], dtype=torch.float64), atol=1e-12)


def test_normal_is_unit_length():
    out = _call([3.0, 0.0, 4.0], "NORMAL", "OBJECT", "WORLD")
    assert torch.allclose(out, torch.tensor([0.6, 0.0, 0.8], dtype=torch.float64), atol=1e-12)
    assert float(torch.linalg.vector_norm(out)) == pytest.approx(1.0, abs=1e-12)


def test_normal_among_identity_spaces():
    # WORLD/OBJECT linear parts are identity, so NORMAL is the normalized input.
    v = [1.0, 2.0, -2.0]
    expect = np.asarray(v) / np.linalg.norm(v)
    for vfrom, vto in [("WORLD", "OBJECT"), ("OBJECT", "WORLD"), ("WORLD", "WORLD")]:
        out = _call(v, "NORMAL", vfrom, vto).numpy()
        assert np.allclose(out, expect, atol=1e-12), (vfrom, vto)


def test_normal_world_to_camera_flips_z_then_normalizes():
    # NORMAL applies the same linear map as VECTOR (here diag(1,1,-1)):
    # z flips, then renormalize.
    v = [1.0, 2.0, 2.0]  # already unit-ish; use a known triple
    out = _call(v, "NORMAL", "WORLD", "CAMERA").numpy()
    expect = np.asarray([1.0, 2.0, -2.0]) / np.linalg.norm(v)
    assert np.allclose(out, expect, atol=1e-12)


def test_normal_zero_vector_guarded():
    out = _call([0.0, 0.0, 0.0], "NORMAL", "WORLD", "CAMERA")
    assert torch.isfinite(out).all()
    assert out.tolist() == [0.0, 0.0, 0.0]


def test_missing_input_defaults_to_zero():
    out = vector_transform({}, {"vector_type": "POINT", "convert_from": "WORLD",
                                "convert_to": "WORLD"}, None)["Vector"]
    assert out.shape == (3,)
    assert torch.allclose(out, torch.zeros(3))


def test_channel_convention_spatial_field():
    # (H, W, 3) field -> (H, W, 3); per-pixel camera translation on z.
    v = torch.rand(4, 5, 3)
    out = vector_transform({"Vector": v}, {"vector_type": "POINT", "convert_from": "WORLD",
                                           "convert_to": "CAMERA"}, None)["Vector"]
    assert out.shape == (4, 5, 3)
    # world->camera: (x, y, z) -> (x, y, CAM_Z - z).
    assert torch.allclose(out[..., :2], v[..., :2], atol=1e-6)
    assert torch.allclose(out[..., 2], CAM_Z - v[..., 2], atol=1e-6)


def test_all_combinations_finite_and_shaped():
    v = torch.rand(3, 3)
    for vtype in ("POINT", "VECTOR", "NORMAL"):
        for vfrom in ("WORLD", "OBJECT", "CAMERA"):
            for vto in ("WORLD", "OBJECT", "CAMERA"):
                out = vector_transform(
                    {"Vector": v},
                    {"vector_type": vtype, "convert_from": vfrom, "convert_to": vto},
                    None,
                )["Vector"]
                assert out.shape == (3, 3)
                assert torch.isfinite(out).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("vector_type", ["POINT", "VECTOR", "NORMAL"])
def test_direct_cuda_call_preserves_device_dtype_and_gradient(vector_type):
    """Node calls outside the executor must move canonical matrices to input CUDA."""
    v = torch.tensor([0.3, 0.5, 0.8], device="cuda", dtype=torch.float64,
                     requires_grad=True)
    out = vector_transform(
        {"Vector": v},
        {"vector_type": vector_type, "convert_from": "WORLD", "convert_to": "CAMERA"},
        None,
    )["Vector"]
    assert out.device == v.device
    assert out.dtype == v.dtype
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert v.grad is not None and torch.isfinite(v.grad).all()


# --------------------------------------------------------------------------- #
# (a2) non-trivial (scaled / rotated / sheared) OBJECT matrices. EEVEE 5.1.2
# transforms NORMAL with the SAME linear map as VECTOR (plain direction map,
# L_to^-1 @ L_from) and only re-normalizes -- it does NOT use the
# Cycles/textbook inverse-transpose map, and the transformed normal is
# generally not perpendicular to transformed tangents under non-uniform
# scale/shear. Measured live (recipe): oracle.setup_scene, plane.scale =
# (1, 2, 0.5) [optionally rotation_euler = (0, 0, radians(15))], constant
# vector (0.3, 0.5, 0.8) -> VectorTransform NORMAL -> Emission, 32x32 EXR,
# centre pixel. `_space_matrices` only yields identity / flip-z on the
# canonical scene, so the matrices are injected via monkeypatch.
# --------------------------------------------------------------------------- #
SHEAR = torch.tensor([[1.0, 0.7, 0.0],
                      [0.0, 1.0, 0.3],
                      [0.2, 0.0, 1.0]], dtype=torch.float64)  # object -> world

SCALE = torch.diag(torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64))
_C15 = float(np.cos(np.radians(15.0)))
_S15 = float(np.sin(np.radians(15.0)))
ROT_SCALE = torch.tensor([[_C15, -_S15, 0.0],
                          [_S15, _C15, 0.0],
                          [0.0, 0.0, 1.0]], dtype=torch.float64) @ SCALE

V_EEVEE = [0.3, 0.5, 0.8]  # the constant vector used in the EEVEE measurement


def _patch_object_matrix(monkeypatch, mat):
    import diff_bpy.nodes.vector_transform as vt

    real = vt._space_matrices

    def fake(scene):
        mats = dict(real(scene))
        mats["OBJECT"] = (mat.clone(), torch.zeros(3, dtype=torch.float64))
        return mats

    monkeypatch.setattr(vt, "_space_matrices", fake)


def test_normal_equals_normalized_vector_map(monkeypatch):
    # EEVEE semantics: NORMAL == the VECTOR result renormalized, for every
    # space pair, even under shear (where the inverse-transpose map differs).
    _patch_object_matrix(monkeypatch, SHEAR)
    n = [0.3, -0.5, 0.8]
    for vfrom, vto in [("WORLD", "OBJECT"), ("OBJECT", "WORLD"),
                       ("OBJECT", "CAMERA"), ("CAMERA", "OBJECT")]:
        out = _call(n, "NORMAL", vfrom, vto)
        vec = _call(n, "VECTOR", vfrom, vto)
        expect = vec / torch.linalg.vector_norm(vec)
        assert torch.allclose(out, expect, atol=1e-12), (vfrom, vto)


def test_normal_scaled_object_pins_eevee(monkeypatch):
    # EEVEE (plane.scale=(1,2,0.5), centre EXR pixel):
    #   WORLD->OBJECT = (0.1821289, 0.1517334, 0.9711914) == normalize(M^-1 v)
    #   OBJECT->WORLD = (0.2683105, 0.8940430, 0.3576660) == normalize(M v)
    # both to ~4e-4; the inverse-transpose map is off by ~0.74 max-abs.
    _patch_object_matrix(monkeypatch, SCALE)
    v = torch.tensor(V_EEVEE, dtype=torch.float64)

    out = _call(V_EEVEE, "NORMAL", "WORLD", "OBJECT")
    expect = torch.linalg.inv(SCALE) @ v
    expect = expect / torch.linalg.vector_norm(expect)
    assert torch.allclose(out, expect, atol=1e-12)
    eevee = torch.tensor([0.1821289, 0.1517334, 0.9711914], dtype=torch.float64)
    assert torch.allclose(out, eevee, atol=1e-3)
    # Reject the Cycles/textbook composition (normal map = transpose of M here).
    wrong = SCALE.T @ v
    wrong = wrong / torch.linalg.vector_norm(wrong)
    assert not torch.allclose(out, wrong, atol=1e-1)

    out = _call(V_EEVEE, "NORMAL", "OBJECT", "WORLD")
    expect = SCALE @ v
    expect = expect / torch.linalg.vector_norm(expect)
    assert torch.allclose(out, expect, atol=1e-12)
    eevee = torch.tensor([0.2683105, 0.8940430, 0.3576660], dtype=torch.float64)
    assert torch.allclose(out, eevee, atol=1e-3)


def test_normal_rotated_scaled_object_pins_eevee(monkeypatch):
    # EEVEE (plane.scale=(1,2,0.5), rotation_euler=(0,0,radians(15)), so
    # M = Rz(15deg) @ S; centre EXR pixel):
    #   WORLD->OBJECT = (0.2514648, 0.1215820, 0.9599609) == normalize(M^-1 v)
    #   OBJECT->WORLD = (0.0276794, 0.9331055, 0.3576660) == normalize(M v)
    # M is non-symmetric here, so this also rejects normalize(M^-T v) (the
    # pre-fix composition), which gives (0.13666, 0.19377, 0.97148) on the
    # WORLD->OBJECT leg -- off by ~0.11.
    _patch_object_matrix(monkeypatch, ROT_SCALE)
    v = torch.tensor(V_EEVEE, dtype=torch.float64)

    out = _call(V_EEVEE, "NORMAL", "WORLD", "OBJECT")
    expect = torch.linalg.inv(ROT_SCALE) @ v
    expect = expect / torch.linalg.vector_norm(expect)
    assert torch.allclose(out, expect, atol=1e-12)
    eevee = torch.tensor([0.2514648, 0.1215820, 0.9599609], dtype=torch.float64)
    assert torch.allclose(out, eevee, atol=1e-3)
    wrong = torch.linalg.inv(ROT_SCALE).T @ v
    wrong = wrong / torch.linalg.vector_norm(wrong)
    assert not torch.allclose(out, wrong, atol=1e-1)

    out = _call(V_EEVEE, "NORMAL", "OBJECT", "WORLD")
    expect = ROT_SCALE @ v
    expect = expect / torch.linalg.vector_norm(expect)
    assert torch.allclose(out, expect, atol=1e-12)
    eevee = torch.tensor([0.0276794, 0.9331055, 0.3576660], dtype=torch.float64)
    assert torch.allclose(out, eevee, atol=1e-3)


def test_normal_does_not_stay_perpendicular_under_shear(monkeypatch):
    # Ground-truth EEVEE violates the textbook normal-map invariant: with the
    # plain direction map, a normal/tangent pair does NOT stay perpendicular
    # under shear (dot ~ -0.232 for WORLD->OBJECT here, ~ +0.077 for
    # OBJECT->WORLD). Guard against "fixing" this back to the Cycles
    # inverse-transpose convention, which would zero these dots.
    _patch_object_matrix(monkeypatch, SHEAR)
    n = torch.tensor([0.3, -0.5, 0.8], dtype=torch.float64)
    t = torch.tensor([0.5, 0.8, 0.3125], dtype=torch.float64)
    t = t - (n @ t) / (n @ n) * n
    assert abs(float(n @ t)) < 1e-15
    for vfrom, vto in [("WORLD", "OBJECT"), ("OBJECT", "WORLD")]:
        n2 = _call(n.tolist(), "NORMAL", vfrom, vto)
        t2 = _call(t.tolist(), "VECTOR", vfrom, vto)
        assert abs(float(n2 @ t2)) > 1e-2, (vfrom, vto, float(n2 @ t2))


def test_normal_sheared_roundtrip(monkeypatch):
    # OBJECT->WORLD then WORLD->OBJECT recovers the normalized input: the
    # plain direction maps compose as L^-1 @ L == I (renormalization commutes).
    _patch_object_matrix(monkeypatch, SHEAR)
    n = [0.3, -0.5, 0.8]
    mid = _call(n, "NORMAL", "OBJECT", "WORLD")
    back = _call(mid.tolist(), "NORMAL", "WORLD", "OBJECT")
    expect = torch.tensor(n, dtype=torch.float64)
    expect = expect / torch.linalg.vector_norm(expect)
    assert torch.allclose(back, expect, atol=1e-12)


def test_gradcheck_normal_sheared(monkeypatch):
    _patch_object_matrix(monkeypatch, SHEAR)
    v = (torch.rand(4, 3, dtype=torch.float64) + 0.5).requires_grad_(True)

    def f(vector):
        return vector_transform(
            {"Vector": vector},
            {"vector_type": "NORMAL", "convert_from": "WORLD", "convert_to": "OBJECT"},
            None,
        )["Vector"]

    assert torch.autograd.gradcheck(f, (v,), eps=1e-6, atol=1e-4)


# --------------------------------------------------------------------------- #
# (b) gradcheck on a differentiable op (float64, CPU)
# --------------------------------------------------------------------------- #
def test_gradcheck_point():
    v = torch.rand(5, 3, dtype=torch.float64, requires_grad=True)

    def f(vector):
        return vector_transform(
            {"Vector": vector},
            {"vector_type": "POINT", "convert_from": "WORLD", "convert_to": "CAMERA"},
            None,
        )["Vector"]

    assert torch.autograd.gradcheck(f, (v,), eps=1e-6, atol=1e-4)


def test_gradcheck_vector():
    v = torch.rand(5, 3, dtype=torch.float64, requires_grad=True)

    def f(vector):
        return vector_transform(
            {"Vector": vector},
            {"vector_type": "VECTOR", "convert_from": "CAMERA", "convert_to": "WORLD"},
            None,
        )["Vector"]

    assert torch.autograd.gradcheck(f, (v,), eps=1e-6, atol=1e-4)


def test_gradcheck_normal():
    # Keep inputs away from the zero-length cusp so the gradient is well defined.
    v = (torch.rand(5, 3, dtype=torch.float64) + 0.5).requires_grad_(True)

    def f(vector):
        return vector_transform(
            {"Vector": vector},
            {"vector_type": "NORMAL", "convert_from": "WORLD", "convert_to": "CAMERA"},
            None,
        )["Vector"]

    assert torch.autograd.gradcheck(f, (v,), eps=1e-6, atol=1e-4)


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy). Not run here; central run handles bpy-marked tests.
# --------------------------------------------------------------------------- #
def _transform_material(vector_type, convert_from, convert_to):
    """Feed TexCoord.Generated -> VectorTransform -> Emission.Color -> Output.

    Generated coords span [0,1] over the plane (z constant at 0.5), so the
    rendered image is the (clamped) transformed coordinate field.
    """

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        vt = nt.nodes.new("ShaderNodeVectorTransform")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        vt.vector_type = vector_type
        vt.convert_from = convert_from
        vt.convert_to = convert_to

        nt.links.new(tc.outputs["Generated"], vt.inputs["Vector"])
        nt.links.new(vt.outputs["Vector"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
@pytest.mark.parametrize(
    "vector_type,convert_from,convert_to",
    [
        # Identity-space conversions: output == Generated, stays inside [0,1].
        ("POINT", "WORLD", "WORLD"),
        ("POINT", "WORLD", "OBJECT"),
        ("VECTOR", "WORLD", "CAMERA"),
        # POINT into camera space: z -> 0.5 - CAM_Z (clamps to 0 in the preview).
        ("POINT", "WORLD", "CAMERA"),
    ],
)
def test_vector_transform_alignment(vector_type, convert_from, convert_to):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_transform_material(vector_type, convert_from, convert_to))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border (plane fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, (
        f"{vector_type} {convert_from}->{convert_to}: interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )
