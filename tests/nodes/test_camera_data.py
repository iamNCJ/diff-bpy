"""Tests for ShaderNodeCameraData: pure-torch values, gradcheck, EEVEE alignment.

The Camera Data node reports the shading point's relationship to the active
camera. On the canonical scene the camera is an orthographic camera at
``(0, 0, 3)`` looking down ``-Z`` and the surface is the flat plane at ``z = 0``.
This forward produces the EEVEE values for that geometry:

* ``View Vector``   = ``normalize(P.x, P.y, camera_z - P.z)``  (camera-space, +Z forward)
* ``View Z Depth``  = ``camera_z - P.z``  (= 3 on the plane)
* ``View Distance`` = ``|camera - P|``    (= 3 at the centre, ~3.30 at corners)

The alignment test renders each output through Emission.Color and compares to
EEVEE; the signed View Vector is recovered through a multiply-add decode so its
negative components survive the Emission clamp.
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.camera_data import camera_data
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)
CAM_Z = 3.0


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape asserts
# --------------------------------------------------------------------------- #
def test_outputs_present():
    out = camera_data({}, {}, make_plane_context(res=8))
    assert set(out.keys()) == {"View Vector", "View Z Depth", "View Distance"}


def test_shapes():
    ctx = make_plane_context(res=8)
    out = camera_data({}, {}, ctx)
    assert out["View Vector"].shape == (8, 8, 3)
    assert out["View Z Depth"].shape == (8, 8, 1)
    assert out["View Distance"].shape == (8, 8, 1)


def test_view_z_depth_is_constant_camera_z():
    # On the z=0 plane the camera-space depth equals camera_z everywhere.
    ctx = make_plane_context(res=16)
    out = camera_data({}, {}, ctx)
    assert torch.allclose(out["View Z Depth"], torch.full_like(out["View Z Depth"], CAM_Z))


def test_view_vector_is_normalized():
    ctx = make_plane_context(res=16)
    vv = camera_data({}, {}, ctx)["View Vector"]
    norms = vv.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)


def test_view_vector_z_is_positive():
    # Camera forward is +Z in camera space; every plane point is in front of it.
    ctx = make_plane_context(res=16)
    vv = camera_data({}, {}, ctx)["View Vector"]
    assert (vv[..., 2] > 0).all()


def test_view_vector_matches_analytic_formula():
    # View Vector = normalize(P.x, P.y, camera_z - P.z).
    ctx = make_plane_context(res=16)
    P = ctx.position
    expected = torch.stack([P[..., 0], P[..., 1], CAM_Z - P[..., 2]], dim=-1)
    expected = expected / expected.norm(dim=-1, keepdim=True)
    vv = camera_data({}, {}, ctx)["View Vector"]
    assert torch.allclose(vv, expected, atol=1e-6)


def test_view_distance_matches_euclidean():
    ctx = make_plane_context(res=16)
    P = ctx.position
    cam = torch.tensor([0.0, 0.0, CAM_Z])
    expected = (cam - P).norm(dim=-1, keepdim=True)
    out = camera_data({}, {}, ctx)["View Distance"]
    assert torch.allclose(out, expected, atol=1e-6)


def test_center_pixel_values():
    # Near the plane centre the point is ~(0,0,0): View Vector ~ (~0, ~0, 1),
    # depth = 3, distance = 3.
    ctx = make_plane_context(res=RES)
    out = camera_data({}, {}, ctx)
    c = RES // 2
    vv = out["View Vector"][c, c]
    assert vv[2] > 0.999
    assert abs(float(vv[0])) < 0.02 and abs(float(vv[1])) < 0.02
    assert float(out["View Z Depth"][c, c]) == pytest.approx(CAM_Z, abs=1e-5)
    # The centre pixel is offset half a pixel from (0,0), so distance is just over 3.
    assert float(out["View Distance"][c, c]) == pytest.approx(CAM_Z, abs=1e-2)


def test_distance_at_least_z_depth():
    # |camera - P| >= |camera_z - P.z| for any in-plane offset.
    ctx = make_plane_context(res=16)
    out = camera_data({}, {}, ctx)
    assert (out["View Distance"] >= out["View Z Depth"] - 1e-6).all()


def test_distance_grows_outward():
    # Distance is minimal at the centre and larger at the corners.
    ctx = make_plane_context(res=RES)
    d = camera_data({}, {}, ctx)["View Distance"]
    c = RES // 2
    assert float(d[c, c]) < float(d[0, 0])
    assert float(d[c, c]) < float(d[RES - 1, RES - 1])


def test_inputs_and_props_ignored():
    # The node has no inputs/props; passing junk must not change the result.
    ctx = make_plane_context(res=8)
    a = camera_data({}, {}, ctx)
    b = camera_data({"Nonsense": torch.rand(8, 8, 3)}, {"junk": 1}, ctx)
    for k in a:
        assert torch.allclose(a[k], b[k])


# --------------------------------------------------------------------------- #
# (b) gradcheck on the differentiable outputs (float64, CPU)
# --------------------------------------------------------------------------- #
def _ctx_from_position(pos):
    """Build a minimal ShadingContext whose .position is the given tensor."""
    from diff_bpy.nodes._context import ShadingContext

    zeros = torch.zeros_like(pos)
    return ShadingContext(
        uv=zeros[..., :2],
        generated=zeros,
        object=pos,
        position=pos,
        normal=zeros,
        view=zeros,
        resolution=(pos.shape[0], 1),
    )


def test_gradcheck_all_outputs():
    # Keep points away from the camera so View Vector / distance are smooth.
    pos = torch.randn(6, 3, dtype=torch.float64, requires_grad=True)

    def f(p):
        out = camera_data({}, {}, _ctx_from_position(p))
        return torch.cat(
            [out["View Vector"], out["View Z Depth"], out["View Distance"]], dim=-1
        )

    assert torch.autograd.gradcheck(f, (pos,), eps=1e-6, atol=1e-5)


def test_z_depth_grad_is_minus_one_in_z():
    # d(View Z Depth)/d(P.z) = -1 (camera_z - P.z); zero in x, y.
    pos = torch.tensor([[0.3, -0.2, 0.1]], dtype=torch.float64, requires_grad=True)
    out = camera_data({}, {}, _ctx_from_position(pos))["View Z Depth"]
    out.sum().backward()
    assert torch.allclose(pos.grad, torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float64))


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy). Central run handles bpy-marked tests.
# --------------------------------------------------------------------------- #
def _scalar_material(output_name):
    """Camera Data <scalar output> -> Emission.Color -> Output."""

    def build(nt):
        cd = nt.nodes.new("ShaderNodeCameraData")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(cd.outputs[output_name], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


def _view_vector_decode_material():
    """Camera Data View Vector, encoded as ``V*0.5 + 0.5`` so negatives survive.

    A Vector Math MULTIPLY_ADD maps the signed [-1, 1] components into [0, 1]
    before they hit the Emission clamp; the test decodes ``(rgb - 0.5) / 0.5``.
    """

    def build(nt):
        cd = nt.nodes.new("ShaderNodeCameraData")
        vm = nt.nodes.new("ShaderNodeVectorMath")
        vm.operation = "MULTIPLY_ADD"
        vm.inputs[1].default_value = (0.5, 0.5, 0.5)
        vm.inputs[2].default_value = (0.5, 0.5, 0.5)
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(cd.outputs["View Vector"], vm.inputs[0])
        nt.links.new(vm.outputs["Vector"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
def test_view_vector_alignment():
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_view_vector_decode_material())
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border (plane fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, (
        f"View Vector interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )


@pytest.mark.bpy
@pytest.mark.parametrize("output_name", ["View Z Depth", "View Distance"])
def test_scalar_output_alignment(output_name):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_scalar_material(output_name))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border (plane fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, (
        f"{output_name} interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )
