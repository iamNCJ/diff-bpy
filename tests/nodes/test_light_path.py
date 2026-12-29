"""Tests for ShaderNodeLightPath: pure-torch values, gradcheck, EEVEE alignment.

The Light Path node has no inputs and no properties; every output reports the
state of the ray that reached the shading point. On the canonical scene the
surface is shaded by a **primary camera ray** (orthographic camera at
``(0, 0, 3)`` looking ``-Z``, flat plane at ``z = 0``), so the EEVEE values are:

    Is Camera Ray         = 1.0   (the shading ray is the primary camera ray)
    Is Shadow Ray         = 0.0
    Is Diffuse Ray        = 0.0
    Is Glossy Ray         = 0.0
    Is Singular Ray       = 0.0
    Is Reflection Ray     = 0.0
    Is Transmission Ray   = 0.0
    Is Volume Scatter Ray = 0.0
    Ray Length            = |camera - P|   (= 3 at the centre, ~3.30 at corners)
    Ray Depth             = 0
    Diffuse Depth         = 0
    Glossy Depth          = 0
    Transparent Depth     = 0
    Transmission Depth    = 0
    Portal Depth          = 0

The flat-plane value-preview alignment is checked for ``Is Camera Ray`` (= 1
everywhere, rendered white). ``Ray Length`` is the only spatially varying,
differentiable output and gets a float64 gradcheck.
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import ShadingContext, make_plane_context
from diff_bpy.nodes.light_path import light_path
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)
CAM_Z = 3.0

_FLAG_KEYS = (
    "Is Camera Ray",
    "Is Shadow Ray",
    "Is Diffuse Ray",
    "Is Glossy Ray",
    "Is Singular Ray",
    "Is Reflection Ray",
    "Is Transmission Ray",
    "Is Volume Scatter Ray",
)
_DEPTH_KEYS = (
    "Ray Depth",
    "Diffuse Depth",
    "Glossy Depth",
    "Transparent Depth",
    "Transmission Depth",
    "Portal Depth",
)


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape tests
# --------------------------------------------------------------------------- #
def test_output_identifiers_complete():
    out = light_path({}, {}, make_plane_context(res=4))
    assert set(out) == set(_FLAG_KEYS) | {"Ray Length"} | set(_DEPTH_KEYS)


def test_all_outputs_are_scalar_fields():
    ctx = make_plane_context(res=6)
    out = light_path({}, {}, ctx)
    for key, v in out.items():
        assert v.shape == (6, 6, 1), key


def test_is_camera_ray_is_one():
    ctx = make_plane_context(res=8)
    out = light_path({}, {}, ctx)
    assert torch.allclose(out["Is Camera Ray"], torch.ones(8, 8, 1), atol=1e-12)


def test_other_flags_are_zero():
    ctx = make_plane_context(res=8)
    out = light_path({}, {}, ctx)
    for key in _FLAG_KEYS:
        if key == "Is Camera Ray":
            continue
        assert torch.allclose(out[key], torch.zeros(8, 8, 1), atol=1e-12), key


def test_all_depths_are_zero():
    ctx = make_plane_context(res=8)
    out = light_path({}, {}, ctx)
    for key in _DEPTH_KEYS:
        assert torch.allclose(out[key], torch.zeros(8, 8, 1), atol=1e-12), key


def test_ray_length_matches_euclidean_distance():
    ctx = make_plane_context(res=16)
    P = ctx.position
    cam = torch.tensor([0.0, 0.0, CAM_Z])
    expected = (cam - P).norm(dim=-1, keepdim=True)
    out = light_path({}, {}, ctx)["Ray Length"]
    assert torch.allclose(out, expected, atol=1e-6)


def test_ray_length_center_and_growth():
    # Distance is minimal (~camera_z) at the centre and larger at the corners.
    ctx = make_plane_context(res=RES)
    rl = light_path({}, {}, ctx)["Ray Length"]
    c = RES // 2
    assert float(rl[c, c]) == pytest.approx(CAM_Z, abs=1e-2)
    assert float(rl[c, c]) < float(rl[0, 0])
    assert float(rl[c, c]) < float(rl[RES - 1, RES - 1])


def test_ray_length_at_least_camera_z():
    # |camera - P| >= |camera_z - P.z| = camera_z for any in-plane offset.
    ctx = make_plane_context(res=16)
    rl = light_path({}, {}, ctx)["Ray Length"]
    assert (rl >= CAM_Z - 1e-6).all()


def test_inputs_and_props_ignored():
    # The node has no inputs/props; passing junk must not change the result.
    ctx = make_plane_context(res=8)
    a = light_path({}, {}, ctx)
    b = light_path(
        {"Nonsense": torch.rand(8, 8, 3)},
        {"junk": 1, "__value__": 9.0},
        ctx,
    )
    for k in a:
        assert torch.allclose(a[k], b[k]), k


def test_dtype_and_device_follow_context():
    ctx = make_plane_context(res=4, dtype=torch.float64)
    out = light_path({}, {}, ctx)
    for key, v in out.items():
        assert v.dtype == torch.float64, key
        assert v.device == ctx.position.device, key


# --------------------------------------------------------------------------- #
# (b) gradcheck: Ray Length is the only differentiable output (distance to the
# camera). The flags/depths are constants and carry no gradient.
# --------------------------------------------------------------------------- #
def _ctx_from_position(pos):
    """Build a minimal ShadingContext whose .position is the given tensor."""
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


def test_gradcheck_ray_length():
    # Keep points away from the camera so the distance is smooth (the canonical
    # plane is always ~3 units away; random points here are well separated too).
    pos = torch.randn(6, 3, dtype=torch.float64, requires_grad=True)

    def f(p):
        return light_path({}, {}, _ctx_from_position(p))["Ray Length"]

    assert torch.autograd.gradcheck(f, (pos,), eps=1e-6, atol=1e-5)


def test_ray_length_gradient_points_from_camera():
    # d|cam - P|/dP = (P - cam) / |P - cam| (the unit vector from camera to P).
    pos = torch.tensor([[0.3, -0.2, 0.1]], dtype=torch.float64, requires_grad=True)
    out = light_path({}, {}, _ctx_from_position(pos))["Ray Length"]
    out.sum().backward()
    cam = torch.tensor([[0.0, 0.0, CAM_Z]], dtype=torch.float64)
    expected = (pos.detach() - cam)
    expected = expected / expected.norm(dim=-1, keepdim=True)
    assert torch.allclose(pos.grad, expected, atol=1e-9)


def test_flags_and_depths_have_no_grad_path():
    # Constant outputs do not depend on ctx.position -> their grad is zero.
    pos = torch.randn(3, 3, dtype=torch.float64, requires_grad=True)
    out = light_path({}, {}, _ctx_from_position(pos))
    for key in (*_FLAG_KEYS, *_DEPTH_KEYS):
        assert not out[key].requires_grad, key


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy). Central run handles bpy-marked tests.
# Value-preview the flat output Is Camera Ray (= 1 everywhere -> white).
# --------------------------------------------------------------------------- #
def _light_path_material(output_name):
    """Light Path.<output_name> -> Emission.Color -> Output."""

    def build(nt):
        lp = nt.nodes.new("ShaderNodeLightPath")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(lp.outputs[output_name], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
def test_is_camera_ray_alignment():
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_light_path_material("Is Camera Ray"))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border (plane fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, (
        f"Is Camera Ray interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )
