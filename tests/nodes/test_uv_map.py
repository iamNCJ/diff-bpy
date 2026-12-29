"""Tests for ShaderNodeUVMap: pure-torch values, gradient flow, EEVEE align.

The UV Map node has a single ``UV`` output and no input sockets. On the
canonical flat plane (quad at z=0 carrying the default UV layer spanning
``[0, 1]^2``) EEVEE reports:

    UV = (u, v, 0) = ctx.uv padded with a zero z channel.

This is the same value the ``UV`` output of Texture Coordinate yields on this
scene; it aligns to render precision (interior max abs diff <= 5e-3).
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.uv_map import uv_map
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape tests
# --------------------------------------------------------------------------- #
def test_output_identifier_is_uv_only():
    out = uv_map({}, {}, make_plane_context(res=4))
    assert set(out) == {"UV"}


def test_uv_output_is_vec3():
    ctx = make_plane_context(res=6)
    out = uv_map({}, {}, ctx)
    assert out["UV"].shape == (6, 6, 3)


def test_uv_equals_context_uv_with_zero_z():
    ctx = make_plane_context(res=10)
    out = uv_map({}, {}, ctx)["UV"]
    # First two channels are exactly ctx.uv; the third is zero.
    assert torch.equal(out[..., :2], ctx.uv)
    assert torch.allclose(out[..., 2], torch.zeros(10, 10), atol=1e-12)


def test_uv_matches_texcoord_uv_output():
    # UV Map must agree with Texture Coordinate's UV output on this scene.
    from diff_bpy.nodes.input import tex_coord

    ctx = make_plane_context(res=8)
    ours = uv_map({}, {}, ctx)["UV"]
    tc = tex_coord({}, {}, ctx)["UV"]
    assert torch.equal(ours, tc)


def test_uv_range_is_unit_square():
    # Pixel centers sample (0, 1); with res=n the values lie in [0.5/n, 1-0.5/n].
    n = 16
    ctx = make_plane_context(res=n)
    out = uv_map({}, {}, ctx)["UV"]
    lo, hi = 0.5 / n, 1.0 - 0.5 / n
    assert out[..., :2].min() >= lo - 1e-6
    assert out[..., :2].max() <= hi + 1e-6


def test_v_increases_upward_u_increases_rightward():
    # Blender UV convention: u along columns (rightward), v along rows (upward).
    ctx = make_plane_context(res=4)
    out = uv_map({}, {}, ctx)["UV"]
    u, v = out[..., 0], out[..., 1]
    # u is constant down a column and increasing across columns.
    assert torch.all(u[0] == u[1])
    assert torch.all(u[:, 1:] > u[:, :-1])
    # v is constant across a row and increasing down rows.
    assert torch.all(v[:, 0] == v[:, 1])
    assert torch.all(v[1:, :] > v[:-1, :])


def test_inputs_and_props_are_ignored():
    ctx = make_plane_context(res=4)
    base = uv_map({}, {}, ctx)["UV"]
    # Garbage inputs and either prop value must not change the output: the node
    # has no input sockets, and on the single-UV-layer plane the props are inert.
    other = uv_map(
        {"Color": torch.rand(4, 4, 3), "Foo": 1.0},
        {"from_instancer": True, "uv_map": "SomeLayer"},
        ctx,
    )["UV"]
    assert torch.equal(base, other)


def test_dtype_and_device_follow_context():
    ctx = make_plane_context(res=4, dtype=torch.float64)
    out = uv_map({}, {}, ctx)["UV"]
    assert out.dtype == torch.float64
    assert out.device == ctx.uv.device


# --------------------------------------------------------------------------- #
# (b) gradient flow. The node has no parameters; the contract is that ctx.uv is
# forwarded without breaking autograd. A float64 gradcheck on a leaf uv tensor
# verifies the (identity-on-uv, zero-on-z) Jacobian.
# --------------------------------------------------------------------------- #
def test_gradcheck_uv_passthrough():
    uv = torch.rand(3, 3, 2, dtype=torch.float64, requires_grad=True)

    class _Ctx:
        pass

    def f(u):
        ctx = _Ctx()
        ctx.uv = u
        return uv_map({}, {}, ctx)["UV"]

    assert torch.autograd.gradcheck(f, (uv,), eps=1e-6, atol=1e-6)


def test_gradient_flows_through_uv():
    uv = torch.rand(4, 4, 2, dtype=torch.float64, requires_grad=True)

    class _Ctx:
        pass

    ctx = _Ctx()
    ctx.uv = uv
    out = uv_map({}, {}, ctx)["UV"]
    out.sum().backward()
    # The two UV channels pass through as identity (grad 1); z is a fresh zero
    # with no dependence on uv, so the gradient w.r.t. every uv element is 1.
    assert torch.allclose(uv.grad, torch.ones_like(uv), atol=1e-12)


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy). Central run handles bpy-marked tests.
# --------------------------------------------------------------------------- #
def _uv_material(from_instancer=False, uv_name=""):
    """UVMap.UV -> Emission.Color -> Output.

    The UV vector is fed straight into the Emission color and previewed, so the
    rendered image *is* the UV value (u in red, v in green, 0 in blue).
    """

    def build(nt):
        node = nt.nodes.new("ShaderNodeUVMap")
        node.from_instancer = from_instancer
        node.uv_map = uv_name
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(node.outputs["UV"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


def _render_pair(build_fn):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(build_fn)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)
    assert ref.shape == ours.shape == (RES, RES, 3)
    return ours, ref


@pytest.mark.bpy
def test_uv_alignment():
    ours, ref = _render_pair(_uv_material())
    m = 2  # crop AA border (plane fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, (
        f"UV: interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )
