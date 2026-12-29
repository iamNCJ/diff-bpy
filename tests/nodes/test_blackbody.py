"""Tests for ShaderNodeBlackbody (EEVEE-sampled LUT + differentiable interp)."""

import numpy as np
import pytest
import torch

from diff_bpy.nodes.blackbody import _DT, _LUT, _T0, blackbody


def test_output_shape_and_channels():
    t = torch.rand(4, 5, 1) * 8000 + 1000
    out = blackbody({"Temperature": t}, {}, None)
    assert set(out) == {"Color"}
    assert out["Color"].shape == (4, 5, 3)


def test_hits_lut_sample_points_exactly():
    for i in (0, 50, 128, len(_LUT) - 1):
        t = torch.tensor([[_T0 + i * _DT]])
        out = blackbody({"Temperature": t}, {}, None)["Color"]
        assert torch.allclose(out[0], _LUT[i].float(), atol=1e-5)


def test_clamps_outside_range():
    lo = blackbody({"Temperature": torch.tensor([[100.0]])}, {}, None)["Color"]
    hi = blackbody({"Temperature": torch.tensor([[50000.0]])}, {}, None)["Color"]
    assert torch.allclose(lo[0], _LUT[0].float(), atol=1e-5)
    assert torch.allclose(hi[0], _LUT[-1].float(), atol=1e-5)


def test_hotter_is_bluer():
    warm = blackbody({"Temperature": torch.tensor([[3000.0]])}, {}, None)["Color"][0]
    cool = blackbody({"Temperature": torch.tensor([[9000.0]])}, {}, None)["Color"][0]
    assert float(cool[2] / cool[0]) > float(warm[2] / warm[0])  # bluer when hotter


def test_gradcheck_in_temperature():
    # Piecewise-linear in T: a 1 K finite-difference step stays within a LUT cell,
    # so the secant slope equals the analytic interpolation gradient.
    t = torch.tensor([[3000.0], [6500.0], [1350.0]], dtype=torch.float64, requires_grad=True)
    f = lambda x: blackbody({"Temperature": x}, {}, None)["Color"]
    assert torch.autograd.gradcheck(f, (t,), eps=1.0, atol=1e-4)


def test_temperature_gradient_is_nonzero():
    t = torch.tensor([[2500.0]], requires_grad=True)
    blackbody({"Temperature": t}, {}, None)["Color"].sum().backward()
    assert t.grad is not None and float(t.grad.abs()) > 0.0


def _ramp_material(nt):
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    mr = nt.nodes.new("ShaderNodeMapRange")
    bb = nt.nodes.new("ShaderNodeBlackbody")
    em = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["X"], mr.inputs["Value"])
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 1.0
    mr.inputs["To Min"].default_value = 800.0
    mr.inputs["To Max"].default_value = 12000.0
    mr.clamp = True
    nt.links.new(mr.outputs["Result"], bb.inputs["Temperature"])
    nt.links.new(bb.outputs["Color"], em.inputs["Color"])
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])


@pytest.mark.bpy
def test_blackbody_alignment_full_range():
    """LUT forward vs EEVEE across the whole 800-12000 K ramp (incl. low-T reds)."""
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    res = 256
    mat = make_material(_ramp_material)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=res)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=res))
    m = 2
    max_diff = float(np.abs(ours[m:-m, m:-m] - ref[m:-m, m:-m]).max())
    assert max_diff < 5e-3, f"interior max diff {max_diff}"
