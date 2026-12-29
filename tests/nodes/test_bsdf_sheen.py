"""Tests for ShaderNodeBsdfSheen (dielectric cloth closure).

Pure-torch tests assert the returned closure type, ``kind`` and
``SurfaceParams`` field values for given inputs; a gradient-through-render check
verifies gradients reach the Color input through ``render_full_shading``; and a
``bpy``-gated alignment test compares the forward render against the EEVEE
oracle. (Blender 5.x renders the *standalone* Sheen BSDF as a plain Lambert
``Color * N.L / pi`` -- its roughness has no effect, verified by sweeping a
tilted normal -- which the diffuse ``kind="sheen"`` fold already matches; the
grazing-angle LTC sheen lobe only appears via the *Principled* Sheen layer, which
is modeled in ``render/sheen.py``.)
"""

import numpy as np
import pytest
import torch

from diff_bpy import values
from diff_bpy.closure import BsdfClosure, SurfaceParams
from diff_bpy.nodes.bsdf_sheen import bsdf_sheen


def test_returns_sheen_closure():
    out = bsdf_sheen({"Color": torch.tensor([0.2, 0.4, 0.6]),
                      "Roughness": torch.tensor([0.3])}, {}, None)
    assert set(out) == {"BSDF"}
    c = out["BSDF"]
    assert isinstance(c, BsdfClosure) and c.kind == "sheen"
    assert isinstance(c.params, SurfaceParams)
    assert torch.allclose(c.params.base_color, torch.tensor([0.2, 0.4, 0.6]))
    assert float(c.params.metallic) == pytest.approx(0.0)  # dielectric
    assert float(c.params.roughness) == pytest.approx(0.3)


def test_defaults():
    c = bsdf_sheen({}, {}, None)["BSDF"]
    assert c.params.base_color.shape == (3,)
    assert torch.allclose(c.params.base_color, torch.full((3,), 0.8))
    assert float(c.params.metallic) == pytest.approx(0.0)
    assert float(c.params.roughness) == pytest.approx(0.5)
    assert c.params.normal is None


def test_normal_is_passed_through():
    normal = torch.tensor([0.0, 1.0, 0.0])
    c = bsdf_sheen({"Color": torch.tensor([0.2, 0.4, 0.6]),
                    "Normal": normal}, {}, None)["BSDF"]
    assert c.params.normal is normal


def test_color_scalar_broadcasts_to_vec3():
    c = bsdf_sheen({"Color": torch.tensor([0.5])}, {}, None)["BSDF"]
    assert c.params.base_color.shape == (3,)
    assert torch.allclose(c.params.base_color, values.to_vec3(torch.tensor([0.5])))


def test_distribution_prop_does_not_change_mapping():
    out = bsdf_sheen({"Color": torch.tensor([0.2, 0.4, 0.6])},
                     {"distribution": "MICROFIBER"}, None)
    c = out["BSDF"]
    assert c.kind == "sheen"
    assert torch.allclose(c.params.base_color, torch.tensor([0.2, 0.4, 0.6]))


def test_gradient_through_render():
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.render import render_full_shading

    ctx = make_plane_context(res=3)
    base = torch.tensor([0.2, 0.4, 0.6], requires_grad=True)
    img = render_full_shading(bsdf_sheen({"Color": base}, {}, ctx)["BSDF"], ctx)
    img.mean().backward()
    assert base.grad is not None and torch.isfinite(base.grad).all()
    assert torch.any(base.grad != 0)


# --- Principled sheen layer (render/sheen.py) --------------------------------
#
# EEVEE 5.1.2 renders the Principled sheen as a *scaled diffuse* closure, so the
# direct lobe is Lambert-shaped in the light direction. Bug #12: the old code
# instead evaluated a per-light LTC in a view-tangent frame that degenerates to
# the zero vector when view == normal (every pixel of the canonical flat plane),
# blowing the re-aim factor up to 1/n_dot_l^3 (~+40-57% at the plane corners).
# The correct re-aim is retro = n_dot_l / n_dot_v (== 1 on the calibrated
# light == view diagonal).

# Exact grid nodes of the EEVEE-measured tables at Sheen Roughness 0.80.
_ROW_R080 = 15          # _SHEEN_ROUGH.index(0.80)
_COL_NV10 = 11          # _SHEEN_NV.index(1.0)
_COL_NV084 = 7          # _SHEEN_NV.index(0.84805)


def _layer(nl, nv, *, w=1.0, rough=0.8, tint=(1.0, 1.0, 1.0), ambient=0.0,
           dtype=torch.float64):
    """Call sheen_layer on a single sample with unit irradiance."""
    from diff_bpy.render.sheen import sheen_layer

    nl_t = torch.tensor([[nl]], dtype=dtype)
    nv_t = torch.tensor([[nv]], dtype=dtype)
    sin_l = float(np.sqrt(max(1.0 - nl * nl, 0.0)))
    sin_v = float(np.sqrt(max(1.0 - nv * nv, 0.0)))
    normal = torch.tensor([[0.0, 0.0, 1.0]], dtype=dtype)
    return sheen_layer(
        sheen_weight=torch.tensor([[w]], dtype=dtype),
        sheen_roughness=torch.tensor([[rough]], dtype=dtype),
        sheen_tint=torch.tensor([list(tint)], dtype=dtype),
        n_dot_v=nv_t,
        n_dot_l=nl_t,
        light_dir=torch.tensor([[sin_l, 0.0, nl]], dtype=dtype),
        view=torch.tensor([[sin_v, 0.0, nv]], dtype=dtype),
        normal=normal,
        irr=torch.ones((1, 3), dtype=dtype),
        ambient=torch.tensor(ambient, dtype=dtype),
    )


def test_sheen_layer_lambert_at_view_equals_normal():
    """view == normal (canonical flat plane): the lobe must be Lambert,
    ``Bd(nv=1) * n_dot_l`` -- not the degenerate-frame ``Bd / n_dot_l^3``."""
    from diff_bpy.render.sheen import _SHEEN_A, _SHEEN_BD

    bd1 = _SHEEN_BD[_ROW_R080][_COL_NV10]   # 0.04785
    a1 = _SHEEN_A[_ROW_R080][_COL_NV10]     # 0.14993
    nl = 0.8926                              # the canonical plane corner
    one_m, add = _layer(nl, 1.0)
    expected = bd1 * nl
    assert torch.allclose(add, torch.full((1, 3), expected, dtype=torch.float64),
                          rtol=1e-6, atol=0.0)
    assert float(one_m[0, 0]) == pytest.approx(1.0 - a1, rel=1e-6)
    # Regression guard for bug #12: the degenerate frame gave Bd / nl^3, which
    # is 1/nl^4 (~1.57x at the corner) times the correct Lambert value.
    buggy = bd1 / nl ** 3
    assert float(add[0, 0]) < 0.7 * buggy
    # Overhead light on the flat plane: retro == 1 exactly.
    _, add_top = _layer(1.0, 1.0)
    assert float(add_top[0, 0]) == pytest.approx(bd1, rel=1e-6)


def test_sheen_layer_diagonal_retro_is_one():
    """light == view (the calibration diagonal): the measured table value is
    carried unchanged, so the tilted-normal calibration is undisturbed."""
    from diff_bpy.render.sheen import _SHEEN_BD, _SHEEN_NV

    nv = _SHEEN_NV[_COL_NV084]              # 0.84805
    bd = _SHEEN_BD[_ROW_R080][_COL_NV084]   # 0.05825
    _, add = _layer(nv, nv)
    assert float(add[0, 0]) == pytest.approx(bd, rel=1e-6)


def test_sheen_layer_zero_weight_is_exactly_zero():
    one_m, add = _layer(0.9, 1.0, w=0.0)
    assert torch.equal(add, torch.zeros_like(add))
    assert torch.equal(one_m, torch.ones_like(one_m))


def test_sheen_layer_degenerate_view_no_nan_grads():
    """view exactly parallel to normal, from grazing to overhead light: values
    and gradients stay finite (the old zero-vector tangent frame lived here)."""
    from diff_bpy.render.sheen import sheen_layer

    dt = torch.float64
    nl = torch.tensor([[0.07], [0.5], [1.0]], dtype=dt, requires_grad=True)
    w = torch.full((3, 1), 0.8, dtype=dt, requires_grad=True)
    rough = torch.full((3, 1), 0.77, dtype=dt, requires_grad=True)
    view = torch.tensor([0.0, 0.0, 1.0], dtype=dt).expand(3, 3)
    one_m, add = sheen_layer(
        sheen_weight=w, sheen_roughness=rough,
        sheen_tint=torch.full((3, 3), 0.6, dtype=dt),
        n_dot_v=torch.ones((3, 1), dtype=dt), n_dot_l=nl,
        light_dir=view, view=view, normal=view,
        irr=torch.ones((3, 3), dtype=dt), ambient=torch.tensor(0.05, dtype=dt),
    )
    assert torch.isfinite(add).all() and torch.isfinite(one_m).all()
    (add.sum() + one_m.sum()).backward()
    for leaf in (nl, w, rough):
        assert leaf.grad is not None and torch.isfinite(leaf.grad).all()
    assert torch.any(nl.grad != 0)


def test_sheen_layer_gradcheck():
    from diff_bpy.render.sheen import sheen_layer

    dt = torch.float64

    def fn(w, rough, nv, nl, tint):
        view = torch.tensor([0.0, 0.0, 1.0], dtype=dt).expand(1, 3)
        one_m, add = sheen_layer(
            sheen_weight=w, sheen_roughness=rough, sheen_tint=tint,
            n_dot_v=nv, n_dot_l=nl,
            light_dir=view, view=view, normal=view,
            irr=torch.full((1, 3), 1.3, dtype=dt),
            ambient=torch.tensor(0.1, dtype=dt),
        )
        return torch.cat([one_m, add], dim=-1)

    # Interior points: away from clamp edges and table-cell boundaries.
    args = (
        torch.tensor([[0.7]], dtype=dt, requires_grad=True),           # weight
        torch.tensor([[0.77]], dtype=dt, requires_grad=True),          # roughness
        torch.tensor([[0.93]], dtype=dt, requires_grad=True),          # n_dot_v
        torch.tensor([[0.85]], dtype=dt, requires_grad=True),          # n_dot_l
        torch.tensor([[0.3, 0.6, 0.9]], dtype=dt, requires_grad=True), # tint
    )
    assert torch.autograd.gradcheck(fn, args)


@pytest.mark.bpy
def test_principled_sheen_alignment_flat():
    """Bug #12 repro: Sheen Weight 1, Sheen Roughness 0.8 over a black base on
    the canonical flat plane (view == normal at every pixel). Before the fix the
    degenerate LTC frame inflated the corners (mean|err| ~0.021, max ~0.053,
    corner-region ~0.038); the Lambert fold aligns to mean ~9e-4."""
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_full_shading
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfPrincipled")
        n.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        n.inputs["Specular IOR Level"].default_value = 0.0
        n.inputs["Sheen Weight"].default_value = 1.0
        n.inputs["Sheen Roughness"].default_value = 0.8
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=64)
    ours = render_full_shading(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=64))
    err = np.abs(ours[2:-2, 2:-2] - ref[2:-2, 2:-2])
    corner = np.mean([err[:12, :12].mean(), err[:12, -12:].mean(),
                      err[-12:, :12].mean(), err[-12:, -12:].mean()])
    assert err.mean() <= 2e-3, f"sheen lobe misaligned; mean {err.mean():.4g}"
    assert err.max() <= 5e-3, f"sheen lobe misaligned; max {err.max():.4g}"
    assert corner <= 2e-3, f"sheen corners misaligned; corner mean {corner:.4g}"


@pytest.mark.bpy
def test_principled_sheen_alignment_tilted_normal():
    """Constant tilted Normal (nv = 0.866): the frame the old code built is
    well-defined here, but EEVEE is still a Lambert fold -- the LTC re-aim
    modelled it at mean|err| ~0.012, the Lambert re-aim at ~1.3e-3."""
    import math

    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_full_shading
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfPrincipled")
        n.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        n.inputs["Specular IOR Level"].default_value = 0.0
        n.inputs["Sheen Weight"].default_value = 1.0
        n.inputs["Sheen Roughness"].default_value = 0.8
        xyz = nt.nodes.new("ShaderNodeCombineXYZ")
        xyz.inputs["X"].default_value = 0.5
        xyz.inputs["Y"].default_value = 0.0
        xyz.inputs["Z"].default_value = math.sqrt(3) / 2
        nt.links.new(xyz.outputs["Vector"], n.inputs["Normal"])
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=64)
    ours = render_full_shading(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=64))
    err = np.abs(ours[2:-2, 2:-2] - ref[2:-2, 2:-2])
    assert err.mean() <= 4e-3, f"tilted sheen misaligned; mean {err.mean():.4g}"
    assert err.max() <= 8e-3, f"tilted sheen misaligned; max {err.max():.4g}"


@pytest.mark.bpy
@pytest.mark.parametrize("roughness", [0.3, 0.7])
def test_alignment(roughness):
    """The standalone Sheen BSDF renders as plain Lambert in EEVEE 5.x (roughness
    has no effect), which the diffuse ``kind="sheen"`` fold matches closely."""
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_full_shading
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfSheen")
        n.inputs["Color"].default_value = (0.2, 0.4, 0.6, 1.0)
        n.inputs["Roughness"].default_value = roughness
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=32)
    ours = render_full_shading(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=32))
    gap = float(np.abs(ours[2:-2, 2:-2] - ref[2:-2, 2:-2]).max())
    assert gap <= 1e-2, f"standalone Sheen BSDF misaligned; max diff ~{gap:.3g}"
