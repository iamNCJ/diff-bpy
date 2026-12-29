"""Diffusion limits, shadow bleed, differentiability, and sharp specular."""

import dataclasses

import pytest
import torch

from diff_bpy.closure import BsdfClosure, SurfaceParams
from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.registry import get
from diff_bpy.render import LightParams, SubsurfaceDiffusion, render_full_shading


def test_uniform_field_is_preserved_and_weight_zero_is_identity():
    scene = SubsurfaceDiffusion(plane_size=1, max_radius=0.2)
    radius, scale = torch.tensor([1.0, 0.4, 0.2]), torch.tensor([0.1])
    uniform = torch.tensor([0.7, 0.3, 0.1]).expand(24, 24, 3)
    out = scene.diffuse(uniform, radius, scale, torch.ones(1))
    torch.testing.assert_close(out, uniform, atol=2e-7, rtol=1e-6)
    noise = torch.rand(24, 24, 3)
    assert torch.equal(scene.diffuse(noise, radius, scale, torch.zeros(1)), noise)


def test_red_light_bleeds_farther_into_shadow_and_scale_has_gradient():
    scene = SubsurfaceDiffusion(plane_size=1, max_radius=0.2)
    image = torch.zeros(32, 32, 3)
    image[:, :16] = 1
    scale = torch.tensor([0.1], requires_grad=True)
    radius = torch.tensor([1.0, 0.4, 0.2], requires_grad=True)
    out = scene.diffuse(image, radius, scale, torch.ones(1))
    assert out[16, 19, 0] > out[16, 19, 1] > out[16, 19, 2]
    assert out[16, 19, 0] > 0.1
    gs = torch.autograd.grad(out[:, 19:, :].mean(), (scale, radius))
    assert all(torch.isfinite(g).all() and g.abs().sum() > 1e-5 for g in gs)


def test_scale_and_weight_match_finite_differences():
    scene = SubsurfaceDiffusion(plane_size=1, max_radius=0.3)
    torch.manual_seed(7)
    image = torch.rand(5, 5, 3, dtype=torch.float64)
    radius = torch.tensor([1.0, 0.7, 0.5], dtype=torch.float64, requires_grad=True)
    scale = torch.tensor([0.19], dtype=torch.float64, requires_grad=True)
    weight = torch.tensor([0.7], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda rr, ss, ww: scene.diffuse(image, rr, ss, ww),
                                    (radius, scale, weight), fast_mode=True)


def test_principled_carries_linked_controls_but_default_render_is_unchanged():
    ctx = make_plane_context(res=16)
    node = get("ShaderNodeBsdfPrincipled")
    scale = torch.tensor([0.05], requires_grad=True)
    out = node({"Base Color": torch.ones(3), "Subsurface Weight": torch.ones(1),
                "Subsurface Scale": scale, "Subsurface Radius": torch.tensor([1.0, 0.4, 0.2])}, {}, ctx)["BSDF"]
    assert out.params.subsurface_scale is scale
    zero = dataclasses.replace(out, params=dataclasses.replace(out.params, subsurface_weight=torch.zeros(1)))
    light = LightParams(kind="SUN", intensity=1, ambient=0)
    torch.testing.assert_close(render_full_shading(out, ctx, light=light),
                                render_full_shading(zero, ctx, light=light))
    visibility = (ctx.uv[..., :1] < 0.5).float()
    scene = SubsurfaceDiffusion(plane_size=1, max_radius=0.2, visibility=visibility)
    a = render_full_shading(out, ctx, light=light, subsurface_scene=scene)
    b = render_full_shading(zero, ctx, light=light, subsurface_scene=scene)
    assert a[:, 9:, 0].mean() > b[:, 9:, 0].mean()
    assert torch.autograd.grad(a[:, 9:, 0].mean(), scale)[0].abs().sum() > 0


def test_pure_specular_is_not_diffused():
    ctx = make_plane_context(res=16)
    visibility = (ctx.uv[..., :1] < 0.5).float()
    scene = SubsurfaceDiffusion(visibility=visibility)
    p = SurfaceParams(torch.ones(3), torch.ones(1), torch.tensor([0.3]),
                      subsurface_weight=torch.ones(1), subsurface_scale=torch.tensor([0.001]))
    a = render_full_shading(BsdfClosure("principled", p), ctx, subsurface_scene=scene)
    b = render_full_shading(BsdfClosure("principled", dataclasses.replace(p, subsurface_weight=torch.zeros(1))),
                            ctx, subsurface_scene=scene)
    assert torch.equal(a, b)


def test_spatial_radius_is_rejected_instead_of_averaged():
    with pytest.raises(ValueError, match="constant"):
        SubsurfaceDiffusion().diffuse(torch.ones(8, 8, 3), torch.ones(8, 8, 3),
                                      torch.ones(1), torch.ones(1))


@pytest.mark.parametrize("kwargs", [dict(plane_size=0), dict(max_radius=-1),
                                         dict(max_radius=float("nan")),
                                         dict(visibility=torch.ones(8, 8))])
def test_invalid_scene_is_rejected(kwargs):
    with pytest.raises(ValueError):
        SubsurfaceDiffusion(**kwargs)
