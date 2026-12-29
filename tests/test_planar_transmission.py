"""Physical limits, image conventions, and gradients of planar transmission."""

import dataclasses

import pytest
import torch

from diff_bpy.closure import BsdfClosure, MixClosure, SurfaceParams
from diff_bpy.nodes._context import make_plane_context
from diff_bpy.render import LightParams, PlanarTransmission, render_full_shading
from diff_bpy.render.transmission import refract_into, transmitted_radiance


def surface(**kw):
    defaults = dict(base_color=torch.ones(3), metallic=torch.zeros(1),
                    roughness=torch.zeros(1), transmission_weight=torch.ones(1),
                    ior=torch.ones(1))
    return BsdfClosure("principled", SurfaceParams(**(defaults | kw)))


def dark():
    return LightParams(power=0, ambient=0)


def test_ior_one_preserves_asymmetric_background_and_alpha_holes():
    ctx = make_plane_context(res=16)
    bg = torch.cat([ctx.uv, ctx.uv[..., :1] * ctx.uv[..., 1:]], -1)
    scene = PlanarTransmission(bg)
    for alpha in (0.0, 0.3, 1.0):
        out = render_full_shading(surface(alpha=torch.tensor([alpha])), ctx,
                                  light=dark(), transmission_scene=scene)
        torch.testing.assert_close(out, bg, atol=2e-6, rtol=0)


def test_fresnel_tint_and_metallic_limit():
    ctx = make_plane_context(res=8)
    scene = PlanarTransmission(torch.full((8, 8, 3), 0.5))
    glass = surface(ior=torch.tensor([1.5]), base_color=torch.tensor([0.64, 0.81, 1.0]))
    out = render_full_shading(glass, ctx, light=dark(), transmission_scene=scene)
    expected = torch.tensor([0.8, 0.9, 1.0]) * 0.5 * 0.96
    torch.testing.assert_close(out, expected.expand_as(out))
    metal = dataclasses.replace(glass, params=dataclasses.replace(glass.params, metallic=torch.ones(1)))
    out = render_full_shading(metal, ctx, light=dark(), transmission_scene=scene)
    assert out.abs().max() == 0


def test_refraction_obeys_snell_and_bends_toward_the_normal():
    view = torch.tensor([0.6, 0.0, 0.8], dtype=torch.float64)
    normal = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    direction = refract_into(view, normal, torch.tensor([1.5], dtype=torch.float64))
    torch.testing.assert_close(direction.norm(), torch.tensor(1.0, dtype=torch.float64))
    assert direction[2] < 0
    assert float(direction[0]) == pytest.approx(-0.4)


def test_roughness_softens_background_and_gradients_are_useful():
    ctx = make_plane_context(res=32)
    uv = ctx.uv
    bg = (0.5 + 0.4 * torch.sin(uv[..., :1] * 100)).expand(32, 32, 3)
    scene = PlanarTransmission(bg, distance=1.0)
    rough = torch.tensor([0.35], requires_grad=True)
    ior = torch.tensor([1.45], requires_grad=True)
    slope = torch.tensor([0.17], requires_grad=True)
    n = torch.stack([slope.expand(32, 32), torch.zeros((32, 32)), torch.ones((32, 32))], -1)
    n = torch.nn.functional.normalize(n, dim=-1)
    p = surface(roughness=rough, ior=ior).params
    blurred = transmitted_radiance(p, n, ctx, scene)
    sharp = transmitted_radiance(dataclasses.replace(p, roughness=torch.zeros(1)), n, ctx, scene)
    assert blurred.std() < sharp.std()
    # Asymmetric statistic avoids cancellation of positive/negative image derivatives.
    loss = (blurred * uv[..., :1].square()).mean()
    grads = torch.autograd.grad(loss, (rough, ior, slope))
    assert all(torch.isfinite(g).all() and g.abs().sum() > 1e-6 for g in grads)


def test_refraction_gradient_matches_finite_differences():
    view = torch.tensor([0.2, -0.1, 0.9746794344808963], dtype=torch.float64)
    n = torch.tensor([0.1, 0.0, 0.99498743710662], dtype=torch.float64, requires_grad=True)
    eta = torch.tensor([1.47], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda nn, ii: refract_into(view, nn, ii), (n, eta))


def test_scene_propagates_through_mix_and_default_stays_black():
    ctx = make_plane_context(res=8)
    glass = surface()
    mixed = MixClosure(torch.tensor([0.25]), glass, glass)
    assert render_full_shading(mixed, ctx, light=dark()).abs().max() == 0
    bg = torch.rand(8, 8, 3)
    out = render_full_shading(mixed, ctx, light=dark(), transmission_scene=PlanarTransmission(bg))
    torch.testing.assert_close(out, bg, atol=2e-6, rtol=0)


@pytest.mark.parametrize("kwargs", [dict(distance=0), dict(distance=-1),
                                         dict(plane_size=0), dict(distance=float("nan"))])
def test_invalid_scene_is_rejected(kwargs):
    with pytest.raises(ValueError):
        PlanarTransmission(torch.ones(8, 8, 3), **kwargs)
