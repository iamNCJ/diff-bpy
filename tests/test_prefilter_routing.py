"""Target-free prefilter routing (``diff_bpy.render.routing``), pure torch.

``prefilter_widening_response`` measures csens = mean|P_c - P_0| / mean(R) in
linear radiance, averaged over lights: P_c and P_0 share the parameter pooling,
so their difference isolates the Toksvig roughness-widening response. These
tests pin: a dense-bumpy low-roughness specular surface scores above the 0.1
routing threshold, a smooth/flat-normal surface scores ~0, the threshold
parameter is respected, the probe neither mutates the closure nor disturbs the
caller's autograd state (it runs under an internal ``no_grad``), and multiple
lights are arithmetically averaged.
"""

import dataclasses
import math

import pytest
import torch

from diff_bpy.closure import BsdfClosure, SurfaceParams
from diff_bpy.nodes._context import make_plane_context
from diff_bpy.render import (LightParams, prefilter_widening_response,
                             should_prefilter)

RES = 16
K = 3


# ---------------------------------------------------------------------------
# Closure builders (hand-built, as in test_prefilter.py)
# ---------------------------------------------------------------------------


def _unit_normals(h, w, max_tilt, seed=0):
    """Unit normals tilted 0..``max_tilt`` radians off +Z at random azimuths.

    ``max_tilt = 0`` gives an exactly flat (0, 0, 1) field; a nonzero value
    gives a dense high-variance field whose Gaussian mean shortens measurably
    while some sub-pixel normals still align with the half vector (so the
    radiance reference keeps real glint energy).
    """
    g = torch.Generator().manual_seed(seed)
    phi = torch.rand(h, w, generator=g) * (2.0 * math.pi)
    tilt = torch.rand(h, w, generator=g) * max_tilt
    s, c = torch.sin(tilt), torch.cos(tilt)
    return torch.stack([s * torch.cos(phi), s * torch.sin(phi), c], dim=-1)


def _bumpy_specular_closure(h, w, max_tilt=0.6):
    """Low-roughness metal over dense sub-pixel random normals."""
    ones = torch.ones(h, w, 1)
    return BsdfClosure(kind="principled", params=SurfaceParams(
        base_color=torch.full((h, w, 3), 0.8),
        metallic=ones,
        roughness=0.12 * ones,
        normal=_unit_normals(h, w, max_tilt),
    ))


def _smooth_diffuse_closure(h, w):
    """Flat-normal, mid-roughness dielectric: pooling removes no normal
    variance, so the widening term is inert and csens ~ 0."""
    ones = torch.ones(h, w, 1)
    base = torch.linspace(0.2, 0.8, w).view(1, w, 1).expand(h, w, 3).clone()
    return BsdfClosure(kind="principled", params=SurfaceParams(
        base_color=base,
        metallic=0.0 * ones,
        roughness=0.5 * ones,
        normal=_unit_normals(h, w, max_tilt=0.0),
    ))


def _params_snapshot(params):
    return {f.name: v.detach().clone()
            for f in dataclasses.fields(params)
            if torch.is_tensor(v := getattr(params, f.name))}


# ---------------------------------------------------------------------------
# (a) bumpy low-roughness specular routes ON
# ---------------------------------------------------------------------------


def test_bumpy_specular_scores_above_threshold_and_routes_on():
    h = K * RES
    ctx = make_plane_context(res=h)
    cl = _bumpy_specular_closure(h, h)
    csens = prefilter_widening_response(cl, ctx, [LightParams()], supersample=K)
    assert csens > 0.1, f"widening response {csens} should exceed the router threshold"
    assert should_prefilter(cl, ctx, [LightParams()], supersample=K) is True


# ---------------------------------------------------------------------------
# (b) smooth/flat-normal surface scores ~0 and routes OFF
# ---------------------------------------------------------------------------


def test_smooth_surface_scores_near_zero_and_routes_off():
    h = K * RES
    ctx = make_plane_context(res=h)
    cl = _smooth_diffuse_closure(h, h)
    csens = prefilter_widening_response(cl, ctx, [LightParams()], supersample=K)
    assert csens == pytest.approx(0.0, abs=1e-3)
    assert should_prefilter(cl, ctx, [LightParams()], supersample=K) is False


# ---------------------------------------------------------------------------
# (c) the threshold parameter is respected
# ---------------------------------------------------------------------------


def test_threshold_parameter_is_respected():
    h = K * RES
    ctx = make_plane_context(res=h)
    cl = _bumpy_specular_closure(h, h)
    lights = [LightParams()]
    csens = prefilter_widening_response(cl, ctx, lights, supersample=K)
    assert should_prefilter(cl, ctx, lights, supersample=K,
                            threshold=csens + 1.0) is False
    assert should_prefilter(cl, ctx, lights, supersample=K,
                            threshold=0.0) is True
    # A negative threshold routes even a zero-response surface on.
    smooth = _smooth_diffuse_closure(h, h)
    assert should_prefilter(smooth, ctx, [LightParams()], supersample=K,
                            threshold=-1.0) is True


# ---------------------------------------------------------------------------
# (d) probe purity: no mutation, internal no_grad, caller's grad mode intact
# ---------------------------------------------------------------------------


def test_probe_does_not_mutate_closure_and_ignores_grad_mode():
    h = K * RES
    ctx = make_plane_context(res=h)
    cl = _bumpy_specular_closure(h, h)
    rough = cl.params.roughness.detach().clone().requires_grad_(True)
    cl = BsdfClosure(kind="principled",
                     params=dataclasses.replace(cl.params, roughness=rough))
    snapshot = _params_snapshot(cl.params)

    with torch.no_grad():                    # works under an outer no_grad ...
        r_nograd = prefilter_widening_response(cl, ctx, [LightParams()],
                                               supersample=K)
    assert torch.is_grad_enabled()
    r_grad = prefilter_widening_response(cl, ctx, [LightParams()],
                                         supersample=K)  # ... and with grad on
    assert isinstance(r_nograd, float) and isinstance(r_grad, float)
    # The internal no_grad makes the probe identical in both caller modes.
    assert r_grad == pytest.approx(r_nograd, rel=1e-12)
    assert rough.grad is None                # no gradient was ever accumulated
    assert rough.requires_grad               # leaf flags untouched
    assert torch.is_grad_enabled()           # caller's grad mode restored
    for name, before in snapshot.items():    # the closure tree is unmutated
        assert torch.equal(getattr(cl.params, name), before), name


# ---------------------------------------------------------------------------
# (e) multiple lights are arithmetically averaged
# ---------------------------------------------------------------------------


def test_multiple_lights_are_averaged():
    h = K * RES
    ctx = make_plane_context(res=h)
    cl = _bumpy_specular_closure(h, h)
    l0 = LightParams()
    l1 = LightParams(power=120.0, location=(0.5, -0.4, 2.0))
    r0 = prefilter_widening_response(cl, ctx, [l0], supersample=K)
    r1 = prefilter_widening_response(cl, ctx, [l1], supersample=K)
    both = prefilter_widening_response(cl, ctx, [l0, l1], supersample=K)
    assert r0 != r1                          # the average below is non-trivial
    assert both == pytest.approx((r0 + r1) / 2.0, rel=1e-9)
    with pytest.raises(ValueError, match="at least one light"):
        prefilter_widening_response(cl, ctx, [], supersample=K)
