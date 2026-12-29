"""Prefiltered shading (``render_full_shading(prefilter_c=...)``), pure torch.

The opt-in Toksvig/LEAN mode pools the closure tree's spatial params from the
supersample grid down to target res, widens each BSDF's specular roughness by
the pooled-out normal variance (``alpha'^2 = alpha^2 + c * sigma^2`` with
``sigma^2 = (1 - |n_mean|) / |n_mean|``), and shades once at target res. These
tests pin: the ``None`` default is bit-identical to the existing paths, the
ValueError contract, the exact pooling/widening math against an independent
reference implementation, gradient flow, and the CYCLES engine path.
"""

import dataclasses
import math

import numpy as np
import pytest
import torch

from diff_bpy.closure import AddClosure, BsdfClosure, MixClosure, SurfaceParams
from diff_bpy.nodes._context import make_plane_context
from diff_bpy.render import gaussian_downsample, render_full_shading
from diff_bpy.render.eevee_forward import _prefilter_closure

RES = 8
K = 3


# ---------------------------------------------------------------------------
# Closure builders
# ---------------------------------------------------------------------------


def _unit_normals(h, w, tilt, seed=0, dtype=torch.float32):
    """Unit normals tilted ``tilt`` radians off +Z at random azimuths.

    ``tilt = 0`` gives an exactly flat (0, 0, 1) field; a nonzero tilt gives a
    known-high-variance field whose Gaussian mean shortens measurably.
    """
    g = torch.Generator().manual_seed(seed)
    phi = torch.rand(h, w, generator=g, dtype=dtype) * (2.0 * math.pi)
    s, c = math.sin(tilt), math.cos(tilt)
    return torch.stack([s * torch.cos(phi), s * torch.sin(phi),
                        torch.full_like(phi, c)], dim=-1)


def _two_lobe_closure(h, w, dtype=torch.float32, seed=1, tilt=0.5):
    """Mix of a bumpy Principled lobe and a flat-normal-free Glossy lobe."""
    g = torch.Generator().manual_seed(seed)

    def rnd(c, lo=0.0, hi=1.0):
        return lo + (hi - lo) * torch.rand(h, w, c, generator=g, dtype=dtype)

    a = BsdfClosure(kind="principled", params=SurfaceParams(
        base_color=rnd(3, 0.1, 0.9),
        metallic=rnd(1),
        roughness=rnd(1, 0.2, 0.8),
        normal=_unit_normals(h, w, tilt, dtype=dtype),
    ))
    b = BsdfClosure(kind="glossy", params=SurfaceParams(
        base_color=rnd(3, 0.2, 1.0),
        metallic=torch.ones(h, w, 1, dtype=dtype),
        roughness=rnd(1, 0.1, 0.6),
    ))
    return MixClosure(fac=rnd(1), a=a, b=b)


def _smooth_closure(h, w, dtype=torch.float32):
    """Constant/smooth-parameter Principled lobe with an explicit flat normal
    field (spatial, so the prefilter's normal path runs but sees ~0 variance)."""
    ones = torch.ones(h, w, 1, dtype=dtype)
    base = torch.linspace(0.2, 0.8, w, dtype=dtype).view(1, w, 1).expand(h, w, 3).clone()
    return BsdfClosure(kind="principled", params=SurfaceParams(
        base_color=base,
        metallic=0.0 * ones,
        roughness=0.4 * ones,
        normal=_unit_normals(h, w, tilt=0.0, dtype=dtype),
    ))


# ---------------------------------------------------------------------------
# (a) default None: bit-identical to today's paths
# ---------------------------------------------------------------------------


def test_prefilter_none_is_bit_identical_at_ss1_and_ss3():
    ctx1 = make_plane_context(res=RES)
    cl1 = _two_lobe_closure(RES, RES)
    assert torch.equal(render_full_shading(cl1, ctx1, prefilter_c=None),
                       render_full_shading(cl1, ctx1))

    ctx3 = make_plane_context(res=K * RES)
    cl3 = _two_lobe_closure(K * RES, K * RES)
    ss = render_full_shading(cl3, ctx3, supersample=K)
    assert torch.equal(render_full_shading(cl3, ctx3, supersample=K, prefilter_c=None), ss)
    # The radiance-supersample path is still exactly shade-then-downsample.
    manual = gaussian_downsample(render_full_shading(cl3, ctx3), K, 1.5)
    assert torch.equal(ss, manual)


# ---------------------------------------------------------------------------
# (b) contract errors: no silent no-op
# ---------------------------------------------------------------------------


def test_prefilter_requires_supersample_gt_1():
    ctx = make_plane_context(res=RES)
    cl = _two_lobe_closure(RES, RES)
    with pytest.raises(ValueError, match="supersample"):
        render_full_shading(cl, ctx, prefilter_c=4.0)                # default ss=1
    with pytest.raises(ValueError, match="supersample"):
        render_full_shading(cl, ctx, supersample=1, prefilter_c=0.0)


def test_prefilter_rejects_even_supersample_and_negative_c():
    ctx = make_plane_context(res=K * RES)
    cl = _two_lobe_closure(K * RES, K * RES)
    with pytest.raises(ValueError, match="odd"):
        render_full_shading(cl, ctx, supersample=2, prefilter_c=4.0)
    with pytest.raises(ValueError, match="prefilter_c"):
        render_full_shading(cl, ctx, supersample=K, prefilter_c=-1.0)


# ---------------------------------------------------------------------------
# (c) math: pooled normal + widened roughness vs an independent reference
# ---------------------------------------------------------------------------


def _ref_gaussian_downsample(x, k, filter_size):
    """Independent numpy reference of the EEVEE film-kernel downsample:
    sigma = 0.284 * filter_size * k supersample px, radius ceil(3 sigma),
    replicate padding, separable convolution, centre sub-sample of each block."""
    sigma = 0.284 * filter_size * k
    rad = max(1, int(np.ceil(3.0 * sigma)))
    t = np.arange(-rad, rad + 1, dtype=np.float64)
    g = np.exp(-0.5 * (t / sigma) ** 2)
    g = g / g.sum()

    def conv_axis(a, axis):
        pad = [(0, 0)] * a.ndim
        pad[axis] = (rad, rad)
        ap = np.pad(a, pad, mode="edge")
        out = np.zeros_like(a)
        for i, wgt in enumerate(g):
            sl = [slice(None)] * a.ndim
            sl[axis] = slice(i, i + a.shape[axis])
            out = out + wgt * ap[tuple(sl)]
        return out

    y = conv_axis(conv_axis(x, 1), 0)                    # horizontal then vertical
    return y[k // 2::k, k // 2::k]


def test_prefilter_math_matches_manual_toksvig_reference():
    c = 4.0
    h = w = K * RES
    cl = _two_lobe_closure(h, w, dtype=torch.float64)
    out = _prefilter_closure(cl, K, 1.5, c, (h, w))

    # Lobe a (bumpy normal): pooled+renormalized normal, Toksvig-widened rough.
    pa = cl.a.params
    n_mean = _ref_gaussian_downsample(pa.normal.numpy(), K, 1.5)
    n_len = np.clip(np.linalg.norm(n_mean, axis=-1, keepdims=True), 1e-4, 1.0)
    sigma2 = (1.0 - n_len) / n_len
    assert float(sigma2.max()) > 0.01, "the test normal field must be high-variance"
    r_mean = np.clip(_ref_gaussian_downsample(pa.roughness.numpy(), K, 1.5), 0.0, 1.0)
    a2 = (r_mean ** 2) ** 2 + c * sigma2
    assert float(a2.min()) > 1e-6                        # the grad guard never binds
    r_ref = np.minimum(a2, 1.0) ** 0.25
    n_ref = n_mean / n_len

    assert out.a.params.roughness.shape == (RES, RES, 1)
    assert out.a.params.normal.shape == (RES, RES, 3)
    np.testing.assert_allclose(out.a.params.normal.numpy(), n_ref, atol=1e-9)
    np.testing.assert_allclose(out.a.params.roughness.numpy(), r_ref, atol=1e-9)
    # Widening really happened (the pooled-only value would be r_mean).
    assert float(np.abs(out.a.params.roughness.numpy() - r_mean).max()) > 1e-3

    # Non-normal fields and the Mix factor are pooled with the same kernel.
    np.testing.assert_allclose(
        out.a.params.base_color.numpy(),
        _ref_gaussian_downsample(pa.base_color.numpy(), K, 1.5), atol=1e-9)
    np.testing.assert_allclose(
        out.fac.numpy(), _ref_gaussian_downsample(cl.fac.numpy(), K, 1.5), atol=1e-9)
    # Lobe b carries no normal field: its roughness is pooled but NOT widened.
    np.testing.assert_allclose(
        out.b.params.roughness.numpy(),
        _ref_gaussian_downsample(cl.b.params.roughness.numpy(), K, 1.5), atol=1e-9)
    # The caller's tree is never mutated.
    assert cl.a.params.roughness.shape == (h, w, 1)


def test_prefilter_flat_normals_leave_roughness_and_match_radiance_ss():
    res = 16
    h = w = K * res
    cl = _smooth_closure(h, w)
    ctx = make_plane_context(res=h)

    # sigma^2 ~ 0: the widening degenerates to ((r^2)^2)^(1/4) == r.
    out = _prefilter_closure(cl, K, 1.5, 4.0, ctx.resolution)
    assert torch.allclose(out.params.roughness,
                          torch.full((res, res, 1), 0.4), atol=1e-6)
    assert torch.allclose(out.params.normal,
                          torch.tensor([0.0, 0.0, 1.0]).expand(res, res, 3), atol=1e-6)

    # On a smooth field the prefiltered shade approximates the radiance
    # supersample of the same closure (both approximate the same integral).
    pre = render_full_shading(cl, ctx, supersample=K, prefilter_c=4.0)
    rad = render_full_shading(cl, ctx, supersample=K)
    assert pre.shape == rad.shape == (res, res, 3)
    rel = float((pre - rad).abs().max() / rad.max())
    assert rel < 0.01, f"smooth-field prefilter vs radiance-ss rel diff {rel}"


# ---------------------------------------------------------------------------
# (d) autograd through the prefiltered path
# ---------------------------------------------------------------------------


def test_prefilter_backward_reaches_roughness_and_base_color():
    h = K * RES
    cl = _two_lobe_closure(h, h, dtype=torch.float64)
    base = cl.a.params.base_color.detach().requires_grad_(True)
    rough = cl.a.params.roughness.detach().requires_grad_(True)
    cl = MixClosure(
        fac=cl.fac,
        a=BsdfClosure(kind="principled", params=dataclasses.replace(
            cl.a.params, base_color=base, roughness=rough)),
        b=cl.b)
    ctx = make_plane_context(res=h, dtype=torch.float64)

    out = render_full_shading(cl, ctx, supersample=K, prefilter_c=4.0)
    out.sum().backward()
    for name, leaf in (("base_color", base), ("roughness", rough)):
        assert leaf.grad is not None, name
        assert torch.isfinite(leaf.grad).all(), name
        assert float(leaf.grad.abs().sum()) > 0.0, name


# ---------------------------------------------------------------------------
# (e) engine="CYCLES" accepts the mode (widening happens before the fold)
# ---------------------------------------------------------------------------


def test_prefilter_works_with_cycles_engine():
    h = K * RES
    cl = _two_lobe_closure(h, h)
    ctx = make_plane_context(res=h)
    out = render_full_shading(cl, ctx, engine="CYCLES", supersample=K, prefilter_c=4.0)
    assert out.shape == (RES, RES, 3)
    assert torch.isfinite(out).all()
    # The widened roughness actually reaches the Cycles specular: widening with
    # a huge c must change the image relative to c=0 (pool-only control).
    ctl = render_full_shading(cl, ctx, engine="CYCLES", supersample=K, prefilter_c=0.0)
    assert not torch.allclose(out, ctl)


def test_prefilter_recurses_add_and_empty_branches():
    h = K * RES
    inner = _two_lobe_closure(h, h)
    tree = AddClosure(a=MixClosure(fac=torch.tensor([0.5]), a=inner, b=None), b=None)
    ctx = make_plane_context(res=h)
    out = render_full_shading(tree, ctx, supersample=K, prefilter_c=4.0)
    assert out.shape == (RES, RES, 3)
    assert torch.isfinite(out).all()
