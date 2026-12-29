"""Tests for ShaderNodeTexWave: pure-torch values, gradcheck, EEVEE alignment.

The Wave texture is analytic for the bands/rings profiles (Distortion == 0) and
matches EEVEE tightly there. With Distortion != 0 the phase is perturbed by
Perlin fBm noise; the Perlin basis is reproduced from Cycles' hash/noise code and
verified bit-exact against an independent numpy reference below, so even the noisy
path is expected to match closely.
"""

import math

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.tex_wave import (
    _grad3,
    _hash_uint3,
    _noise_fbm,
    _perlin_3d,
    _snoise_3d,
    _wave,
    tex_wave,
)
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)

_HALF_PI = math.pi / 2.0
_TWO_PI = 2.0 * math.pi


# --------------------------------------------------------------------------- #
# Independent numpy references (pure python ints, explicit 32-bit masking) for
# Blender's Perlin noise, used to pin the noise basis bit-for-bit.
# --------------------------------------------------------------------------- #
_M = 0xFFFFFFFF


def _ref_rot(x, k):
    return ((x << k) | (x >> (32 - k))) & _M


def _ref_final(a, b, c):
    a &= _M; b &= _M; c &= _M
    c = (c ^ b) & _M; c = (c - _ref_rot(b, 14)) & _M
    a = (a ^ c) & _M; a = (a - _ref_rot(c, 11)) & _M
    b = (b ^ a) & _M; b = (b - _ref_rot(a, 25)) & _M
    c = (c ^ b) & _M; c = (c - _ref_rot(b, 16)) & _M
    a = (a ^ c) & _M; a = (a - _ref_rot(c, 4)) & _M
    b = (b ^ a) & _M; b = (b - _ref_rot(a, 14)) & _M
    c = (c ^ b) & _M; c = (c - _ref_rot(b, 24)) & _M
    return a, b, c


def _ref_hash3(kx, ky, kz):
    init = (0xDEADBEEF + (3 << 2) + 13) & _M
    a = b = c = init
    c = (c + (kz & _M)) & _M
    b = (b + (ky & _M)) & _M
    a = (a + (kx & _M)) & _M
    _, _, c = _ref_final(a, b, c)
    return c


def _ref_fade(t):
    return t * t * t * (t * (t * 6 - 15) + 10)


def _ref_grad3(h, x, y, z):
    hl = h & 15
    u = x if hl < 8 else y
    vt = x if (hl == 12 or hl == 14) else z
    v = y if hl < 4 else vt
    if hl & 1:
        u = -u
    if hl & 2:
        v = -v
    return u + v


def _ref_perlin(x, y, z):
    Xf, Yf, Zf = math.floor(x), math.floor(y), math.floor(z)
    X, Y, Z = int(Xf) & _M, int(Yf) & _M, int(Zf) & _M
    fx, fy, fz = x - Xf, y - Yf, z - Zf
    u, v, w = _ref_fade(fx), _ref_fade(fy), _ref_fade(fz)
    g = [
        _ref_grad3(_ref_hash3(X, Y, Z), fx, fy, fz),
        _ref_grad3(_ref_hash3((X + 1) & _M, Y, Z), fx - 1, fy, fz),
        _ref_grad3(_ref_hash3(X, (Y + 1) & _M, Z), fx, fy - 1, fz),
        _ref_grad3(_ref_hash3((X + 1) & _M, (Y + 1) & _M, Z), fx - 1, fy - 1, fz),
        _ref_grad3(_ref_hash3(X, Y, (Z + 1) & _M), fx, fy, fz - 1),
        _ref_grad3(_ref_hash3((X + 1) & _M, Y, (Z + 1) & _M), fx - 1, fy, fz - 1),
        _ref_grad3(_ref_hash3(X, (Y + 1) & _M, (Z + 1) & _M), fx, fy - 1, fz - 1),
        _ref_grad3(_ref_hash3((X + 1) & _M, (Y + 1) & _M, (Z + 1) & _M), fx - 1, fy - 1, fz - 1),
    ]
    x1, y1, z1 = 1 - u, 1 - v, 1 - w
    return (z1 * (y1 * (g[0] * x1 + g[1] * u) + v * (g[2] * x1 + g[3] * u))
            + w * (y1 * (g[4] * x1 + g[5] * u) + v * (g[6] * x1 + g[7] * u)))


def _ref_snoise(x, y, z):
    # Blender snoise_3d: repeat the lattice every 100000 on each axis, adding
    # 0.5 per component once its magnitude reaches 1e6 to preserve precision.
    corr = lambda v: 0.5 if abs(v) >= 1000000.0 else 0.0
    return 0.9820 * _ref_perlin(math.fmod(x, 100000.0) + corr(x),
                                math.fmod(y, 100000.0) + corr(y),
                                math.fmod(z, 100000.0) + corr(z))


def _ref_noise_fbm(p, detail, roughness, lacunarity=2.0, normalize=True):
    fscale = 1.0
    amp = 1.0
    maxamp = 0.0
    sum_ = 0.0
    for _ in range(int(detail) + 1):
        t = _ref_snoise(fscale * p[0], fscale * p[1], fscale * p[2])
        sum_ += t * amp
        maxamp += amp
        amp *= roughness
        fscale *= lacunarity
    rmd = detail - math.floor(detail)
    if rmd != 0.0:
        t = _ref_snoise(fscale * p[0], fscale * p[1], fscale * p[2])
        sum2 = sum_ + t * amp
        if normalize:
            a = 0.5 * sum_ / maxamp + 0.5
            b = 0.5 * sum2 / (maxamp + amp) + 0.5
            return a + rmd * (b - a)
        return sum_ + rmd * (sum2 - sum_)
    return (0.5 * sum_ / maxamp + 0.5) if normalize else sum_


def _ref_wave_value(px, py, pz, distortion, detail, dscale, droughness, phase,
                    wave_type, bands_dir, rings_dir, profile):
    """Scalar numpy reference for one wave value (pre-scale already applied)."""
    px = (px + 0.000001) * 0.999999
    py = (py + 0.000001) * 0.999999
    pz = (pz + 0.000001) * 0.999999
    if wave_type == "BANDS":
        if bands_dir == "X":
            n = px * 20.0
        elif bands_dir == "Y":
            n = py * 20.0
        elif bands_dir == "Z":
            n = pz * 20.0
        else:
            n = (px + py + pz) * 10.0
    else:
        if rings_dir == "X":
            rp = (0.0, py, pz)
        elif rings_dir == "Y":
            rp = (px, 0.0, pz)
        elif rings_dir == "Z":
            rp = (px, py, 0.0)
        else:
            rp = (px, py, pz)
        n = math.sqrt(rp[0] ** 2 + rp[1] ** 2 + rp[2] ** 2) * 20.0
    n += phase
    if distortion != 0.0:
        fbm = _ref_noise_fbm((px * dscale, py * dscale, pz * dscale),
                             detail, droughness, 2.0, True)
        n += distortion * (fbm * 2.0 - 1.0)
    if profile == "SIN":
        return 0.5 + 0.5 * math.sin(n - _HALF_PI)
    if profile == "SAW":
        nn = n / _TWO_PI
        return nn - math.floor(nn)
    nn = n / _TWO_PI
    return abs(nn - math.floor(nn + 0.5)) * 2.0


def _call(vector, scale=1.0, distortion=0.0, detail=2.0, dscale=1.0,
          droughness=0.5, phase=0.0, wave_type="BANDS", bands_dir="X",
          rings_dir="X", profile="SIN", dtype=torch.float64):
    def t(x):
        return torch.tensor([x], dtype=dtype)

    return tex_wave(
        {
            "Vector": torch.as_tensor(vector, dtype=dtype),
            "Scale": t(scale),
            "Distortion": t(distortion),
            "Detail": t(detail),
            "Detail Scale": t(dscale),
            "Detail Roughness": t(droughness),
            "Phase Offset": t(phase),
        },
        {"wave_type": wave_type, "bands_direction": bands_dir,
         "rings_direction": rings_dir, "wave_profile": profile},
        None,
    )


# --------------------------------------------------------------------------- #
# (a.0) Perlin basis is reproduced bit-for-bit (this is what makes the noisy
#       distortion path match EEVEE).
# --------------------------------------------------------------------------- #
def test_hash_uint3_matches_reference():
    pts = [(0, 0, 0), (1, 2, 3), (-1, 5, -7), (123, -456, 789), (-3, -3, -3)]
    for kx, ky, kz in pts:
        ref = _ref_hash3(kx, ky, kz)
        got = _hash_uint3(torch.tensor([kx]), torch.tensor([ky]), torch.tensor([kz])).item()
        assert got == ref, (kx, ky, kz, got, ref)


def test_grad3_matches_reference_all_nibbles():
    x, y, z = 0.31, 0.62, 0.93
    for hl in range(16):
        ref = _ref_grad3(hl, x, y, z)
        got = _grad3(torch.tensor([hl]),
                     torch.tensor([x]), torch.tensor([y]), torch.tensor([z])).item()
        assert abs(got - ref) < 1e-6, (hl, got, ref)


def test_snoise_large_coordinate_precision_correction_matches_reference():
    # Regression: fmod alone evaluates 1e6 at lattice coordinate 0 and loses
    # Blender's component-wise +0.5 precision correction.
    points = torch.tensor([
        [1000000.0, 0.25, -1000000.0],
        [999999.0, -1000001.0, 1100000.0],
        [-1200000.25, 42.0, 999999.5],
    ], dtype=torch.float64)
    got = _snoise_3d(points[:, 0], points[:, 1], points[:, 2])
    ref = torch.tensor([_ref_snoise(*p.tolist()) for p in points], dtype=torch.float64)
    assert torch.allclose(got, ref, atol=1e-12, rtol=1e-12)

    # Pin that the threshold correction is observable, rather than accidentally
    # passing because both reference and implementation omitted it.
    uncorrected = 0.9820 * _perlin_3d(
        torch.fmod(points[:, 0], 100000.0),
        torch.fmod(points[:, 1], 100000.0),
        torch.fmod(points[:, 2], 100000.0),
    )
    assert not torch.allclose(got, uncorrected, atol=1e-6, rtol=1e-6)


def test_perlin_3d_matches_reference():
    pts = [(0.3, 0.7, 0.1), (-1.2, 5.6, -7.9), (2.5, -0.5, 3.14159),
           (0.0, 0.0, 0.0), (10.1, -20.2, 30.3), (0.31, 0.62, 0.93)]
    for x, y, z in pts:
        ref = _ref_perlin(x, y, z)
        got = _perlin_3d(torch.tensor([x], dtype=torch.float64),
                         torch.tensor([y], dtype=torch.float64),
                         torch.tensor([z], dtype=torch.float64)).item()
        assert abs(got - ref) < 1e-10, (x, y, z, got, ref)


def test_noise_fbm_matches_reference():
    rng = np.random.default_rng(3)
    for _ in range(20):
        p = rng.uniform(-5, 5, 3)
        detail = float(rng.uniform(0, 6))
        rough = float(rng.uniform(0, 1))
        ref = _ref_noise_fbm(tuple(p), detail, rough)
        got = _noise_fbm(torch.tensor(p, dtype=torch.float64), detail, rough).item()
        assert abs(got - ref) < 1e-10, (p, detail, rough, got, ref)


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape asserts
# --------------------------------------------------------------------------- #
def test_output_keys_and_shapes():
    out = _call(torch.rand(4, 5, 3))
    assert set(out) == {"Color", "Fac"}
    assert out["Color"].shape == (4, 5, 3)
    assert out["Fac"].shape == (4, 5, 1)
    # Color is the Fac value broadcast to RGB.
    assert torch.allclose(out["Color"], out["Fac"].expand(4, 5, 3))


def test_sin_bands_x_closed_form():
    # SIN bands along X with scale=1: value = 0.5 + 0.5*sin(p*20 - pi/2), p=(x+1e-6)*0.999999.
    xs = [0.0, 0.05, 0.1, 0.37, 0.9]
    v = torch.tensor([[x, 0.0, 0.0] for x in xs], dtype=torch.float64)
    fac = _call(v, scale=1.0)["Fac"].squeeze(-1)
    for i, x in enumerate(xs):
        p = (x + 1e-6) * 0.999999
        expected = 0.5 + 0.5 * math.sin(p * 20.0 - _HALF_PI)
        assert fac[i].item() == pytest.approx(expected, abs=1e-12)


def test_value_range_is_unit_interval():
    # Wave value is always in [0, 1] for every profile/type (no distortion).
    v = torch.rand(200, 3, dtype=torch.float64) * 4 - 2
    for profile in ("SIN", "SAW", "TRI"):
        for wt, bd, rd in (("BANDS", "DIAGONAL", "X"), ("RINGS", "X", "SPHERICAL")):
            fac = _call(v, scale=2.5, wave_type=wt, bands_dir=bd,
                        rings_dir=rd, profile=profile)["Fac"]
            assert float(fac.min()) >= -1e-9
            assert float(fac.max()) <= 1.0 + 1e-9


def test_saw_profile_closed_form():
    # SAW bands X: value = frac(p*20 / 2pi).
    xs = [0.0, 0.2, 0.55, 0.95]
    v = torch.tensor([[x, 0.0, 0.0] for x in xs], dtype=torch.float64)
    fac = _call(v, scale=1.0, profile="SAW")["Fac"].squeeze(-1)
    for i, x in enumerate(xs):
        p = (x + 1e-6) * 0.999999
        nn = (p * 20.0) / _TWO_PI
        assert fac[i].item() == pytest.approx(nn - math.floor(nn), abs=1e-12)


def test_tri_profile_closed_form():
    xs = [0.0, 0.2, 0.55, 0.95]
    v = torch.tensor([[x, 0.0, 0.0] for x in xs], dtype=torch.float64)
    fac = _call(v, scale=1.0, profile="TRI")["Fac"].squeeze(-1)
    for i, x in enumerate(xs):
        p = (x + 1e-6) * 0.999999
        nn = (p * 20.0) / _TWO_PI
        assert fac[i].item() == pytest.approx(abs(nn - math.floor(nn + 0.5)) * 2.0, abs=1e-12)


def test_rings_spherical_depends_on_radius_only():
    # SPHERICAL rings: value depends only on |p|, so points on a sphere match.
    # (Blender's 1e-6 coordinate nudge makes this radius-equality hold only to
    # ~1e-4, not exactly, since the nudge perturbs the zero components.)
    r = 0.3
    pts = torch.tensor([[r, 0, 0], [0, r, 0], [0, 0, r],
                        [r / math.sqrt(3)] * 3], dtype=torch.float64)
    fac = _call(pts, scale=2.0, wave_type="RINGS", rings_dir="SPHERICAL")["Fac"].squeeze(-1)
    assert torch.allclose(fac, fac[0].expand_as(fac), atol=1e-4)


def test_rings_x_ignores_x_component():
    # RINGS X projects onto (0, y, z); changing x must not change the value.
    base = torch.tensor([[0.1, 0.4, 0.2]], dtype=torch.float64)
    moved = torch.tensor([[0.9, 0.4, 0.2]], dtype=torch.float64)
    f1 = _call(base, scale=2.0, wave_type="RINGS", rings_dir="X")["Fac"]
    f2 = _call(moved, scale=2.0, wave_type="RINGS", rings_dir="X")["Fac"]
    assert torch.allclose(f1, f2, atol=1e-12)


def test_phase_offset_shifts_pattern():
    # Adding 2*pi of phase to SIN/scale recovers the same value (period 2pi in n).
    v = torch.tensor([[0.13, 0.27, 0.05]], dtype=torch.float64)
    f0 = _call(v, scale=1.0, phase=0.0)["Fac"]
    f2pi = _call(v, scale=1.0, phase=_TWO_PI)["Fac"]
    assert torch.allclose(f0, f2pi, atol=1e-9)


def test_matches_scalar_reference_no_distortion():
    rng = np.random.default_rng(11)
    cases = [
        ("BANDS", "X", "X", "SIN"), ("BANDS", "Y", "X", "SAW"),
        ("BANDS", "Z", "X", "TRI"), ("BANDS", "DIAGONAL", "X", "SIN"),
        ("RINGS", "X", "X", "SIN"), ("RINGS", "X", "Y", "SAW"),
        ("RINGS", "X", "Z", "TRI"), ("RINGS", "X", "SPHERICAL", "SIN"),
    ]
    for wt, bd, rd, prof in cases:
        v = rng.uniform(-1.5, 1.5, (15, 3))
        scale = float(rng.uniform(0.5, 4.0))
        phase = float(rng.uniform(-2, 2))
        got = _call(torch.tensor(v), scale=scale, phase=phase, wave_type=wt,
                    bands_dir=bd, rings_dir=rd, profile=prof)["Fac"].squeeze(-1).numpy()
        for i in range(v.shape[0]):
            ps = v[i] * scale
            ref = _ref_wave_value(ps[0], ps[1], ps[2], 0.0, 2.0, 1.0, 0.5,
                                  phase, wt, bd, rd, prof)
            assert abs(got[i] - ref) < 1e-9, (wt, bd, rd, prof, got[i], ref)


def test_matches_scalar_reference_with_distortion():
    rng = np.random.default_rng(19)
    for _ in range(6):
        v = rng.uniform(-1.0, 1.0, (10, 3))
        scale = float(rng.uniform(1.0, 3.0))
        distortion = float(rng.uniform(0.5, 3.0))
        detail = float(rng.uniform(0.0, 5.0))
        dscale = float(rng.uniform(0.5, 2.0))
        rough = float(rng.uniform(0.2, 0.9))
        got = _call(torch.tensor(v), scale=scale, distortion=distortion,
                    detail=detail, dscale=dscale, droughness=rough,
                    profile="SIN")["Fac"].squeeze(-1).numpy()
        for i in range(v.shape[0]):
            ps = v[i] * scale
            ref = _ref_wave_value(ps[0], ps[1], ps[2], distortion, detail,
                                  dscale, rough, 0.0, "BANDS", "X", "X", "SIN")
            assert abs(got[i] - ref) < 1e-9, (got[i], ref)


def test_unconnected_vector_falls_back_to_generated():
    # Contract: absent Vector -> ctx.generated.
    ctx = make_plane_context(res=8)
    out = tex_wave({"Scale": torch.tensor([3.0])},
                   {"wave_type": "BANDS", "bands_direction": "X", "wave_profile": "SIN"},
                   ctx)
    assert out["Fac"].shape == (8, 8, 1)
    # Should equal feeding ctx.generated explicitly as the Vector field.
    explicit = tex_wave({"Vector": ctx.generated, "Scale": torch.tensor([3.0])},
                        {"wave_type": "BANDS", "bands_direction": "X", "wave_profile": "SIN"},
                        ctx)
    assert torch.allclose(out["Fac"], explicit["Fac"])


def test_missing_optional_inputs_use_defaults():
    # Only Vector provided -> Scale=5, Distortion=0, etc. (schema defaults).
    v = torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float64)
    out = tex_wave({"Vector": v}, {"wave_type": "BANDS", "bands_direction": "X",
                                    "wave_profile": "SIN"}, None)
    ps = v.numpy()[0] * 5.0
    ref = _ref_wave_value(ps[0], ps[1], ps[2], 0.0, 2.0, 1.0, 0.5, 0.0,
                          "BANDS", "X", "X", "SIN")
    assert out["Fac"].item() == pytest.approx(ref, abs=1e-9)


def test_distortion_zero_matches_no_noise_path():
    # Distortion=0 must give exactly the analytic value (noise path skipped).
    v = torch.rand(20, 3, dtype=torch.float64)
    a = _call(v, scale=2.0, distortion=0.0, detail=5.0)["Fac"]
    b = _call(v, scale=2.0, distortion=0.0, detail=0.0)["Fac"]  # detail irrelevant
    assert torch.allclose(a, b, atol=1e-12)


# --------------------------------------------------------------------------- #
# (b) gradcheck (float64, CPU) on the differentiable Fac output.
# --------------------------------------------------------------------------- #
def test_gradcheck_sin_bands_vector_scale():
    v = (0.1 + 0.6 * torch.rand(6, 3, dtype=torch.float64)).requires_grad_(True)
    scale = torch.tensor([3.0], dtype=torch.float64, requires_grad=True)

    def f(vec, sc):
        return _wave(vec * sc, 0.0, 2.0, 1.0, 0.5, 0.0,
                     "BANDS", "X", "X", "SIN")

    assert torch.autograd.gradcheck(f, (v, scale), eps=1e-6, atol=1e-5, rtol=1e-3)


def test_gradcheck_rings_spherical_sin():
    v = (0.2 + 0.5 * torch.rand(6, 3, dtype=torch.float64)).requires_grad_(True)
    scale = torch.tensor([2.0], dtype=torch.float64, requires_grad=True)

    def f(vec, sc):
        return _wave(vec * sc, 0.0, 2.0, 1.0, 0.5, 0.0,
                     "RINGS", "X", "SPHERICAL", "SIN")

    assert torch.autograd.gradcheck(f, (v, scale), eps=1e-6, atol=1e-5, rtol=1e-3)


def test_gradcheck_through_noise_distortion():
    # The Perlin fBm path must keep gradients flowing wrt Vector/Scale/Distortion.
    v = (0.15 + 0.5 * torch.rand(6, 3, dtype=torch.float64)).requires_grad_(True)
    scale = torch.tensor([2.5], dtype=torch.float64, requires_grad=True)
    dist = torch.tensor([1.5], dtype=torch.float64, requires_grad=True)

    def f(vec, sc, ds):
        return _wave(vec * sc, ds, 2.0, 1.0, 0.5, 0.0,
                     "BANDS", "X", "X", "SIN")

    assert torch.autograd.gradcheck(f, (v, scale, dist), eps=1e-6, atol=1e-5, rtol=1e-3)


def test_gradient_is_finite_for_saw_and_tri():
    # SAW/TRI have floor() kinks; gradient must still be finite a.e.
    for profile in ("SAW", "TRI"):
        v = (0.13 + 0.5 * torch.rand(8, 3, dtype=torch.float64)).requires_grad_(True)
        out = _wave(v * 2.0, 0.0, 2.0, 1.0, 0.5, 0.0, "BANDS", "X", "X", profile)
        out.sum().backward()
        assert torch.isfinite(v.grad).all()


# --------------------------------------------------------------------------- #
# (b') Detail / Detail Roughness are schema-differentiable params: they must
#      stay tensors end-to-end (bug audit #24 -- float() severed autograd and
#      crashed on linked, spatially-varying fields).
# --------------------------------------------------------------------------- #
def test_gradcheck_detail_and_detail_roughness():
    # amp *= roughness is smooth; rmd = detail - floor(detail) is smooth off
    # integer detail. Both must carry a real autograd gradient.
    v = 0.15 + 0.5 * torch.rand(6, 3, dtype=torch.float64)
    det = torch.tensor([2.3], dtype=torch.float64, requires_grad=True)
    rgh = torch.tensor([0.55], dtype=torch.float64, requires_grad=True)

    def f(d, r):
        return _wave(v * 2.0, 1.5, d, 1.0, r, 0.0, "BANDS", "X", "X", "SIN")

    assert torch.autograd.gradcheck(f, (det, rgh), eps=1e-6, atol=1e-5, rtol=1e-3)


def test_detail_roughness_gradient_nonzero_through_node():
    # Regression (audit #24a): before the fix the forward detached these params
    # and backward() failed outright ("does not require grad"). The gradient
    # w.r.t. Detail Roughness must be real and nonzero.
    torch.manual_seed(5)
    v = torch.rand(6, 6, 3, dtype=torch.float64)
    det = torch.tensor([2.5], dtype=torch.float64, requires_grad=True)
    rgh = torch.tensor([0.5], dtype=torch.float64, requires_grad=True)
    out = tex_wave(
        {"Vector": v, "Scale": torch.tensor([2.0], dtype=torch.float64),
         "Distortion": torch.tensor([1.5], dtype=torch.float64),
         "Detail": det, "Detail Scale": torch.tensor([1.0], dtype=torch.float64),
         "Detail Roughness": rgh,
         "Phase Offset": torch.tensor([0.0], dtype=torch.float64)},
        {"wave_type": "BANDS", "bands_direction": "X", "wave_profile": "SIN"},
        None)
    out["Fac"].sum().backward()
    assert rgh.grad is not None and torch.isfinite(rgh.grad).all()
    assert float(rgh.grad.abs()) > 1e-6
    assert det.grad is not None and torch.isfinite(det.grad).all()
    assert float(det.grad.abs()) > 1e-6  # non-integer detail: rmd blend has slope


def test_spatially_varying_detail_and_roughness_match_reference():
    # Regression (audit #24b): linked (H, W, 1) Detail / Detail Roughness fields
    # used to crash float(). Per-pixel masked octave accumulation must match the
    # scalar reference (i <= int(detail_px), fractional remainder blend) exactly.
    rng = np.random.default_rng(23)
    n = 24
    v = torch.tensor(rng.uniform(-1.0, 1.0, (n, 3)))
    # Cross several integer octave boundaries; pin exact integers and the
    # trunc-toward-zero case -0.5 as well.
    det_vals = np.concatenate([rng.uniform(0.0, 5.5, n - 4), [0.0, 1.0, 3.0, -0.5]])
    rgh_vals = np.concatenate([rng.uniform(0.1, 1.0, n - 2), [0.0, 1.0]])
    det = torch.tensor(det_vals).unsqueeze(-1)
    rgh = torch.tensor(rgh_vals).unsqueeze(-1)
    out = tex_wave(
        {"Vector": v, "Scale": torch.tensor([2.0], dtype=torch.float64),
         "Distortion": torch.tensor([2.0], dtype=torch.float64),
         "Detail": det, "Detail Scale": torch.tensor([1.5], dtype=torch.float64),
         "Detail Roughness": rgh,
         "Phase Offset": torch.tensor([0.0], dtype=torch.float64)},
        {"wave_type": "BANDS", "bands_direction": "X", "wave_profile": "SIN"},
        None)["Fac"].squeeze(-1).numpy()
    for i in range(n):
        ps = v[i].numpy() * 2.0
        ref = _ref_wave_value(ps[0], ps[1], ps[2], 2.0, float(det_vals[i]), 1.5,
                              float(rgh_vals[i]), 0.0, "BANDS", "X", "X", "SIN")
        assert abs(out[i] - ref) < 1e-9, (i, det_vals[i], rgh_vals[i], out[i], ref)


def test_spatially_varying_detail_gradients_flow():
    # Linked fields are differentiable inputs too: backward must stay finite and
    # reach every requires-grad leaf.
    torch.manual_seed(9)
    v = torch.rand(5, 5, 3, dtype=torch.float64)
    det = (torch.rand(5, 5, 1, dtype=torch.float64) * 4).requires_grad_(True)
    rgh = (0.2 + 0.6 * torch.rand(5, 5, 1, dtype=torch.float64)).requires_grad_(True)
    out = tex_wave(
        {"Vector": v, "Scale": torch.tensor([2.0], dtype=torch.float64),
         "Distortion": torch.tensor([1.5], dtype=torch.float64),
         "Detail": det, "Detail Scale": torch.tensor([1.0], dtype=torch.float64),
         "Detail Roughness": rgh,
         "Phase Offset": torch.tensor([0.0], dtype=torch.float64)},
        {"wave_type": "BANDS", "bands_direction": "X", "wave_profile": "SIN"},
        None)
    out["Fac"].sum().backward()
    assert torch.isfinite(det.grad).all()
    assert torch.isfinite(rgh.grad).all()
    assert float(rgh.grad.abs().sum()) > 0.0


def test_detail_above_15_is_not_clamped():
    # EEVEE 5.1 measurably runs the extra octaves for Detail > 15 (a linked
    # Detail of 25 differs from 15, and 15.9 from 15) -- there is no [0, 15]
    # clamp in its fbm. Pin the unclamped trunc/rmd semantics via the scalar
    # reference at detail = 17.5.
    v = torch.tensor([[0.31, -0.22, 0.11], [-0.7, 0.4, 0.9]], dtype=torch.float64)
    out = _call(v, scale=1.5, distortion=2.0, detail=17.5, dscale=1.0,
                droughness=0.9)["Fac"].squeeze(-1).numpy()
    for i in range(v.shape[0]):
        ps = v[i].numpy() * 1.5
        ref = _ref_wave_value(ps[0], ps[1], ps[2], 2.0, 17.5, 1.0, 0.9, 0.0,
                              "BANDS", "X", "X", "SIN")
        assert abs(out[i] - ref) < 1e-9, (out[i], ref)


def test_negative_detail_trunc_semantics_and_guard():
    # float_to_int truncates toward zero, so detail = -0.5 behaves exactly like
    # +0.5 (same octave count, same rmd) -- EEVEE 5.1 renders the two
    # bit-identically. For detail <= -1 no octave runs; Blender's 0/0 is NaN and
    # EEVEE sanitizes the observable output to black.
    v = torch.rand(10, 3, dtype=torch.float64)
    neg = _call(v, scale=2.0, distortion=1.5, detail=-0.5)["Fac"]
    pos = _call(v, scale=2.0, distortion=1.5, detail=0.5)["Fac"]
    assert torch.allclose(neg, pos, atol=1e-12)
    zero = _call(v, scale=2.0, distortion=1.5, detail=0.0)["Fac"]
    assert not torch.allclose(neg, zero, atol=1e-3)  # rmd octave is present

    deg = _call(v, scale=2.0, distortion=1.5, detail=-2.0)["Fac"]
    assert torch.isfinite(deg).all()
    assert torch.equal(deg, torch.zeros_like(deg))

    # Distortion == 0 branches around fBM in Blender, so Detail is irrelevant
    # and the ordinary analytic wave remains visible rather than turning black.
    no_dist_neg = _call(v, scale=2.0, distortion=0.0, detail=-2.0)["Fac"]
    no_dist_pos = _call(v, scale=2.0, distortion=0.0, detail=2.0)["Fac"]
    assert torch.equal(no_dist_neg, no_dist_pos)
    assert (no_dist_neg != 0.0).any()


def test_negative_detail_black_mask_is_spatial():
    # Linked Detail and Distortion are fields: only pixels that actually enter
    # the invalid fBM branch should be sanitized to black.
    torch.manual_seed(17)
    v = torch.rand(4, 3, dtype=torch.float64)
    detail = torch.tensor([[-2.0], [-1.0], [-0.5], [-2.0]], dtype=torch.float64)
    distortion = torch.tensor([[1.0], [2.0], [1.0], [0.0]], dtype=torch.float64)
    out = tex_wave(
        {"Vector": v, "Scale": torch.tensor([2.0], dtype=torch.float64),
         "Distortion": distortion, "Detail": detail,
         "Detail Scale": torch.tensor([1.0], dtype=torch.float64),
         "Detail Roughness": torch.tensor([0.5], dtype=torch.float64),
         "Phase Offset": torch.tensor([0.0], dtype=torch.float64)},
        {"wave_type": "BANDS", "bands_direction": "X", "wave_profile": "SIN"},
        None)["Fac"]
    assert torch.equal(out[:2], torch.zeros_like(out[:2]))
    assert out[2].item() != 0.0       # -0.5 executes octave zero
    assert out[3].item() != 0.0       # distortion zero skips fBM


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy). Not run inline; the central run handles bpy tests.
# --------------------------------------------------------------------------- #
def _wave_material(scale, wave_type, bands_dir, rings_dir, profile,
                   distortion=0.0, detail=2.0, dscale=1.0, droughness=0.5, phase=0.0):
    """TexCoord.Generated -> TexWave.Vector ; Wave.Color -> Emission -> Output."""

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        wave = nt.nodes.new("ShaderNodeTexWave")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        wave.wave_type = wave_type
        wave.bands_direction = bands_dir
        wave.rings_direction = rings_dir
        wave.wave_profile = profile
        wave.inputs["Scale"].default_value = scale
        wave.inputs["Distortion"].default_value = distortion
        wave.inputs["Detail"].default_value = detail
        wave.inputs["Detail Scale"].default_value = dscale
        wave.inputs["Detail Roughness"].default_value = droughness
        wave.inputs["Phase Offset"].default_value = phase

        nt.links.new(tc.outputs["Generated"], wave.inputs["Vector"])
        nt.links.new(wave.outputs["Color"], emit.inputs["Color"])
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
    m = 2  # crop AA border (plane fills the frame)
    return ours[m:-m, m:-m], ref[m:-m, m:-m]


@pytest.mark.bpy
@pytest.mark.parametrize(
    "scale,wave_type,bands_dir,rings_dir,profile",
    [
        (5.0, "BANDS", "X", "X", "SIN"),
        (4.0, "BANDS", "DIAGONAL", "X", "SAW"),
        (6.0, "BANDS", "Y", "X", "TRI"),
        (5.0, "RINGS", "X", "SPHERICAL", "SIN"),
    ],
)
def test_wave_analytic_alignment(scale, wave_type, bands_dir, rings_dir, profile):
    # Distortion == 0 -> fully analytic; expect a tight pixel match to EEVEE.
    o, r = _render_pair(_wave_material(scale, wave_type, bands_dir, rings_dir, profile))
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, f"{wave_type}/{bands_dir}/{rings_dir}/{profile}: max diff {max_diff}"


@pytest.mark.bpy
def test_wave_distortion_alignment_measured():
    # Noise-based distortion path. The Perlin basis is reproduced bit-exact, so
    # this is expected to match; we still measure and stay honest if EEVEE's
    # float32 GLSL noise rounds differently.
    o, r = _render_pair(
        _wave_material(5.0, "BANDS", "X", "X", "SIN",
                       distortion=2.0, detail=2.0, dscale=1.0, droughness=0.5)
    )
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, f"distortion path max diff {max_diff}"


@pytest.mark.bpy
def test_wave_linked_detail_field_alignment():
    # Regression (audit #24b): a Gradient linked into Detail is a valid Blender
    # graph that used to crash float(detail.detach()). The spatially-varying
    # field sweeps Detail across 0..4, crossing integer octave boundaries; the
    # per-pixel masked octave accumulation must match EEVEE.
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        grad = nt.nodes.new("ShaderNodeTexGradient")
        grad.gradient_type = "LINEAR"
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = 4.0
        wave = nt.nodes.new("ShaderNodeTexWave")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        wave.wave_type = "BANDS"
        wave.bands_direction = "X"
        wave.wave_profile = "SIN"
        wave.inputs["Scale"].default_value = 5.0
        wave.inputs["Distortion"].default_value = 2.0
        wave.inputs["Detail Scale"].default_value = 1.5
        wave.inputs["Detail Roughness"].default_value = 0.7

        nt.links.new(tc.outputs["Generated"], grad.inputs["Vector"])
        nt.links.new(grad.outputs["Fac"], mul.inputs[0])
        nt.links.new(mul.outputs["Value"], wave.inputs["Detail"])
        nt.links.new(tc.outputs["Generated"], wave.inputs["Vector"])
        nt.links.new(wave.outputs["Color"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    o, r = _render_pair(build)
    max_diff = float(np.abs(o - r).max())
    mean_diff = float(np.abs(o - r).mean())
    assert max_diff <= 5e-3, f"linked-Detail field: max {max_diff}, mean {mean_diff}"


@pytest.mark.bpy
def test_wave_linked_negative_detail_alignment():
    # Detail = -0.5 via a link (below the unlinked UI range) pins EEVEE's
    # unclamped float_to_int truncation: it renders like +0.5, not like a
    # clamp-to-zero. A [0, 15]-clamping implementation fails this by ~7e-2 mean.
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        val = nt.nodes.new("ShaderNodeValue")
        val.outputs[0].default_value = -0.5
        wave = nt.nodes.new("ShaderNodeTexWave")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        wave.wave_type = "BANDS"
        wave.bands_direction = "X"
        wave.wave_profile = "SIN"
        wave.inputs["Scale"].default_value = 5.0
        wave.inputs["Distortion"].default_value = 3.0
        wave.inputs["Detail Scale"].default_value = 2.0
        wave.inputs["Detail Roughness"].default_value = 0.9

        nt.links.new(tc.outputs["Generated"], wave.inputs["Vector"])
        nt.links.new(val.outputs[0], wave.inputs["Detail"])
        nt.links.new(wave.outputs["Color"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    o, r = _render_pair(build)
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, f"linked negative Detail: max diff {max_diff}"


@pytest.mark.bpy
def test_wave_linked_detail_below_minus_one_renders_black():
    # Linked values bypass the UI's non-negative range. With nonzero
    # Distortion, Detail <= -1 makes Blender's normalized fBM 0/0; EEVEE
    # sanitizes the resulting wave output to black.
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        val = nt.nodes.new("ShaderNodeValue")
        val.outputs[0].default_value = -2.0
        wave = nt.nodes.new("ShaderNodeTexWave")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        wave.wave_type = "BANDS"
        wave.bands_direction = "X"
        wave.inputs["Scale"].default_value = 5.0
        wave.inputs["Distortion"].default_value = 3.0
        nt.links.new(tc.outputs["Generated"], wave.inputs["Vector"])
        nt.links.new(val.outputs[0], wave.inputs["Detail"])
        nt.links.new(wave.outputs["Color"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    o, r = _render_pair(build)
    assert float(np.abs(r).max()) <= 1e-7
    assert float(np.abs(o).max()) <= 1e-7
