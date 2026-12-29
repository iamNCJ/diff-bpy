# Adapted for PyTorch by the diff-bpy authors from Blender shader code and data.
# Cycles portions copyright 2011-2022 Blender Foundation (Apache-2.0).
# Noise portions copyright 2009-2010 Sony Pictures Imageworks Inc., et al.
# All Rights Reserved. (BSD-3-Clause)
# See THIRD_PARTY_NOTICES.md and LICENSES/ for upstream notices and terms.

"""Noise Texture node (``ShaderNodeTexNoise``).

Reproduces Blender 5.0's procedural Perlin-noise texture (EEVEE / Cycles),
implemented in pure torch so the result stays differentiable in the continuous
texture-coordinate input.

Pipeline (matching ``blenlib/intern/noise.cc`` / the GPU + OSL implementations):

1. The texture coordinate (``inputs["Vector"]`` if linked, else ``ctx.generated``)
   is scaled by ``Scale``. ``noise_dimensions`` (1D/2D/3D/4D) picks which axes are
   used; ``W`` supplies the extra coordinate for 1D / 4D.
2. ``Distortion`` warps the coordinate by adding signed-Perlin offsets per axis
   (Blender ``noise_texture_*`` -> ``random_*_offset``).
3. A fractal of Perlin noise is evaluated; ``noise_type`` selects the variant
   (FBM, MULTIFRACTAL, RIDGED_MULTIFRACTAL, HYBRID_MULTIFRACTAL, HETERO_TERRAIN),
   driven by ``Detail`` / ``Roughness`` / ``Lacunarity`` / ``Offset`` / ``Gain``.
   ``Detail`` is clamped to [0, 15] (Blender's input sanitization) and the
   octave loops are gated per pixel, so a spatially varying linked Detail
   reproduces Blender's per-shading-point ``i <= int(detail)`` loop exactly.
   ``perlin_signed`` applies Blender's precision wrap (repeat every 100000,
   +0.5 nudge past 1e6) before lattice evaluation.
4. ``Fac`` is the scalar fractal; ``Color`` is the fractal evaluated at the point
   plus two large per-channel offsets (Blender's decorrelated R/G/B lattices).

The integer hashing (Jenkins ``lookup3``), the gradient lattice (``negate_if`` /
``grad``), the quintic ``fade`` and the multilinear blend follow Blender exactly.
Hashing uses int64 with explicit ``& 0xffffffff`` masking to emulate uint32
wraparound (exact in float64). The continuous parts (scaling, distortion, fade,
interpolation, fractal sums) are plain differentiable torch ops; the discrete
lattice/gradient selection is held constant (the noise is piecewise-smooth, so
this is the analytic derivative away from cell edges).

Differentiability: ``Fac``/``Color`` are differentiable w.r.t. the Vector input
and w.r.t. the continuous scalar params (Scale, Roughness, Lacunarity, Offset,
Gain, Distortion, and the fractional part of Detail). ``noise_dimensions`` /
``noise_type`` / ``normalize`` are discrete props (non-differentiable).

Render-time divergence from EEVEE is small (~5e-4): the GPU evaluates the same
algorithm in 32-bit float, accumulating slightly different rounding than this
path. One subtlety: ``normalize`` only affects FBM, so the multiplicative
fractals (e.g. HYBRID_MULTIFRACTAL with Offset=0) can return a signed value;
when such a value drives an Emission color, EEVEE clamps the negative part to 0
in the render path. The hybrid forward also relies on Blender's ``weight > 0.001``
octave early-exit guard -- without it the multiplicative chain over-accumulates.
"""

from __future__ import annotations

import struct as _struct

import torch

from diff_bpy.nodes.registry import register

_UINT32 = 0xFFFFFFFF


# --------------------------------------------------------------------------- #
# Integer hashing: Jenkins lookup3 (Blender ``BLI_hash`` / Cycles ``hash.h``).
# int64 tensors with explicit 32-bit masking reproduce the uint32 wraparound.
# --------------------------------------------------------------------------- #
def _rot(x: torch.Tensor, k: int) -> torch.Tensor:
    return ((x << k) | (x >> (32 - k))) & _UINT32


def _mix(a, b, c):
    a = (a - c) & _UINT32; a = a ^ _rot(c, 4); c = (c + b) & _UINT32
    b = (b - a) & _UINT32; b = b ^ _rot(a, 6); a = (a + c) & _UINT32
    c = (c - b) & _UINT32; c = c ^ _rot(b, 8); b = (b + a) & _UINT32
    a = (a - c) & _UINT32; a = a ^ _rot(c, 16); c = (c + b) & _UINT32
    b = (b - a) & _UINT32; b = b ^ _rot(a, 19); a = (a + c) & _UINT32
    c = (c - b) & _UINT32; c = c ^ _rot(b, 4); b = (b + a) & _UINT32
    return a, b, c


def _final(a, b, c):
    c = c ^ b; c = (c - _rot(b, 14)) & _UINT32
    a = a ^ c; a = (a - _rot(c, 11)) & _UINT32
    b = b ^ a; b = (b - _rot(a, 25)) & _UINT32
    c = c ^ b; c = (c - _rot(b, 16)) & _UINT32
    a = a ^ c; a = (a - _rot(c, 4)) & _UINT32
    b = b ^ a; b = (b - _rot(a, 14)) & _UINT32
    c = c ^ b; c = (c - _rot(b, 24)) & _UINT32
    return c


def _seed(template: torch.Tensor, n: int) -> torch.Tensor:
    return torch.full_like(template, (0xDEADBEEF + (n << 2) + 13) & _UINT32)


def hash_uint(kx):
    s = _seed(kx, 1)
    a = (s + kx) & _UINT32  # only ``a`` gets the key; ``b``/``c`` stay at the seed
    return _final(a, s.clone(), s.clone())


def hash_uint2(kx, ky):
    s = _seed(kx, 2)
    a = s.clone(); b = s.clone(); c = s.clone()
    b = (b + ky) & _UINT32
    a = (a + kx) & _UINT32
    return _final(a, b, c)


def hash_uint3(kx, ky, kz):
    s = _seed(kx, 3)
    a = s.clone(); b = s.clone(); c = s.clone()
    c = (c + kz) & _UINT32
    b = (b + ky) & _UINT32
    a = (a + kx) & _UINT32
    return _final(a, b, c)


def hash_uint4(kx, ky, kz, kw):
    s = _seed(kx, 4)
    a = s.clone(); b = s.clone(); c = s.clone()
    a = (a + kx) & _UINT32
    b = (b + ky) & _UINT32
    c = (c + kz) & _UINT32
    a, b, c = _mix(a, b, c)
    a = (a + kw) & _UINT32
    return _final(a, b, c)


def _as_uint(coord_int: torch.Tensor) -> torch.Tensor:
    """Two's-complement reinterpretation of a signed lattice coord to uint32."""
    return coord_int.to(torch.int64) & _UINT32


# --------------------------------------------------------------------------- #
# Float hashing -> [0, 1) (Blender ``hash_float*_to_float``). The float bits are
# reinterpreted as uint32 (``__float_as_uint``) before integer hashing. These
# feed the ``random_*_offset`` constants below; they are evaluated on plain
# python floats (the distortion / color seeds are constants), so we use python
# bit-twiddling rather than tensors.
# --------------------------------------------------------------------------- #
def _float_as_uint(x: float) -> int:
    return _struct.unpack("<I", _struct.pack("<f", float(x)))[0]


def _hashc_uint(kx: int) -> int:
    s = (0xDEADBEEF + (1 << 2) + 13) & _UINT32
    a = (s + kx) & _UINT32  # b, c remain the seed
    return _final_scalar(a, s, s)


def _hashc_uint2(kx: int, ky: int) -> int:
    a = b = c = (0xDEADBEEF + (2 << 2) + 13) & _UINT32
    b = (b + ky) & _UINT32
    a = (a + kx) & _UINT32
    return _final_scalar(a, b, c)


def _rot_s(x: int, k: int) -> int:
    return ((x << k) | (x >> (32 - k))) & _UINT32


def _final_scalar(a: int, b: int, c: int) -> int:
    c ^= b; c = (c - _rot_s(b, 14)) & _UINT32
    a ^= c; a = (a - _rot_s(c, 11)) & _UINT32
    b ^= a; b = (b - _rot_s(a, 25)) & _UINT32
    c ^= b; c = (c - _rot_s(b, 16)) & _UINT32
    a ^= c; a = (a - _rot_s(c, 4)) & _UINT32
    b ^= a; b = (b - _rot_s(a, 14)) & _UINT32
    c ^= b; c = (c - _rot_s(b, 24)) & _UINT32
    return c


def _hash_float_to_float(x: float) -> float:
    return _hashc_uint(_float_as_uint(x)) / float(_UINT32)


def _hash_float2_to_float(x: float, y: float) -> float:
    return _hashc_uint2(_float_as_uint(x), _float_as_uint(y)) / float(_UINT32)


def random_float_offset(seed: float) -> float:
    """Scalar coordinate offset (Blender ``random_float_offset``)."""
    return 100.0 + _hash_float_to_float(seed) * 100.0


def random_float2_offset(seed: float):
    return [100.0 + _hash_float2_to_float(seed, 0.0) * 100.0,
            100.0 + _hash_float2_to_float(seed, 1.0) * 100.0]


def random_float3_offset(seed: float):
    return [100.0 + _hash_float2_to_float(seed, 0.0) * 100.0,
            100.0 + _hash_float2_to_float(seed, 1.0) * 100.0,
            100.0 + _hash_float2_to_float(seed, 2.0) * 100.0]


def random_float4_offset(seed: float):
    return [100.0 + _hash_float2_to_float(seed, 0.0) * 100.0,
            100.0 + _hash_float2_to_float(seed, 1.0) * 100.0,
            100.0 + _hash_float2_to_float(seed, 2.0) * 100.0,
            100.0 + _hash_float2_to_float(seed, 3.0) * 100.0]


# --------------------------------------------------------------------------- #
# Perlin gradient lattice (Blender ``noise_grad`` / Cycles ``grad``).
# --------------------------------------------------------------------------- #
def _negate_if(value, cond):
    return torch.where(cond != 0, -value, value)


def _grad1(h, x):
    h = h & 15
    g = 1.0 + (h & 7).to(x.dtype)  # gradient 1..8
    return _negate_if(g, h & 8) * x


def _grad2(h, x, y):
    h = h & 7
    u = torch.where(h < 4, x, y)
    v = 2.0 * torch.where(h < 4, y, x)
    return _negate_if(u, h & 1) + _negate_if(v, h & 2)


def _grad3(h, x, y, z):
    h = h & 15
    u = torch.where(h < 8, x, y)
    vsel = torch.where((h == 12) | (h == 14), x, z)
    v = torch.where(h < 4, y, vsel)
    return _negate_if(u, h & 1) + _negate_if(v, h & 2)


def _grad4(h, x, y, z, w):
    h = h & 31
    u = torch.where(h < 24, x, y)
    v = torch.where(h < 16, y, z)
    t = torch.where(h < 8, z, w)
    return _negate_if(u, h & 1) + _negate_if(v, h & 2) + _negate_if(t, h & 4)


# --------------------------------------------------------------------------- #
# Quintic fade and (bi/tri/quad)linear blends (Blender ``fade`` / ``mix``).
# --------------------------------------------------------------------------- #
def _fade(t):
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _mix1(a, b, t):
    return (1.0 - t) * a + t * b


def _bi(v0, v1, v2, v3, x, y):
    return _mix1(_mix1(v0, v1, x), _mix1(v2, v3, x), y)


def _tri(v0, v1, v2, v3, v4, v5, v6, v7, x, y, z):
    return _mix1(_bi(v0, v1, v2, v3, x, y), _bi(v4, v5, v6, v7, x, y), z)


# --------------------------------------------------------------------------- #
# Raw (signed) Perlin noise per dimension.
# --------------------------------------------------------------------------- #
def _perlin1(x):
    X = torch.floor(x)
    fx = x - X
    Xi = _as_uint(X.to(torch.int64))
    u = _fade(fx)
    return _mix1(_grad1(hash_uint(Xi), fx),
                 _grad1(hash_uint((Xi + 1) & _UINT32), fx - 1.0), u)


def _perlin2(x, y):
    X = torch.floor(x); Y = torch.floor(y)
    fx = x - X; fy = y - Y
    Xi = _as_uint(X.to(torch.int64)); Yi = _as_uint(Y.to(torch.int64))
    X1 = (Xi + 1) & _UINT32; Y1 = (Yi + 1) & _UINT32
    u = _fade(fx); v = _fade(fy)
    return _bi(
        _grad2(hash_uint2(Xi, Yi), fx, fy),
        _grad2(hash_uint2(X1, Yi), fx - 1.0, fy),
        _grad2(hash_uint2(Xi, Y1), fx, fy - 1.0),
        _grad2(hash_uint2(X1, Y1), fx - 1.0, fy - 1.0),
        u, v)


def _perlin3(x, y, z):
    X = torch.floor(x); Y = torch.floor(y); Z = torch.floor(z)
    fx = x - X; fy = y - Y; fz = z - Z
    Xi = _as_uint(X.to(torch.int64)); Yi = _as_uint(Y.to(torch.int64)); Zi = _as_uint(Z.to(torch.int64))
    X1 = (Xi + 1) & _UINT32; Y1 = (Yi + 1) & _UINT32; Z1 = (Zi + 1) & _UINT32
    u = _fade(fx); v = _fade(fy); w = _fade(fz)
    return _tri(
        _grad3(hash_uint3(Xi, Yi, Zi), fx, fy, fz),
        _grad3(hash_uint3(X1, Yi, Zi), fx - 1.0, fy, fz),
        _grad3(hash_uint3(Xi, Y1, Zi), fx, fy - 1.0, fz),
        _grad3(hash_uint3(X1, Y1, Zi), fx - 1.0, fy - 1.0, fz),
        _grad3(hash_uint3(Xi, Yi, Z1), fx, fy, fz - 1.0),
        _grad3(hash_uint3(X1, Yi, Z1), fx - 1.0, fy, fz - 1.0),
        _grad3(hash_uint3(Xi, Y1, Z1), fx, fy - 1.0, fz - 1.0),
        _grad3(hash_uint3(X1, Y1, Z1), fx - 1.0, fy - 1.0, fz - 1.0),
        u, v, w)


def _perlin4(x, y, z, w):
    X = torch.floor(x); Y = torch.floor(y); Z = torch.floor(z); W = torch.floor(w)
    fx = x - X; fy = y - Y; fz = z - Z; fw = w - W
    Xi = _as_uint(X.to(torch.int64)); Yi = _as_uint(Y.to(torch.int64))
    Zi = _as_uint(Z.to(torch.int64)); Wi = _as_uint(W.to(torch.int64))
    X1 = (Xi + 1) & _UINT32; Y1 = (Yi + 1) & _UINT32
    Z1 = (Zi + 1) & _UINT32; W1 = (Wi + 1) & _UINT32
    u = _fade(fx); v = _fade(fy); t = _fade(fz); s = _fade(fw)

    def g(hx, hy, hz, hw, dx, dy, dz, dw):
        return _grad4(hash_uint4(hx, hy, hz, hw), dx, dy, dz, dw)

    lo = _tri(
        g(Xi, Yi, Zi, Wi, fx, fy, fz, fw),
        g(X1, Yi, Zi, Wi, fx - 1.0, fy, fz, fw),
        g(Xi, Y1, Zi, Wi, fx, fy - 1.0, fz, fw),
        g(X1, Y1, Zi, Wi, fx - 1.0, fy - 1.0, fz, fw),
        g(Xi, Yi, Z1, Wi, fx, fy, fz - 1.0, fw),
        g(X1, Yi, Z1, Wi, fx - 1.0, fy, fz - 1.0, fw),
        g(Xi, Y1, Z1, Wi, fx, fy - 1.0, fz - 1.0, fw),
        g(X1, Y1, Z1, Wi, fx - 1.0, fy - 1.0, fz - 1.0, fw),
        u, v, t)
    hi = _tri(
        g(Xi, Yi, Zi, W1, fx, fy, fz, fw - 1.0),
        g(X1, Yi, Zi, W1, fx - 1.0, fy, fz, fw - 1.0),
        g(Xi, Y1, Zi, W1, fx, fy - 1.0, fz, fw - 1.0),
        g(X1, Y1, Zi, W1, fx - 1.0, fy - 1.0, fz, fw - 1.0),
        g(Xi, Yi, Z1, W1, fx, fy, fz - 1.0, fw - 1.0),
        g(X1, Yi, Z1, W1, fx - 1.0, fy, fz - 1.0, fw - 1.0),
        g(Xi, Y1, Z1, W1, fx, fy - 1.0, fz - 1.0, fw - 1.0),
        g(X1, Y1, Z1, W1, fx - 1.0, fy - 1.0, fz - 1.0, fw - 1.0),
        u, v, t)
    return _mix1(lo, hi, s)


# Blender rescales raw Perlin so the signed value sits comfortably in [-1, 1].
# (``perlin_1d``..``perlin_4d`` in noise.cc apply these constants.)
_PERLIN_SCALE = {1: 0.2500, 2: 0.6616, 3: 0.9820, 4: 0.8344}


def _perlin_raw(dim, c):
    if dim == 1:
        return _perlin1(c[0])
    if dim == 2:
        return _perlin2(c[0], c[1])
    if dim == 3:
        return _perlin3(c[0], c[1], c[2])
    return _perlin4(c[0], c[1], c[2], c[3])


def _precision_wrap(p: torch.Tensor) -> torch.Tensor:
    """Blender's per-axis precision wrap (``perlin_signed`` in noise.cc, GLSL
    ``snoise`` / OSL ``safe_snoise``)::

        precision_correction = 0.5 * float(abs(p) >= 1000000.0)
        p = fmod(p, 100000.0) + precision_correction

    The noise repeats every 100000 on each axis to keep float precision; past
    1e6 the wrapped value is nudged by 0.5 so it never lands exactly on the
    coarse float grid. For ``|p| < 100000`` this is an exact identity
    (``torch.fmod`` is exact, the correction is 0), so the common domain is
    bit-identical with or without the wrap. ``fmod`` has derivative 1 in ``p``
    away from the (measure-zero) wrap seams, keeping the autograd graph intact.
    """
    correction = 0.5 * (p.abs() >= 1000000.0).to(p.dtype)
    return torch.fmod(p, 100000.0) + correction


def perlin_signed(dim, c):
    """Signed Perlin noise in ~[-1, 1] (Blender ``perlin``)."""
    c = [_precision_wrap(ci) for ci in c]
    out = _PERLIN_SCALE[dim] * _perlin_raw(dim, c)
    return torch.where(torch.isfinite(out), out, torch.zeros_like(out))


def perlin(dim, c):
    """Unsigned Perlin noise in ~[0, 1] (Blender ``perlin``)."""
    return 0.5 * perlin_signed(dim, c) + 0.5


# --------------------------------------------------------------------------- #
# Fractal variants. ``detail`` is split into ``int(detail) + 1`` full octaves
# plus a fractional-remainder octave blended by ``rmd = detail - floor(detail)``.
# This matches Blender ``noise.cc`` and keeps the result continuous in Detail.
#
# ``detail`` may be a spatially varying field (linked Detail socket). Blender's
# octave loop is per shading point (``for (i = 0; i <= int(detail); i++)``), so
# the loops below run to the *global* maximum octave (vectorization) but gate
# every state update per pixel on ``active = int(detail) >= i``: sums only
# accumulate while the pixel's own loop would still run, and the carried state
# (amplitude / frequency / weight) freezes at each pixel's own loop exit so the
# fractional-remainder octave sees exactly Blender's end-of-loop values. When
# ``detail`` is uniform every mask is all-true and each ``torch.where`` is an
# exact identity, so uniform-Detail results are bit-identical to the unmasked
# loop. ``torch.trunc`` mirrors C's ``int()`` truncation toward zero.
# --------------------------------------------------------------------------- #
def _scaled(c, fscale):
    return [ci * fscale for ci in c]


def _n_octaves(detail) -> int:
    return int(torch.floor(detail.detach().abs().max()).item()) if detail.numel() else 0


def _masked(active, value):
    """``value`` where ``active`` else 0 (per-pixel octave gating)."""
    return torch.where(active, value, torch.zeros_like(value))


def fbm(dim, c, detail, roughness, lacunarity, normalize):
    """Fractal Brownian Motion (Blender ``fractal_noise``)."""
    fscale = torch.ones_like(detail)
    amp = torch.ones_like(detail)
    maxamp = torch.zeros_like(detail)
    total = torch.zeros_like(c[0]) if c else torch.zeros_like(detail)
    n = torch.trunc(detail)
    for i in range(_n_octaves(detail) + 1):
        active = n >= i
        total = total + _masked(active, amp * perlin_signed(dim, _scaled(c, fscale)))
        maxamp = torch.where(active, maxamp + amp, maxamp)
        amp = torch.where(active, amp * roughness, amp)
        fscale = torch.where(active, fscale * lacunarity, fscale)
    rmd = detail - torch.floor(detail)
    t = perlin_signed(dim, _scaled(c, fscale))
    total2 = total + amp * t
    if normalize:
        a = 0.5 * total / maxamp + 0.5
        b = 0.5 * total2 / (maxamp + amp) + 0.5
    else:
        a = total
        b = total2
    return torch.where(rmd != 0.0, _mix1(a, b, rmd), a)


def multi_fractal(dim, c, detail, roughness, lacunarity):
    """Multifractal (Blender ``multi_fractal``)."""
    fscale = torch.ones_like(detail)
    pwr = torch.ones_like(detail)
    value = torch.ones_like(c[0]) if c else torch.ones_like(detail)
    n = torch.trunc(detail)
    for i in range(_n_octaves(detail) + 1):
        active = n >= i
        octave = pwr * perlin_signed(dim, _scaled(c, fscale)) + 1.0
        value = value * torch.where(active, octave, torch.ones_like(octave))
        pwr = torch.where(active, pwr * roughness, pwr)
        fscale = torch.where(active, fscale * lacunarity, fscale)
    rmd = detail - torch.floor(detail)
    extra = value * (pwr * perlin_signed(dim, _scaled(c, fscale)) + 1.0)
    return torch.where(rmd != 0.0, _mix1(value, extra, rmd), value)


def hetero_terrain(dim, c, detail, roughness, lacunarity, offset):
    """Heterogeneous terrain (Blender ``hetero_terrain``)."""
    fscale = lacunarity.clone()
    pwr = roughness.clone()
    value = offset + perlin_signed(dim, c)
    n = torch.trunc(detail)
    for i in range(1, _n_octaves(detail) + 1):
        active = n >= i
        incr = (perlin_signed(dim, _scaled(c, fscale)) + offset) * pwr * value
        value = value + _masked(active, incr)
        pwr = torch.where(active, pwr * roughness, pwr)
        fscale = torch.where(active, fscale * lacunarity, fscale)
    rmd = detail - torch.floor(detail)
    incr = (perlin_signed(dim, _scaled(c, fscale)) + offset) * pwr * value
    return torch.where(rmd != 0.0, value + rmd * incr, value)


def hybrid_multi_fractal(dim, c, detail, roughness, lacunarity, offset, gain):
    """Hybrid multifractal (Blender ``perlin_hybrid_multi_fractal``).

    Blender's loop carries an early-exit guard that is decisive here::

        float pwr = 1.0f, value = 0.0f, weight = 1.0f;
        for (int i = 0; (weight > 0.001f) && (i <= int(detail)); i++) {
          weight = min(weight, 1.0f);
          float signal = (perlin_signed(p) + offset) * pwr;
          pwr *= roughness;
          value += weight * signal;
          weight *= gain * signal;
          p *= lacunarity;
        }
        const float rmd = detail - floorf(detail);
        if ((rmd != 0.0f) && (weight > 0.001f)) { ... value += rmd*weight*signal; }

    The first iteration (``i==0``) starts at ``weight=1``/``pwr=1`` and is folded
    into the initialization below (``min(1,1)==1``). ``weight`` then becomes
    ``gain * signal_0``; because the signal straddles zero when ``Offset`` is
    small, ``weight`` frequently drops to <= 0.001 right after the first octave
    and Blender stops accumulating. We must honour that guard per-pixel: once a
    pixel's incoming ``weight`` is <= 0.001 it contributes nothing more (and the
    octave loop in Blender would have ``break``-ed for that pixel). Modelling this
    as a running ``active`` mask reproduces EEVEE; dropping it (the previous bug)
    over-accumulates and diverged by up to ~0.8.
    """
    fscale = lacunarity.clone()
    pwr = roughness.clone()
    value = perlin_signed(dim, c) + offset      # signal_0 (pwr_0 == 1), i.e. value after i==0
    weight = gain * value                       # weight after i==0
    n = torch.trunc(detail)
    for i in range(1, _n_octaves(detail) + 1):
        # Blender's loop condition ``(weight > 0.001) && (i <= int(detail))`` is
        # evaluated *before* the body, on the state carried out of the previous
        # iteration; ``i == 0`` always runs (weight starts at 1) and is folded
        # into the initialization above.
        active = (weight > 0.001) & (n >= i)
        wclamp = torch.clamp(weight, max=1.0)
        signal = (perlin_signed(dim, _scaled(c, fscale)) + offset) * pwr
        pwr = torch.where(active, pwr * roughness, pwr)
        value = value + torch.where(active, wclamp * signal, torch.zeros_like(signal))
        # Only advance the carried state for still-active pixels; a pixel whose
        # loop has exited (weight guard or octave count) keeps its end-of-loop
        # weight/pwr/fscale so later octaves and the remainder term see exactly
        # Blender's values.
        weight = torch.where(active, wclamp * gain * signal, weight)
        fscale = torch.where(active, fscale * lacunarity, fscale)
    rmd = detail - torch.floor(detail)
    active = weight > 0.001
    wclamp = torch.clamp(weight, max=1.0)
    signal = (perlin_signed(dim, _scaled(c, fscale)) + offset) * pwr
    extra = torch.where((rmd != 0.0) & active, rmd * wclamp * signal,
                        torch.zeros_like(signal))
    return value + extra


def ridged_multi_fractal(dim, c, detail, roughness, lacunarity, offset, gain):
    """Ridged multifractal (Blender ``ridged_multi_fractal``)."""
    fscale = lacunarity.clone()
    pwr = roughness.clone()
    signal = offset - torch.abs(perlin_signed(dim, c))
    signal = signal * signal
    value = signal
    n = torch.trunc(detail)
    for i in range(1, _n_octaves(detail) + 1):
        active = n >= i
        weight = torch.clamp(signal * gain, 0.0, 1.0)
        octave = offset - torch.abs(perlin_signed(dim, _scaled(c, fscale)))
        signal = torch.where(active, octave * octave * weight, signal)
        value = value + _masked(active, signal * pwr)
        pwr = torch.where(active, pwr * roughness, pwr)
        fscale = torch.where(active, fscale * lacunarity, fscale)
    return value


def _fractal(noise_type, dim, c, detail, roughness, lacunarity, offset, gain, normalize):
    if noise_type == "FBM":
        return fbm(dim, c, detail, roughness, lacunarity, normalize)
    if noise_type == "MULTIFRACTAL":
        return multi_fractal(dim, c, detail, roughness, lacunarity)
    if noise_type == "HETERO_TERRAIN":
        return hetero_terrain(dim, c, detail, roughness, lacunarity, offset)
    if noise_type == "HYBRID_MULTIFRACTAL":
        return hybrid_multi_fractal(dim, c, detail, roughness, lacunarity, offset, gain)
    if noise_type == "RIDGED_MULTIFRACTAL":
        return ridged_multi_fractal(dim, c, detail, roughness, lacunarity, offset, gain)
    raise NotImplementedError(f"ShaderNodeTexNoise noise_type {noise_type!r} not implemented")


# --------------------------------------------------------------------------- #
# Distortion: warp the coordinate by signed-Perlin offsets (Blender
# ``noise_texture_*``). Each output axis ``i`` is displaced by
# ``distortion * snoise(p + random_floatN_offset(i))``; the offsets decorrelate
# the per-axis warps. Seeds 0..N-1 are used for distortion, leaving the next two
# (``_COLOR_SEEDS``) for the G/B color channels.
# --------------------------------------------------------------------------- #
def _offset(c, off):
    return [ci + oi for ci, oi in zip(c, off)]


def _distort(dim, c, distortion):
    if dim == 1:
        x = c[0]
        return [x + distortion * perlin_signed(1, [x + random_float_offset(0.0)])]
    if dim == 2:
        dx = distortion * perlin_signed(2, _offset(c, random_float2_offset(0.0)))
        dy = distortion * perlin_signed(2, _offset(c, random_float2_offset(1.0)))
        return [c[0] + dx, c[1] + dy]
    if dim == 3:
        dx = distortion * perlin_signed(3, _offset(c, random_float3_offset(0.0)))
        dy = distortion * perlin_signed(3, _offset(c, random_float3_offset(1.0)))
        dz = distortion * perlin_signed(3, _offset(c, random_float3_offset(2.0)))
        return [c[0] + dx, c[1] + dy, c[2] + dz]
    # 4D
    dx = distortion * perlin_signed(4, _offset(c, random_float4_offset(0.0)))
    dy = distortion * perlin_signed(4, _offset(c, random_float4_offset(1.0)))
    dz = distortion * perlin_signed(4, _offset(c, random_float4_offset(2.0)))
    dw = distortion * perlin_signed(4, _offset(c, random_float4_offset(3.0)))
    return [c[0] + dx, c[1] + dy, c[2] + dz, c[3] + dw]


# Per-dimension color-channel offset seeds. Distortion consumes seeds
# ``0..dim-1`` (one per warped axis), so the two color channels (G, B) take the
# next two seeds. Verified against EEVEE for every dimension (max diff ~5e-4).
_COLOR_SEEDS = {1: (1.0, 2.0), 2: (2.0, 3.0), 3: (3.0, 4.0), 4: (4.0, 5.0)}
_RANDOM_OFFSET = {1: lambda s: [random_float_offset(s)],
                  2: random_float2_offset,
                  3: random_float3_offset,
                  4: random_float4_offset}


def noise_texture(noise_type, dim, c, detail, roughness, lacunarity,
                  offset, gain, distortion, normalize):
    """Full Blender ``noise_texture_Nd`` -> scalar fractal value (the Fac output)."""
    c = _distort(dim, c, distortion)
    return _fractal(noise_type, dim, c, detail, roughness, lacunarity,
                    offset, gain, normalize)


# --------------------------------------------------------------------------- #
# The node forward.
# --------------------------------------------------------------------------- #
_DIM = {"1D": 1, "2D": 2, "3D": 3, "4D": 4}


@register("ShaderNodeTexNoise")
def tex_noise(inputs, props, ctx):
    """Procedural Perlin noise. Returns ``{"Fac", "Color"}``.

    ``inputs`` provides scaled socket fields (scalar -> ``(..,1)``, vector ->
    ``(..,3)``). When ``Vector`` is unlinked it falls back to ``ctx.generated``.
    ``props`` carries ``noise_dimensions`` / ``noise_type`` / ``normalize``.
    """
    dim = _DIM[props.get("noise_dimensions", "3D")]
    noise_type = props.get("noise_type", "FBM")
    normalize = bool(props.get("normalize", True))

    vector = inputs.get("Vector")
    if vector is None:
        vector = ctx.generated if ctx is not None else torch.zeros(3)

    scale = _scalar(inputs.get("Scale"), 5.0, vector)
    # Blender clamps Detail to [0, 15] in every backend before the fractal loops
    # (e.g. node_noise_texture.osl: ``float detail = clamp(Detail, 0.0, 15.0);``),
    # exactly as Roughness gets its max(0) below. This also bounds the octave
    # loop when a link / the optimizer drives Detail far out of range.
    detail = _scalar(inputs.get("Detail"), 2.0, vector)[..., 0].clamp(0.0, 15.0)
    roughness = _scalar(inputs.get("Roughness"), 0.5, vector)[..., 0].clamp(min=0.0)
    lacunarity = _scalar(inputs.get("Lacunarity"), 2.0, vector)[..., 0]
    offset = _scalar(inputs.get("Offset"), 0.0, vector)[..., 0]
    gain = _scalar(inputs.get("Gain"), 1.0, vector)[..., 0]
    distortion = _scalar(inputs.get("Distortion"), 0.0, vector)[..., 0]
    w_in = _scalar(inputs.get("W"), 0.0, vector)[..., 0]

    p = vector * scale            # (...,3)
    sc = scale[..., 0]
    px, py, pz = p[..., 0], p[..., 1], p[..., 2]
    w = w_in * sc

    if dim == 1:
        base = [w]
    elif dim == 2:
        base = [px, py]
    elif dim == 3:
        base = [px, py, pz]
    else:  # 4D
        base = [px, py, pz, w]

    # Distort the coordinate once; Fac and the two color channels are the fractal
    # evaluated at the distorted point (and at the distorted point plus the two
    # decorrelating color offsets), matching Blender ``noise_texture_Nd``.
    pd = _distort(dim, base, distortion)
    frac = (detail, roughness, lacunarity, offset, gain, normalize)
    fac = _fractal(noise_type, dim, pd, *frac)

    seed_g, seed_b = _COLOR_SEEDS[dim]
    ofs_g = _RANDOM_OFFSET[dim](seed_g)
    ofs_b = _RANDOM_OFFSET[dim](seed_b)
    g = _fractal(noise_type, dim, _offset(pd, ofs_g), *frac)
    b = _fractal(noise_type, dim, _offset(pd, ofs_b), *frac)

    color = torch.stack([fac, g, b], dim=-1)   # (...,3)
    return {"Fac": fac.unsqueeze(-1), "Color": color}


# --------------------------------------------------------------------------- #
# Input coercion: optional socket tensor -> (...,1) float matching the coord
# field's dtype/device, then squeezed by the caller as needed.
# --------------------------------------------------------------------------- #
def _scalar(value, default, like: torch.Tensor) -> torch.Tensor:
    dtype, device = like.dtype, like.device
    if value is None:
        return torch.full((1,), float(default), dtype=dtype, device=device)
    if not torch.is_tensor(value):
        value = torch.as_tensor(value, dtype=dtype, device=device)
    value = value.to(dtype=dtype, device=device)
    if value.dim() == 0:
        value = value.reshape(1)
    if value.shape[-1] != 1:
        value = value.mean(dim=-1, keepdim=True)
    return value
