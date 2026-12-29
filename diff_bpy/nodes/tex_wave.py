# Adapted for PyTorch by the diff-bpy authors from Blender shader code and data.
# Cycles portions copyright 2011-2022 Blender Foundation (Apache-2.0).
# Noise portions copyright 2009-2010 Sony Pictures Imageworks Inc., et al.
# All Rights Reserved. (BSD-3-Clause)
# See THIRD_PARTY_NOTICES.md and LICENSES/ for upstream notices and terms.

"""Wave texture node (``ShaderNodeTexWave``).

Implements Blender 5.0 EEVEE/Cycles semantics for the Wave texture. The pattern
is mostly analytic (bands / rings with sin / saw / triangle profiles) and matches
EEVEE tightly when ``Distortion == 0``. When ``Distortion != 0`` the band/ring
phase is perturbed by Perlin fractal-Brownian-motion noise
(``noise_fbm(p * detail_scale, detail, detail_roughness, lacunarity=2, normalize=True)``);
the Perlin basis is reproduced from Cycles' ``noise.h`` / ``hash.h`` (32-bit
integer hash, fade/grad/trilinear interpolation) and is differentiable in ``p``.

Reference: ``intern/cycles/kernel/svm/wave.h`` (``svm_wave``),
``fractal_noise.h`` (``noise_fbm``), ``noise.h`` (``perlin_3d``/``snoise_3d``),
``util/hash.h`` (``hash_uint3``); and the matching GLSL
``gpu_shader_material_tex_wave.glsl`` used by EEVEE.

Value model: ``Vector`` is a ``(..., 3)`` field, scalar params are ``(..., 1)``.
The texture coordinate arrives via ``inputs["Vector"]`` when the socket is linked;
when absent it falls back to ``ctx.generated`` (Blender's implicit "Generated"
coordinate for an unconnected Vector input). Outputs: ``Color`` (``(..., 3)``,
the grayscale wave value broadcast to RGB) and ``Fac`` (``(..., 1)``, the same
scalar). Both equal Blender's single wave value.
"""

from __future__ import annotations

import math

import torch

from diff_bpy.nodes.registry import register

_HALF_PI = math.pi / 2.0
_TWO_PI = 2.0 * math.pi
_UINT32 = 0xFFFFFFFF


# --------------------------------------------------------------------------- #
# Perlin noise -- ported from Cycles intern/cycles/kernel/svm/noise.h and intern/cycles/util/hash.h.
# All hashing is unsigned 32-bit; we carry int64 tensors masked to 32 bits.
# --------------------------------------------------------------------------- #
def _rot(x: torch.Tensor, k: int) -> torch.Tensor:
    """32-bit left-rotate (``rot(x, k)`` from hash.h)."""
    return ((x << k) | (x >> (32 - k))) & _UINT32


def _final(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor):
    """The Jenkins ``final(a, b, c)`` mixing macro (32-bit, in place semantics)."""
    c = (c ^ b) & _UINT32; c = (c - _rot(b, 14)) & _UINT32
    a = (a ^ c) & _UINT32; a = (a - _rot(c, 11)) & _UINT32
    b = (b ^ a) & _UINT32; b = (b - _rot(a, 25)) & _UINT32
    c = (c ^ b) & _UINT32; c = (c - _rot(b, 16)) & _UINT32
    a = (a ^ c) & _UINT32; a = (a - _rot(c, 4)) & _UINT32
    b = (b ^ a) & _UINT32; b = (b - _rot(a, 14)) & _UINT32
    c = (c ^ b) & _UINT32; c = (c - _rot(b, 24)) & _UINT32
    return a, b, c


def _hash_uint3(kx: torch.Tensor, ky: torch.Tensor, kz: torch.Tensor) -> torch.Tensor:
    """``hash_uint3`` from hash.h. Inputs are int64 tensors (treated as uint32)."""
    init = (0xDEADBEEF + (3 << 2) + 13) & _UINT32
    a = torch.full_like(kx, init)
    b = torch.full_like(kx, init)
    c = torch.full_like(kx, init)
    c = (c + (kz & _UINT32)) & _UINT32
    b = (b + (ky & _UINT32)) & _UINT32
    a = (a + (kx & _UINT32)) & _UINT32
    _, _, c = _final(a, b, c)
    return c


def _fade(t: torch.Tensor) -> torch.Tensor:
    """Quintic fade ``t*t*t*(t*(t*6-15)+10)``."""
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _grad3(h: torch.Tensor, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Cycles ``grad3``: select two of (x,y,z) by the low hash bits and negate.

    ``h`` is the integer hash tensor (int64); x/y/z are the float offsets. The
    result is differentiable in x/y/z (the gradient selection is data-dependent
    but piecewise-constant in the integer lattice cell).
    """
    hl = h & 15
    # u = h < 8 ? x : y
    u = torch.where(hl < 8, x, y)
    # vt = (h==12 || h==14) ? x : z ;  v = h < 4 ? y : vt
    vt = torch.where((hl == 12) | (hl == 14), x, z)
    v = torch.where(hl < 4, y, vt)
    u = torch.where((hl & 1) != 0, -u, u)
    v = torch.where((hl & 2) != 0, -v, v)
    return u + v


def _tri_mix(v0, v1, v2, v3, v4, v5, v6, v7, x, y, z):
    """Trilinear interpolation matching Cycles ``tri_mix``."""
    x1 = 1.0 - x
    y1 = 1.0 - y
    z1 = 1.0 - z
    return (z1 * (y1 * (v0 * x1 + v1 * x) + y * (v2 * x1 + v3 * x))
            + z * (y1 * (v4 * x1 + v5 * x) + y * (v6 * x1 + v7 * x)))


def _perlin_3d(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """3D Perlin noise (Cycles ``perlin_3d``); differentiable in x/y/z."""
    fx_floor = torch.floor(x)
    fy_floor = torch.floor(y)
    fz_floor = torch.floor(z)
    X = fx_floor.to(torch.int64)
    Y = fy_floor.to(torch.int64)
    Z = fz_floor.to(torch.int64)
    fx = x - fx_floor
    fy = y - fy_floor
    fz = z - fz_floor

    u = _fade(fx)
    v = _fade(fy)
    w = _fade(fz)

    one = torch.ones_like(X)
    g000 = _grad3(_hash_uint3(X, Y, Z), fx, fy, fz)
    g100 = _grad3(_hash_uint3(X + one, Y, Z), fx - 1.0, fy, fz)
    g010 = _grad3(_hash_uint3(X, Y + one, Z), fx, fy - 1.0, fz)
    g110 = _grad3(_hash_uint3(X + one, Y + one, Z), fx - 1.0, fy - 1.0, fz)
    g001 = _grad3(_hash_uint3(X, Y, Z + one), fx, fy, fz - 1.0)
    g101 = _grad3(_hash_uint3(X + one, Y, Z + one), fx - 1.0, fy, fz - 1.0)
    g011 = _grad3(_hash_uint3(X, Y + one, Z + one), fx, fy - 1.0, fz - 1.0)
    g111 = _grad3(_hash_uint3(X + one, Y + one, Z + one), fx - 1.0, fy - 1.0, fz - 1.0)

    return _tri_mix(g000, g100, g010, g110, g001, g101, g011, g111, u, v, w)


def _snoise_3d(px, py, pz):
    """Signed, scaled Perlin noise (Cycles ``snoise_3d`` -> ``noise_scale3``).

    Blender repeats the lattice every 100000 units and offsets components at
    ``abs(p) >= 1e6`` by 0.5.  The latter avoids losing all fractional precision
    before the Perlin lookup at very large coordinates.
    """
    px = torch.fmod(px, 100000.0) + 0.5 * (px.abs() >= 1000000.0).to(px.dtype)
    py = torch.fmod(py, 100000.0) + 0.5 * (py.abs() >= 1000000.0).to(py.dtype)
    pz = torch.fmod(pz, 100000.0) + 0.5 * (pz.abs() >= 1000000.0).to(pz.dtype)
    return 0.9820 * _perlin_3d(px, py, pz)


def _spatial_param(x, ref: torch.Tensor) -> torch.Tensor:
    """Coerce a float / channel-last tensor param onto ``ref``'s dtype/device.

    Socket tensors arrive channel-last (``(..., 1)`` fields or ``(1,)``
    constants); the noise internals work on component fields of shape
    ``(...,)``, so the trailing channel dim is dropped. Python floats become
    0-d tensors. Autograd through tensor inputs is preserved.
    """
    if not torch.is_tensor(x):
        return torch.tensor(float(x), dtype=ref.dtype, device=ref.device)
    t = x.to(dtype=ref.dtype, device=ref.device)
    return t[..., 0] if t.dim() > 0 else t


def _noise_fbm(p: torch.Tensor, detail, roughness,
               lacunarity: float = 2.0, normalize: bool = True) -> torch.Tensor:
    """Fractal Brownian motion over Perlin noise (Cycles ``noise_fbm``, 3D).

    ``p`` is a ``(..., 3)`` field; ``detail``/``roughness`` may be python
    floats or channel-last tensors (``(1,)`` params or linked ``(..., 1)``
    fields) and both stay in the autograd graph: ``roughness`` through the
    per-octave amplitudes (``amp *= roughness``), ``detail`` through the
    fractional-remainder blend (``rmd = detail - floor(detail)``). Returns a
    ``(..., 1)`` field, differentiable in ``p`` (hence in the texture
    coordinate / Scale) as well.

    Octave semantics match EEVEE/Cycles exactly (verified against EEVEE 5.1
    renders): the loop runs ``i = 0 .. float_to_int(detail)`` where
    ``float_to_int`` truncates toward zero, with **no** [0, 15] clamp (a linked
    Detail of 25 measurably differs from 15 in EEVEE, and -0.5 renders
    bit-identical to +0.5). A spatially-varying Detail therefore uses per-pixel
    masked octave accumulation; the loop bound is the field's max octave count.
    For ``detail <= -1`` no octave runs and Blender's ``0.5*0/0 + 0.5`` is NaN
    (EEVEE sanitizes the pixel to black); we guard that divide with a safe
    divisor so the forward stays finite and gradients stay clean (hygiene, not
    a surrogate).
    """
    px, py, pz = p[..., 0], p[..., 1], p[..., 2]
    det = _spatial_param(detail, p)
    rough = _spatial_param(roughness, p)

    # Octave *structure* (loop bound, per-pixel masks) is integer-valued and
    # detached; the octave *values* keep detail/roughness differentiable.
    n_oct = det.detach().trunc()  # float_to_int truncates toward zero
    max_oct = int(n_oct.max().item())

    zero = torch.zeros((), dtype=p.dtype, device=p.device)
    sum_ = zero
    maxamp = zero
    amp = torch.ones_like(rough)  # per-pixel roughness^i, frozen once i > n_oct
    fscale = 1.0
    for i in range(max_oct + 1):
        t = _snoise_3d(fscale * px, fscale * py, fscale * pz)
        active = n_oct >= i
        sum_ = sum_ + torch.where(active, t * amp, zero)
        maxamp = maxamp + torch.where(active, amp, zero)
        amp = torch.where(active, amp * rough, amp)
        fscale *= lacunarity

    # Fractional-remainder octave: per pixel it sits at lacunarity^(n_oct + 1)
    # with amplitude roughness^(n_oct + 1) (the loop-final fscale/amp).
    fscale_rmd = torch.pow(
        torch.tensor(float(lacunarity), dtype=p.dtype, device=p.device),
        n_oct + 1.0,
    )
    t = _snoise_3d(fscale_rmd * px, fscale_rmd * py, fscale_rmd * pz)
    sum2 = sum_ + t * amp

    rmd = det - torch.floor(det)
    if normalize:
        safe_max = torch.where(maxamp == 0.0, torch.ones_like(maxamp), maxamp)
        total = maxamp + amp
        safe_total = torch.where(total == 0.0, torch.ones_like(total), total)
        a = 0.5 * sum_ / safe_max + 0.5
        b = 0.5 * sum2 / safe_total + 0.5
    else:
        a = sum_
        b = sum2
    out = torch.where(rmd != 0.0, a + rmd * (b - a), a)

    return out.unsqueeze(-1)


# --------------------------------------------------------------------------- #
# Wave value -- ported from svm_wave (intern/cycles/kernel/svm/wave.h).
# --------------------------------------------------------------------------- #
def _wave(p: torch.Tensor, distortion, detail, dscale, droughness, phase,
          wave_type: str, bands_dir: str, rings_dir: str, profile: str) -> torch.Tensor:
    """Single Wave value in ``[0, 1]``; ``p`` is the (already scaled) coordinate.

    All tensor args broadcast over the spatial dims. ``distortion``/``detail``/
    ``dscale``/``droughness`` may be ``(..., 1)`` fields (linked inputs) or
    ``(1,)`` params; ``detail`` and ``droughness`` stay tensors end-to-end so
    they keep their autograd graph and support spatially-varying values
    (per-pixel masked octave accumulation in :func:`_noise_fbm`).
    """
    # Cycles nudges p off the integer lattice for stable bands/rings.
    p = (p + 0.000001) * 0.999999
    x = p[..., 0:1]
    y = p[..., 1:2]
    z = p[..., 2:3]

    if wave_type == "BANDS":
        if bands_dir == "X":
            n = x * 20.0
        elif bands_dir == "Y":
            n = y * 20.0
        elif bands_dir == "Z":
            n = z * 20.0
        else:  # DIAGONAL
            n = (x + y + z) * 10.0
    else:  # RINGS
        if rings_dir == "X":
            rp = torch.cat([torch.zeros_like(x), y, z], dim=-1)
        elif rings_dir == "Y":
            rp = torch.cat([x, torch.zeros_like(y), z], dim=-1)
        elif rings_dir == "Z":
            rp = torch.cat([x, y, torch.zeros_like(z)], dim=-1)
        else:  # SPHERICAL
            rp = torch.cat([x, y, z], dim=-1)
        n = torch.linalg.vector_norm(rp, dim=-1, keepdim=True) * 20.0

    n = n + phase

    # Distortion: skip the noise only for a static zero (matches Cycles'
    # `distortion != 0` branch; a zero *tensor* still evaluates `n + 0`).
    # Detail / Detail Roughness pass through as tensors: both are
    # schema-differentiable and may be linked, spatially-varying fields.
    distortion_is_zero = (not torch.is_tensor(distortion)) and distortion == 0.0
    if not distortion_is_zero:
        fbm = _noise_fbm(p * dscale, detail, droughness, lacunarity=2.0, normalize=True)
        n = n + distortion * (fbm * 2.0 - 1.0)

    if profile == "SIN":
        value = 0.5 + 0.5 * torch.sin(n - _HALF_PI)
    elif profile == "SAW":
        nn = n / _TWO_PI
        value = nn - torch.floor(nn)
    else:  # TRI
        nn = n / _TWO_PI
        value = torch.abs(nn - torch.floor(nn + 0.5)) * 2.0

    # With non-zero distortion and Detail <= -1 Blender's fBM loop executes no
    # octaves, divides 0/0 during normalization, and EEVEE sanitizes the NaN
    # output to black.  Keep our fBM arithmetic finite for autograd hygiene, but
    # reproduce the observable per-pixel result here.  A zero Distortion takes
    # Blender's branch around fBM, so negative Detail must remain irrelevant.
    invalid_fbm = ((_spatial_param(detail, p) <= -1.0) &
                   (_spatial_param(distortion, p) != 0.0))
    return torch.where(invalid_fbm.unsqueeze(-1), torch.zeros_like(value), value)


@register("ShaderNodeTexWave")
def tex_wave(inputs, props, ctx):
    """Forward for the Wave texture; see module docstring for the formula."""
    vector = inputs.get("Vector")
    if vector is None:
        vector = ctx.generated  # unconnected Vector -> Generated coordinate

    def _get(name, default):
        v = inputs.get(name)
        return default if v is None else v

    scale = _get("Scale", torch.tensor([5.0]))
    distortion = _get("Distortion", torch.tensor([0.0]))
    detail = _get("Detail", torch.tensor([2.0]))
    dscale = _get("Detail Scale", torch.tensor([1.0]))
    droughness = _get("Detail Roughness", torch.tensor([0.5]))
    phase = _get("Phase Offset", torch.tensor([0.0]))

    p = vector * scale  # scale broadcasts (..,1) over (..,3)

    wave_type = props.get("wave_type", "BANDS")
    bands_dir = props.get("bands_direction", "X")
    rings_dir = props.get("rings_direction", "X")
    profile = props.get("wave_profile", "SIN")

    value = _wave(p, distortion, detail, dscale, droughness, phase,
                  wave_type, bands_dir, rings_dir, profile)  # (.., 1)

    color = value.expand(*value.shape[:-1], 3)
    return {"Color": color, "Fac": value}
