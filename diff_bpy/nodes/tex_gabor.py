# Adapted for PyTorch by the diff-bpy authors from Blender shader code and data.
# See THIRD_PARTY_NOTICES.md and LICENSES/ for upstream notices and terms.

"""Gabor texture node (``ShaderNodeTexGabor``).

Implements Blender 5.0's procedural Gabor-noise texture (EEVEE / Cycles), in
pure torch so the result stays differentiable in the continuous texture
coordinate and the continuous scalar parameters.

Reference: Blender ``source/blender/blenlib/intern/noise.cc`` (the
``compute_2d_gabor_*`` / ``compute_3d_gabor_*`` / ``gabor`` functions, exposed
through ``BLI_noise.hh`` and used by the multi-function CPU path), and the
matching ``gpu_shader_material_tex_gabor.glsl`` used by EEVEE. The C1-continuous
windowed-Gabor formulation (Hann-windowed Gaussian phasor) was added in Blender
4.3 and is the one shipped in 5.0.

Algorithm
---------
The coordinate (``inputs["Vector"]`` if linked, else ``ctx.generated``) is scaled
by ``Scale``. Gabor noise is the sum of randomly-placed, randomly-oriented Gabor
kernels over a lattice. For a query point we visit the 3x3 (2D) or 3x3x3 (3D)
neighbourhood of integer cells; each cell scatters ``IMPULSES_COUNT = 8`` kernels
whose centre, orientation and sign (Bernoulli +/-1 weight) are drawn from
Blender's float hash seeded by ``(cell.x, cell.y[, cell.z], i*3 + k)``.

Each kernel is a Hann-windowed Gaussian phasor::

    r2 = |position|^2
    window   = exp(-pi*r2) * (0.5 + 0.5*cos(pi*r2))      # 0 outside r2 >= 1
    angle    = 2*pi * dot(position, frequency * orientation_dir)
    phasor   = (cos(angle), sin(angle))                   # complex e^{i*angle}
    kernel   = window * phasor

The complex sum over all impulses is the Gabor phasor. Outputs (matching
Blender exactly):

* ``Value``     = (phasor.imag / norm) * 0.5 + 0.5
* ``Phase``     = (atan2(phasor.imag, phasor.real) + pi) / (2*pi)
* ``Intensity`` = |phasor| / norm

with ``norm = 6 * standard_deviation``. The standard deviation is
``sqrt(IMPULSES_COUNT * 0.5 * integral)`` where ``integral`` is ``0.25`` (2D) or
``1/(4*sqrt(2))`` (3D); these are the closed-form second-moment integrals of the
windowed kernel, so the normalisation is a constant (independent of frequency).

Orientation. ``isotropy = 1 - clamp(Anisotropy, 0, 1)``. In 2D the per-impulse
orientation is ``Orientation 2D + (h - 0.5)*pi * isotropy``. In 3D, when
``isotropy == 0`` (Anisotropy at its socket default 1.0) Blender uses the
normalised ``Orientation 3D`` vector verbatim (an early return, per shading
point); otherwise the vector is converted to (inclination, azimuth) -- with
GLSL's ``sign(0) == 0`` azimuth convention -- each perturbed by
``h*pi*isotropy``, then back to a unit direction.

Differentiability. ``Value`` / ``Phase`` / ``Intensity`` are differentiable
w.r.t. the Vector input and w.r.t. ``Scale``, ``Frequency``, ``Anisotropy``,
``Orientation 2D`` and ``Orientation 3D`` (every continuous op -- floor, the
hash, the per-impulse early-out mask -- is piecewise-constant in the integer
lattice, so autograd gives the correct analytic derivative away from cell
edges). The Hann window makes each kernel vanish smoothly at ``r2 = 1``, so the
``r2 >= 1`` early-out (a multiply by a 0/1 mask) introduces no discontinuity.
``gabor_type`` (2D / 3D) is a discrete prop.

Render-time divergence from EEVEE is expected: the GPU evaluates the same
algorithm in 32-bit float, so the float-bit hash and the long impulse sum
accumulate slightly different rounding than this float64-capable path. The
measured max diff is recorded in the test/doc.
"""

from __future__ import annotations

import math

import torch

from diff_bpy.nodes.registry import register

_UINT32 = 0xFFFFFFFF
_IMPULSES = 8
_PI = math.pi
_TWO_PI = 2.0 * math.pi
_INV_U32 = 1.0 / float(0xFFFFFFFF)


# --------------------------------------------------------------------------- #
# Integer hashing: Jenkins lookup3 (Blender ``BLI_hash`` / ``hash(uint...)``).
# int64 tensors with explicit 32-bit masking reproduce the uint32 wraparound
# (exact in float64). This is the same basis used by the Noise/Wave textures.
# --------------------------------------------------------------------------- #
def _rot(x: torch.Tensor, k: int) -> torch.Tensor:
    return ((x << k) | (x >> (32 - k))) & _UINT32


def _final(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor):
    c = (c ^ b) & _UINT32; c = (c - _rot(b, 14)) & _UINT32
    a = (a ^ c) & _UINT32; a = (a - _rot(c, 11)) & _UINT32
    b = (b ^ a) & _UINT32; b = (b - _rot(a, 25)) & _UINT32
    c = (c ^ b) & _UINT32; c = (c - _rot(b, 16)) & _UINT32
    a = (a ^ c) & _UINT32; a = (a - _rot(c, 4)) & _UINT32
    b = (b ^ a) & _UINT32; b = (b - _rot(a, 14)) & _UINT32
    c = (c ^ b) & _UINT32; c = (c - _rot(b, 24)) & _UINT32
    return c


def _hash_uint3(kx: torch.Tensor, ky: torch.Tensor, kz: torch.Tensor) -> torch.Tensor:
    """``hash(uint, uint, uint)`` from Blender ``noise.cc``. Inputs are int64."""
    init = (0xDEADBEEF + (3 << 2) + 13) & _UINT32
    a = torch.full_like(kx, init)
    b = torch.full_like(kx, init)
    c = torch.full_like(kx, init)
    c = (c + (kz & _UINT32)) & _UINT32
    b = (b + (ky & _UINT32)) & _UINT32
    a = (a + (kx & _UINT32)) & _UINT32
    return _final(a, b, c)


def _float_as_uint(x: torch.Tensor) -> torch.Tensor:
    """Reinterpret the float32 bit pattern as uint32 (Blender ``float_as_uint``).

    Blender hashes floats by their raw IEEE-754 bits. We force float32, view the
    bits as int32, then widen to int64 and mask -- exact, and detached from the
    autograd graph (hashing is a discrete lattice operation).
    """
    x32 = x.detach().to(torch.float32).contiguous()
    return x32.view(torch.int32).to(torch.int64) & _UINT32


def _uint_to_float01(k: torch.Tensor, dtype, device) -> torch.Tensor:
    """``uint_to_float_01``: uint32 -> float in [0, 1] (divide by 0xFFFFFFFF)."""
    return k.to(dtype=dtype, device=device) * _INV_U32


def _hash_f3_to_f(kx: torch.Tensor, ky: torch.Tensor, kz: torch.Tensor,
                  dtype, device) -> torch.Tensor:
    """Blender ``hash_float_to_float(float3)``: uint_to_float_01(hash(bits...))."""
    h = _hash_uint3(_float_as_uint(kx), _float_as_uint(ky), _float_as_uint(kz))
    return _uint_to_float01(h, dtype, device)


def _hash_f3_to_f2(kx, ky, kz, dtype, device):
    """Blender ``hash_float_to_float2(float3)`` = (h(x,y,z), h(z,x,y))."""
    a = _hash_f3_to_f(kx, ky, kz, dtype, device)
    b = _hash_f3_to_f(kz, kx, ky, dtype, device)
    return a, b


# --------------------------------------------------------------------------- #
# Orientation randomisation.
# --------------------------------------------------------------------------- #
def _orientation_2d(base, isotropy, cell_x, cell_y, i: int, dtype, device):
    """Per-impulse 2D orientation angle.

    ``base`` is the Orientation-2D field (broadcastable to the cell grid);
    ``isotropy = 1 - clamp(anisotropy)``. The random part is detached (it depends
    only on the discrete cell/impulse index), so the result stays differentiable
    in ``base`` and ``isotropy``.
    """
    seed_z = torch.full_like(cell_x, float(i * 3))
    h = _hash_f3_to_f(cell_x, cell_y, seed_z, dtype, device)
    random_orientation = (h - 0.5) * _PI
    return base + random_orientation * isotropy


def _orientation_3d(base_dir, isotropy, cell_x, cell_y, cell_z, i: int, dtype, device):
    """Per-impulse 3D orientation unit vector (spherical perturbation).

    ``base_dir`` is the normalised Orientation-3D field, shape ``(..., 3)``.
    Returns a ``(..., 3)`` unit direction per cell. Blender seeds the random
    angles from ``float4(cell.x, cell.y, cell.z, i*3)`` via
    ``hash_float_to_float2``. Differentiable in ``base_dir`` and ``isotropy``;
    the random angles are detached.

    Blender's ``compute_3d_orientation`` (EEVEE GLSL / noise.cc / SVM / OSL)
    early-returns ``orientation`` verbatim when ``isotropy == 0`` (Anisotropy
    at its socket default 1.0), *before* the spherical round-trip. The round
    trip is not the identity on the y == 0, x < 0 half-plane -- ``sign(0) == 0``
    collapses the azimuth to 0, flipping e.g. (-1,0,0) to (+1,0,0) -- so the
    early return is semantic, not just an optimisation. GLSL evaluates it per
    shading point, hence the per-element ``torch.where`` here. For
    ``isotropy != 0`` the ``torch.sign(oy)`` collapse *matches* GLSL/C++
    ``sign`` exactly and is kept.
    """
    ox, oy, oz = base_dir[..., 0], base_dir[..., 1], base_dir[..., 2]
    iso_zero = isotropy == 0.0

    # Double-where hygiene: where the early return is selected the round-trip
    # result is discarded, but ``acos`` at |x| == 1 has an infinite local slope
    # (0 * inf = NaN in backward), so feed it a safe interior value there.
    zero = torch.zeros((), dtype=oz.dtype, device=oz.device)
    inclination = torch.acos(torch.where(iso_zero, zero, oz.clamp(-1.0, 1.0)))
    # Floor *inside* the sqrt: sqrt(0) has a 0/0 = NaN backward even when the
    # early-return branch is selected. Same forward value as sqrt(..).clamp_min.
    xy_len = torch.sqrt((ox * ox + oy * oy).clamp_min(1e-24))
    cos_azimuth = (ox / xy_len).clamp(-1.0, 1.0)
    azimuth = torch.sign(oy) * torch.acos(torch.where(iso_zero, zero, cos_azimuth))

    seed_w = torch.full_like(cell_x, float(i * 3))
    ra, rb = _hash_f4_to_f2(cell_x, cell_y, cell_z, seed_w, dtype, device)
    inclination = inclination + (ra * _PI) * isotropy
    azimuth = azimuth + (rb * _PI) * isotropy

    si = torch.sin(inclination)
    dir_x = si * torch.cos(azimuth)
    dir_y = si * torch.sin(azimuth)
    dir_z = torch.cos(inclination)
    perturbed = torch.stack([dir_x, dir_y, dir_z], dim=-1)
    return torch.where(iso_zero.unsqueeze(-1), base_dir, perturbed)


# --------------------------------------------------------------------------- #
# Gabor kernels: Hann-windowed Gaussian phasor. Returns the complex phasor as
# (real, imag). ``frequency`` may be a (..,1)-broadcastable field.
# --------------------------------------------------------------------------- #
def _gabor_kernel_2d(pos, frequency, orientation):
    """2D kernel at ``pos`` (.., 2); ``orientation`` is an angle (..,) field."""
    r2 = (pos * pos).sum(dim=-1)
    window = torch.exp(-_PI * r2) * (0.5 + 0.5 * torch.cos(_PI * r2))
    fx = frequency * torch.cos(orientation)
    fy = frequency * torch.sin(orientation)
    angle = _TWO_PI * (pos[..., 0] * fx + pos[..., 1] * fy)
    return window * torch.cos(angle), window * torch.sin(angle)


def _gabor_kernel_3d(pos, frequency, orientation_dir):
    """3D kernel at ``pos`` (.., 3); ``orientation_dir`` is a unit (..,3) field."""
    r2 = (pos * pos).sum(dim=-1)
    window = torch.exp(-_PI * r2) * (0.5 + 0.5 * torch.cos(_PI * r2))
    fvec = frequency.unsqueeze(-1) * orientation_dir if frequency.dim() == pos.dim() - 1 \
        else frequency * orientation_dir
    angle = _TWO_PI * (pos * fvec).sum(dim=-1)
    return window * torch.cos(angle), window * torch.sin(angle)


# --------------------------------------------------------------------------- #
# Per-cell impulse sum.
# --------------------------------------------------------------------------- #
def _cell_2d(cell_pos, pos_in_cell, frequency, isotropy, base_orientation,
             dtype, device):
    cx, cy = cell_pos[..., 0], cell_pos[..., 1]
    sum_re = torch.zeros_like(cx)
    sum_im = torch.zeros_like(cx)
    for i in range(_IMPULSES):
        orientation = _orientation_2d(base_orientation, isotropy, cx, cy, i, dtype, device)
        z1 = torch.full_like(cx, float(i * 3 + 1))
        kx, ky = _hash_f3_to_f2(cx, cy, z1, dtype, device)
        kernel_center = torch.stack([kx, ky], dim=-1)
        p = pos_in_cell - kernel_center
        z2 = torch.full_like(cx, float(i * 3 + 2))
        hw = _hash_f3_to_f(cx, cy, z2, dtype, device)
        weight = torch.where(hw < 0.5, -torch.ones_like(hw), torch.ones_like(hw))
        # Hann window already zeroes the kernel at r2 >= 1; the explicit mask
        # matches Blender's early-out and keeps the (already ~0) tail exact.
        mask = ((p * p).sum(dim=-1) < 1.0).to(dtype)
        re, im = _gabor_kernel_2d(p, frequency, orientation)
        sum_re = sum_re + weight * mask * re
        sum_im = sum_im + weight * mask * im
    return sum_re, sum_im


def _cell_3d(cell_pos, pos_in_cell, frequency, isotropy, base_dir, dtype, device):
    cx, cy, cz = cell_pos[..., 0], cell_pos[..., 1], cell_pos[..., 2]
    sum_re = torch.zeros_like(cx)
    sum_im = torch.zeros_like(cx)
    for i in range(_IMPULSES):
        orientation_dir = _orientation_3d(base_dir, isotropy, cx, cy, cz, i, dtype, device)
        z1 = torch.full_like(cx, float(i * 3 + 1))
        kx, ky, kz = _hash_f4_to_f3(cx, cy, cz, z1, dtype, device)
        kernel_center = torch.stack([kx, ky, kz], dim=-1)
        p = pos_in_cell - kernel_center
        z2 = torch.full_like(cx, float(i * 3 + 2))
        hw = _hash_f4_to_f(cx, cy, cz, z2, dtype, device)
        weight = torch.where(hw < 0.5, -torch.ones_like(hw), torch.ones_like(hw))
        mask = ((p * p).sum(dim=-1) < 1.0).to(dtype)
        re, im = _gabor_kernel_3d(p, frequency, orientation_dir)
        sum_re = sum_re + weight * mask * re
        sum_im = sum_im + weight * mask * im
    return sum_re, sum_im


def _hash_f4_to_f2(kx, ky, kz, kw, dtype, device):
    """Blender ``hash_float_to_float2(float4)`` = (h(x,y,z,w), h(z,x,w,y))."""
    a = _hash_f4_to_f(kx, ky, kz, kw, dtype, device)
    b = _hash_f4_to_f(kz, kx, kw, ky, dtype, device)
    return a, b


def _hash_f4_to_f3(kx, ky, kz, kw, dtype, device):
    """``hash_vec4_to_vec3`` = (h(x,y,z,w), h(z,x,w,y), h(w,z,y,x)).

    NOTE: we follow the EEVEE *GLSL* permutation (``gpu_shader_common_hash``),
    NOT the CPU ``noise.cc`` one. The two diverge for the float4->float3 hash
    (CPU uses (xyzw, wxyz, zwxy)); since EEVEE is our render oracle, matching the
    GLSL order is what makes the 3D Gabor kernel centres line up.
    """
    a = _hash_f4_to_f(kx, ky, kz, kw, dtype, device)
    b = _hash_f4_to_f(kz, kx, kw, ky, dtype, device)
    c = _hash_f4_to_f(kw, kz, ky, kx, dtype, device)
    return a, b, c


def _hash_uint4(kx, ky, kz, kw):
    """``hash(uint,uint,uint,uint)`` from Blender ``noise.cc`` (lookup3)."""
    init = (0xDEADBEEF + (4 << 2) + 13) & _UINT32
    a = torch.full_like(kx, init)
    b = torch.full_like(kx, init)
    c = torch.full_like(kx, init)
    a = (a + (kx & _UINT32)) & _UINT32
    b = (b + (ky & _UINT32)) & _UINT32
    c = (c + (kz & _UINT32)) & _UINT32
    a, b, c = _mix(a, b, c)
    a = (a + (kw & _UINT32)) & _UINT32
    return _final(a, b, c)


def _mix(a, b, c):
    a = (a - c) & _UINT32; a = (a ^ _rot(c, 4)) & _UINT32; c = (c + b) & _UINT32
    b = (b - a) & _UINT32; b = (b ^ _rot(a, 6)) & _UINT32; a = (a + c) & _UINT32
    c = (c - b) & _UINT32; c = (c ^ _rot(b, 8)) & _UINT32; b = (b + a) & _UINT32
    a = (a - c) & _UINT32; a = (a ^ _rot(c, 16)) & _UINT32; c = (c + b) & _UINT32
    b = (b - a) & _UINT32; b = (b ^ _rot(a, 19)) & _UINT32; a = (a + c) & _UINT32
    c = (c - b) & _UINT32; c = (c ^ _rot(b, 4)) & _UINT32; b = (b + a) & _UINT32
    return a, b, c


def _hash_f4_to_f(kx, ky, kz, kw, dtype, device):
    h = _hash_uint4(_float_as_uint(kx), _float_as_uint(ky),
                    _float_as_uint(kz), _float_as_uint(kw))
    return _uint_to_float01(h, dtype, device)


# --------------------------------------------------------------------------- #
# Full Gabor noise over the 3x3 (or 3x3x3) neighbourhood.
# --------------------------------------------------------------------------- #
def _gabor_noise_2d(coords, frequency, isotropy, base_orientation, dtype, device):
    cell = torch.floor(coords)
    local = coords - cell
    re = torch.zeros(coords.shape[:-1], dtype=dtype, device=device)
    im = torch.zeros_like(re)
    for j in (-1, 0, 1):
        for i in (-1, 0, 1):
            offset = torch.tensor([float(i), float(j)], dtype=dtype, device=device)
            cell_pos = cell + offset
            pos_in_cell = local - offset
            cre, cim = _cell_2d(cell_pos, pos_in_cell, frequency, isotropy,
                                base_orientation, dtype, device)
            re = re + cre
            im = im + cim
    return re, im


def _gabor_noise_3d(coords, frequency, isotropy, base_dir, dtype, device):
    cell = torch.floor(coords)
    local = coords - cell
    re = torch.zeros(coords.shape[:-1], dtype=dtype, device=device)
    im = torch.zeros_like(re)
    for k in (-1, 0, 1):
        for j in (-1, 0, 1):
            for i in (-1, 0, 1):
                offset = torch.tensor([float(i), float(j), float(k)],
                                      dtype=dtype, device=device)
                cell_pos = cell + offset
                pos_in_cell = local - offset
                cre, cim = _cell_3d(cell_pos, pos_in_cell, frequency, isotropy,
                                    base_dir, dtype, device)
                re = re + cre
                im = im + cim
    return re, im


# Closed-form normalisation constants (independent of frequency in 5.0).
_STD_2D = math.sqrt(_IMPULSES * 0.5 * 0.25)
_STD_3D = math.sqrt(_IMPULSES * 0.5 * (1.0 / (4.0 * math.sqrt(2.0))))


def _outputs(re, im, std):
    norm = 6.0 * std
    value = (im / norm) * 0.5 + 0.5
    phase = (torch.atan2(im, re) + _PI) / _TWO_PI
    intensity = torch.sqrt(re * re + im * im) / norm
    return value, phase, intensity


# --------------------------------------------------------------------------- #
# Input coercion: optional socket tensor -> (..,1) scalar field matching the
# coord field's dtype / device.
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


@register("ShaderNodeTexGabor")
def tex_gabor(inputs, props, ctx):
    """Procedural Gabor noise. Returns ``{"Value", "Phase", "Intensity"}``.

    ``inputs`` provides socket fields (scalar -> ``(..,1)``, vector -> ``(..,3)``)
    already converted by the executor. When ``Vector`` is unlinked it falls back
    to ``ctx.generated``: the tracer leaves unconnected Tex* Vector sockets
    unbound, so unconnected arrives strictly as an *absent* input. A linked
    all-zero vector (e.g. a default CombineXYZ) is a legitimate coordinate and
    is evaluated at the origin, exactly as EEVEE does. ``props`` carries
    ``gabor_type`` ("2D" / "3D").
    """
    vector = inputs.get("Vector")
    if vector is None:
        vector = ctx.generated if ctx is not None else torch.zeros(3)

    dtype, device = vector.dtype, vector.device

    scale = _scalar(inputs.get("Scale"), 5.0, vector)            # (..,1)
    frequency = _scalar(inputs.get("Frequency"), 2.0, vector)[..., 0]
    anisotropy = _scalar(inputs.get("Anisotropy"), 1.0, vector)[..., 0]
    frequency = frequency.clamp_min(0.001)
    isotropy = 1.0 - anisotropy.clamp(0.0, 1.0)

    coords = vector * scale                                       # (..,3)
    gabor_type = props.get("gabor_type", "2D")

    if gabor_type == "2D":
        base_orientation = _scalar(inputs.get("Orientation 2D"), _PI / 4.0, vector)[..., 0]
        re, im = _gabor_noise_2d(coords[..., :2], frequency, isotropy,
                                 base_orientation, dtype, device)
        value, phase, intensity = _outputs(re, im, _STD_2D)
    else:  # 3D
        o3 = inputs.get("Orientation 3D")
        if o3 is None:
            o3 = torch.tensor([math.sqrt(2.0), math.sqrt(2.0), 0.0],
                              dtype=dtype, device=device)
        else:
            o3 = o3.to(dtype=dtype, device=device)
        base_dir = torch.nn.functional.normalize(o3, dim=-1, eps=1e-12)
        re, im = _gabor_noise_3d(coords, frequency, isotropy, base_dir, dtype, device)
        value, phase, intensity = _outputs(re, im, _STD_3D)

    return {
        "Value": value.unsqueeze(-1),
        "Phase": phase.unsqueeze(-1),
        "Intensity": intensity.unsqueeze(-1),
    }
