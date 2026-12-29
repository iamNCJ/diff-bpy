# Adapted for PyTorch by the diff-bpy authors from Blender shader code and data.
# Cycles portions copyright 2011-2022 Blender Foundation (Apache-2.0).
# See THIRD_PARTY_NOTICES.md and LICENSES/ for upstream notices and terms.

"""Brick texture node (``ShaderNodeTexBrick``).

Faithful re-implementation of Blender 5.0 EEVEE's analytic brick pattern
(``gpu_shader_material_tex_brick.glsl``). A brick lattice is laid out in the
XY-plane of the texture coordinate; each brick gets a deterministic "tint"
from an integer hash, and the gaps between bricks are filled with a mortar
color whose coverage is anti-aliased by ``smoothstep``.

Coordinate input
----------------
The texture coordinate arrives via ``inputs["Vector"]`` (a ``(..., 3)`` field)
when the Vector socket is linked; otherwise it falls back to ``ctx.generated``
(EEVEE's default source for an unconnected texture-coordinate socket).

Outputs
-------
* ``Color`` -- ``(..., 3)`` field: brick colors mixed by tint, then composited
  with the mortar color by mortar coverage ``f``.
* ``Fac``   -- ``(..., 1)`` field: the mortar coverage ``f`` in ``[0, 1]``.

Differentiability
-----------------
The pattern is piecewise w.r.t. the coordinate (``floor`` boundaries are
non-differentiable, hash tint is integer-valued per brick), exactly like
Blender. Where the result is smooth -- the mortar ``smoothstep`` ramp, and the
linear color mixes -- gradients flow to the differentiable inputs (the two
brick colors, the mortar color, ``Bias``, the mortar/geometry sizes and
``Scale``). We use plain ``torch`` ops with no smoothing surrogates; ``floor``
and the integer hash carry zero gradient just as in EEVEE.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register

_U32 = 0xFFFFFFFF


def _integer_noise(n: torch.Tensor) -> torch.Tensor:
    """Blender ``integer_noise(int n)``, returns ``[0, 1)``.

    Reproduces ``gpu_shader_common_hash.glsl`` exactly by emulating 32-bit
    unsigned wrap-around arithmetic on an int64 tensor (every product is masked
    back to 32 bits). ``n`` holds int32-valued integers (possibly negative); its
    low 32 bits are reinterpreted as ``uint``.

    The final division is evaluated in float64 where the device supports it
    (CPU / CUDA), so float64 pipelines see the exact value ``nn / 2**31``. MPS
    has no float64; there we fall back to float32, which is *still* the
    correctly rounded float32 of the exact result: ``nn`` is a 31-bit integer
    and the divisor is a power of two, so the single rounding in
    ``nn.to(float32)`` commutes with the exact scaling -- bit-identical to
    computing in float64 and casting down to the (necessarily float32 on MPS)
    consumer dtype. Verified exhaustively over all 2**31 hash values.
    """
    nn = n.to(torch.int64) & _U32                      # reinterpret int32 bits as uint32
    nn = (nn + 1013) & 0x7FFFFFFF
    nn = (nn >> 13) ^ nn
    inner = (nn * nn) & _U32
    inner = (inner * 60493) & _U32
    inner = (inner + 19990303) & _U32
    nn = (nn * inner) & _U32
    nn = (nn + 1376312589) & 0x7FFFFFFF
    dtype = torch.float32 if nn.device.type == "mps" else torch.float64
    return 0.5 * (nn.to(dtype) / 1073741824.0)


def _i32(x: torch.Tensor) -> torch.Tensor:
    """Wrap an int64 tensor into the signed int32 range (2's-complement)."""
    x = x & _U32
    return torch.where(x >= 0x80000000, x - (1 << 32), x)


def _smoothstep(edge0: float, edge1, x: torch.Tensor) -> torch.Tensor:
    """GLSL ``smoothstep`` with ``edge0`` < ``edge1`` (``edge1`` may be a field)."""
    t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _calc_brick(p, mortar_size, mortar_smooth, bias, brick_width, row_height,
                offset_amount, offset_frequency, squash_amount, squash_frequency):
    """Port of ``calc_brick_texture`` -> ``(tint, f)`` as ``(..., 1)`` fields.

    ``p`` is the already-scaled coordinate ``(..., 3)``. Scalar parameters are
    ``(..., 1)`` fields (broadcastable). ``offset_frequency`` /
    ``squash_frequency`` are python ints (baked node props).
    """
    px = p[..., 0:1]
    py = p[..., 1:2]

    # rownum = int(floor(p.y / row_height)); brick width is squashed per row.
    rownum_f = torch.floor(py / row_height)
    bw = brick_width
    offset = torch.zeros_like(px)
    if offset_frequency != 0 and squash_frequency != 0:
        rownum_i = _i32(rownum_f.to(torch.int64))
        # C/GLSL "%": truncated remainder (sign follows the dividend). torch's
        # `remainder` floors, so subtract the modulus back on negative rows.
        sq_rem = torch.remainder(rownum_i, squash_frequency)
        sq_rem = torch.where((rownum_i < 0) & (sq_rem != 0), sq_rem - squash_frequency, sq_rem)
        off_rem = torch.remainder(rownum_i, offset_frequency)
        off_rem = torch.where((rownum_i < 0) & (off_rem != 0), off_rem - offset_frequency, off_rem)

        bw = torch.where(sq_rem != 0, brick_width, brick_width * squash_amount)
        offset = torch.where(off_rem != 0, torch.zeros_like(bw), bw * offset_amount)

    # bricknum = int(floor((p.x + offset) / brick_width_squashed))
    px_off = px + offset
    bricknum_f = torch.floor(px_off / bw)

    x = px_off - bw * bricknum_f
    y = py - row_height * rownum_f

    # tint = clamp(integer_noise((rownum << 16) + (bricknum & 0xFFFF)) + bias, 0, 1)
    rownum_i = _i32(rownum_f.to(torch.int64))
    bricknum_i = _i32(bricknum_f.to(torch.int64))
    n = _i32((rownum_i << 16) + (bricknum_i & 0xFFFF))
    tint = (_integer_noise(n).to(bias.dtype) + bias).clamp(0.0, 1.0)

    # min_dist to the nearest brick edge.
    min_dist = torch.minimum(torch.minimum(x, y), torch.minimum(bw - x, row_height - y))

    # Mortar coverage f: 0 outside the mortar band, smoothstep ramp inside.
    inside = min_dist < mortar_size
    # mortar_size may be 0 (valid; hard_min 0, disables mortar). `inside` is
    # then all-False (min_dist >= 0) so the forward is right either way, but
    # the discarded ramp branch must not divide by 0: 0 * inf = NaN in the
    # `where` backward would poison the grads of mortar_size, brick_width and
    # row_height. Double-where safe-divisor pattern (same as ms_safe below).
    msize_safe = torch.where(mortar_size > 0, mortar_size, torch.ones_like(mortar_size))
    ramp = 1.0 - min_dist / msize_safe
    # mortar_smooth may be 0 -> hard edge (f = 1 inside). Guard the divide.
    ms_safe = torch.where(mortar_smooth > 0, mortar_smooth, torch.ones_like(mortar_smooth))
    smooth_f = _smoothstep(0.0, ms_safe, ramp)
    f_inside = torch.where(mortar_smooth == 0, torch.ones_like(smooth_f), smooth_f)
    f = torch.where(inside, f_inside, torch.zeros_like(f_inside))
    return tint, f


@register("ShaderNodeTexBrick")
def tex_brick(inputs, props, ctx):
    """Analytic brick pattern; see module docstring for the EEVEE port."""
    co = inputs.get("Vector")
    if co is None:
        co = ctx.generated

    def scalar(name, default):
        v = inputs.get(name)
        if v is None:
            v = torch.tensor([default], dtype=co.dtype)
        return v

    color1 = inputs.get("Color1")
    color2 = inputs.get("Color2")
    mortar_col = inputs.get("Mortar")
    if color1 is None:
        color1 = torch.tensor([0.8, 0.8, 0.8], dtype=co.dtype)
    if color2 is None:
        color2 = torch.tensor([0.2, 0.2, 0.2], dtype=co.dtype)
    if mortar_col is None:
        mortar_col = torch.zeros(3, dtype=co.dtype)

    scale = scalar("Scale", 5.0)
    mortar_size = scalar("Mortar Size", 0.02)
    mortar_smooth = scalar("Mortar Smooth", 0.1)
    bias = scalar("Bias", 0.0)
    brick_width = scalar("Brick Width", 0.5)
    row_height = scalar("Row Height", 0.25)

    offset_amount = float(props.get("offset", 0.5))
    offset_frequency = int(props.get("offset_frequency", 2))
    squash_amount = float(props.get("squash", 1.0))
    squash_frequency = int(props.get("squash_frequency", 2))

    p = co * scale
    tint, f = _calc_brick(
        p, mortar_size, mortar_smooth, bias, brick_width, row_height,
        offset_amount, offset_frequency, squash_amount, squash_frequency,
    )

    # Color: mix the two brick colors by tint, then composite mortar by f.
    #   if f != 1: color1 = (1 - tint) * color1 + tint * color2
    #   color = mix(color1, mortar, f)
    mixed = (1.0 - tint) * color1 + tint * color2
    # Blender only applies the tint mix when f != 1; where f == 1 the mortar
    # color fully covers it anyway, so torch.lerp(mixed, mortar, f) is identical.
    color = torch.lerp(mixed, mortar_col, f)
    return {"Color": color, "Fac": f}
