"""Hue/Saturation/Value node (``ShaderNodeHueSaturation``).

Blender's legacy Hue Saturation Value node shifts the hue, scales the
saturation and value of the input color in HSV space, then blends the result
back toward the original color by ``Fac`` (matching EEVEE's
``gpu_shader_material_hue_sat_val.glsl`` as extracted from bpy 5.1.2):

    hsv = rgb_to_hsv(Color)
    hsv.h = fract(hsv.h + Hue + 0.5)
    hsv.s = clamp(hsv.s * Saturation, 0, 1)
    hsv.v = hsv.v * Value
    out = mix(Color, hsv_to_rgb(hsv), Fac)

Note there is **no clamp on the output**: EEVEE passes negative colors (and
negative results from a negative linked ``Value``) straight through the mix.
(Cycles clamps after the mix; EEVEE — the alignment target — does not clamp at
all, so neither do we.)

The RGB<->HSV helpers are implemented here with plain, branch-free torch ops
(``torch.where`` selects the HSV sector) so the whole transform stays inside the
autograd graph. There are no smooth surrogates: the only non-smooth pieces are
the inherent ``floor``/``max``/``min`` kinks of the HSV mapping itself.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register


def _fract(x: torch.Tensor) -> torch.Tensor:
    """GLSL ``fract``: ``x - floor(x)``, always in ``[0, 1)`` (unlike torch.frac)."""
    return x - torch.floor(x)


def rgb_to_hsv(rgb: torch.Tensor) -> torch.Tensor:
    """Convert an RGB color field ``(..., 3)`` to HSV ``(..., 3)``.

    Matches Blender's ``rgb_to_hsv``: hue in ``[0, 1)``, saturation/value in
    ``[0, 1]`` for inputs in ``[0, 1]`` (value may exceed 1 for HDR inputs;
    saturation may be negative or exceed 1 for out-of-gamut inputs, exactly as
    in EEVEE's GLSL — ``s = delta / cmax`` with no clamp). Differentiable;
    ``h = 0`` exactly when GLSL's ``s == 0`` (i.e. ``delta == 0`` or
    ``cmax == 0``) and a safe denominator keeps gradients finite on the masked
    branch.
    """
    r = rgb[..., 0:1]
    g = rgb[..., 1:2]
    b = rgb[..., 2:3]

    cmax = torch.maximum(torch.maximum(r, g), b)
    cmin = torch.minimum(torch.minimum(r, g), b)
    delta = cmax - cmin

    # Value and saturation (guard the cmax == 0 division).
    v = cmax
    safe_cmax = torch.where(cmax != 0, cmax, torch.ones_like(cmax))
    s = torch.where(cmax != 0, delta / safe_cmax, torch.zeros_like(cmax))

    # Hue: per-channel offsets toward the dominant channel (Blender layout).
    safe_delta = torch.where(delta != 0, delta, torch.ones_like(delta))
    rc = (cmax - r) / safe_delta
    gc = (cmax - g) / safe_delta
    bc = (cmax - b) / safe_delta

    h_when_r = bc - gc            # red is max
    h_when_g = 2.0 + rc - bc      # green is max
    h_when_b = 4.0 + gc - rc      # blue is max
    h = torch.where(r >= cmax, h_when_r, torch.where(g >= cmax, h_when_g, h_when_b))
    h = h / 6.0
    h = torch.where(h < 0.0, h + 1.0, h)
    # GLSL sets h = 0 whenever s == 0, i.e. delta == 0 (achromatic) *or*
    # cmax == 0 (which includes all-non-positive colors with delta != 0).
    h = torch.where((delta != 0) & (cmax != 0), h, torch.zeros_like(h))

    return torch.cat([h, s, v], dim=-1)


def hsv_to_rgb(hsv: torch.Tensor) -> torch.Tensor:
    """Convert an HSV color field ``(..., 3)`` to RGB ``(..., 3)``.

    Matches Blender's ``hsv_to_rgb``. The six hue sectors are selected with
    ``torch.where`` on the (piecewise-constant) sector index, so the op is
    differentiable w.r.t. ``h``, ``s`` and ``v`` away from sector boundaries.
    """
    h = hsv[..., 0:1]
    s = hsv[..., 1:2]
    v = hsv[..., 2:3]

    h6 = h * 6.0
    i = torch.floor(h6)
    f = h6 - i

    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))

    sector = torch.fmod(i, 6.0)
    sector = torch.where(sector < 0.0, sector + 6.0, sector)

    def rgb(rr, gg, bb):
        return torch.cat([rr, gg, bb], dim=-1)

    # Default (sector 0 or any unmatched index) is (v, t, p).
    out = rgb(v, t, p)
    out = torch.where(sector == 1.0, rgb(q, v, p), out)
    out = torch.where(sector == 2.0, rgb(p, v, t), out)
    out = torch.where(sector == 3.0, rgb(p, q, v), out)
    out = torch.where(sector == 4.0, rgb(t, p, v), out)
    out = torch.where(sector == 5.0, rgb(v, p, q), out)

    # s == 0 is achromatic gray (v, v, v); avoids any hue ambiguity.
    out = torch.where(s != 0.0, out, rgb(v, v, v))
    return out


@register("ShaderNodeHueSaturation")
def hue_saturation(inputs, props, ctx):
    """Forward for ``ShaderNodeHueSaturation`` (HSV shift + blend by Fac)."""
    # Normalize socket dims (Blender's implicit conversions), shape-only so the
    # autograd dtype (float64 gradcheck) is preserved: Color -> (...,3); a
    # colour/vector wired into a scalar socket -> its average (...,1).
    def _scalar(t, default):
        if t is None:
            return torch.full((1,), default)
        return t.mean(-1, keepdim=True) if t.shape[-1] != 1 else t

    color = inputs.get("Color")
    color = color if color is not None else torch.full((3,), 0.8)
    if color.shape[-1] == 1:
        color = color.expand(*color.shape[:-1], 3)
    hue = _scalar(inputs.get("Hue"), 0.5)
    sat = _scalar(inputs.get("Saturation"), 1.0)
    val = _scalar(inputs.get("Value"), 1.0)
    fac = _scalar(inputs.get("Fac"), 1.0)

    hsv = rgb_to_hsv(color)
    h = _fract(hsv[..., 0:1] + hue + 0.5)
    s = torch.clamp(hsv[..., 1:2] * sat, 0.0, 1.0)
    v = hsv[..., 2:3] * val
    # h/s/v may differ in leading dims (some sockets spatial, some flat); unify.
    h, s, v = torch.broadcast_tensors(h, s, v)

    # No clamp: EEVEE mixes the raw hsv_to_rgb result with the input color, so
    # negative colors / negative Value pass straight through.
    result = hsv_to_rgb(torch.cat([h, s, v], dim=-1))

    out = torch.lerp(color, result, fac)  # fac (.., 1) broadcasts over (.., 3)
    return {"Color": out}
