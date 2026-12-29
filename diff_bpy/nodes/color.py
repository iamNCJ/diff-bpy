"""Color nodes. Legacy MixRGB for now (a filter-type node)."""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register


def _div_fallback(a, b):
    """Blender's DIVIDE blend: ``a / b`` where ``b != 0``, else ``a`` unchanged.

    EEVEE 5.1.2's ``mix_div_fallback`` GLSL initialises ``outcol = col1`` and only
    overwrites channels whose divisor is non-zero; the oracle confirms *both*
    ShaderNodeMix (RGBA) and legacy ShaderNodeMixRGB render this fallback (a=0.6,
    b=0, fac=0.5 stays 0.6 — not ``lerp(a, 0, fac)``), matching Cycles
    ``svm_mix_div`` and CPU ``ramp_blend``. Returning ``a`` on zero-divisor
    channels reproduces it through the generic ``lerp(a, f(a, b), fac)`` since
    ``lerp(a, a, fac) == a``. The double-``where`` keeps the divisor branch
    NaN-free in backward; the zero gradient w.r.t. ``b`` at ``b == 0`` is the
    correct piecewise convention at the step discontinuity."""
    nz = b != 0
    return torch.where(nz, a / torch.where(nz, b, torch.ones_like(b)), a)


# Blend functions f(a, b) on color fields (..., 3). The node result is
# lerp(a, f(a, b), fac), matching Blender's MixRGB.
_BLEND = {
    "MIX": lambda a, b: b,
    "ADD": lambda a, b: a + b,
    "MULTIPLY": lambda a, b: a * b,
    "SUBTRACT": lambda a, b: a - b,
    "SCREEN": lambda a, b: 1.0 - (1.0 - a) * (1.0 - b),
    "DIFFERENCE": lambda a, b: (a - b).abs(),
    "DARKEN": lambda a, b: torch.minimum(a, b),
    "LIGHTEN": lambda a, b: torch.maximum(a, b),
    "DIVIDE": _div_fallback,
    # Per Blender's gpu_shader_material_mix_rgb.glsl. These weave nothing extra
    # into `fac`, so the generic lerp(a, f(a, b), fac) reproduces them exactly.
    "OVERLAY": lambda a, b: torch.where(
        a < 0.5, 2.0 * a * b, 1.0 - 2.0 * (1.0 - a) * (1.0 - b)),
    "SOFT_LIGHT": lambda a, b: (1.0 - a) * b * a + a * (1.0 - (1.0 - b) * (1.0 - a)),
    "LINEAR_LIGHT": lambda a, b: a + 2.0 * b - 1.0,
}


def blend_colors(blend, a, b, fac):
    """Blender's MixRGB / Mix-node colour blend, ``fac`` applied (per
    gpu_shader_material_mix_color.glsl / ramp_blend). Returns the blended (..,3).

    Most modes are ``lerp(a, f(a,b), fac)`` (the ``_BLEND`` table). BURN/DODGE and
    the saturation/value HSV mixes weave ``fac`` into the formula, so they are
    computed directly. ``fac`` is a (..,1) field broadcasting over (..,3). All
    branches are gradient-safe (``torch.where`` guards every division)."""
    # A field mixed with a constant (e.g. (H,W,3) vs (3,)) must share a shape so
    # the HSV-mode torch.cat works and where-masks broadcast cleanly.
    a, b = torch.broadcast_tensors(a, b)
    if blend in _BLEND:
        return torch.lerp(a, _BLEND[blend](a, b), fac)
    facm = 1.0 - fac
    if blend == "EXCLUSION":
        return torch.lerp(a, a + b - 2.0 * a * b, fac).clamp(min=0.0)
    if blend == "BURN":
        tmp = facm + fac * b
        safe = torch.where(tmp > 0, tmp, torch.ones_like(tmp))
        val = (1.0 - (1.0 - a) / safe).clamp(0.0, 1.0)
        return torch.where(tmp <= 0, torch.zeros_like(a), val)
    if blend == "DODGE":
        tmp = 1.0 - fac * b
        safe = torch.where(tmp > 0, tmp, torch.ones_like(tmp))
        val = (a / safe).clamp(max=1.0)
        return torch.where(a == 0, a, torch.where(tmp <= 0, torch.ones_like(a), val))
    if blend in ("HUE", "SATURATION", "COLOR", "VALUE"):
        from diff_bpy.nodes.separate_combine_color import hsv_to_rgb, rgb_to_hsv
        hsv, hsv2 = rgb_to_hsv(a), rgb_to_hsv(b)
        h, s, v = hsv[..., 0:1], hsv[..., 1:2], hsv[..., 2:3]
        h2, s2, v2 = hsv2[..., 0:1], hsv2[..., 1:2], hsv2[..., 2:3]
        if blend == "HUE":
            tmp = hsv_to_rgb(torch.cat([h2, s, v], dim=-1))
            return torch.where(s2 != 0, torch.lerp(a, tmp, fac), a)
        if blend == "COLOR":
            tmp = hsv_to_rgb(torch.cat([h2, s2, v], dim=-1))
            return torch.where(s2 != 0, torch.lerp(a, tmp, fac), a)
        if blend == "SATURATION":  # fac woven into S; only where A is chromatic
            tmp = hsv_to_rgb(torch.cat([h, facm * s + fac * s2, v], dim=-1))
            return torch.where(s != 0, tmp, a)
        # VALUE: fac woven into V
        return hsv_to_rgb(torch.cat([h, s, facm * v + fac * v2], dim=-1))
    raise NotImplementedError(f"blend_type {blend!r} not implemented")


@register("ShaderNodeMixRGB")
def mix_rgb(inputs, props, ctx):
    fac = inputs.get("Fac")
    a = inputs.get("Color1")
    b = inputs.get("Color2")
    if a is None:
        a = torch.zeros(3)
    if b is None:
        b = torch.zeros(3)
    if fac is None:
        fac = torch.full((1,), 0.5)

    # Blender's legacy MixRGB always clamps the factor to [0, 1] before blending
    # (every `mix_*` helper in gpu_shader_material_mix_rgb.glsl begins with
    # `fac = clamp(fac, 0, 1)`). This is independent of the `use_clamp` checkbox,
    # which clamps the *result* below. Without it a factor > 1 extrapolates the
    # blend and can drive colors negative (oracle-confirmed: Fac=2, 0.2 -> 0.6
    # renders 0.6, not lerp(0.2, 0.6, 2) = 1.0).
    fac = fac.clamp(0.0, 1.0)

    out = blend_colors(props.get("blend_type", "MIX"), a, b, fac)
    if props.get("use_clamp", False):
        out = out.clamp(0.0, 1.0)
    return {"Color": out}
