"""Separate Color / Combine Color shader nodes.

Implements ``ShaderNodeSeparateColor`` and ``ShaderNodeCombineColor`` for the
three color models Blender supports: ``RGB``, ``HSV`` and ``HSL``.

In Blender the three scalar sockets keep the *stable* identifiers ``Red``,
``Green`` and ``Blue`` regardless of the selected ``mode`` -- only the UI label
changes (e.g. to ``H``/``S``/``V``). We therefore key on those identifiers and
interpret their meaning according to ``mode``.

The color-space conversions reproduce Blender's ``intern/math_color.c``
(``rgb_to_hsv`` / ``hsv_to_rgb`` / ``rgb_to_hsl`` / ``hsl_to_rgb``) using plain
torch ops so gradients flow on the differentiable path. The hue branches are
selected with ``torch.where`` on which channel is the maximum: this is
piecewise-smooth, so the autograd graph stays intact and gradients are
well-defined away from exact channel ties.
"""
from __future__ import annotations

import torch

from .registry import register


# --- channel helpers -------------------------------------------------------
# Values follow the diff-bpy convention: scalars are (...,1), colors (...,3).
def _split3(color: torch.Tensor):
    """Split a (...,3) color into three (...,1) scalar channels."""
    r = color[..., 0:1]
    g = color[..., 1:2]
    b = color[..., 2:3]
    return r, g, b


def _stack3(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Concatenate three (...,1) scalars into a (...,3) color.

    Channels may carry mismatched batch dims -- e.g. a constant scalar ``(1,)``
    combined with a spatially-varying ``(H,W,1)`` channel -- so broadcast the
    batch dims to a common shape before concatenating on the channel axis.
    """
    x, y, z = torch.broadcast_tensors(x, y, z)
    return torch.cat((x, y, z), dim=-1)


def _safe_div(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    """Divide, returning 0 where the denominator is 0 (graph-safe)."""
    safe_den = torch.where(den == 0, torch.ones_like(den), den)
    return torch.where(den == 0, torch.zeros_like(num), num / safe_den)


# --- RGB <-> HSV (Blender math_color.c) ------------------------------------
def rgb_to_hsv(color: torch.Tensor) -> torch.Tensor:
    """Convert an RGB color (...,3) to HSV (...,3), matching Blender.

    All components are in [0,1] for in-gamut inputs. Differentiable.
    """
    r, g, b = _split3(color)
    cmax = torch.maximum(torch.maximum(r, g), b)
    cmin = torch.minimum(torch.minimum(r, g), b)
    delta = cmax - cmin

    v = cmax
    s = _safe_div(delta, cmax)  # 0 when cmax == 0

    # Per-channel distances from the max (Blender's bc/gc/rc terms).
    rc = _safe_div(cmax - r, delta)
    gc = _safe_div(cmax - g, delta)
    bc = _safe_div(cmax - b, delta)

    h_r = bc - gc
    h_g = 2.0 + rc - bc
    h_b = 4.0 + gc - rc
    # Select the branch by which channel equals cmax (r has priority, then g).
    h = torch.where(r >= cmax, h_r, torch.where(g >= cmax, h_g, h_b))
    h = h / 6.0
    h = torch.where(h < 0.0, h + 1.0, h)
    # When there is no chroma, hue is undefined -> Blender reports 0.
    h = torch.where(delta == 0, torch.zeros_like(h), h)
    return _stack3(h, s, v)


def hsv_to_rgb(color: torch.Tensor) -> torch.Tensor:
    """Convert an HSV color (...,3) to RGB (...,3), matching Blender.

    Differentiable (piecewise-linear in h, linear in s and v).
    """
    h, s, v = _split3(color)
    h6 = h * 6.0
    nr = torch.clamp(torch.abs(h6 - 3.0) - 1.0, 0.0, 1.0)
    ng = torch.clamp(2.0 - torch.abs(h6 - 2.0), 0.0, 1.0)
    nb = torch.clamp(2.0 - torch.abs(h6 - 4.0), 0.0, 1.0)
    r = ((nr - 1.0) * s + 1.0) * v
    g = ((ng - 1.0) * s + 1.0) * v
    b = ((nb - 1.0) * s + 1.0) * v
    return _stack3(r, g, b)


# --- RGB <-> HSL (Blender math_color.c) ------------------------------------
def rgb_to_hsl(color: torch.Tensor) -> torch.Tensor:
    """Convert an RGB color (...,3) to HSL (...,3), matching Blender.

    Differentiable away from exact channel ties. Blender clamps lightness to
    ``l = min(1, (cmax + cmin) / 2)`` (BLI ``math_color.c`` and EEVEE's
    ``gpu_shader_common_color_utils.glsl``), so HDR inputs saturate at L = 1
    while H and S keep the unclamped ``cmax``/``cmin`` formulas.
    """
    r, g, b = _split3(color)
    cmax = torch.maximum(torch.maximum(r, g), b)
    cmin = torch.minimum(torch.minimum(r, g), b)
    d = cmax - cmin

    l = torch.clamp((cmax + cmin) / 2.0, max=1.0)

    # Saturation: branch on lightness vs 0.5 (Blender's formulation).
    denom_low = cmax + cmin
    denom_high = 2.0 - cmax - cmin
    s_low = _safe_div(d, denom_low)
    s_high = _safe_div(d, denom_high)
    s = torch.where(l > 0.5, s_high, s_low)
    s = torch.where(d == 0, torch.zeros_like(s), s)

    # Hue (same six-sector layout as HSV but using signed differences).
    h_r = _safe_div(g - b, d) + torch.where(g < b, torch.full_like(d, 6.0),
                                            torch.zeros_like(d))
    h_g = _safe_div(b - r, d) + 2.0
    h_b = _safe_div(r - g, d) + 4.0
    h = torch.where(r >= cmax, h_r, torch.where(g >= cmax, h_g, h_b))
    h = h / 6.0
    h = torch.where(d == 0, torch.zeros_like(h), h)
    return _stack3(h, s, l)


def hsl_to_rgb(color: torch.Tensor) -> torch.Tensor:
    """Convert an HSL color (...,3) to RGB (...,3), matching Blender.

    Differentiable.
    """
    h, s, l = _split3(color)
    h6 = h * 6.0
    nr = torch.clamp(torch.abs(h6 - 3.0) - 1.0, 0.0, 1.0)
    ng = torch.clamp(2.0 - torch.abs(h6 - 2.0), 0.0, 1.0)
    nb = torch.clamp(2.0 - torch.abs(h6 - 4.0), 0.0, 1.0)
    chroma = (1.0 - torch.abs(2.0 * l - 1.0)) * s
    r = (nr - 0.5) * chroma + l
    g = (ng - 0.5) * chroma + l
    b = (nb - 0.5) * chroma + l
    return _stack3(r, g, b)


# --- node forwards ---------------------------------------------------------
@register("ShaderNodeSeparateColor")
def separate_color(inputs, props, ctx):
    """Split a color into three scalar channels according to ``mode``.

    The output sockets keep the identifiers ``Red``/``Green``/``Blue`` for all
    modes; in ``HSV``/``HSL`` they carry H/S/V or H/S/L respectively.
    """
    color = inputs["Color"]
    mode = props.get("mode", "RGB")
    if mode == "HSV":
        color = rgb_to_hsv(color)
    elif mode == "HSL":
        color = rgb_to_hsl(color)
    # RGB: pass through.
    r, g, b = _split3(color)
    return {"Red": r, "Green": g, "Blue": b}


@register("ShaderNodeCombineColor")
def combine_color(inputs, props, ctx):
    """Combine three scalar channels into a color according to ``mode``.

    Inverse of :func:`separate_color`. Inputs keep the identifiers
    ``Red``/``Green``/``Blue`` for all modes.
    """
    r = inputs.get("Red")
    g = inputs.get("Green")
    b = inputs.get("Blue")
    # Default unconnected channels to 0 (Blender's socket default).
    ref = next((t for t in (r, g, b) if t is not None), None)
    if ref is None:
        ref = torch.zeros(1)
    zero = torch.zeros_like(ref)
    r = zero if r is None else r
    g = zero if g is None else g
    b = zero if b is None else b

    color = _stack3(r, g, b)
    mode = props.get("mode", "RGB")
    if mode == "HSV":
        color = hsv_to_rgb(color)
    elif mode == "HSL":
        color = hsl_to_rgb(color)
    # RGB: already assembled.
    return {"Color": color}
