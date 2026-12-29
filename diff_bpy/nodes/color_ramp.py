"""Color Ramp node (``ShaderNodeValToRGB``).

Maps a scalar ``Fac`` through a gradient of color stops. Stop positions, colors,
and alphas are differentiable parameters (extracted from ``node.color_ramp`` by
``diff_bpy.trace.extractors`` and passed in via ``props`` under the
``ramp_pos_*`` / ``ramp_col_*`` / ``ramp_alpha_*`` keys).

Reproduces ``BKE_colorband_evaluate`` (``colorband.cc``) — including on
**unsorted element arrays** — up to the two calibrated EEVEE-GPU exceptions
noted below. Blender never re-sorts the colorband when a script
reassigns ``elements[i].position`` after ``elements.new()`` (a very common
writer idiom), and ``BKE_colorband_evaluate`` does a *first-match scan in index
order*, not a sorted-interval lookup:

* ``tot == 1``: that element everywhere.
* LINEAR / EASE / CONSTANT (and any mode when ``color_mode != RGB``, which
  forces LINEAR): ``in <= data[0].pos`` outputs ``data[0]`` — the first element
  *by index*, whatever its position. Otherwise scan ``a = 0..tot-1`` in index
  order and stop at the first element with ``pos > in``; no match
  (``a == tot``) outputs ``data[tot-1]``. Otherwise interpolate between
  ``left = data[a-1]`` and ``right = data[a]`` with
  ``fac = (in - right.pos) / (left.pos - right.pos)`` (EASE applies
  ``3f^2 - 2f^3`` to ``fac``; CONSTANT holds ``left``). On an unsorted band the
  passed-over elements are simply dead — that "mangled" result is the ground
  truth (verified against bpy 5.2 ``ColorRamp.evaluate`` to ~1e-7 on sorted,
  unsorted, and duplicate-position bands).
* ``B_SPLINE`` / ``CARDINAL`` (RGB only) run the same scan with no early-outs:
  ``a == 0`` / ``a == tot`` substitute a virtual endpoint stop (same color, pos
  0 / 1; ``fac = 0`` / ``1`` when that makes the segment degenerate), the four
  control colors are the index-neighbors ``data[a-2] .. data[a+1]`` clamped to
  the array (``key_curve_position_weights``: CARDINAL ``fc = 0.71``, uniform
  cubic B_SPLINE), and the result is clamped to ``[0, 1]`` per channel.
* In ``HSV`` / ``HSL`` modes the left/right stops blend linearly in that space,
  with the hue path chosen by ``hue_interpolation`` (NEAR / FAR / CW / CCW).
* Alpha is interpolated exactly like the color channels in every mode.

``Fac`` is clamped to ``[0, 1]`` first: RNA ``evaluate()``, Cycles'
``rgb_ramp_lookup`` and EEVEE's LUT sampler all clamp, and the raw CPU code
differs from the clamped one only on measure-zero spline edge cases.

Two calibrated exceptions (EEVEE GPU, not ``BKE_colorband_evaluate``): EEVEE
compiles a **two-stop RGB LINEAR/EASE** ramp to inline GPU math with no
degeneracy or sortedness gate — ``t = clamp((fac - pos1) / (pos2 - pos1), 0,
1)`` then ``mix(color1, color2, t)``, with EASE easing *after* the clamp — so

* **coincident stops** NaN the division and NVIDIA's clamp picks Color1: the
  degenerate band holds the first color everywhere (``evaluate()`` and Cycles
  switch to the second color above the shared position);
* **strictly descending stored positions** render a smooth *reversed*
  gradient (``evaluate()`` and Cycles step at ``data[0].pos`` instead). This
  library is EEVEE-aligned by default, so the reversed gradient wins.

Everything else matches ``evaluate()``: bands of three or more stops
(unsorted and coincident included) and all non-RGB modes are LUT-baked from
``BKE_colorband_evaluate``, and the two-stop CONSTANT fast path steps at
``max(pos1, pos2)``, which equals the BKE step.

The forward is smooth in ``Fac`` and the stop positions/colors/alphas away from
the stop crossings (the first-match index is piecewise constant, as in
Blender), with the autograd graph kept intact throughout.

Outputs ``Color`` (``(..., 3)``) and ``Alpha`` (``(..., 1)``).
"""

from __future__ import annotations

import torch

from diff_bpy import values
from diff_bpy.nodes.separate_combine_color import hsl_to_rgb, hsv_to_rgb, rgb_to_hsl, rgb_to_hsv
from diff_bpy.nodes.registry import register


def _smoothstep(t):
    return t * t * (3.0 - 2.0 * t)


def _spline_coeffs(t, cardinal):
    """Blender's colorband cubic basis weights (``key_curve_position_weights``).

    Returned in Blender's ``data[0..3]`` order: with the colorband's
    right-to-left parameter ``fac`` (0 at the right stop, 1 at the left stop)
    the weighted stops are ``w0 * cbd0 + w1 * cbd1 + w2 * cbd2 + w3 * cbd3``
    for ``(cbd0, cbd1, cbd2, cbd3) = (beyond-right, right, left, beyond-left)``.
    The CARDINAL spline uses Blender's tension constant ``fc = 0.71`` (NOT the
    textbook Catmull-Rom 0.5); B_SPLINE is the uniform cubic B-spline.
    """
    t2, t3 = t * t, t * t * t
    if cardinal:
        fc = 0.71
        return (-fc * t3 + 2.0 * fc * t2 - fc * t,
                (2.0 - fc) * t3 + (fc - 3.0) * t2 + 1.0,
                (fc - 2.0) * t3 + (3.0 - 2.0 * fc) * t2 + fc * t,
                fc * t3 - fc * t2)
    return ((-t3 + 3.0 * t2 - 3.0 * t + 1.0) / 6.0,   # uniform cubic B-spline
            (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
            (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
            t3 / 6.0)


def _gather_stops(props):
    """Return (positions, colors) tensors from the extracted param_props.

    positions: list of scalar tensors; colors: list of (4,) RGBA tensors. Order
    follows the original element order (the tracer preserves it — essential:
    the colorband is evaluated in stored index order, which writers routinely
    leave unsorted). Stops traced before per-stop alpha extraction existed (no
    ``__ramp_alpha_keys__``) default to opaque.
    """
    n = props.get("__ramp_n__", 0)
    pos_keys = props.get("__ramp_pos_keys__", [])
    col_keys = props.get("__ramp_col_keys__", [])
    alpha_keys = props.get("__ramp_alpha_keys__", [])
    positions = [values.to_float(props[k]).reshape(()) for k in pos_keys[:n]]
    colors = []
    for i, k in enumerate(col_keys[:n]):
        rgb = values.to_vec3(props[k]).reshape(3)
        if i < len(alpha_keys) and alpha_keys[i] in props:
            alpha = values.to_float(props[alpha_keys[i]]).reshape(1)
        else:
            alpha = torch.ones(1, dtype=rgb.dtype, device=rgb.device)
        colors.append(torch.cat((rgb, alpha)))
    return positions, colors


def _hue_delta(h0, h1, mode: str):
    """Hue delta from h0 (left stop) to h1 (right stop) under Blender's
    ``colorband_hue_interp`` path selector. Both hues are in [0, 1)."""
    raw = h1 - h0  # in (-1, 1)
    if mode == "CW":
        return torch.remainder(raw, 1.0)
    if mode == "CCW":
        return -torch.remainder(-raw, 1.0)
    if mode == "NEAR":
        # Shortest way around. At a delta of exactly +/-0.5 Blender keeps the
        # raw delta (neither mode-1 nor mode-2 strict inequality fires), which
        # round-half-to-even reproduces: round(+/-0.5) == 0.
        return raw - torch.round(raw)
    if mode == "FAR":
        # Longest way around. Equal hues do the full +1 loop (Blender sets
        # mode 1 when h1 == h2); |raw| >= 0.5 already is the far way (mode 0);
        # otherwise go the other way around the wheel.
        return torch.where(
            raw == 0.0,
            torch.ones_like(raw),
            torch.where(raw.abs() >= 0.5, raw,
                        torch.where(raw > 0.0, raw - 1.0, raw + 1.0)))
    raise NotImplementedError(f"ColorRamp hue_interpolation {mode!r} not implemented")


def _adjust_hue(base, other, mode: str):
    """Return ``other`` with hue unwrapped relative to ``base``."""
    return torch.cat((_hue_delta(base[..., 0:1], other[..., 0:1], mode) + base[..., 0:1],
                      other[..., 1:]), dim=-1)


def _convert_to_color_mode(color, mode: str):
    """Convert the RGB part of an RGBA stop into ``mode`` space (alpha rides along)."""
    if mode == "HSV":
        return torch.cat((rgb_to_hsv(color[..., :3]), color[..., 3:]), dim=-1)
    if mode == "HSL":
        return torch.cat((rgb_to_hsl(color[..., :3]), color[..., 3:]), dim=-1)
    return color


def _convert_from_color_mode(color, mode: str):
    if mode == "HSV":
        return torch.cat((hsv_to_rgb(torch.cat((torch.remainder(color[..., 0:1], 1.0),
                                                color[..., 1:3]), dim=-1)),
                          color[..., 3:]), dim=-1)
    if mode == "HSL":
        return torch.cat((hsl_to_rgb(torch.cat((torch.remainder(color[..., 0:1], 1.0),
                                                color[..., 1:3]), dim=-1)),
                          color[..., 3:]), dim=-1)
    return color


def _split_rgba(out):
    return {"Color": out[..., :3], "Alpha": out[..., 3:]}


def _scan_band(fac, positions):
    """BKE_colorband_evaluate's first-match index-order scan, vectorized.

    ``a`` is the index of the first element (in stored order) with
    ``pos > fac``, or ``n`` when no element lies above. Returns
    ``(a, left_idx, right_idx, left_pos, right_pos)`` for
    ``left = cbd2 = data[a-1]`` / ``right = cbd1 = data[a]`` with the virtual
    endpoint substitutions applied to the *positions* only (``a == 0`` puts the
    left stop at pos 0, ``a == n`` puts the right stop at pos 1; both virtual
    stops reuse the endpoint element's color, so the clamped indices already
    gather the right colors).

    ``fac``: ``(..., 1)``; ``positions``: list of scalar tensors in element
    order. All index tensors share ``fac``'s shape.
    """
    n = len(positions)
    stops = torch.stack(positions)  # (n,)
    # Leading run of elements with pos <= fac == index of the first pos > fac.
    above = (stops > fac.unsqueeze(-1)).to(torch.int64)  # (..., 1, n)
    a = (above.cumsum(dim=-1) == 0).sum(dim=-1)          # (..., 1) in [0, n]
    right_idx = a.clamp(max=n - 1)
    left_idx = (a - 1).clamp(min=0)
    right_pos = torch.where(a == n, torch.ones_like(fac), stops[right_idx])
    left_pos = torch.where(a == 0, torch.zeros_like(fac), stops[left_idx])
    return a, left_idx, right_idx, left_pos, right_pos


def _band_fac(fac, a, n, left_pos, right_pos):
    """Blender's segment parameter: 0 at the right stop, 1 at the left stop.

    ``fac_seg = (in - right.pos) / (left.pos - right.pos)``; when the two
    positions coincide (only possible through a virtual endpoint stop) Blender
    hardcodes 0 for ``a != tot`` and 1 for ``a == tot``.
    """
    denom = left_pos - right_pos
    degenerate = denom == 0
    safe = torch.where(degenerate, torch.ones_like(denom), denom)
    f = (fac - right_pos) / safe
    return torch.where(degenerate, (a == n).to(f.dtype), f)


@register("ShaderNodeValToRGB")
def color_ramp(inputs, props, ctx):
    fac = inputs.get("Fac")
    if fac is None:
        fac = torch.zeros(1)
    fac = values.to_float(fac)  # (..., 1)

    positions, colors = _gather_stops(props)  # colors: (4,) RGBA per stop
    if not positions:  # no ramp data -> pass fac through as greyscale
        grey = values.to_vec3(fac)
        return {"Color": grey, "Alpha": torch.ones_like(fac)}

    color_mode = props.get("color_mode", "RGB")
    if color_mode not in ("RGB", "HSV", "HSL"):
        raise NotImplementedError(f"ColorRamp color_mode {color_mode!r} not implemented")
    hue_interp = props.get("hue_interpolation", "NEAR")
    if color_mode != "RGB" and hue_interp not in ("NEAR", "FAR", "CW", "CCW"):
        raise NotImplementedError(
            f"ColorRamp hue_interpolation {hue_interp!r} not implemented"
        )

    interp = props.get("interpolation", "LINEAR")
    # Exhaustive-or-raise: never silently fall back to LINEAR for an unknown mode.
    if interp not in ("LINEAR", "EASE", "B_SPLINE", "CARDINAL", "CONSTANT"):
        raise NotImplementedError(f"ColorRamp interpolation {interp!r} not implemented")
    if color_mode != "RGB":
        # BKE_colorband_evaluate blends HSV/HSL linearly no matter the ipotype
        # (ipotype is forced to LINEAR outside RGB mode).
        interp = "LINEAR"

    if len(positions) == 1:
        return _split_rgba(colors[0].expand(*fac.shape[:-1], 4))

    # RNA evaluate(), Cycles' ramp table lookup and EEVEE's LUT sampler all
    # clamp the coordinate into [0, 1] before the band is evaluated.
    fac_c = fac.clamp(0.0, 1.0)

    if interp in ("LINEAR", "EASE") and color_mode == "RGB":
        if len(positions) == 2:
            # EEVEE never LUT-bakes this band: it compiles to inline GPU math
            # with no degeneracy or sortedness gate,
            #   t = clamp((fac - p0) / (p1 - p0), 0, 1); mix(color1, color2, t)
            # which yields the module docstring's two deliberate deviations
            # from BKE_colorband_evaluate.
            if _positions_are_coincident(positions):
                # (p1 - p0) == 0 NaNs the division; NVIDIA's clamp(NaN) picks
                # Color1 for the whole ramp. (BKE_colorband_evaluate would
                # give Color2 above the shared position.)
                return _split_rgba(colors[0].expand(*fac.shape[:-1], 4))
            if bool(positions[0] > positions[1]):
                # Strictly descending stored positions: the mulbias math runs
                # backwards, rendering a smooth REVERSED gradient where
                # evaluate()/Cycles step at data[0].pos. Ascending bands stay
                # on the general path below (bit-identical to the inline math).
                t = ((fac - positions[0])
                     / (positions[1] - positions[0])).clamp(0.0, 1.0)
                if interp == "EASE":
                    # valtorgb_opti_ease eases AFTER the clamp.
                    t = _smoothstep(t)
                return _split_rgba(torch.lerp(colors[0], colors[1], t))
        elif _positions_are_coincident(positions):
            # Three or more coincident stops are LUT-baked through
            # BKE_colorband_evaluate: at/below the shared position the first
            # element (by index) owns the value; above it the last one does
            # (a == tot). Kept as a dedicated branch for bit-exact outputs on
            # this degenerate band.
            first = colors[0].expand(*fac.shape[:-1], 4)
            last = colors[-1].expand_as(first)
            return _split_rgba(torch.where(fac_c > positions[0], last, first))

    if interp in ("B_SPLINE", "CARDINAL"):
        # Spline modes only ever run in RGB space (see the collapse above); BKE
        # clamps the spline result to [0, 1] per channel, alpha included.
        out = _spline_ramp(fac_c, positions, colors, cardinal=(interp == "CARDINAL"))
        return _split_rgba(out.clamp(0.0, 1.0))

    n = len(positions)
    band = torch.stack(colors)  # (n, 4), element (index) order
    a, left_idx, right_idx, left_pos, right_pos = _scan_band(fac_c, positions)
    f = _band_fac(fac_c, a, n, left_pos, right_pos)
    left_col = band[left_idx.squeeze(-1)]    # (..., 4)
    right_col = band[right_idx.squeeze(-1)]  # (..., 4)

    if interp == "CONSTANT":
        # CONSTANT holds the left stop (cbd2) of the matched segment.
        seg = left_col
    else:
        t = 1.0 - f  # from-left parameter (mfac); EASE eases symmetrically
        if color_mode != "RGB":
            left_c = _convert_to_color_mode(left_col, color_mode)
            right_c = _adjust_hue(left_c, _convert_to_color_mode(right_col, color_mode),
                                  hue_interp)
        else:
            left_c, right_c = left_col, right_col
        seg = torch.lerp(left_c, right_c, _smoothstep(t) if interp == "EASE" else t)
        seg = _convert_from_color_mode(seg, color_mode)

    # Early-outs (index order, not position order): past the last scanned
    # element (a == tot) the last element wins; at/below data[0].pos the first
    # element wins — checked first in BKE, so it takes precedence.
    out = torch.where(a == n, band[-1], seg)
    out = torch.where(fac_c <= positions[0], band[0], out)
    return _split_rgba(out)


def _positions_are_coincident(positions) -> bool:
    base = positions[0]
    return all(bool(torch.allclose(p, base, atol=1e-7, rtol=0.0)) for p in positions[1:])


def _spline_ramp(fac, positions, ramp_colors, cardinal: bool):
    """CARDINAL / B_SPLINE colorband evaluation (RGB mode only).

    Matches BKE_colorband_evaluate on arbitrary (also unsorted) element arrays:
    the first-match scan picks ``right = data[a]`` / ``left = data[a-1]``, the
    two outer control colors are the index-neighbors ``data[a+1]`` /
    ``data[a-2]`` clamped to the array, and outside ``[data[0].pos, 1]`` /
    past the last matched element the segment runs against a virtual endpoint
    stop carrying the endpoint color (pos 0 below, pos 1 above), so only the
    outermost basis weight pulls the result away from the endpoint color.
    ``fac`` is expected pre-clamped to [0, 1]; the caller applies BKE's final
    per-channel clamp to the returned (unclamped) spline value.
    """
    n = len(positions)
    band = torch.stack(ramp_colors)  # (n, 4)
    a, left_idx, right_idx, left_pos, right_pos = _scan_band(fac, positions)
    # CLAMP(fac, 0, 1) from the C code: a no-op for in already in [0, 1] (the
    # segment parameter is sign-exact in [0, 1] there), kept for direct callers.
    f = _band_fac(fac, a, n, left_pos, right_pos).clamp(0.0, 1.0)

    # Index-neighbor control points, clamped per BKE: cbd0 = data[a+1] unless
    # a >= tot-1 (then the right stop repeats), cbd3 = data[a-2] unless a < 2
    # (then the left stop repeats; at a == 0 that is the virtual endpoint,
    # which shares data[0]'s color).
    idx0 = (a + 1).clamp(max=n - 1).squeeze(-1)
    idx3 = (a - 2).clamp(min=0).squeeze(-1)
    c0 = band[idx0]                       # beyond-right
    c1 = band[right_idx.squeeze(-1)]      # right (cbd1)
    c2 = band[left_idx.squeeze(-1)]       # left (cbd2)
    c3 = band[idx3]                       # beyond-left
    w0, w1, w2, w3 = _spline_coeffs(f, cardinal)
    return w3 * c3 + w2 * c2 + w1 * c1 + w0 * c0
