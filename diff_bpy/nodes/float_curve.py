"""Float Curve node (``ShaderNodeFloatCurve``).

Maps ``Value`` through a single curve, then blends by ``Factor``:
``out = lerp(Value, curve(Value), Factor)``. The curve's control points are
differentiable parameters (see ``diff_bpy.trace.extractors`` /
``diff_bpy.nodes._curve``).

Unlike the shared piecewise-linear ``_curve.eval_curve`` fallback, this module
reproduces Blender's actual **bezier** evaluation (shared by the RGB/Vector
curve nodes) so that genuinely curved control points align with EEVEE. The
algorithm mirrors ``BKE_curvemapping`` in Blender's
``source/blender/blenkernel/intern/colortools.cc``
(``calchandle_curvemap`` with per-point AUTO / AUTO_CLAMPED / VECTOR handle
types -> first/last handle correction -> ``correct_bezpart`` ->
``BKE_curve_forward_diff_bezier`` -> uniform-x resample table ->
``BKE_curvemap_evaluateF``), kept in pure differentiable torch. Per-point
handle types arrive as the baked ``__curve_handle_types__`` prop recorded by
the tracer's curve extractor.

For 2-point curves (the default identity and any straight line) the auto handles
are collinear with the segment, so this reduces exactly to the linear map -- the
common case stays exact and differentiable in the control points.
"""

from __future__ import annotations

import torch

from diff_bpy import values
from diff_bpy.nodes._curve import check_curve_mapping_props
from diff_bpy.nodes.registry import register

# Blender constants (DNA_color_types.h): CM_RESOL points per bezier segment,
# CM_TABLE+1 entries in the resampled lookup table.
_CM_RESOL = 32
_CM_TABLE = 256
# Auto-handle length scale used by calchandle_curvemap (colortools.cc).
_HANDLE_SCALE = 2.5614


def _forward_diff_bezier(q0, q1, q2, q3, it: int):
    """Sample ``it+1`` points of a 1-D cubic bezier via forward differencing.

    Mirrors ``BKE_curve_forward_diff_bezier`` (curve.cc). ``q0..q3`` are the four
    control values (each a tensor, broadcastable); returns a tensor with a new
    leading sample axis of length ``it+1``.
    """
    f = float(it)
    rt0 = q0
    rt1 = 3.0 * (q1 - q0) / f
    f2 = f * f
    rt2 = 3.0 * (q0 - 2.0 * q1 + q2) / f2
    f3 = f2 * it
    rt3 = (q3 - q0 + 3.0 * (q1 - q2)) / f3

    c0 = rt0
    c1 = rt1 + rt2 + rt3
    c2 = 2.0 * rt2 + 6.0 * rt3
    c3 = 6.0 * rt3

    out = []
    for _ in range(it + 1):
        out.append(c0)
        c0 = c0 + c1
        c1 = c1 + c2
        c2 = c2 + c3
    return torch.stack(out, dim=0)


def _correct_bezpart(v1, v2, v3, v4):
    """Clamp crossing handles in x, mirroring ``BKE_curve_correct_bezpart``.

    ``v1,v4`` are segment endpoints (knots), ``v2,v3`` the right/left handles.
    Each is a length-2 tensor ``[x, y]``. Returns possibly-adjusted ``(v2, v3)``.
    """
    h1 = v1 - v2
    h2 = v4 - v3
    length = v4[0] - v1[0]
    len1 = torch.abs(h1[0])
    len2 = torch.abs(h2[0])
    total = len1 + len2
    # If handles overlap in x, scale both back by the overlap proportion.
    if float(total) > float(length) and float(total) > 0.0:
        fac = length / total
        v2 = v1 - fac * h1
        v3 = v4 - fac * h2
    return v2, v3


def _calc_handle(p2, p1, p3):
    """Auto-handle (HD_AUTO) computation, mirroring ``calchandle_curvemap``.

    ``p2`` is the knot; ``p1``/``p3`` are the (possibly mirrored) neighbour knots.
    Returns ``(h1, h2)`` = left/right handle positions (length-2 tensors).
    """
    dvec_a = p2 - p1
    dvec_b = p3 - p2

    len_a = torch.linalg.vector_norm(dvec_a)
    len_b = torch.linalg.vector_norm(dvec_b)
    if float(len_a) == 0.0:
        len_a = torch.ones_like(len_a)
    if float(len_b) == 0.0:
        len_b = torch.ones_like(len_b)

    tvec = dvec_b / len_b + dvec_a / len_a
    length = torch.linalg.vector_norm(tvec) * _HANDLE_SCALE
    if float(length) == 0.0:
        return p2.clone(), p2.clone()

    la = len_a / length
    lb = len_b / length
    h1 = p2 - tvec * la
    h2 = p2 + tvec * lb
    return h1, h2


_HANDLE_TYPES = ("AUTO", "AUTO_CLAMPED", "VECTOR")


def _build_handles(xs, ys, handle_types=None):
    """Compute per-knot left/right handles for a non-wrapping curve.

    ``handle_types`` is the per-point ``CurveMapPoint.handle_type`` list
    (``AUTO`` | ``AUTO_CLAMPED`` | ``VECTOR``; ``None`` means all-AUTO).
    Returns ``knots, h_left, h_right`` lists of length-2 tensors. Reproduces
    ``curvemap_make_table``'s handle pass from ``colortools.cc``: mirror
    endpoints + ``calchandle_curvemap`` (HD_AUTO tangents, HD_VECT straight-line
    handles, HD_AUTO_ANIM's horizontal-at-local-extrema clamp) + the first/last
    handle re-aim, which Blender applies to HD_AUTO endpoints only.
    """
    n = xs.shape[0]
    if handle_types is None:
        handle_types = ["AUTO"] * n
    for ht in handle_types:
        if ht not in _HANDLE_TYPES:
            raise NotImplementedError(f"curve point handle_type {ht!r} not implemented")

    knots = [torch.stack([xs[i], ys[i]]) for i in range(n)]

    h_left = [None] * n
    h_right = [None] * n
    for a in range(n):
        p2 = knots[a]
        if a == 0:
            # prev is null: mirror next about p2.
            p3 = knots[1]
            p1 = 2.0 * p2 - p3
        else:
            p1 = knots[a - 1]
        if a == n - 1:
            # next is null: mirror prev about p2.
            p1n = knots[a - 1]
            p3 = 2.0 * p2 - p1n
            p1 = p1n
        else:
            p3 = knots[a + 1]

        if handle_types[a] == "VECTOR":
            # HD_VECT: straight-line handles one third of the way to each
            # neighbour (calchandle_curvemap's `madd(p2_h*, p2, dvec_*, ±1/3)`).
            h_left[a] = p2 - (p2 - p1) / 3.0
            h_right[a] = p2 + (p3 - p2) / 3.0
            continue

        hl, hr = _calc_handle(p2, p1, p3)
        if handle_types[a] == "AUTO_CLAMPED" and 0 < a < n - 1:
            # HD_AUTO_ANIM (interior points only: Blender requires prev && next):
            # horizontal handles at a local y-extremum, otherwise the handle y
            # may not overshoot the neighbouring knot's y.
            ydiff1 = float(ys[a - 1]) - float(ys[a])
            ydiff2 = float(ys[a + 1]) - float(ys[a])
            if (ydiff1 <= 0.0 and ydiff2 <= 0.0) or (ydiff1 >= 0.0 and ydiff2 >= 0.0):
                hl = torch.stack([hl[0], ys[a]])
                hr = torch.stack([hr[0], ys[a]])
            elif ydiff1 <= 0.0:
                # Ascending through the knot: left handle not below prev y,
                # right handle not above next y.
                hl = torch.stack([hl[0], torch.maximum(hl[1], ys[a - 1])])
                hr = torch.stack([hr[0], torch.minimum(hr[1], ys[a + 1])])
            else:
                # Descending: mirror of the above.
                hl = torch.stack([hl[0], torch.minimum(hl[1], ys[a - 1])])
                hr = torch.stack([hr[0], torch.maximum(hr[1], ys[a + 1])])
        h_left[a], h_right[a] = hl, hr

    # First/last handle correction: re-aim the endpoint handle at the closest
    # neighbour handle, preserving handle length (only for >2 points, and only
    # when that endpoint is HD_AUTO — curvemap_make_table checks `h2 == HD_AUTO`,
    # so VECTOR and AUTO_CLAMPED endpoints keep their calchandle result).
    if n > 2:
        if handle_types[0] == "AUTO":
            # First point's right handle aims toward bezt[1].vec[0] (its left handle).
            hlen = torch.linalg.vector_norm(h_right[0] - knots[0])
            vec = h_left[1].clone()
            vec = torch.stack([torch.maximum(vec[0], knots[0][0]), vec[1]])
            vec = vec - knots[0]
            nlen = torch.linalg.vector_norm(vec)
            if float(nlen) > 1e-7:
                vec = vec * (hlen / nlen)
                h_right[0] = knots[0] + vec
                h_left[0] = knots[0] - vec

        a = n - 1
        if handle_types[a] == "AUTO":
            hlen = torch.linalg.vector_norm(h_left[a] - knots[a])
            vec = h_right[a - 1].clone()
            vec = torch.stack([torch.minimum(vec[0], knots[a][0]), vec[1]])
            vec = vec - knots[a]
            nlen = torch.linalg.vector_norm(vec)
            if float(nlen) > 1e-7:
                vec = vec * (hlen / nlen)
                h_left[a] = knots[a] + vec
                h_right[a] = knots[a] - vec

    return knots, h_left, h_right


def _make_table(xs, ys, horizontal=False, handle_types=None):
    """Build Blender's uniform-x lookup table (``CM_TABLE+1`` entries).

    Returns ``table_x (T,), table_y (T,)``, plus ``mintable, maxtable`` and the
    unit extrapolation tangents ``ext_in, ext_out`` (each length-2 tensors).
    ``horizontal`` selects Blender's CUMA_EXTEND_HORIZONTAL behaviour (hold the
    endpoint y flat) instead of CUMA_EXTEND_EXTRAPOLATE (continue the tangent).
    ``handle_types`` is the per-point handle-type list (see ``_build_handles``).
    """
    knots, h_left, h_right = _build_handles(xs, ys, handle_types)
    n = len(knots)

    # mintable/maxtable: clip rect [0,1] expanded by point x-range. FloatCurve's
    # clip rect is {0,1,0,1}; default points sit at x in [0,1] so this is [0,1],
    # but a moved point could extend it.
    min_x = xs.min()
    max_x = xs.max()
    mintable = torch.minimum(min_x, torch.zeros_like(min_x))
    maxtable = torch.maximum(max_x, torch.ones_like(max_x))
    table_range = maxtable - mintable

    # Sample each segment with CM_RESOL points (forward-diff bezier), after the
    # per-segment correct_bezpart handle clamp.
    seg_x = []
    seg_y = []
    for a in range(n - 1):
        v1 = knots[a]
        v2 = h_right[a]
        v3 = h_left[a + 1]
        v4 = knots[a + 1]
        v2, v3 = _correct_bezpart(v1, v2, v3, v4)
        px = _forward_diff_bezier(v1[0], v2[0], v3[0], v4[0], _CM_RESOL - 1)
        py = _forward_diff_bezier(v1[1], v2[1], v3[1], v4[1], _CM_RESOL - 1)
        seg_x.append(px)
        seg_y.append(py)
    all_x = torch.cat(seg_x, dim=0)  # (n-1)*CM_RESOL
    all_y = torch.cat(seg_y, dim=0)

    # Unit extrapolation tangents (colortools.cc):
    #   ext_in  = bezt[0].vec[0]   - bezt[0].vec[1]   = h_left[0]  - knots[0]
    #   ext_out = bezt[-1].vec[1]  - bezt[-1].vec[2]  = knots[-1]  - h_right[-1]
    ext_in = h_left[0] - knots[0]
    ext_in = ext_in / torch.linalg.vector_norm(ext_in).clamp_min(1e-12)
    ext_out = knots[n - 1] - h_right[n - 1]
    ext_out = ext_out / torch.linalg.vector_norm(ext_out).clamp_min(1e-12)

    # Resample to CM_TABLE+1 entries at uniform x = mintable + range*a.
    rng = table_range / _CM_TABLE
    idx = torch.arange(_CM_TABLE + 1, dtype=all_x.dtype, device=all_x.device)
    table_x = mintable + rng * idx  # (T,)
    table_y = _resample_uniform(table_x, all_x, all_y, mintable, maxtable,
                                ext_in, ext_out, horizontal)
    return table_x, table_y, mintable, maxtable, ext_in, ext_out


def _resample_uniform(cur_x, all_x, all_y, mintable, maxtable, ext_in, ext_out,
                      horizontal=False):
    """Vectorized version of curvemap_make_table's per-entry x-walk + lerp.

    For each ``cur_x`` find the first sample point with ``px >= cur_x`` and
    linearly interpolate in x between it and its predecessor; entries on/outside
    the endpoints extrapolate via the unit tangents.
    """
    first_x = all_x[0]
    first_y = all_y[0]
    last_x = all_x[-1]
    last_y = all_y[-1]

    # searchsorted-style: smallest index j with all_x[j] >= cur_x. Blender walks
    # `while cur_x >= point[0]` i.e. advances while strictly greater-or-equal, so
    # it stops at the first sample strictly greater than cur_x ('right' side).
    j = torch.searchsorted(all_x.contiguous(), cur_x.contiguous(), right=True)
    j = j.clamp(1, all_x.shape[0] - 1)  # need point[-2]; keep in-range
    px = all_x[j]
    px_prev = all_x[j - 1]
    py = all_y[j]
    py_prev = all_y[j - 1]

    fac1 = px - px_prev
    fac2 = px - cur_x
    fac = torch.where(fac1 > 1e-7, fac2 / fac1.clamp_min(1e-12),
                      torch.zeros_like(fac1))
    interp = fac * py_prev + (1.0 - fac) * py

    # Extrapolation past the endpoints (CUMA_EXTEND_EXTRAPOLATE is set by default
    # for FloatCurve). ext_in/ext_out are unit tangents.
    ein0 = torch.where(ext_in[0].abs() < 1e-12, torch.ones_like(ext_in[0]), ext_in[0])
    eout0 = torch.where(ext_out[0].abs() < 1e-12, torch.ones_like(ext_out[0]), ext_out[0])
    lo = torch.where(
        ext_in[0].abs() < 1e-12,
        first_y + ext_in[1] * 1e4,
        first_y + ext_in[1] * (cur_x - first_x) / ein0,
    )
    hi = torch.where(
        ext_out[0].abs() < 1e-12,
        last_y - ext_out[1] * 1e4,
        last_y + ext_out[1] * (cur_x - last_x) / eout0,
    )

    if horizontal:
        # CUMA_EXTEND_HORIZONTAL: hold the endpoint y flat past the curve range.
        lo, hi = first_y, last_y
    out = interp
    # Blender's walk (`while (cur_x >= point[0])`) advances past the first sample
    # when cur_x == first_x and interpolates (fac=1 -> exactly first_y); only
    # strictly-below extrapolates. An inclusive mask here would poison table entry
    # 0 with the degenerate 1e4 tangent value whenever the endpoint handle
    # correction clips the start tangent vertical (ext_in[0] == 0).
    out = torch.where(cur_x < first_x, lo, out)
    out = torch.where(cur_x >= last_x, hi, out)
    return out


def _evaluate(x, table_x, table_y, mintable, maxtable, ext_in, ext_out,
              horizontal=False):
    """``BKE_curvemap_evaluateF``: index the uniform table and lerp; extrapolate
    outside [mintable, maxtable] (or hold the endpoint y flat when ``horizontal``)."""
    table_range = (maxtable - mintable).clamp_min(1e-12)
    cuma_range = _CM_TABLE / table_range  # = 1 / (table_range / CM_TABLE)

    fi = (x - mintable) * cuma_range  # (..., 1) table float index
    i = torch.floor(fi).clamp(0, _CM_TABLE - 1).to(torch.long)
    frac = fi - i.to(fi.dtype)
    y0 = table_y[i.squeeze(-1)].unsqueeze(-1)
    y1 = table_y[(i + 1).clamp(max=_CM_TABLE).squeeze(-1)].unsqueeze(-1)
    interp = (1.0 - frac) * y0 + frac * y1

    first_x = table_x[0]
    last_x = table_x[-1]
    first_y = table_y[0]
    last_y = table_y[-1]
    lo = first_y + ext_in[1] * (x - first_x) / torch.where(
        ext_in[0].abs() < 1e-12, torch.ones_like(ext_in[0]), ext_in[0])
    lo = torch.where(ext_in[0].abs() < 1e-12, first_y + ext_in[1] * 1e4, lo)
    hi = last_y + ext_out[1] * (x - last_x) / torch.where(
        ext_out[0].abs() < 1e-12, torch.ones_like(ext_out[0]), ext_out[0])
    hi = torch.where(ext_out[0].abs() < 1e-12, last_y - ext_out[1] * 1e4, hi)

    if horizontal:
        # CUMA_EXTEND_HORIZONTAL: hold the endpoint y flat past [mintable, maxtable].
        lo, hi = first_y, last_y
    out = interp
    out = torch.where(fi < 0.0, lo, out)
    out = torch.where(fi > _CM_TABLE, hi, out)
    return out


def _stack_points(props, keys):
    xs, ys = [], []
    for k in keys:
        p = props[k]
        # Preserve float64 control points so the evaluator can be gradchecked
        # in double precision; everything else goes through the usual float32
        # channel coercion (the production executor always passes float32).
        if not (torch.is_tensor(p) and p.dtype == torch.float64):
            p = values.as_channels(p)
        p = p.reshape(-1)
        xs.append(p[0])
        ys.append(p[1])
    return torch.stack(xs), torch.stack(ys)


def eval_float_curve(x: torch.Tensor, props, curve_index: int = 0) -> torch.Tensor:
    """Evaluate Blender's auto-handle bezier curve ``curve_index`` at field ``x``.

    ``x`` has shape ``(..., 1)``; returns ``(..., 1)``. Differentiable in both
    ``x`` and the control-point parameters.
    """
    check_curve_mapping_props(props)
    keys_all = props.get("__curve_point_keys__", [])
    if not keys_all or curve_index >= len(keys_all):
        return x
    keys = keys_all[curve_index]
    if len(keys) < 2:
        return x

    xs, ys = _stack_points(props, keys)
    horizontal = props.get("extend", "EXTRAPOLATED") == "HORIZONTAL"
    handle_types_all = props.get("__curve_handle_types__") or []
    handle_types = (list(handle_types_all[curve_index])
                    if curve_index < len(handle_types_all) else None)
    table_x, table_y, mintable, maxtable, ext_in, ext_out = _make_table(
        xs, ys, horizontal, handle_types)
    return _evaluate(x, table_x, table_y, mintable, maxtable, ext_in, ext_out, horizontal)


@register("ShaderNodeFloatCurve")
def float_curve(inputs, props, ctx):
    value = inputs.get("Value")
    if value is None:
        value = torch.zeros(1)
    value = values.to_float(value)
    factor = inputs.get("Factor")
    factor = values.to_float(factor) if factor is not None else torch.ones_like(value)

    mapped = eval_float_curve(value, props, 0)
    return {"Value": torch.lerp(value, mapped, factor)}
