"""Differentiable fallback curve helpers.

Blender's curve widget interpolates control points with auto-handle beziers. We
use a piecewise-linear interpolation through the control points here only as a
small fallback; the production Float/RGB/Vector Curve forwards use the Bezier
evaluator in ``float_curve.py``. This helper remains exact for the default
identity (two points on the diagonal) and for any linear segment.

Control points are passed in via ``props`` as ``(2,)`` tensors ``[x, y]`` under
the keys the tracer's curve extractor recorded (``__curve_point_keys__``).
"""

from __future__ import annotations

import torch

from diff_bpy import values


def check_curve_mapping_props(props) -> None:
    tone = props.get("tone", "STANDARD")
    # EEVEE's shader curve nodes ignore CurveMapping tone: the FILMLIKE shoulder is
    # applied only in the compositor / colour-management table path, never in the
    # ShaderNode*Curve GLSL codegen or CurveMapping.evaluate (oracle-confirmed
    # STANDARD == FILMLIKE, diff 0.000), so FILMLIKE is a faithful no-op here.
    if tone not in ("STANDARD", "FILMLIKE"):
        raise NotImplementedError(f"CurveMapping tone {tone!r} not implemented")
    # EXTRAPOLATED continues the endpoint tangent; HORIZONTAL holds the endpoint y
    # flat (handled in float_curve._make_table / _evaluate).
    extend = props.get("extend", "EXTRAPOLATED")
    if extend not in ("EXTRAPOLATED", "HORIZONTAL"):
        raise NotImplementedError(f"CurveMapping extend {extend!r} not implemented")


def _stack_points(props, keys):
    """Return (xs, ys): each a 1-D tensor of the control-point coords, in order."""
    xs, ys = [], []
    for k in keys:
        p = values.as_channels(props[k]).reshape(-1)
        xs.append(p[0])
        ys.append(p[1])
    return torch.stack(xs), torch.stack(ys)


def eval_curve(x: torch.Tensor, props, curve_index: int) -> torch.Tensor:
    """Evaluate curve ``curve_index`` at scalar field ``x`` (shape ``(..., 1)``).

    Returns a ``(..., 1)`` tensor. Piecewise-linear through the control points,
    holding the endpoint y outside the point range, with per-segment masking so
    the result composites correctly across the whole domain.
    """
    check_curve_mapping_props(props)
    keys_all = props.get("__curve_point_keys__", [])
    if not keys_all or curve_index >= len(keys_all):
        return x
    keys = keys_all[curve_index]
    if len(keys) < 2:
        return x

    xs, ys = _stack_points(props, keys)  # (P,), (P,)
    n = xs.shape[0]

    # Below the first point: hold the first y. (Segments overwrite from x0 up.)
    out = ys[0].expand(*x.shape[:-1], 1).clone()
    out = torch.where(x >= xs[-1], ys[-1].expand_as(out), out)

    for i in range(n - 1):
        x0, x1 = xs[i], xs[i + 1]
        y0, y1 = ys[i], ys[i + 1]
        denom = (x1 - x0).clamp(min=1e-8)
        t = ((x - x0) / denom).clamp(0.0, 1.0)  # (..., 1)
        seg = y0 + (y1 - y0) * t
        # This segment owns pixels with x in [x0, x1); later segments overwrite
        # where x >= x1. A mask of (x >= x0) composited in order achieves that.
        active = ((x >= x0) & (x < xs[-1])).to(x.dtype)
        out = torch.lerp(out, seg, active)
    return out
