"""Clamp node (ShaderNodeClamp).

Clamps a scalar ``Value`` between ``Min`` and ``Max``. Two modes:

* ``MINMAX``: ``out = clamp(Value, Min, Max)`` -- Min/Max are taken literally,
  so if ``Min > Max`` the result collapses to ``Max`` (Blender's behavior:
  ``min(max(v, lo), hi)`` with ``lo = Min``, ``hi = Max``).
* ``RANGE``:  the bounds are sorted first, ``lo = min(Min, Max)``,
  ``hi = max(Min, Max)``, then ``out = clamp(Value, lo, hi)``. This guarantees a
  well-ordered interval regardless of which bound is larger.

All sockets are scalar fields ``(..., 1)``; clamping is elementwise and broadcasts
naturally. The op is piecewise-linear: gradient is 1 inside the active interval
and 0 on the saturated regions (standard ``torch.clamp`` autograd), with no smooth
surrogate.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register


def _clamp(value, lo, hi):
    """Elementwise clamp using min/max so broadcasting and autograd both work.

    ``torch.clamp`` does not accept tensor bounds in a broadcasting-friendly way
    across all versions, so compose it from ``minimum``/``maximum``: this is the
    exact ``min(max(value, lo), hi)`` that Blender's MINMAX mode uses.
    """
    return torch.minimum(torch.maximum(value, lo), hi)


@register("ShaderNodeClamp")
def clamp_node(inputs, props, ctx):
    value = inputs.get("Value")
    lo = inputs.get("Min")
    hi = inputs.get("Max")

    # Socket defaults (Blender): Value=0, Min=0, Max=1.
    if value is None:
        value = torch.zeros(1)
    if lo is None:
        lo = torch.zeros(1)
    if hi is None:
        hi = torch.ones(1)

    clamp_type = props.get("clamp_type", "MINMAX")
    if clamp_type == "RANGE":
        # Sort the bounds so the interval is well-ordered regardless of input.
        lo, hi = torch.minimum(lo, hi), torch.maximum(lo, hi)
    elif clamp_type != "MINMAX":
        raise NotImplementedError(
            f"ShaderNodeClamp clamp_type {clamp_type!r} not implemented yet"
        )

    return {"Result": _clamp(value, lo, hi)}
