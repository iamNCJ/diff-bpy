"""ShaderNodeMapRange: remap a value/vector from one range to another.

Pure torch, no bpy. Mirrors Blender's Map Range node.

For ``data_type == FLOAT`` the scalar (``Value``) family of sockets is used and
the ``Result`` output is produced. For ``data_type == FLOAT_VECTOR`` the
``Vector`` family of sockets is used (per-component) and the ``Vector`` output
is produced. The executor delivers every socket already converted to its
declared type, so the FLOAT sockets arrive as ``(..., 1)`` and the FLOAT_VECTOR
sockets as ``(..., 3)``; ``data_type`` selects which family is active.

Core math (applied componentwise, identical for scalar and vector):

    factor = (Value - FromMin) / (FromMax - FromMin)   # 0 where denom == 0
    LINEAR        t = factor
    SMOOTHSTEP    c = clamp(factor, 0, 1); t = c*c*(3 - 2c)
    SMOOTHERSTEP  c = clamp(factor, 0, 1); t = c*c*c*(c*(c*6 - 15) + 10)
    STEPPED       t = floor(factor*(Steps + 1)) / Steps  # 0 where Steps <= 0
    out = ToMin + t*(ToMax - ToMin)
    if clamp: out = clamp(out, min(ToMin, ToMax), max(ToMin, ToMax))

Clamp semantics mirror Blender's GPU code. The FLOAT_VECTOR GLSL
(``vector_map_range_*``) clamps in-function for every interpolation mode, but
on the FLOAT path the clamp is a separate ``clamp_range`` GPU link that
Blender adds only for LINEAR and STEPPED — SMOOTHSTEP/SMOOTHERSTEP get no
link (their clamped factor already bounds the result within [ToMin, ToMax]),
so for them the ``clamp`` flag is a no-op on the FLOAT path.

Degenerate range (FromMin == FromMax): EEVEE's scalar GLSL (``map_range_*``)
returns 0.0 outright; with clamp on, LINEAR/STEPPED then clamp that 0 into
[ToMin, ToMax] via the separate link while SMOOTHSTEP/SMOOTHERSTEP keep the
raw 0.0. Blender constant-folds a fully uniform scalar subgraph on the CPU,
where ``safe_divide`` instead yields ToMin. The executor preserves this useful
distinction in tensor shape: constants/parameters are rank <= 1, while a
spatially varying shader field is ``(H,W,C)``. The forward therefore selects
the CPU result for an all-uniform call and the GLSL result when any input is a
spatial field. The vector path uses ``safe_divide`` in both cases and always
collapses a degenerate component to ToMin.

Differentiability: ``out`` is a plain-torch composition of the differentiable
inputs (Value, From*, To*, Steps), so autograd flows through every path.
SMOOTHSTEP/SMOOTHERSTEP use ``clamp`` (sub-gradient outside [0, 1]) and STEPPED
uses ``floor`` (piecewise-constant, zero grad but graph intact); both follow the
project's "plain ops, no smooth surrogates" policy.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register


def _safe_factor(value, from_min, from_max):
    """(value - from_min) / (from_max - from_min), 0 where the denom is 0."""
    denom = from_max - from_min
    nz = denom != 0
    safe_denom = torch.where(nz, denom, torch.ones_like(denom))
    factor = (value - from_min) / safe_denom
    return torch.where(nz, factor, torch.zeros_like(factor))


def _interp_factor(factor, steps, interpolation_type):
    """Apply the selected interpolation curve to the raw ``factor``."""
    if interpolation_type == "LINEAR":
        return factor
    if interpolation_type == "SMOOTHSTEP":
        c = factor.clamp(0.0, 1.0)
        return c * c * (3.0 - 2.0 * c)
    if interpolation_type == "SMOOTHERSTEP":
        c = factor.clamp(0.0, 1.0)
        return c * c * c * (c * (c * 6.0 - 15.0) + 10.0)
    if interpolation_type == "STEPPED":
        pos = steps > 0.0
        safe_steps = torch.where(pos, steps, torch.ones_like(steps))
        stepped = torch.floor(factor * (steps + 1.0)) / safe_steps
        return torch.where(pos, stepped, torch.zeros_like(stepped))
    raise NotImplementedError(
        f"MapRange interpolation_type {interpolation_type!r} not implemented"
    )


def _map_range(value, from_min, from_max, to_min, to_max, steps,
               interpolation_type, clamp, degenerate_zero=False):
    factor = _safe_factor(value, from_min, from_max)
    t = _interp_factor(factor, steps, interpolation_type)
    out = to_min + t * (to_max - to_min)
    if degenerate_zero:
        # EEVEE's scalar GLSL returns 0.0 when FromMin == FromMax. Whether the
        # clamp below then applies to that 0 is the caller's call: on the FLOAT
        # path Blender links clamp_range only for LINEAR/STEPPED, so the caller
        # passes clamp=False for SMOOTHSTEP/SMOOTHERSTEP and the 0 stays raw.
        out = torch.where(from_max - from_min == 0, torch.zeros_like(out), out)
    if clamp:
        lo = torch.minimum(to_min, to_max)
        hi = torch.maximum(to_min, to_max)
        out = torch.maximum(torch.minimum(out, hi), lo)
    return out


def _has_spatial_field(*socket_values) -> bool:
    """Whether any active socket value is an executor ``(H,W,C)`` field.

    Unlinked parameters and constant-folded upstream nodes stay rank <= 1;
    texture/geometry-driven values carry the two spatial dimensions. This is
    the observable distinction Blender itself makes between its CPU constant
    folder and the varying GPU Map Range implementation. Callers pass only the
    socket family selected by ``data_type``: Blender ignores links retained on
    the node's hidden, inactive family.
    """
    return any(torch.is_tensor(v) and v.dim() >= 3 for v in socket_values)


@register("ShaderNodeMapRange")
def map_range(inputs, props, ctx):
    interpolation_type = props.get("interpolation_type", "LINEAR")
    clamp = props.get("clamp", True)
    data_type = props.get("data_type", "FLOAT")

    if data_type == "FLOAT_VECTOR":
        value = inputs.get("Vector", torch.zeros(3))
        from_min = inputs.get("From_Min_FLOAT3", torch.zeros(3))
        from_max = inputs.get("From_Max_FLOAT3", torch.ones(3))
        to_min = inputs.get("To_Min_FLOAT3", torch.zeros(3))
        to_max = inputs.get("To_Max_FLOAT3", torch.ones(3))
        steps = inputs.get("Steps_FLOAT3", torch.full((3,), 4.0))
        out = _map_range(value, from_min, from_max, to_min, to_max, steps,
                         interpolation_type, clamp)
        return {"Vector": out}

    if data_type != "FLOAT":
        raise NotImplementedError(
            f"MapRange data_type {data_type!r} not implemented"
        )

    value = inputs.get("Value", torch.ones(1))
    from_min = inputs.get("From Min", torch.zeros(1))
    from_max = inputs.get("From Max", torch.ones(1))
    to_min = inputs.get("To Min", torch.zeros(1))
    to_max = inputs.get("To Max", torch.ones(1))
    steps = inputs.get("Steps", torch.full((1,), 4.0))
    varying = _has_spatial_field(
        value, from_min, from_max, to_min, to_max, steps,
    )
    # Blender adds the FLOAT clamp_range GPU link only for LINEAR/STEPPED;
    # SMOOTHSTEP/SMOOTHERSTEP get no link, so their degenerate 0.0 is never
    # clamped (verified against EEVEE; see module docstring).
    clamp_result = clamp and interpolation_type in ("LINEAR", "STEPPED")
    out = _map_range(value, from_min, from_max, to_min, to_max, steps,
                     interpolation_type, clamp_result, degenerate_zero=varying)
    return {"Result": out}
