"""Converter nodes. Math for now (the canonical filter-type node)."""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register


def _safe_div(a, b):
    nz = b != 0
    return torch.where(nz, a / torch.where(nz, b, torch.ones_like(b)), torch.zeros_like(a))


def _smooth_min(a, b, c):
    lo = torch.minimum(a, b)
    safe_c = torch.where(c == 0, torch.ones_like(c), c)
    h = (c - (a - b).abs()).clamp(min=0.0) / safe_c
    return torch.where(c == 0, lo, lo - h * h * h * c * (1.0 / 6.0))


def _pingpong(a, b):
    safe = torch.where(b == 0, torch.ones_like(b), b)
    t = (a - b) / (safe * 2.0)
    frac = t - torch.floor(t)
    return torch.where(b == 0, torch.zeros_like(a + b), (frac * b * 2.0 - b).abs())


def _wrap(a, b, c):
    rng = b - c
    safe = torch.where(rng == 0, torch.ones_like(rng), rng)
    return torch.where(rng == 0, c, a - rng * torch.floor((a - c) / safe))


def _floored_mod(a, b):
    safe = torch.where(b == 0, torch.ones_like(b), b)
    return torch.where(b == 0, torch.zeros_like(a + b), a - torch.floor(a / safe) * b)


def _snap(a, b):
    safe = torch.where(b == 0, torch.ones_like(b), b)
    return torch.where(b == 0, torch.zeros_like(a + b), torch.floor(a / safe) * b)


def compatible_pow(x, y):
    """EEVEE's GLSL ``compatible_pow`` (gpu_shader_common_math_utils.glsl),
    componentwise and verified against varying-input EEVEE 5.1 renders:

        y == 0            -> 1  (including 0^0 and negative bases)
        x < 0             -> mod(-y, 2) == 0 ? pow(-x, y) : -pow(-x, y)
                             (even integer exponents are positive; odd integers
                             *and every non-integer exponent* flip the sign)
        x == 0 (y != 0)   -> 0  (including negative exponents)
        otherwise         -> pow(x, y)

    Gradient hygiene: the discarded branches are computed on guarded inputs
    (double-where) so they never emit NaN/inf grads; active branches carry the
    true derivative of the GLSL expression.
    """
    x_safe = torch.where(x == 0, torch.ones_like(x), x)
    mag = x_safe.abs().pow(y)
    even = torch.remainder(-y, 2.0) == 0  # GLSL mod(-y, 2.0) == 0
    signed = torch.where((x < 0) & ~even, -mag, mag)
    out = torch.where(x == 0, torch.zeros_like(signed), signed)
    return torch.where(y == 0, torch.ones_like(out), out)


def _power(a, b):
    """EEVEE's GLSL ``math_power``: ``compatible_pow(a, b)`` for ``a >= 0``;
    for ``a < 0`` the exponent must be within 0.001 of an integer (then it is
    rounded and fed to ``compatible_pow``), otherwise the result is 0.
    """
    fraction = torch.remainder(b.abs(), 1.0)
    near_int = (fraction > 0.999) | (fraction < 0.001)
    b_eff = torch.where(a < 0, torch.floor(b + 0.5), b)
    out = compatible_pow(a, b_eff)
    valid = (a >= 0) | near_int
    return torch.where(valid, out, torch.zeros_like(out))


def _logarithm(a, b):
    """EEVEE's GLSL ``math_logarithm``: ``log(a)/log(b)`` when ``a > 0`` and
    ``b > 0``, else 0. Guarded inputs keep discarded-branch grads finite; the
    genuine ``b == 1`` pole is preserved (GLSL divides by zero there too).
    """
    valid = (a > 0) & (b > 0)
    safe_a = torch.where(valid, a, torch.ones_like(a))
    safe_b = torch.where(valid, b, torch.full_like(b, 2.0))
    out = torch.log(safe_a) / torch.log(safe_b)
    return torch.where(valid, out, torch.zeros_like(out))


def _arcsine(a):
    """EEVEE's GLSL ``math_arcsine``: ``asin(a)`` for ``|a| <= 1``, else 0
    (Cycles clamps instead; EEVEE is the oracle)."""
    inside = (a >= -1.0) & (a <= 1.0)
    safe_a = torch.where(inside, a, torch.zeros_like(a))
    return torch.where(inside, torch.asin(safe_a), torch.zeros_like(a))


def _arccosine(a):
    """EEVEE's GLSL ``math_arccosine``: ``acos(a)`` for ``|a| <= 1``, else 0."""
    inside = (a >= -1.0) & (a <= 1.0)
    safe_a = torch.where(inside, a, torch.zeros_like(a))
    return torch.where(inside, torch.acos(safe_a), torch.zeros_like(a))


# Blender Math operations on scalar fields (..., 1). Per the design (D7) we use
# plain torch ops -- no smooth surrogates; gradients are whatever autograd gives.
_MATH = {
    "ADD": lambda a, b, c: a + b,
    "SUBTRACT": lambda a, b, c: a - b,
    "MULTIPLY": lambda a, b, c: a * b,
    "DIVIDE": lambda a, b, c: _safe_div(a, b),
    "MULTIPLY_ADD": lambda a, b, c: a * b + c,
    "POWER": lambda a, b, c: _power(a, b),
    "LOGARITHM": lambda a, b, c: _logarithm(a, b),
    "SQRT": lambda a, b, c: a.clamp(min=0).sqrt(),
    "INVERSE_SQRT": lambda a, b, c: a.clamp(min=1e-12).rsqrt(),
    "ABSOLUTE": lambda a, b, c: a.abs(),
    "EXPONENT": lambda a, b, c: torch.exp(a),
    "MINIMUM": lambda a, b, c: torch.minimum(a, b),
    "MAXIMUM": lambda a, b, c: torch.maximum(a, b),
    "LESS_THAN": lambda a, b, c: (a < b).to(a.dtype),
    "GREATER_THAN": lambda a, b, c: (a > b).to(a.dtype),
    "SIGN": lambda a, b, c: torch.sign(a),
    "ROUND": lambda a, b, c: torch.round(a),
    "FLOOR": lambda a, b, c: torch.floor(a),
    "CEIL": lambda a, b, c: torch.ceil(a),
    "FRACT": lambda a, b, c: a - torch.floor(a),
    "MODULO": lambda a, b, c: torch.where(b != 0, torch.fmod(a, torch.where(b != 0, b, torch.ones_like(b))), torch.zeros_like(a)),
    "SINE": lambda a, b, c: torch.sin(a),
    "COSINE": lambda a, b, c: torch.cos(a),
    "TANGENT": lambda a, b, c: torch.tan(a),
    "ARCTAN2": lambda a, b, c: torch.atan2(a, b),
    "COMPARE": lambda a, b, c: ((a - b).abs() <= c.clamp(min=1e-5)).to(a.dtype),
    "SMOOTH_MIN": lambda a, b, c: _smooth_min(a, b, c),
    "SMOOTH_MAX": lambda a, b, c: -_smooth_min(-a, -b, c),
    "TRUNC": lambda a, b, c: torch.trunc(a),
    "FLOORED_MODULO": lambda a, b, c: _floored_mod(a, b),
    "WRAP": lambda a, b, c: _wrap(a, b, c),
    "SNAP": lambda a, b, c: _snap(a, b),
    "PINGPONG": lambda a, b, c: _pingpong(a, b),
    "ARCSINE": lambda a, b, c: _arcsine(a),
    "ARCCOSINE": lambda a, b, c: _arccosine(a),
    "ARCTANGENT": lambda a, b, c: torch.atan(a),
    "SINH": lambda a, b, c: torch.sinh(a),
    "COSH": lambda a, b, c: torch.cosh(a),
    "TANH": lambda a, b, c: torch.tanh(a),
    "RADIANS": lambda a, b, c: a * (torch.pi / 180.0),
    "DEGREES": lambda a, b, c: a * (180.0 / torch.pi),
}


@register("ShaderNodeMath")
def math_node(inputs, props, ctx):
    a = inputs.get("Value")
    b = inputs.get("Value_001")
    c = inputs.get("Value_002")
    zero = torch.zeros(1)
    a = zero if a is None else a
    b = zero if b is None else b
    c = zero if c is None else c

    op = props.get("operation", "ADD")
    fn = _MATH.get(op)
    if fn is None:
        raise NotImplementedError(f"ShaderNodeMath operation {op!r} not implemented yet")
    out = fn(a, b, c)
    if props.get("use_clamp", False):
        out = out.clamp(0.0, 1.0)
    return {"Value": out}
