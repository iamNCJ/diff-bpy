"""Vector converter shader nodes (VectorMath)."""

from __future__ import annotations

import torch

from .converter import compatible_pow
from .registry import register


def _safe_div(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Componentwise division that returns 0 where the divisor is 0.

    Mirrors Blender's ``safe_divide`` semantics and keeps the autograd graph
    intact for the non-zero divisor path.
    """
    safe_b = torch.where(b == 0, torch.ones_like(b), b)
    return torch.where(b == 0, torch.zeros_like(a + b), a / safe_b)


def _length(v: torch.Tensor) -> torch.Tensor:
    """Euclidean norm over the trailing channel dim, kept as ``(...,1)``."""
    return torch.linalg.vector_norm(v, dim=-1, keepdim=True)


def _safe_normalize(v: torch.Tensor) -> torch.Tensor:
    """Normalize a vector, returning the zero vector for zero-length input.

    Blender's VectorMath ``NORMALIZE`` uses ``safe_normalize`` which maps the
    zero vector to itself instead of producing NaNs.
    """
    length = _length(v)
    safe_len = torch.where(length == 0, torch.ones_like(length), length)
    return torch.where(length == 0, torch.zeros_like(v), v / safe_len)


def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Dot product over the trailing channel dim, kept as ``(...,1)``."""
    return (a * b).sum(dim=-1, keepdim=True)


@register("ShaderNodeVectorMath")
def vector_math(inputs, props, ctx):
    """Blender Vector Math node.

    Inputs are vectors (``(...,3)``) except ``Scale`` which is a scalar
    (``(...,1)``). The operation is selected by the ``operation`` enum.

    The node exposes two outputs: ``Vector`` (vec3) and ``Value`` (scalar).
    For vector-producing operations the ``Value`` output is set to ``0`` and for
    scalar-producing operations (``DOT_PRODUCT``, ``DISTANCE``, ``LENGTH``) the
    ``Vector`` output is set to the zero vector. This matches Blender, where the
    unused socket of the node always carries those constants.

    All operations use plain torch ops and stay differentiable on the
    non-degenerate path. Piecewise-constant operations (``ROUND``, ``FLOOR``,
    ``CEIL``, ``FRACTION``, ``SNAP``, ``MODULO``, ``WRAP``) keep the autograd graph intact
    but have zero gradient almost everywhere, exactly like Blender's GPU code.
    """
    op = props.get("operation", "ADD")

    a = inputs.get("Vector")
    b = inputs.get("Vector_001")
    c = inputs.get("Vector_002")
    scale = inputs.get("Scale")

    # Resolve a reference tensor to size up missing optional inputs.
    ref = None
    for cand in (a, b, c):
        if cand is not None:
            ref = cand
            break

    def gv(x):
        """Default a missing vector input to a zero vec3, broadcast-friendly."""
        if x is not None:
            return x
        if ref is not None:
            return torch.zeros_like(ref)
        return torch.zeros(1, 3)

    a = gv(a)
    b = gv(b)
    c = gv(c)

    if scale is None:
        base = ref if ref is not None else a
        scale = torch.ones(*base.shape[:-1], 1, dtype=base.dtype, device=base.device)

    # Defaults: zero vector and zero scalar. Each branch overrides exactly one.
    vec = torch.zeros_like(a)
    val = torch.zeros(*a.shape[:-1], 1, dtype=a.dtype, device=a.device)

    if op == "ADD":
        vec = a + b
    elif op == "SUBTRACT":
        vec = a - b
    elif op == "MULTIPLY":
        vec = a * b
    elif op == "DIVIDE":
        vec = _safe_div(a, b)
    elif op == "CROSS_PRODUCT":
        # torch.linalg.cross requires both inputs to have the same ndim, but a
        # linked per-pixel field ``(H, W, 3)`` crossed with an unlinked socket
        # default ``(3,)`` legitimately mixes ndims. Broadcast to a common
        # shape first (a no-op when shapes already match, autograd-safe).
        a_bc, b_bc = torch.broadcast_tensors(a, b)
        vec = torch.linalg.cross(a_bc, b_bc, dim=-1)
    elif op == "PROJECT":
        len_sq = _dot(b, b)
        safe_len_sq = torch.where(len_sq == 0, torch.ones_like(len_sq), len_sq)
        proj = (_dot(a, b) / safe_len_sq) * b
        vec = torch.where(len_sq == 0, torch.zeros_like(proj), proj)
    elif op == "REFLECT":
        # Blender reflects A about the normalized B: a - 2*dot(a, n)*n.
        n = _safe_normalize(b)
        vec = a - 2.0 * _dot(a, n) * n
    elif op == "DOT_PRODUCT":
        val = _dot(a, b)
    elif op == "DISTANCE":
        val = _length(a - b)
    elif op == "LENGTH":
        val = _length(a)
    elif op == "SCALE":
        vec = a * scale
    elif op == "NORMALIZE":
        vec = _safe_normalize(a)
    elif op == "ABSOLUTE":
        vec = torch.abs(a)
    elif op == "MINIMUM":
        vec = torch.minimum(a, b)
    elif op == "MAXIMUM":
        vec = torch.maximum(a, b)
    elif op == "ROUND":
        # New in Blender 5.1. Round-to-nearest per component; torch.round matches
        # the Math node's ROUND (converter.py). Half-integer ties differ from C's
        # roundf only on measure-zero inputs, exactly like the Math node.
        vec = torch.round(a)
    elif op == "FLOOR":
        vec = torch.floor(a)
    elif op == "CEIL":
        vec = torch.ceil(a)
    elif op == "FRACTION":
        vec = a - torch.floor(a)
    elif op == "MODULO":
        # Double-where: fmod's backward multiplies by -trunc(a/b), which is
        # inf/NaN at b == 0 even though torch.where discards the value, so the
        # divisor itself must be guarded (same pattern as the scalar MODULO).
        safe_b = torch.where(b == 0, torch.ones_like(b), b)
        vec = torch.where(b == 0, torch.zeros_like(a + b), torch.fmod(a, safe_b))
    elif op == "WRAP":
        # Componentwise wrap into [c, b); identity to c when range is 0.
        rng = b - c
        safe_rng = torch.where(rng == 0, torch.ones_like(rng), rng)
        wrapped = a - rng * torch.floor((a - c) / safe_rng)
        vec = torch.where(rng == 0, c, wrapped)
    elif op == "SNAP":
        vec = torch.where(b == 0, torch.zeros_like(a + b), torch.floor(_safe_div(a, b)) * b)
    elif op == "SINE":
        vec = torch.sin(a)
    elif op == "COSINE":
        vec = torch.cos(a)
    elif op == "TANGENT":
        vec = torch.tan(a)
    elif op == "MULTIPLY_ADD":
        vec = a * b + c
    elif op == "POWER":
        # EEVEE's GLSL calls componentwise compatible_pow directly (no
        # negative-base/non-integer-exponent zeroing, unlike the scalar Math
        # node): verified against a varying-input EEVEE render,
        # (-2,-2,4)^(3,0.5,0.5) = (-8, -1.41421, 2).
        vec = compatible_pow(a, b)
    elif op == "SIGN":
        vec = torch.sign(a)
    elif op == "REFRACT":
        n = _safe_normalize(b)
        dni = _dot(n, a)
        k = 1.0 - scale * scale * (1.0 - dni * dni)
        refr = scale * a - (scale * dni + torch.sqrt(k.clamp(min=0.0))) * n
        vec = torch.where(k < 0, torch.zeros_like(a), refr)
    elif op == "FACEFORWARD":
        vec = torch.where(_dot(c, b) < 0, a, -a)
    else:
        # Unknown operation: pass the first vector through unchanged.
        vec = a

    return {"Vector": vec, "Value": val}
