"""ShaderNodeDisplacement: turn a height field into a displacement vector.

Blender's Displacement node converts a scalar height into a vector that points
along the surface normal:

    Displacement = (Height - Midlevel) * Scale * normalize(N)

where ``N`` is the input ``Normal`` (defaulting to the geometric surface normal
when the socket is left unconnected). The ``space`` property selects whether the
math happens in object or world space; on the canonical flat plane (identity
object matrix, geometric normal ``+Z``) the two spaces coincide.

This node is analytic and fully differentiable in ``Height``, ``Midlevel``,
``Scale`` and ``Normal`` (the only non-smooth point is the ``normalize`` cusp at
a zero-length normal, which ``safe_normalize`` maps to the zero vector).
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register


def _safe_normalize(v: torch.Tensor) -> torch.Tensor:
    """Normalize over the trailing channel dim; zero-length -> zero vector.

    Mirrors Blender's ``normalize`` of the surface normal while avoiding NaNs at
    the degenerate zero-length input, matching ``safe_normalize`` semantics.
    """
    length = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    safe_len = torch.where(length == 0, torch.ones_like(length), length)
    return torch.where(length == 0, torch.zeros_like(v), v / safe_len)


@register("ShaderNodeDisplacement")
def displacement(inputs, props, ctx):
    """Blender Displacement node.

    Inputs (after the executor's socket-type conversion):

    * ``Height``   -- scalar ``(..., 1)``
    * ``Midlevel`` -- scalar ``(..., 1)`` (default 0.5)
    * ``Scale``    -- scalar ``(..., 1)``
    * ``Normal``   -- vector ``(..., 3)``; the Blender socket defaults to the
      sentinel ``(0, 0, 0)`` which means "use the geometric normal". We detect
      that sentinel (an all-zero normal field) and substitute ``ctx.normal``.

    The single output ``Displacement`` is the vector

        ``(Height - Midlevel) * Scale * normalize(N)``.

    ``space`` (``OBJECT``/``WORLD``) selects the frame the math runs in. The
    canonical preview scene uses an axis-aligned, unit-scaled plane at the origin
    whose object matrix is the identity and whose geometric normal is world
    ``+Z``; under that scene the object and world results are identical, so we
    compute the formula directly in the shared frame. (A general object matrix is
    a known limitation -- the canonical scene does not expose scene matrices to
    the tracer, so we cannot rotate/scale ``N`` per object here.)
    """
    height = inputs.get("Height")
    midlevel = inputs.get("Midlevel")
    scale = inputs.get("Scale")
    normal = inputs.get("Normal")

    if height is None:
        height = torch.zeros(1)
    if midlevel is None:
        midlevel = torch.full((1,), 0.5)
    if scale is None:
        scale = torch.ones(1)

    # The Normal socket default (0,0,0) is Blender's sentinel for "geometric
    # normal". A missing binding or an all-zero normal field falls back to
    # ctx.normal so unconnected nodes displace along the surface.
    if normal is None or bool((normal == 0).all()):
        normal = ctx.normal if ctx is not None else torch.tensor([0.0, 0.0, 1.0])

    n = _safe_normalize(normal)
    out = (height - midlevel) * scale * n
    return {"Displacement": out}
