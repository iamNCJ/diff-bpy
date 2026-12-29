"""Tangent node (``ShaderNodeTangent``).

Emits the surface *tangent* used by anisotropic shading. The node has two enum
properties and a single ``Tangent`` vector output:

* ``direction_type`` -- ``UV_MAP`` or ``RADIAL``.
* ``axis``           -- ``X`` / ``Y`` / ``Z`` (only consulted for ``RADIAL``).

Blender 5.0 EEVEE semantics on the canonical flat plane (verified empirically;
see ``tests/nodes/test_tangent.py``):

``UV_MAP``
    The tangent follows the direction of increasing UV ``u``. The canonical
    plane carries the standard UV layout, so this is ``+X = (1, 0, 0)``
    everywhere, independent of ``axis``.

``RADIAL``
    A swirl tangent that circles the chosen ``axis`` through the object's
    *Generated* texture space. Blender builds a raw radial direction from the
    Generated coordinate ``g in [0,1]^3`` (centered at ``0.5``)::

        axis X:  B = ( 0,         -(g.z - 0.5),  (g.y - 0.5) )
        axis Y:  B = ( (g.z-0.5),  0,           -(g.x - 0.5) )
        axis Z:  B = (-(g.y-0.5),  (g.x - 0.5),  0           )

    then projects ``B`` onto the surface tangent plane (removing the component
    along the geometric normal ``N``) and normalizes:

        T = safe_normalize( B - (B . N) N )

    The projection is what makes a tangent: the result is guaranteed to lie in
    the surface plane. On the flat plane the Generated z-extent is degenerate
    (``g.z == 0.5`` everywhere), so:

    * ``axis Z`` -> ``B`` already lies in the XY plane (which *is* the tangent
      plane, since ``N = +Z``); the projection is a no-op and ``T`` is the
      familiar rotational field around the plane centre.
    * ``axis X`` / ``axis Y`` -> ``B`` is purely along ``+Z`` / a Z-aligned
      direction (its in-plane part vanishes because ``g.z - 0.5 == 0``), so the
      projection removes everything and ``T == (0, 0, 0)``. EEVEE returns the
      same zero vector here -- there is no in-plane radial direction about an
      in-plane axis on a flat surface.

Differentiability: ``UV_MAP`` is a constant (zero gradient). ``RADIAL`` is a
smooth function of the Generated coordinate, but the canonical tracer treats the
Generated grid as a fixed context buffer, so there is no differentiable input
socket on this node -- the output is data-driven, not parameter-driven. The
forward is nonetheless plain torch and keeps the autograd graph intact; the only
non-smooth point is the ``safe_normalize`` cusp at the plane centre / for the
degenerate X/Y axes, which is guarded to return the zero vector (matching
Blender's ``safe_normalize``).
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register


def _safe_normalize(v: torch.Tensor) -> torch.Tensor:
    """Normalize over the trailing channel dim; return 0 for zero-length input.

    Mirrors Blender's ``safe_normalize``: a degenerate (zero-length) vector maps
    to the zero vector instead of producing NaNs. The autograd graph is kept
    intact on the non-degenerate path.
    """
    length = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    safe_len = torch.where(length == 0, torch.ones_like(length), length)
    return torch.where(length == 0, torch.zeros_like(v), v / safe_len)


def _radial_basis(generated: torch.Tensor, axis: str) -> torch.Tensor:
    """Raw (un-projected) radial direction about ``axis`` from Generated coords.

    ``generated`` is a ``(..., 3)`` field in ``[0, 1]``; the swirl is built about
    its centre ``0.5``. See the module docstring for the per-axis expressions.
    """
    gx = generated[..., 0] - 0.5
    gy = generated[..., 1] - 0.5
    gz = generated[..., 2] - 0.5
    zero = torch.zeros_like(gx)
    if axis == "X":
        return torch.stack([zero, -gz, gy], dim=-1)
    if axis == "Y":
        return torch.stack([gz, zero, -gx], dim=-1)
    # axis == "Z"
    return torch.stack([-gy, gx, zero], dim=-1)


@register("ShaderNodeTangent")
def tangent(inputs, props, ctx):
    """Blender Tangent node; see the module docstring for conventions.

    Ignores ``inputs`` (the node has none) and reads the canonical-plane
    geometry from ``ctx``. Returns ``{"Tangent": (..., 3)}`` -- a unit
    (or zero) tangent vector in world space.
    """
    direction_type = props.get("direction_type", "RADIAL")
    axis = props.get("axis", "Z")

    if direction_type == "UV_MAP":
        # Tangent follows increasing UV u; on the canonical plane that is +X.
        if ctx is not None and getattr(ctx, "uv", None) is not None:
            shape = (*ctx.uv.shape[:-1], 3)
            out = torch.zeros(shape, dtype=ctx.uv.dtype, device=ctx.uv.device)
        else:
            out = torch.zeros(3)
        out[..., 0] = 1.0
        return {"Tangent": out}

    if direction_type != "RADIAL":  # pragma: no cover - schema restricts the enum
        raise NotImplementedError(
            f"ShaderNodeTangent direction_type {direction_type!r} not implemented"
        )

    # RADIAL: build the raw swirl from the Generated coordinate, project it onto
    # the surface tangent plane (remove the normal component), then normalize.
    if ctx is not None and getattr(ctx, "generated", None) is not None:
        generated = ctx.generated
        normal = ctx.normal
    else:
        # No geometry context: degenerate Generated (all 0.5) -> zero radial.
        generated = torch.full((3,), 0.5)
        normal = torch.tensor([0.0, 0.0, 1.0])

    basis = _radial_basis(generated, axis).to(generated.dtype)
    normal = normal.to(basis.dtype)
    # Project onto the tangent plane: B - (B . N) N.
    along_n = (basis * normal).sum(dim=-1, keepdim=True)
    in_plane = basis - along_n * normal
    out = _safe_normalize(in_plane)
    return {"Tangent": out}
