"""Geometry input node (``ShaderNodeNewGeometry``).

Blender's *Geometry* node exposes the per-fragment geometric quantities that a
shader can read from the surface being shaded.  On the canonical diff-bpy
flat-plane scene most of these reduce to simple constants or to fields that are
already available on the :class:`ShadingContext`.

Outputs (Blender socket identifiers):

* ``Position``           -- world-space surface position (``ctx.position``).
* ``Normal``            -- shading normal; ``+Z`` on the flat plane (``ctx.normal``).
* ``Tangent``           -- radial-Z tangent from the *Generated* coordinate.
  EEVEE's ``node_geometry`` computes this as ``tangent_orco_z`` + ``node_tangent``
  (Cycles: ``primitive_tangent``), i.e. the raw swirl
  ``(-(g.y - 0.5), g.x - 0.5, 0)`` projected onto the tangent plane and
  safe-normalized -- identical to ``ShaderNodeTangent`` in ``RADIAL``/``Z`` mode
  (see :mod:`diff_bpy.nodes.tangent`, oracle-verified). On the canonical plane
  this is the rotational field around the plane centre, *not* a constant.
* ``True Normal``        -- geometric normal; identical to ``Normal`` here.
* ``Incoming``          -- unit vector from the surface toward the camera
  (``ctx.view``, i.e. ``+Z`` under the orthographic camera).
* ``Parametric``         -- parametric surface coordinates; approximated by the
  UV field (extended to 3 channels) on the flat plane.
* ``Backfacing``         -- ``1`` for back faces, ``0`` otherwise.  The plane is
  front-facing toward the camera, so this is ``0``.
* ``Pointiness``         -- local curvature measure in ``[0, 1]``; ``0.5`` for a
  perfectly flat surface.
* ``Random Per Island``   -- per-island random value; ``0`` with no island data.

The node has no inputs and no properties; it reads the shading context only.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register
from diff_bpy.nodes.tangent import _radial_basis, _safe_normalize


@register("ShaderNodeNewGeometry")
def new_geometry(inputs, props, ctx):
    """Forward for the *Geometry* node on the flat-plane scene."""

    position = ctx.position          # (H, W, 3)
    normal = ctx.normal             # (H, W, 3), +Z
    view = ctx.view                 # (H, W, 3), +Z

    # A scalar field matching the spatial shape of the context with a trailing
    # channel dimension of 1.  ``ctx.position`` is ``(..., 3)``; slice one
    # channel to inherit dtype/device and the leading shape.
    zeros_scalar = torch.zeros_like(position[..., :1])   # (H, W, 1)

    # Tangent: EEVEE/Cycles derive the Geometry node's tangent from the
    # Generated (orco) coordinate as the radial swirl about the Z axis --
    # exactly the ShaderNodeTangent RADIAL/Z path. Build the raw basis
    # (-(g.y - 0.5), g.x - 0.5, 0), project it onto the tangent plane and
    # safe-normalize (zero vector at the degenerate plane centre, no NaNs).
    basis = _radial_basis(ctx.generated, "Z").to(position.dtype)
    along_n = (basis * normal).sum(dim=-1, keepdim=True)
    tangent = _safe_normalize(basis - along_n * normal)

    # Parametric coordinates: extend UV (..., 2) to (..., 3) with a zero W.
    parametric = torch.cat([ctx.uv, torch.zeros_like(ctx.uv[..., :1])], dim=-1)

    return {
        "Position": position,
        "Normal": normal,
        "Tangent": tangent,
        "True Normal": normal,
        "Incoming": view,
        "Parametric": parametric,
        # Front-facing toward the camera.
        "Backfacing": zeros_scalar,
        # Flat surface -> neutral pointiness.
        "Pointiness": zeros_scalar + 0.5,
        # No island data available -> Blender default.
        "Random Per Island": zeros_scalar,
    }
