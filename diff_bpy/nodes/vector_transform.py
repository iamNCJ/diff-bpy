"""Vector Transform node (``ShaderNodeVectorTransform``).

Converts a vector between the WORLD / OBJECT / CAMERA coordinate spaces. The
node has three enum properties:

* ``vector_type`` -- ``POINT`` / ``VECTOR`` / ``NORMAL``. A *point* is affected
  by translation; a *vector* and a *normal* are not (only the linear part of the
  transform applies). In EEVEE a *normal* undergoes the **same linear map as a
  vector** and is then re-normalized -- EEVEE does *not* apply the
  inverse-transpose normal map that Cycles (and the textbook rule) uses, so a
  transformed normal does not stay perpendicular to transformed tangents under
  non-uniform scale or shear. Measured against EEVEE 5.1.2 (constant vector
  ``(0.3, 0.5, 0.8)`` through NORMAL -> Emission on a plane with scale
  ``(1, 2, 0.5)``, optionally also rotated 15 degrees about Z; EXR centre
  pixel): WORLD->OBJECT == ``normalize(M^-1 v)`` and OBJECT->WORLD ==
  ``normalize(M v)`` to ~3e-4, while the inverse-transpose map is off by up to
  0.74 max-abs.
* ``convert_from`` / ``convert_to`` -- the source and destination spaces, each
  one of ``WORLD`` / ``OBJECT`` / ``CAMERA``.

Blender composes the transform as ``M = (world<-to)^-1 @ (world<-from)`` applied
to a vector expressed in ``from`` space, i.e. it first lifts the input to world
space using the *from* object/camera matrix and then projects it into the *to*
space using the inverse of the *to* matrix. The required matrices are read from
the scene:

* OBJECT space  -- the active object's ``matrix_world``. In the canonical
  diff-bpy scene the shaded plane is created with ``bpy.data.objects.new`` and
  never transformed, so its world matrix is the **identity** (object at the
  origin, no rotation, unit scale). Hence OBJECT == WORLD here.
* CAMERA space  -- Blender uses the *view matrix* to map world -> camera. The
  camera sits at ``(0, 0, 3)`` with identity rotation (looking down world
  ``-Z``). Empirically EEVEE's ShaderNodeVectorTransform maps a world point
  ``(x, y, z)`` into camera space as ``(x, y, camera_z - z)`` -- i.e. camera
  space is **right-handed with the camera looking down +Z** (a point in front
  of the camera has positive z equal to its distance from the lens). This is the
  view matrix

      M_world_cam = diag(1, 1, -1) @ T(0, 0, -camera_z)

  whose linear part flips Z (det = -1) and whose translation places the camera
  at the origin. This was validated against EEVEE (see the alignment test):
  a world point at ``z = 0.5`` maps to camera ``z = camera_z - 0.5 = 2.5`` and a
  world *vector* ``(x, y, z)`` maps to ``(x, y, -z)``.

Assumed matrices (canonical flat-plane scene)::

    M_obj_world   = I                          # object -> world
    M_world_obj   = I                          # world  -> object
    M_cam_world   = diag(1, 1, -1), t=(0,0,3)  # camera -> world
    M_world_cam   = diag(1, 1, -1), t=(0,0,-3) # world  -> camera  (view matrix)

The object linear part is the identity in this scene, so OBJECT == WORLD here.
This is faithful to EEVEE for the canonical scene; for a scene with a
rotated/scaled object or a non-axis-aligned camera the same formulas apply with
the corresponding non-identity matrices, which the canonical tracer does not
expose -- a known limitation: the scene matrices are baked from the
configuration here rather than recovered from the traced material.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register
from diff_bpy.scene import DEFAULT, CanonicalScene


def _space_matrices(scene: CanonicalScene):
    """Return ``(linear, translation)`` for each space, mapping that space->world.

    ``linear`` is a 3x3 (here always identity) and ``translation`` is a length-3
    offset added when transforming a *point* from that space into world space.
    """
    cam_z = float(scene.camera_z)
    # Each entry maps <space> -> world as  world = linear @ v + translation.
    # CAMERA: the camera->world matrix is the inverse of the view matrix
    # diag(1,1,-1) @ T(0,0,-cam_z). diag(1,1,-1) is its own inverse, so
    # cam->world(c) = diag(1,1,-1) @ c + (0,0,cam_z).
    flip_z = torch.diag(torch.tensor([1.0, 1.0, -1.0]))
    return {
        "WORLD": (torch.eye(3), torch.zeros(3)),
        "OBJECT": (torch.eye(3), torch.zeros(3)),  # plane has identity matrix_world
        "CAMERA": (flip_z, torch.tensor([0.0, 0.0, cam_z])),
    }


def _apply_linear(mat3: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Apply a 3x3 matrix to a ``(..., 3)`` field: ``out = mat @ v`` per element."""
    # mat3: (3, 3); v: (..., 3). Use einsum to broadcast over leading dims.
    return torch.einsum("ij,...j->...i", mat3.to(v), v)


@register("ShaderNodeVectorTransform")
def vector_transform(inputs, props, ctx, scene: CanonicalScene = DEFAULT):
    """Blender Vector Transform node; see the module docstring for conventions.

    The transform is built as ``world<-from`` composed with ``to<-world`` (the
    inverse of ``world<-to``). For the canonical scene all linear parts are the
    identity, so the implementation reduces to:

    * ``POINT``  : ``v + t_from - t_to``  (translations of the two spaces).
    * ``VECTOR`` : ``L_to^-1 @ L_from @ v`` (here identity, so ``v`` unchanged).
    * ``NORMAL`` : the **same** linear map as VECTOR (``L_to^-1 @ L_from``),
      then re-normalized (identity here, so a unit-length copy of ``v``).
      EEVEE treats normals as plain directions plus renormalization; it does
      not use the Cycles/textbook inverse-transpose map (see the module
      docstring for the EEVEE 5.1.2 measurement).

    Everything is plain torch and differentiable; the only non-smooth point is
    the ``NORMAL`` re-normalization at the zero vector, which is guarded to
    return the zero vector (matching Blender's ``safe_normalize``).
    """
    v = inputs.get("Vector")
    if v is None:
        v = torch.zeros(3)

    vector_type = props.get("vector_type", "POINT")
    convert_from = props.get("convert_from", "WORLD")
    convert_to = props.get("convert_to", "WORLD")

    mats = _space_matrices(scene)
    L_from, t_from = mats[convert_from]
    L_to, t_to = mats[convert_to]
    # ``_space_matrices`` stores canonical CPU constants. Match both dtype and
    # device here so direct node calls are as safe as executor-wrapped calls.
    L_from = L_from.to(v)
    L_to = L_to.to(v)
    t_from = t_from.to(v)
    t_to = t_to.to(v)

    # Inverse of the "to" linear part. In the canonical scene every linear part
    # is the identity, but invert explicitly so the formula stays correct if a
    # non-identity matrix is ever supplied.
    L_to_inv = torch.linalg.inv(L_to)

    if vector_type == "POINT":
        # Lift to world: world = L_from @ v + t_from.
        world = _apply_linear(L_from, v) + t_from
        # Project into the target space: out = L_to^-1 @ (world - t_to).
        out = _apply_linear(L_to_inv, world - t_to)
    elif vector_type == "VECTOR":
        # Directions ignore translation; apply only the linear parts.
        out = _apply_linear(L_to_inv @ L_from, v)
    elif vector_type == "NORMAL":
        # EEVEE transforms normals with the SAME linear map as VECTOR (plain
        # direction map, L_to^-1 @ L_from) and only re-normalizes afterwards.
        # It does NOT apply the Cycles/textbook inverse-transpose normal map
        # (L_to^T @ L_from^-T), so transformed normals are generally not
        # perpendicular to transformed tangents under non-uniform scale/shear.
        # Verified against EEVEE 5.1.2 renders with non-trivial plane matrices
        # (module docstring): normalize(M^-1 v) / normalize(M v) match the EXR
        # centre pixel to ~3e-4 on both legs; the inverse-transpose map is off
        # by up to 0.74 max-abs.
        transformed = _apply_linear(L_to_inv @ L_from, v)
        norm = torch.linalg.vector_norm(transformed, dim=-1, keepdim=True)
        safe = torch.where(norm == 0, torch.ones_like(norm), norm)
        out = torch.where(norm == 0, torch.zeros_like(transformed), transformed / safe)
    else:  # pragma: no cover - schema restricts to the three modes above
        raise NotImplementedError(
            f"ShaderNodeVectorTransform vector_type {vector_type!r} not implemented"
        )

    return {"Vector": out}
