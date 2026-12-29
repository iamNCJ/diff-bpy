# Adapted for PyTorch by the diff-bpy authors from Blender shader code and data.
# Cycles portions copyright 2011-2022 Blender Foundation (Apache-2.0).
# See THIRD_PARTY_NOTICES.md and LICENSES/ for upstream notices and terms.

"""Vector Rotate node (``ShaderNodeVectorRotate``).

Rotates ``Vector`` around a pivot ``Center`` and returns ``Center`` plus the
rotated offset. Five rotation parametrizations are supported via the
``rotation_type`` property:

* ``AXIS_ANGLE`` -- rotate by ``Angle`` (radians) about the (normalized) ``Axis``
  input, using Rodrigues' rotation formula.
* ``X_AXIS`` / ``Y_AXIS`` / ``Z_AXIS`` -- same, but the axis is the fixed unit
  basis vector; the ``Axis`` input socket is ignored.
* ``EULER_XYZ`` -- rotate by the ``Rotation`` input interpreted as Euler-XYZ
  angles (radians), i.e. ``R = Rz @ Ry @ Rx`` applied to the offset.

The ``invert`` boolean reverses the rotation. For the axis modes this negates
the angle (equivalently transposes the Rodrigues matrix); for ``EULER_XYZ`` it
applies the transpose of the Euler matrix.

This matches Blender 5.0 EEVEE/Cycles
(``gpu_shader_material_vector_rotate.glsl`` / ``node_vector_rotate.osl``).

Value model: every socket is a vector, so inputs/outputs are ``(..., 3)`` fields
except ``Angle`` which is a scalar ``(..., 1)``. Operands may be spatial fields
(``(H, W, 3)``); the rotation is built from per-pixel ``sin``/``cos`` and applied
component-wise so it broadcasts cleanly whether operands are ``(3,)`` constants
or ``(H, W, ...)`` fields.

Differentiability: fully differentiable in ``Vector``, ``Center``, ``Axis``,
``Angle`` and ``Rotation`` via plain torch ops. The only non-smooth path is the
``length(axis) == 0`` guard (degenerate axis falls back to the unrotated
offset), exactly as in Blender's ``safe_normalize``.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register


def _cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cross product over the trailing channel dim, broadcasting leading dims.

    Unlike ``torch.linalg.cross`` this does not require both operands to share
    the same number of dimensions, so a ``(3,)`` axis can cross a ``(H, W, 3)``
    field directly.
    """
    ax, ay, az = a[..., 0:1], a[..., 1:2], a[..., 2:3]
    bx, by, bz = b[..., 0:1], b[..., 1:2], b[..., 2:3]
    return torch.cat([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx], dim=-1)


def _rotate_around_axis(p: torch.Tensor, axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues' rotation of ``p`` ``(..., 3)`` about a *unit* ``axis`` by ``angle``.

    ``angle`` is a scalar field ``(..., 1)``. Returns ``(..., 3)``::

        p_rot = p*cos + (axis x p)*sin + axis*(axis . p)*(1 - cos)
    """
    cos = torch.cos(angle)
    sin = torch.sin(angle)
    # axis . p  -> (..., 1)
    dot = (axis * p).sum(dim=-1, keepdim=True)
    cross = _cross(axis, p)
    return p * cos + cross * sin + axis * dot * (1.0 - cos)


def _safe_normalize(v: torch.Tensor) -> torch.Tensor:
    """Normalize ``(..., 3)``; the zero vector maps to itself (no NaN)."""
    length = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    safe = torch.where(length == 0, torch.ones_like(length), length)
    return torch.where(length == 0, torch.zeros_like(v), v / safe)


def _euler_xyz_rows(rot: torch.Tensor):
    """Rows of the Euler-XYZ rotation matrix ``R = Rz @ Ry @ Rx``.

    ``rot`` is a ``(..., 3)`` field of angles (radians). Returns the nine entries
    as ``(..., 1)`` fields grouped by row (matches Blender ``eul_to_mat3``).
    """
    rx = rot[..., 0:1]
    ry = rot[..., 1:2]
    rz = rot[..., 2:3]
    cx, sx = torch.cos(rx), torch.sin(rx)
    cy, sy = torch.cos(ry), torch.sin(ry)
    cz, sz = torch.cos(rz), torch.sin(rz)

    r00 = cy * cz
    r01 = sx * sy * cz - cx * sz
    r02 = cx * sy * cz + sx * sz
    r10 = cy * sz
    r11 = sx * sy * sz + cx * cz
    r12 = cx * sy * sz - sx * cz
    r20 = -sy
    r21 = sx * cy
    r22 = cx * cy
    return (r00, r01, r02), (r10, r11, r12), (r20, r21, r22)


def _mat_mul_vec(rows, v: torch.Tensor) -> torch.Tensor:
    """Apply a 3x3 matrix (rows of ``(..., 1)`` fields) to ``v`` ``(..., 3)``."""
    (r00, r01, r02), (r10, r11, r12), (r20, r21, r22) = rows
    vx = v[..., 0:1]
    vy = v[..., 1:2]
    vz = v[..., 2:3]
    ox = r00 * vx + r01 * vy + r02 * vz
    oy = r10 * vx + r11 * vy + r12 * vz
    oz = r20 * vx + r21 * vy + r22 * vz
    return torch.cat([ox, oy, oz], dim=-1)


def _mat_t_mul_vec(rows, v: torch.Tensor) -> torch.Tensor:
    """Apply the transpose ``R^T`` (columns become rows) to ``v`` ``(..., 3)``."""
    (r00, r01, r02), (r10, r11, r12), (r20, r21, r22) = rows
    vx = v[..., 0:1]
    vy = v[..., 1:2]
    vz = v[..., 2:3]
    ox = r00 * vx + r10 * vy + r20 * vz
    oy = r01 * vx + r11 * vy + r21 * vz
    oz = r02 * vx + r12 * vy + r22 * vz
    return torch.cat([ox, oy, oz], dim=-1)


# Fixed unit axes for the X/Y/Z_AXIS rotation types.
_FIXED_AXIS = {
    "X_AXIS": (1.0, 0.0, 0.0),
    "Y_AXIS": (0.0, 1.0, 0.0),
    "Z_AXIS": (0.0, 0.0, 1.0),
}


@register("ShaderNodeVectorRotate")
def vector_rotate(inputs, props, ctx):
    """Rotate ``(Vector - Center)`` and add ``Center`` back.

    See the module docstring for the per-``rotation_type`` formulas and the
    ``invert`` semantics.
    """
    vector = inputs.get("Vector")
    center = inputs.get("Center")
    axis = inputs.get("Axis")
    angle = inputs.get("Angle")
    rotation = inputs.get("Rotation")

    if vector is None:
        vector = torch.zeros(3)
    if center is None:
        center = torch.zeros(3)

    rotation_type = props.get("rotation_type", "AXIS_ANGLE")
    invert = bool(props.get("invert", False))

    # Offset that actually gets rotated; the pivot is restored afterwards.
    offset = vector - center

    if rotation_type == "EULER_XYZ":
        if rotation is None:
            rotation = torch.zeros(3)
        rows = _euler_xyz_rows(rotation)
        # Invert == apply the transpose (inverse of an orthonormal rotation).
        rotated = _mat_t_mul_vec(rows, offset) if invert else _mat_mul_vec(rows, offset)
        out = rotated + center
        return {"Vector": out}

    # --- Axis-angle family (AXIS_ANGLE / X_AXIS / Y_AXIS / Z_AXIS). --- #
    if angle is None:
        # Scalar field shaped to match the offset's leading dims.
        angle = torch.zeros(*offset.shape[:-1], 1, dtype=offset.dtype, device=offset.device)
    if invert:
        angle = -angle

    if rotation_type in _FIXED_AXIS:
        unit = torch.tensor(_FIXED_AXIS[rotation_type], dtype=offset.dtype, device=offset.device)
        rotated = _rotate_around_axis(offset, unit, angle)
        out = rotated + center
        return {"Vector": out}

    # AXIS_ANGLE: degenerate (zero-length) axis -> no rotation (Blender guard).
    if axis is None:
        axis = torch.zeros(3)
    axis_len = torch.linalg.vector_norm(axis, dim=-1, keepdim=True)
    unit_axis = _safe_normalize(axis)
    rotated = _rotate_around_axis(offset, unit_axis, angle)
    rotated = torch.where(axis_len == 0, offset, rotated)
    out = rotated + center
    return {"Vector": out}
