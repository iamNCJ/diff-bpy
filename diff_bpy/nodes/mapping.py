# Adapted for PyTorch by the diff-bpy authors from Blender shader code and data.
# Cycles portions copyright 2011-2022 Blender Foundation (Apache-2.0).
# See THIRD_PARTY_NOTICES.md and LICENSES/ for upstream notices and terms.

"""Vector Mapping node (``ShaderNodeMapping``).

Applies an affine transform (location / Euler-XYZ rotation / scale) to a vector
field. The four ``vector_type`` modes (POINT, TEXTURE, VECTOR, NORMAL) match
Blender's EEVEE/Cycles implementation (``gpu_shader_material_mapping.glsl`` /
``node_mapping.osl``).

Value model: every socket is a vector, so inputs/outputs are ``(..., 3)`` fields.
The rotation, location and scale may themselves be spatial ``(..., 3)`` fields
(e.g. driven by another node), so the rotation matrix is built from per-pixel
``sin``/``cos`` and applied component-wise; this broadcasts cleanly whether the
operands are ``(3,)`` constants or ``(H, W, 3)`` fields.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register


def _safe_div(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Component-wise a / b, returning 0 where b == 0 (Blender ``safe_divide``)."""
    nz = b != 0
    return torch.where(nz, a / torch.where(nz, b, torch.ones_like(b)), torch.zeros_like(a))


def _euler_xyz_rows(rot: torch.Tensor):
    """Rows of the Euler-XYZ rotation matrix ``R = Rz @ Ry @ Rx``.

    ``rot`` is a ``(..., 3)`` field of rotation angles (radians). Returns the
    nine matrix entries as ``(..., 1)`` fields, grouped by row, so that applying
    ``R`` to a vector broadcasts over arbitrary leading (spatial) dims.
    """
    rx = rot[..., 0:1]
    ry = rot[..., 1:2]
    rz = rot[..., 2:3]
    cx, sx = torch.cos(rx), torch.sin(rx)
    cy, sy = torch.cos(ry), torch.sin(ry)
    cz, sz = torch.cos(rz), torch.sin(rz)

    # R = Rz @ Ry @ Rx (apply X, then Y, then Z), matching Blender eul_to_mat3.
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
    """Apply a rotation matrix (given as 3x3 ``(..., 1)`` fields) to ``v`` ``(..., 3)``."""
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
    # R^T row i = R column i.
    ox = r00 * vx + r10 * vy + r20 * vz
    oy = r01 * vx + r11 * vy + r21 * vz
    oz = r02 * vx + r12 * vy + r22 * vz
    return torch.cat([ox, oy, oz], dim=-1)


@register("ShaderNodeMapping")
def mapping(inputs, props, ctx):
    """Affine vector transform; see module docstring for the per-mode formulas."""
    vector = inputs.get("Vector")
    location = inputs.get("Location")
    rotation = inputs.get("Rotation")
    scale = inputs.get("Scale")

    if vector is None:
        vector = torch.zeros(3)
    if location is None:
        location = torch.zeros(3)
    if rotation is None:
        rotation = torch.zeros(3)
    if scale is None:
        scale = torch.ones(3)

    vector_type = props.get("vector_type", "POINT")
    rows = _euler_xyz_rows(rotation)

    if vector_type == "POINT":
        out = _mat_mul_vec(rows, vector * scale) + location
    elif vector_type == "VECTOR":
        # No translation; scale + rotate only.
        out = _mat_mul_vec(rows, vector * scale)
    elif vector_type == "TEXTURE":
        # Inverse transform: undo translation, rotation (R^T), then scale.
        out = _safe_div(_mat_t_mul_vec(rows, vector - location), scale)
    elif vector_type == "NORMAL":
        rotated = _mat_mul_vec(rows, _safe_div(vector, scale))
        norm = torch.linalg.vector_norm(rotated, dim=-1, keepdim=True)
        out = _safe_div(rotated, norm)
    else:  # pragma: no cover - schema restricts to the four modes above
        raise NotImplementedError(f"ShaderNodeMapping vector_type {vector_type!r} not implemented")

    return {"Vector": out}
