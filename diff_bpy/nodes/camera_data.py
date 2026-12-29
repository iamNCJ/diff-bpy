"""Camera Data info node (``ShaderNodeCameraData``).

The Camera Data node exposes the shading point's relationship to the active
camera. On the canonical preview scene the camera is an *orthographic* camera at
``(0, 0, camera_z)`` looking down ``-Z`` (see :mod:`diff_bpy.scene`), and the
shaded surface is the flat plane at ``z = 0``. This forward produces exactly the
values EEVEE yields for that geometry.

Outputs (verified against Blender 5.0.1 EEVEE on the canonical plane)
---------------------------------------------------------------------
``View Vector`` (vector)
    The normalized direction from the camera toward the shading point expressed
    in *camera (view) space*, where the camera's forward axis is ``+Z``. For a
    world-space point ``P`` and camera location ``C`` this is::

        normalize(P.x - C.x, P.y - C.y, C.z - P.z)

    i.e. the world ``-Z`` view direction is flipped so that depth in front of the
    camera is positive. On the ``z = 0`` plane with ``C = (0, 0, 3)`` it reduces
    to ``normalize(x, y, 3)`` -- near ``(0, 0, 1)`` at the plane centre and
    tilting outward at the edges. An EEVEE probe (View Vector -> Emission.Color,
    decoded through a multiply-add to recover the signed components) matches this
    formula to ~1e-3 (float16 EXR storage).

``View Z Depth`` (scalar)
    The camera-space depth of the shading point, ``C.z - P.z``. For the flat
    plane this is the constant ``camera_z`` (= 3). EEVEE returns exactly 3 across
    the whole plane.

``View Distance`` (scalar)
    The Euclidean distance ``|C - P|`` from the camera to the shading point. It
    is ``camera_z`` (= 3) at the plane centre and grows toward the edges
    (~3.30 at the plane corners).

The node has no inputs and no node-level properties; every output is derived from
``ctx`` (the canonical-plane geometry) and the camera location, so the result is
a smooth, differentiable function of the shading point ``ctx.position``.
"""

from __future__ import annotations

import torch

from diff_bpy.scene import DEFAULT

from .registry import register

# Canonical-scene camera location (orthographic camera looking down -Z).
_CAM = (0.0, 0.0, float(DEFAULT.camera_z))


@register("ShaderNodeCameraData")
def camera_data(inputs, props, ctx):
    """Blender Camera Data node on the canonical orthographic preview scene.

    Inputs
        None (the node has no input sockets; ``inputs`` is ignored).

    Outputs
        ``View Vector`` -- vector field ``(..., 3)``: normalized camera-space
        direction toward the shading point (camera forward = ``+Z``).
        ``View Z Depth`` -- scalar field ``(..., 1)``: camera-space depth
        ``camera_z - P.z``.
        ``View Distance`` -- scalar field ``(..., 1)``: ``|camera - P|``.

    All outputs are differentiable in ``ctx.position`` and the autograd graph is
    preserved throughout.
    """
    pos = ctx.position                       # (H, W, 3) world-space shading point
    cam = torch.as_tensor(_CAM, dtype=pos.dtype, device=pos.device)

    # Camera-space view vector: x/y offsets from the camera, with the world -Z
    # depth flipped to +Z so points in front of the camera have positive depth.
    rel = cam - pos                          # camera - point: (-x, -y, camera_z - z)
    view_vec = torch.stack(
        [-rel[..., 0], -rel[..., 1], rel[..., 2]], dim=-1
    )
    view_vec = view_vec / view_vec.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    # View Z Depth: camera-space depth (positive in front of the camera).
    z_depth = rel[..., 2:3]                  # camera_z - P.z

    # View Distance: Euclidean distance from the camera to the shading point.
    distance = rel.norm(dim=-1, keepdim=True)

    return {
        "View Vector": view_vec,
        "View Z Depth": z_depth,
        "View Distance": distance,
    }
