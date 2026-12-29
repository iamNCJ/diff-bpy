"""ShaderNodeLightPath: ray-state information for the shading point.

The *Light Path* node has no inputs; every output reports state about the ray
that reached the shading point (which kind of ray it is, how deep into the path
it is, how far it travelled). On the canonical preview scene the surface is shaded
by a **primary camera ray**: the orthographic camera at ``(0, 0, camera_z)`` looks
down ``-Z`` and the first thing each ray hits is the flat plane at ``z = 0``. There
are no prior bounces, so this forward produces the values for a fresh camera ray.

Outputs (identifiers confirmed from ``load_specs()['ShaderNodeLightPath']``):

* ``Is Camera Ray``      -- ``1.0``: the shading ray *is* the primary camera ray.
* ``Is Shadow Ray``      -- ``0.0``: not a shadow ray.
* ``Is Diffuse Ray``     -- ``0.0``: not a diffuse-bounce ray.
* ``Is Glossy Ray``      -- ``0.0``: not a glossy-bounce ray.
* ``Is Singular Ray``    -- ``0.0``: not a singular (sharp reflect/refract) ray.
* ``Is Reflection Ray``  -- ``0.0``: not a reflection ray.
* ``Is Transmission Ray``-- ``0.0``: not a transmission ray.
* ``Is Volume Scatter Ray`` -- ``0.0``: not a volume-scatter ray.
* ``Ray Length``         -- ``|camera - P|``: the distance the camera ray
  travelled to reach the shading point. On the orthographic ``z = 0`` plane this
  is ``camera_z`` (= 3) at the centre and grows toward the edges (~3.30 at the
  corners). This is the only spatially varying, differentiable output.
* ``Ray Depth``          -- ``0``: the camera ray is at path depth 0.
* ``Diffuse Depth``      -- ``0``: no diffuse bounces yet.
* ``Glossy Depth``       -- ``0``: no glossy bounces yet.
* ``Transparent Depth``  -- ``0``: no transparent bounces yet.
* ``Transmission Depth`` -- ``0``: no transmission bounces yet.
* ``Portal Depth``       -- ``0``: no portal bounces yet.

Value model: every Light Path output is a Blender *float* socket, so each is a
scalar field ``(..., 1)``. The flag and depth outputs are constants; ``Ray Length``
is read from ``ctx.position`` and stays in the autograd graph (the node introduces
no parameters of its own and never breaks the graph).

EEVEE note: EEVEE evaluates the Light Path node for the visible surface, which on
this scene is always reached by a primary camera ray. The boolean ray-type flags
collapse to ``Is Camera Ray = 1`` and everything else ``0``; the integer depths are
all ``0`` (the camera ray is the path origin). These are the flat-plane / first-hit
limits and match Blender's documented camera-ray defaults.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register
from diff_bpy.scene import DEFAULT

# Canonical-scene camera location (orthographic camera looking down -Z).
_CAM = (0.0, 0.0, float(DEFAULT.camera_z))


@register("ShaderNodeLightPath")
def light_path(inputs, props, ctx):
    """Blender Light Path node forward on the canonical primary-camera-ray scene.

    Parameters
    ----------
    inputs : dict
        Ignored; the Light Path node has no input sockets.
    props : dict
        Ignored; the node has no properties.
    ctx : ShadingContext
        Source of the per-pixel geometry. Only ``ctx.position`` is used (for
        ``Ray Length``); the device/dtype/spatial shape of the constant outputs
        are matched to it.

    Returns
    -------
    dict
        One scalar field ``(..., 1)`` per output socket identifier.
    """
    pos = ctx.position                       # (H, W, 3) world-space shading point
    scalar_shape = (*pos.shape[:-1], 1)      # (..., 1) matched to the field

    zero = torch.zeros(scalar_shape, dtype=pos.dtype, device=pos.device)
    one = torch.ones(scalar_shape, dtype=pos.dtype, device=pos.device)

    # Ray Length: distance the camera ray travelled from the camera to the point.
    cam = torch.as_tensor(_CAM, dtype=pos.dtype, device=pos.device)
    ray_length = (cam - pos).norm(dim=-1, keepdim=True)

    return {
        # Ray-type flags: a primary camera ray.
        "Is Camera Ray": one,
        "Is Shadow Ray": zero,
        "Is Diffuse Ray": zero,
        "Is Glossy Ray": zero,
        "Is Singular Ray": zero,
        "Is Reflection Ray": zero,
        "Is Transmission Ray": zero,
        "Is Volume Scatter Ray": zero,
        # Geometry of the ray.
        "Ray Length": ray_length,
        # Path depths: the camera ray is the origin of the path -> all zero.
        "Ray Depth": zero,
        "Diffuse Depth": zero,
        "Glossy Depth": zero,
        "Transparent Depth": zero,
        "Transmission Depth": zero,
        "Portal Depth": zero,
    }
