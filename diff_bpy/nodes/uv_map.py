"""ShaderNodeUVMap: the named UV map of the shaded geometry.

The *UV Map* node retrieves a named UV layer from the mesh and exposes it as a
vector. It has no input sockets; its single ``UV`` output is read from the
geometry of the shading point. We produce the value EEVEE yields on the
canonical preview plane (a flat quad at ``z=0`` with the default UV layer
spanning ``[0, 1]^2``).

Outputs (identifier confirmed from ``load_specs()['ShaderNodeUVMap']``):

* ``UV`` -- the selected UV layer as a vector ``(u, v, 0)`` = ``ctx.uv`` padded
  with a zero z channel. Identical to the ``UV`` output of *Texture Coordinate*
  on this scene.

Properties:

* ``from_instancer`` (bool, default ``False``) -- read the UV from the
  instancing object instead of the geometry. The canonical plane is not
  instanced, so this is a no-op here.
* ``uv_map`` (string, default ``""``) -- the name of the UV layer to read. The
  canonical plane carries a single default UV layer, so any (empty or named)
  selection resolves to the same ``ctx.uv``. The string prop is non-numeric and
  is therefore not baked into ``props`` by the tracer; the forward ignores it.

Value model: the ``UV`` output is a 3-channel vector ``(..., 3)``. The value is
read straight from the context, so it flows through the autograd graph unchanged
-- the node introduces no parameters of its own and never breaks the graph.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register


@register("ShaderNodeUVMap")
def uv_map(inputs, props, ctx):
    """Blender UV Map node forward on the canonical plane.

    Parameters
    ----------
    inputs : dict
        Ignored; the UV Map node has no input sockets.
    props : dict
        Ignored; ``from_instancer`` / ``uv_map`` do not change the result on the
        single-UV-layer canonical plane.
    ctx : ShadingContext
        Source of the per-pixel UV coordinates (``ctx.uv``).

    Returns
    -------
    dict
        ``{"UV": (..., 3)}`` -- the UV layer as ``(u, v, 0)``.
    """
    # ctx.uv is (..., 2); pad a zero z channel to report it as a 3-vector, the
    # way EEVEE drives a vector socket. Build z from ctx.uv so dtype/device match.
    uv3 = torch.cat([ctx.uv, torch.zeros_like(ctx.uv[..., :1])], dim=-1)
    return {"UV": uv3}
