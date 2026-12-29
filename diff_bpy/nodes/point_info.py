"""Point Info shader node (pure-torch forward).

``ShaderNodePointInfo`` exposes per-point attributes of a point-cloud geometry
(position, radius and a per-point random value). On the canonical flat-plane
scene there is no point-cloud data, so EEVEE evaluates every output to its
Blender default:

* ``Position`` -> ``(0, 0, 0)``
* ``Radius``   -> ``0``
* ``Random``   -> ``0``

The node ignores its (empty) input set and has no properties; the outputs are
constants broadcast to the shading grid. They carry no gradient because there
is no differentiable quantity to depend on for this degenerate scene.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register


@register("ShaderNodePointInfo")
def point_info(inputs, props, ctx):
    """Point Info node.

    With no point-cloud data the node returns the Blender defaults: a zero
    position vector and zero radius / random scalars, broadcast to the shading
    grid so downstream nodes receive grid-shaped tensors.
    """
    # ``ctx.position`` provides dtype/device and the leading (H, W) grid shape.
    ref = ctx.position
    hw = ref.shape[:-1]
    zeros_vec = torch.zeros((*hw, 3), dtype=ref.dtype, device=ref.device)
    zeros_scalar = torch.zeros((*hw, 1), dtype=ref.dtype, device=ref.device)
    return {
        "Position": zeros_vec,
        "Radius": zeros_scalar,
        "Random": zeros_scalar.clone(),
    }
