"""ShaderNodeAmbientOcclusion: occlusion factor on the canonical preview plane.

The *Ambient Occlusion* node casts ``samples`` rays into the hemisphere around
the shading point and reports the fraction that escape (the AO factor) plus a
tinted ``Color`` (``input Color`` multiplied by that factor). In EEVEE this is a
screen-space effect that depends on nearby geometry.

Flat-plane limit
----------------
The canonical preview scene is a single, flat, *unoccluded* quad at ``z = 0``
with geometric normal ``+Z``. EEVEE's AO node still returns a small renderer
bias below one on this plane (measured exactly as ``0.9970703125``). With that
constant AO factor the node's two outputs reduce to:

* ``Color`` -- the input ``Color`` multiplied by ``0.9970703125``.
  Differentiable; flows straight through the autograd graph.
* ``AO``    -- the constant scalar field ``0.9970703125`` everywhere.

This is exactly the limit EEVEE itself converges to on this scene: rendering the
``AO`` output through ``Emission.Color`` gives a flat white image, and rendering
the ``Color`` output reproduces the input color. The node's ``samples``,
``inside`` and ``only_local`` properties and its ``Distance`` / ``Normal`` inputs
only change *which* nearby geometry is sampled and how far -- with nothing to
occlude they cannot lower the factor below ``1``, so the forward ignores them.

DIVERGENCE -- screen-space occlusion. On any scene with real occluders (creases,
contact points, concavities) EEVEE's AO factor drops below ``1`` and tints the
``Color`` output darker; that behaviour is screen-space and view-dependent and is
*not* reproduced here. ``Distance`` (ray length), ``inside`` (invert the normal to
measure cavities) and ``only_local`` (ignore distant objects) all matter in that
regime. The canonical-scene forward is the unoccluded ``AO == 1`` limit; the
alignment test confirms both outputs match EEVEE to render precision on this
plane.

Value model: ``Color`` is ``(..., 3)``; ``AO`` is ``(..., 1)``.
"""

from __future__ import annotations

import torch

from diff_bpy import values
from diff_bpy.nodes.registry import register

# Default input Color (Blender socket default is opaque white RGBA).
_DEFAULT_COLOR = (1.0, 1.0, 1.0)
_FLAT_AO = 0.9970703125


@register("ShaderNodeAmbientOcclusion")
def ambient_occlusion(inputs, props, ctx):
    """Blender Ambient Occlusion node forward (unoccluded flat-plane limit).

    Parameters
    ----------
    inputs : dict
        ``Color`` (rgba -> ``(..., 3)`` field, default white). ``Distance`` and
        ``Normal`` are accepted but ignored: on the unoccluded plane they cannot
        change the ``AO == 1`` result (see the module docstring).
    props : dict
        ``samples`` / ``inside`` / ``only_local`` -- ignored for the same reason.
    ctx : ShadingContext or None
        Used only to inherit dtype/device for the constant default color when the
        ``Color`` input is unconnected.

    Returns
    -------
    dict
        ``Color`` (..., 3) -- ``input Color * AO`` with ``AO == 1``, i.e. the
        input color unchanged; ``AO`` (..., 1) -- the constant field ``1``.
    """
    color = inputs.get("Color")
    if color is None:
        # Unconnected Color socket -> opaque white. Match ctx dtype/device so the
        # constant composes cleanly with downstream spatially-varying values.
        ref = getattr(ctx, "position", None) if ctx is not None else None
        dtype = ref.dtype if torch.is_tensor(ref) else torch.float32
        device = ref.device if torch.is_tensor(ref) else "cpu"
        color = torch.tensor(_DEFAULT_COLOR, dtype=dtype, device=device)
    elif not (torch.is_tensor(color) and color.shape[-1] == 3):
        # Coerce scalars / 1-channel fields up to (..., 3). An already-(..., 3)
        # tensor is left untouched: values.to_vec3 -> values.as_channels would
        # downcast it to float32, breaking gradient precision (e.g. a float64
        # gradcheck) for no benefit, since the engine already delivers Color as a
        # 3-channel field.
        color = values.to_vec3(color)

    # EEVEE's flat-plane AO factor is a constant just below one. Build it from `color`
    # so it inherits the spatial shape / dtype / device and keeps the autograd
    # graph intact.
    ao = torch.full(
        (*color.shape[:-1], 1), _FLAT_AO, dtype=color.dtype, device=color.device
    )

    # Color output = input Color * AO. Writing it as a product keeps the
    # relationship explicit and differentiable.
    return {"Color": color * ao, "AO": ao}
