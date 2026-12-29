"""Background shader node (``ShaderNodeBackground``).

The Background node is the world/environment emitter: it emits ``Color *
Strength`` with no view-dependent shading. It is the exact analogue of the
Emission node (see ``shader.py``), so we map it to an :class:`EmissionClosure`.
The only difference is the output socket name, which is ``Background`` rather
than ``Emission``/``BSDF``.
"""

from __future__ import annotations

import torch

from diff_bpy import values
from diff_bpy.closure import EmissionClosure
from diff_bpy.nodes.registry import register


@register("ShaderNodeBackground")
def background(inputs, props, ctx):
    """Map a Background node to an :class:`EmissionClosure`.

    Inputs:
        ``Color``    -> emission color ``(..., 3)``
        ``Strength`` -> emission strength ``(..., 1)``

    Output id is ``Background`` (the node's only output socket), not ``BSDF``.
    """
    color = inputs.get("Color")
    strength = inputs.get("Strength")
    if color is None:
        color = torch.ones(3)
    if strength is None:
        strength = torch.ones(1)
    return {"Background": EmissionClosure(color=values.to_vec3(color),
                                         strength=values.to_float(strength))}
