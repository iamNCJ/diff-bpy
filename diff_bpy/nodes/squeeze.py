"""Squeeze node (legacy logistic / sigmoid shaping; pure-torch forward).

The Squeeze node maps an input scalar through a sigmoid whose steepness is
controlled by ``Width`` and whose inflection point is controlled by ``Center``.

Blender semantics (verified against Blender 5.0 sources)
--------------------------------------------------------
EEVEE GLSL (``gpu_shader_material_squeeze.glsl``)::

    void node_squeeze(float val, float width, float center, out float outval)
    {
      outval = 1.0 / (1.0 + exp(-((val - center) * width)));
    }

Cycles / CPU multi-function (``node_shader_squeeze.cc``)::

    return 1.0f / (1.0f + std::exp(-((val - center) * width)));

Both backends agree on ``(val - center) * width`` -- note the *minus* sign in
front of ``center``. The task brief quoted ``(Value + Center) * Width``; the
canonical Blender source uses ``-`` instead, which is what we implement here so
that the value preview matches the EEVEE oracle.

Socket identifiers (from the schema -- ``load_specs()['ShaderNodeSqueeze']``)
-----------------------------------------------------------------------------
* input ``Value``  -> ``val``    (scalar, default 0.0)
* input ``Width``  -> ``width``  (scalar, default 1.0)
* input ``Center`` -> ``center`` (scalar, default 0.0)
* output ``Value`` -> the squeezed scalar

The node has no node properties. The output is a smooth logistic, differentiable
everywhere with respect to all three inputs; the formula is already smooth, so
no surrogate is used and the autograd graph is exact.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register


@register("ShaderNodeSqueeze")
def squeeze(inputs, props, ctx):
    """Logistic squeeze: ``1 / (1 + exp(-((value - center) * width)))``.

    Args:
        inputs: dict of scalar fields ``(..., 1)`` keyed by the socket
            identifiers ``Value``, ``Width`` and ``Center``. Missing inputs fall
            back to the Blender socket defaults (0.0, 1.0, 0.0).
        props: unused (the Squeeze node has no node properties).
        ctx: shading context (unused; the node is geometry-independent).

    Returns:
        ``{"Value": tensor}`` with the squeezed scalar field, shape ``(..., 1)``.
    """
    value = inputs.get("Value")
    if value is None:
        value = torch.zeros(1)
    width = inputs.get("Width")
    if width is None:
        width = torch.ones(1)
    center = inputs.get("Center")
    if center is None:
        center = torch.zeros(1)

    # torch.sigmoid(x) == 1 / (1 + exp(-x)); numerically stable.
    out = torch.sigmoid((value - center) * width)
    return {"Value": out}
