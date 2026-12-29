"""Color Attribute node (``ShaderNodeVertexColor``).

This node reads a named *color attribute* (formerly "vertex color") layer from
the mesh and exposes it as a ``Color`` (rgba) plus a separate ``Alpha`` scalar.

On the canonical preview plane there is no painted color attribute and no
attribute layer with the requested name. Blender/EEVEE then samples a *missing*
color attribute, which yields the renderer's default: opaque black, i.e.
``Color = (0, 0, 0)`` with ``Alpha = 1``. The forward therefore returns those
constants (ignoring ``inputs``/``ctx``).

If a future tracer surfaces actual per-vertex/painted data as a constant
(``props["__color__"]`` / ``props["__alpha__"]``) those values are used instead,
so the forward stays correct once attribute data becomes available. The node
spec carries no differentiable props, so the outputs are plain constants.
"""

from __future__ import annotations

import torch

from diff_bpy import values
from diff_bpy.nodes.registry import register

# Blender's default for an unbound/missing color attribute: opaque black.
_DEFAULT_COLOR = (0.0, 0.0, 0.0)
_DEFAULT_ALPHA = 1.0


@register("ShaderNodeVertexColor")
def vertex_color(inputs, props, ctx):
    color = values.to_vec3(values.as_channels(props.get("__color__", _DEFAULT_COLOR)))
    alpha = values.to_float(values.as_channels(props.get("__alpha__", _DEFAULT_ALPHA)))
    return {"Color": color, "Alpha": alpha}
