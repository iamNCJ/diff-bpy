"""Input nodes: Texture Coordinate, Value, RGB.

Value/RGB store their constant in the node's *output* socket default, not an
input. The tracer extracts that into ``props["__value__"]`` / ``["__color__"]``
(see trace.from_node_tree); these forwards read it.
"""

from __future__ import annotations

import torch

from diff_bpy import values
from diff_bpy.nodes.registry import register


@register("ShaderNodeTexCoord")
def tex_coord(inputs, props, ctx):
    uv3 = torch.cat([ctx.uv, torch.zeros_like(ctx.uv[..., :1])], dim=-1)
    depth = torch.as_tensor(ctx.camera_z, dtype=ctx.position.dtype, device=ctx.position.device)
    camera = torch.stack(
        [ctx.position[..., 0], ctx.position[..., 1], depth - ctx.position[..., 2]],
        dim=-1,
    )
    return {
        "Generated": ctx.generated,
        "Normal": ctx.normal,
        "UV": uv3,
        "Object": ctx.object,
        "Camera": camera,
        "Window": uv3,            # placeholder
        "Reflection": ctx.view,   # placeholder
    }


@register("ShaderNodeValue")
def value_node(inputs, props, ctx):
    return {"Value": values.as_channels(props.get("__value__", 0.0))}


@register("ShaderNodeRGB")
def rgb_node(inputs, props, ctx):
    return {"Color": values.to_vec3(values.as_channels(props.get("__color__", [0.0, 0.0, 0.0])))}
