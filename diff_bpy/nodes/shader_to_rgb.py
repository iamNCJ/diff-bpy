"""Shader to RGB node (``ShaderNodeShaderToRGB``).

SPECIAL node: it does not produce a closure. It bakes a shader ``Closure`` input
into a flat ``Color`` (rgba-ish, 3 channels here) plus a constant ``Alpha``.
This is the one node that evaluates the generic full-shading model directly, so
``render_full_shading`` is imported lazily inside ``forward`` to avoid a
module-level dependency cycle with the render package.

The executor passes the upstream ``Shader`` closure through to this forward; we
fold it to radiance and expose the result on the ``Color`` output. ``Alpha`` is
a constant ``ones(H, W, 1)`` field sized from ``ctx.resolution`` -- per-shader
transparency is not modeled.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register


@register("ShaderNodeShaderToRGB")
def shader_to_rgb(inputs, props, ctx):
    """Map a Shader to RGB node to ``{"Color": ..., "Alpha": ...}``.

    ``Color = render_full_shading(Shader, ctx)`` (``zeros(3)`` if ``Shader`` is
    ``None``); ``Alpha = ones(H, W, 1)`` from ``ctx.resolution``. Aligns
    wherever the shared Lambert+GGX full-shading model aligns.
    """
    # Lazy import: only this node pulls in the render package.
    from diff_bpy.render import render_full_shading

    shader = inputs.get("Shader")
    if shader is None:
        color = torch.zeros(3)
    else:
        color = render_full_shading(shader, ctx)

    h, w = ctx.resolution
    alpha = torch.ones(h, w, 1)
    return {"Color": color, "Alpha": alpha}
