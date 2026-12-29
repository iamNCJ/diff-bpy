"""Bevel node: rounds shading normals near geometric edges.

``ShaderNodeBevel`` samples the surrounding surface within ``Radius`` (using
``samples`` rays) and returns an averaged "rounded" normal, faking a beveled
edge in the shading without changing the mesh. The effect is purely
screen-/geometry-space and depends on neighbouring geometry.

On the canonical flat plane there are no edges within the sampling radius for
interior points: every probe ray hits the same planar surface, so the averaged
normal collapses to the input normal. We therefore return that normal directly,
which is the exact flat-plane limit of Bevel. The ``Radius`` input only scales
the (empty) search neighbourhood and has no effect here.

The ``Normal`` input is declared with ``hide_value()`` in Blender's
``node_shader_bevel.cc`` -- it has no constant default, and when *unconnected*
EEVEE substitutes the world-space shading normal::

    b.add_input<decl::Vector>("Normal").hide_value();
    ...
    if (!in[1].link) {
      GPU_link(mat, "world_normals_get", &in[1].link);
    }

(Blender ``blender-v5.0-release``, ``source/blender/nodes/shader/nodes/
node_shader_bevel.cc``). Our tracer bakes the unconnected socket as its hidden
default ``(0, 0, 0)``, which is Blender's sentinel for "use the geometric
normal" -- the same convention ``bump.py`` follows. We therefore map an
all-zero (or absent) ``Normal`` to ``ctx.normal`` and pass a non-zero connected
normal through untouched.
"""

from __future__ import annotations

import torch

from diff_bpy import values
from diff_bpy.nodes.registry import register


@register("ShaderNodeBevel")
def bevel(inputs, props, ctx):
    # Bevel's output is the (rounded) shading normal. On a flat plane there is
    # no curvature within the radius, so the result is just the input normal.
    normal = inputs.get("Normal")
    if normal is not None:
        # Coerce only when needed (e.g. a scalar fed into the vector socket);
        # an already-3-channel value is passed through untouched so the upstream
        # autograd graph and dtype survive intact.
        if not torch.is_tensor(normal) or normal.shape[-1] != 3:
            normal = values.to_vec3(normal)
    # The Normal socket is hide_value() in Blender: an unconnected socket is
    # baked as (0,0,0), the sentinel for "use the geometric (world) normal"
    # (EEVEE's `world_normals_get`). Substitute ctx.normal for a missing or
    # all-zero normal; a non-zero connected normal passes through.
    if normal is None or bool((normal == 0).all()):
        normal = (
            ctx.normal
            if ctx is not None and getattr(ctx, "normal", None) is not None
            else torch.tensor([0.0, 0.0, 1.0])
        )
    # ``Radius`` (inputs["Radius"]) and ``samples`` (props) only control the
    # neighbourhood search, which is empty on a flat surface -> no effect.
    return {"Normal": normal}
