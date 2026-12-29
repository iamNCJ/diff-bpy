"""ShaderNodeOutputAOV -- AOV (Arbitrary Output Variable) sink node.

The AOV Output node writes a named auxiliary value (Color and/or Value) into a
render pass. It is a terminal sink: it has input sockets but no output sockets.
diff-bpy does not yet emit AOV passes, so this node is a no-op that returns an
empty mapping, exactly like :mod:`diff_bpy.nodes.output` (ShaderNodeOutputMaterial).
"""
from __future__ import annotations

from diff_bpy.nodes.registry import register


@register("ShaderNodeOutputAOV")
def output_aov(inputs, props, ctx):
    """Terminal AOV sink: consumes Color/Value inputs, exposes no outputs."""
    return {}


# ``forward`` alias kept for parity with other node modules.
forward = output_aov
