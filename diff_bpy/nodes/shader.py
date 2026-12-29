"""Shader (closure-producing) nodes. Emission for now; BSDFs land in M4."""

from __future__ import annotations

import torch

from diff_bpy import values
from diff_bpy.closure import EmissionClosure
from diff_bpy.nodes.registry import register


@register("ShaderNodeEmission")
def emission(inputs, props, ctx):
    color = inputs.get("Color")
    strength = inputs.get("Strength")
    if color is None:
        color = torch.ones(3)
    if strength is None:
        strength = torch.ones(1)
    return {"Emission": EmissionClosure(color=values.to_vec3(color),
                                        strength=values.to_float(strength))}
