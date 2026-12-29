"""BSDF / shader-mixing nodes. They produce Closures, folded by render (M4).

Coverage: Principled, Diffuse, Mix Shader, Add Shader. These are enough to
render and optimize the common ``Principled BSDF -> Material Output`` material.
"""

from __future__ import annotations

import torch

from diff_bpy import values
from diff_bpy.closure import (AddClosure, BsdfClosure, MixClosure, SurfaceParams,
                              resolve_multiscatter)
from diff_bpy.nodes.registry import register


def _or(inputs, key, default):
    v = inputs.get(key)
    return default if v is None else v


@register("ShaderNodeBsdfPrincipled")
def principled(inputs, props, ctx):
    params = SurfaceParams(
        base_color=values.to_vec3(_or(inputs, "Base Color", torch.full((3,), 0.8))),
        metallic=values.to_float(_or(inputs, "Metallic", torch.zeros(1))),
        roughness=values.to_float(_or(inputs, "Roughness", torch.full((1,), 0.5))),
        normal=inputs.get("Normal"),
        emission_color=inputs.get("Emission Color"),
        emission_strength=inputs.get("Emission Strength"),
        alpha=inputs.get("Alpha"),
        transmission_weight=inputs.get("Transmission Weight"),
        subsurface_weight=inputs.get("Subsurface Weight"),
        subsurface_radius=inputs.get("Subsurface Radius"),
        subsurface_scale=inputs.get("Subsurface Scale"),
        ior=inputs.get("IOR"),
        specular_ior_level=inputs.get("Specular IOR Level"),
        specular_tint=inputs.get("Specular Tint"),
        anisotropy=inputs.get("Anisotropic"),
        anisotropy_rotation=inputs.get("Anisotropic Rotation"),
        tangent=inputs.get("Tangent"),
        coat_weight=inputs.get("Coat Weight"),
        coat_roughness=inputs.get("Coat Roughness"),
        coat_ior=inputs.get("Coat IOR"),
        coat_tint=inputs.get("Coat Tint"),
        coat_normal=inputs.get("Coat Normal"),
        sheen_weight=inputs.get("Sheen Weight"),
        sheen_roughness=inputs.get("Sheen Roughness"),
        sheen_tint=inputs.get("Sheen Tint"),
        # distribution: GGX (single-scatter) vs MULTI_GGX (default). Recorded so
        # a non-default single-scatter glossy lobe is not silently multiscattered.
        multiscatter=resolve_multiscatter(props.get("distribution")),
    )
    return {"BSDF": BsdfClosure("principled", params)}


@register("ShaderNodeBsdfDiffuse")
def diffuse(inputs, props, ctx):
    params = SurfaceParams(
        base_color=values.to_vec3(_or(inputs, "Color", torch.full((3,), 0.8))),
        metallic=torch.zeros(1),
        roughness=values.to_float(_or(inputs, "Roughness", torch.zeros(1))),
        normal=inputs.get("Normal"),
    )
    return {"BSDF": BsdfClosure("diffuse", params)}


@register("ShaderNodeMixShader")
def mix_shader(inputs, props, ctx):
    fac = values.to_float(_or(inputs, "Fac", torch.full((1,), 0.5))).clamp(0.0, 1.0)
    return {"Shader": MixClosure(fac=fac, a=inputs.get("Shader"), b=inputs.get("Shader_001"))}


@register("ShaderNodeAddShader")
def add_shader(inputs, props, ctx):
    return {"Shader": AddClosure(a=inputs.get("Shader"), b=inputs.get("Shader_001"))}
