"""Toon BSDF shader node (``ShaderNodeBsdfToon``).

Blender's Toon BSDF produces a hard, ramped (cel-shaded) response controlled by
``Size`` (the angular width of the lit region) and ``Smooth`` (the softness of
the ramp edge). The ``component`` property selects between a diffuse and a
glossy toon lobe.

The toon ramp is *not* modeled by the generic Lambert+GGX full-shading model, so
we only carry ``Color`` and ``Normal`` through and pin ``metallic = 0``,
``roughness = 1`` (a diffuse-like placeholder). ``Size`` / ``Smooth`` /
``component`` are intentionally not threaded into the closure. At their default
values on the flat-plane scene the Toon DIFFUSE lobe still coincides with plain
Lambert (the alignment test asserts closeness); the ramp only diverges from this
placeholder at non-default ``Size`` / ``Smooth`` / ``component`` settings.
"""

from __future__ import annotations

import torch

from diff_bpy import values
from diff_bpy.closure import BsdfClosure, SurfaceParams
from diff_bpy.nodes.registry import register


def _or(inputs, key, default):
    v = inputs.get(key)
    return default if v is None else v


@register("ShaderNodeBsdfToon")
def toon(inputs, props, ctx):
    """Map a Toon BSDF node to a :class:`BsdfClosure`.

    Blender inputs: ``Color`` (3), ``Size`` (1), ``Smooth`` (1),
    ``Normal`` (3); prop ``component`` in {DIFFUSE, GLOSSY}.

    Only ``Color`` and ``Normal`` map onto the shared :class:`SurfaceParams`.
    The closure is diffuse-like (``metallic = 0``, ``roughness = 1``); the toon
    ramp (``Size`` / ``Smooth`` / ``component``) is not represented by the
    current shared model.
    """
    params = SurfaceParams(
        base_color=values.to_vec3(_or(inputs, "Color", torch.full((3,), 0.8))),
        metallic=torch.zeros(1),
        roughness=torch.ones(1),
        normal=inputs.get("Normal"),
    )
    return {"BSDF": BsdfClosure("toon", params)}
