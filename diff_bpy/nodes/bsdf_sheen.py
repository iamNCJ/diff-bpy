"""Sheen BSDF shader node (``ShaderNodeBsdfSheen``).

The Sheen BSDF models the soft, retro-reflective microfiber lobe seen on
cloth/fabric (a velvet-like brightening at grazing angles). Blender exposes
``Color``, ``Roughness`` and ``Normal`` inputs plus a ``distribution`` property
selecting the sheen model (e.g. ``ASHIKHMIN`` / ``MICROFIBER``).

We map it onto the shared :class:`SurfaceParams` as a dielectric surface:
``Color`` -> ``base_color``, ``Roughness`` -> ``roughness``, ``Normal`` ->
``normal`` and ``metallic`` forced to 0. The ``distribution`` property does not
change the closure mapping. Produces a :class:`BsdfClosure` with
``kind="sheen"`` on the ``BSDF`` output socket.

Blender 5.x renders the *standalone* Sheen BSDF as a plain Lambert
(``Color * N.L / pi`` -- its Roughness has no visible effect), which the diffuse
``kind="sheen"`` fold reproduces. The grazing-angle LTC microfiber sheen lobe is
exposed only through the *Principled* Sheen layer (Sheen Weight/Roughness/Tint),
which the renderer models in ``render/sheen.py``; this closure deliberately does
NOT set those ``SurfaceParams`` sheen fields, so it stays a pure Lambert here.
"""

from __future__ import annotations

import torch

from diff_bpy import values
from diff_bpy.closure import BsdfClosure, SurfaceParams
from diff_bpy.nodes.registry import register


def _or(inputs, key, default):
    v = inputs.get(key)
    return default if v is None else v


@register("ShaderNodeBsdfSheen")
def bsdf_sheen(inputs, props, ctx):
    """Map a Sheen BSDF node to a :class:`BsdfClosure`.

    Blender inputs: ``Color`` (3), ``Roughness`` (1), ``Normal`` (3).
    The surface is dielectric, so ``metallic`` is forced to 0. ``Color``,
    ``Roughness`` and ``Normal`` map directly onto the shared
    :class:`SurfaceParams`; the ``distribution`` property is recorded by
    Blender but does not affect the closure mapping.
    """
    roughness = values.to_float(_or(inputs, "Roughness", torch.full((1,), 0.5)))
    params = SurfaceParams(
        base_color=values.to_vec3(_or(inputs, "Color", torch.full((3,), 0.8))),
        metallic=torch.zeros_like(roughness),
        roughness=roughness,
        normal=inputs.get("Normal"),
    )
    return {"BSDF": BsdfClosure("sheen", params)}
