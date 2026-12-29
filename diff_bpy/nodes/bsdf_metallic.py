"""Metallic BSDF shader node (``ShaderNodeBsdfMetallic``).

The Metallic BSDF (added in newer Blender) describes a pure conductor
surface. Unlike the Principled BSDF it has no dielectric/diffuse
component, so the closure is always fully metallic (``metallic == 1``):
``Base Color`` drives the reflectance at normal incidence and ``Edge
Tint`` shifts the grazing-angle (Fresnel edge) reflectance.

Produces a :class:`~diff_bpy.closure.BsdfClosure` on the ``BSDF`` output
socket (confirmed via ``load_specs()["ShaderNodeBsdfMetallic"]``), folded
into radiance by ``diff_bpy.render.eevee_forward``.
"""

from __future__ import annotations

import torch

from diff_bpy import values
from diff_bpy.closure import (BsdfClosure, SurfaceParams, resolve_fresnel_type,
                              resolve_multiscatter)
from diff_bpy.nodes.registry import register


def _or(inputs, key, default):
    v = inputs.get(key)
    return default if v is None else v


@register("ShaderNodeBsdfMetallic")
def metallic(inputs, props, ctx):
    """Map a Metallic BSDF node to a :class:`BsdfClosure`.

    Blender inputs: ``Base Color`` (3), ``Edge Tint`` (3), ``IOR`` (3),
    ``Extinction`` (3), ``Roughness`` (1), ``Anisotropy`` (1),
    ``Rotation`` (1), ``Normal`` (3), ``Tangent`` (3), ``Weight`` (1).

    The conductor is fully metallic, so ``metallic`` is forced to 1.0.
    ``Base Color``, ``Roughness`` and ``Normal`` map directly onto the
    shared :class:`SurfaceParams`; ``Edge Tint`` drives the F82 conductor
    Fresnel edge colour. ``Anisotropy`` / ``Rotation`` / ``Tangent`` are
    inert in EEVEE mode — EEVEE does not shade them (verified bit-identical;
    see test_bsdf_anisotropic.py::test_eevee_ignores_anisotropy) — and shaded
    by the Cycles-aligned anisotropic GGX (Disney aspect mapping) with
    ``render_full_shading(engine="CYCLES")``.
    """
    base_color = values.to_vec3(_or(inputs, "Base Color", torch.full((3,), 0.8)))
    roughness = values.to_float(_or(inputs, "Roughness", torch.full((1,), 0.5)))
    # The Metallic BSDF is a pure conductor: metallic is always 1.
    metal = torch.ones_like(roughness)
    params = SurfaceParams(
        base_color=base_color,
        metallic=metal,
        roughness=roughness,
        normal=inputs.get("Normal"),
        # F82-tint conductor Fresnel edge colour + anisotropy controls (inert in
        # EEVEE mode -- EEVEE ignores them, verified bit-identical -- shaded by
        # the Cycles-aligned lobe with engine="CYCLES").
        edge_tint=inputs.get("Edge Tint"),
        anisotropy=inputs.get("Anisotropy"),
        anisotropy_rotation=inputs.get("Rotation"),
        tangent=inputs.get("Tangent"),
        # Microfacet model + conductor Fresnel model, recorded (not dropped) so
        # an unknown enum is rejected loudly rather than silently mis-rendered.
        multiscatter=resolve_multiscatter(props.get("distribution")),
        fresnel_type=resolve_fresnel_type(props.get("fresnel_type")),
    )
    return {"BSDF": BsdfClosure("metallic", params)}
