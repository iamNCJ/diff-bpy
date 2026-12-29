"""Subsurface Scattering node (``ShaderNodeSubsurfaceScattering``).

The SSS node models light that enters a surface, scatters beneath it, and
re-emerges nearby (a BSSRDF). In Blender 5.0 EEVEE the subsurface closure
(``CLOSURE_BSSRDF_BURLEY_ID``) is evaluated for *direct* lighting with the exact
same Lambertian diffuse BRDF as ``CLOSURE_BSDF_DIFFUSE_ID`` (see
``eevee_closure_lib.glsl`` -- both fall through to ``bxdf_diffuse_eval`` /
``bxdf_diffuse_light``); the diffusion profile is applied only as a separate
screen-space convolution that blurs the diffuse irradiance by the radius. So we
fold the closure to a fully diffuse dielectric: ``Color`` drives the albedo,
``metallic`` is forced to 0 and ``roughness`` to 1 (Lambertian). The ``Scale``,
``Radius``, ``IOR``, ``Roughness`` and ``Anisotropy`` inputs only parameterize the
screen-space diffusion blur (a near-no-op on a uniform-albedo surface) and are
intentionally not threaded into the closure.

Produces a :class:`~diff_bpy.closure.BsdfClosure` on the ``BSSRDF`` output socket
(note: the output id is ``BSSRDF``, not ``BSDF``).
"""

from __future__ import annotations

import torch

from diff_bpy import values
from diff_bpy.closure import BsdfClosure, SurfaceParams
from diff_bpy.nodes.registry import register


def _or(inputs, key, default):
    v = inputs.get(key)
    return default if v is None else v


@register("ShaderNodeSubsurfaceScattering")
def subsurface_scattering(inputs, props, ctx):
    """Map a Subsurface Scattering node to a :class:`BsdfClosure`.

    Blender inputs: ``Color`` (3), ``Scale`` (1), ``Radius`` (3), ``IOR`` (1),
    ``Roughness`` (1), ``Anisotropy`` (1), ``Normal`` (3).

    We fold the BSSRDF to a diffuse surface: ``base_color = Color``,
    ``metallic = 0`` and ``roughness = 1`` (Lambertian), matching how EEVEE
    evaluates the subsurface closure's direct lighting. The diffusion-profile
    inputs (Scale, Radius, IOR, Roughness, Anisotropy) only drive EEVEE's
    screen-space blur (negligible on a uniform-albedo surface) and are dropped.
    ``Normal`` (optional) maps to the shading normal. The result is emitted on the
    ``BSSRDF`` output socket.
    """
    base_color = values.to_vec3(_or(inputs, "Color", torch.full((3,), 0.8)))
    params = SurfaceParams(
        base_color=base_color,
        metallic=torch.zeros(1),
        roughness=torch.ones(1),
        normal=inputs.get("Normal"),
    )
    return {"BSSRDF": BsdfClosure("sss", params)}
