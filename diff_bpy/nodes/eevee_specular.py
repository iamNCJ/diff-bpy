"""EEVEE Specular shader node (``ShaderNodeEeveeSpecular``).

The legacy EEVEE specular/glossy surface. Mapped onto the generic
``BsdfClosure``: Base Color -> base_color, Roughness -> roughness, Emissive
Color -> emission. Full-shading specular alignment to EEVEE is pending the
specular calibration task (honest ``xfail``); the closure wiring is
differentiable.
"""

from __future__ import annotations

import torch

from diff_bpy import values
from diff_bpy.closure import BsdfClosure, SurfaceParams
from diff_bpy.nodes.registry import register


@register("ShaderNodeEeveeSpecular")
def eevee_specular(inputs, props, ctx):
    base = inputs.get("Base Color")
    base = values.to_vec3(base) if base is not None else torch.full((3,), 0.8)
    rough = inputs.get("Roughness")
    emis = inputs.get("Emissive Color")
    spec = inputs.get("Specular")
    params = SurfaceParams(
        base_color=base,
        metallic=torch.zeros(1),
        roughness=values.to_float(rough) if rough is not None else torch.full((1,), 0.2),
        normal=inputs.get("Normal"),
        emission_color=values.to_vec3(emis) if emis is not None else None,
        emission_strength=torch.ones(1) if emis is not None else None,
        # The "Specular" input is the dielectric F0 reflectance colour directly
        # (EEVEE Specular node default ~0.03 grey), not a 0..1 IOR-level factor.
        specular_tint=values.to_vec3(spec) if spec is not None else None,
    )
    return {"BSDF": BsdfClosure("specular", params)}
