"""Anisotropic (Glossy) BSDF shader node.

``ShaderNodeBsdfAnisotropic`` is a pure-specular glossy reflection lobe with an
anisotropic microfacet distribution. Blender inputs are Color, Roughness,
Anisotropy, Rotation, Normal and Tangent, plus a ``distribution`` enum prop
(BECKMANN / GGX / ASHIKHMIN_SHIRLEY / MULTI_GGX).

We map this node to a fully metallic (pure-specular) glossy ``BsdfClosure``:
metallic=1 so the forward shader emits no Lambert diffuse and tints the specular
F0 by the base color.

The Anisotropy / Rotation / Tangent inputs are carried on ``SurfaceParams``
(including spatially-varying per-pixel tangent fields) and their shading is
engine-split:

* **EEVEE mode (default)** — deliberately inert: EEVEE itself does not shade
  them — renders are bit-identical for any values, even under a grazing light,
  and the same holds for Principled's Anisotropic inputs (verified on Blender
  5.2; ``test_bsdf_anisotropic.py::test_eevee_ignores_anisotropy`` pins this and
  fails loudly if a future Blender starts shading them). The isotropic lobe is
  therefore exact alignment, not a simplification.
* **Cycles mode** (``render_full_shading(engine="CYCLES")``) — the ground truth
  for anisotropy: the exact anisotropic-GGX lobe in ``render/cycles_ggx.py``
  shades them (and makes them optimizable), aligned to the Cycles oracle at
  ~0.01-0.3% mean relative.
"""

from __future__ import annotations

import torch

from diff_bpy import values
from diff_bpy.closure import BsdfClosure, SurfaceParams, resolve_multiscatter
from diff_bpy.nodes.registry import register


def _or(inputs, key, default):
    v = inputs.get(key)
    return default if v is None else v


@register("ShaderNodeBsdfAnisotropic")
def bsdf_anisotropic(inputs, props, ctx):
    """Map an Anisotropic BSDF node to a pure-specular glossy closure.

    Inputs arrive pre-converted (color -> ``(..., 3)``, scalar -> ``(..., 1)``).
    """
    base_color = values.to_vec3(_or(inputs, "Color", torch.full((3,), 0.8)))
    roughness = values.to_float(_or(inputs, "Roughness", torch.full((1,), 0.5)))

    # Pure specular: metallic == 1 (broadcasts the differentiable roughness'
    # dtype/shape so the closure stays in the autograd graph).
    metallic = torch.ones_like(roughness)

    params = SurfaceParams(
        base_color=base_color,
        metallic=metallic,
        roughness=roughness,
        normal=inputs.get("Normal"),
        anisotropy=inputs.get("Anisotropy"),
        anisotropy_rotation=inputs.get("Rotation"),
        tangent=inputs.get("Tangent"),
        # GGX/BECKMANN/ASHIKHMIN_SHIRLEY -> single-scatter (EEVEE renders all
        # three identically); MULTI_GGX (default) -> multiscatter compensation.
        multiscatter=resolve_multiscatter(props.get("distribution")),
    )
    return {"BSDF": BsdfClosure("glossy", params)}
