"""Runtime value types for shader (closure) sockets.

Non-shader sockets carry plain tensors (see ``values``). Shader sockets carry
a :class:`Closure`. BSDF nodes produce leaf closures; Mix/Add Shader produce
composite closures. ``render`` folds the closure tree into radiance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class SurfaceParams:
    """A generalized SVBRDF bundle (superset of EEVEE Principled inputs).

    Fields are ``(..., 3)`` for colors/normals and ``(..., 1)`` for scalars.
    Optional fields default to ``None`` and are filled in as coverage grows.
    """

    base_color: torch.Tensor
    metallic: torch.Tensor
    roughness: torch.Tensor
    normal: Optional[torch.Tensor] = None
    emission_color: Optional[torch.Tensor] = None
    emission_strength: Optional[torch.Tensor] = None
    alpha: Optional[torch.Tensor] = None
    transmission_weight: Optional[torch.Tensor] = None
    # Opt-in screen-space diffusion; default shading keeps its opaque behavior.
    subsurface_weight: Optional[torch.Tensor] = None
    subsurface_radius: Optional[torch.Tensor] = None
    subsurface_scale: Optional[torch.Tensor] = None
    ior: Optional[torch.Tensor] = None
    # --- EEVEE specular extensions (all optional; None => the EEVEE default) ---
    # Principled "Specular IOR Level" (default 0.5 -> dielectric F0 = 0.08*0.5 = 0.04).
    specular_ior_level: Optional[torch.Tensor] = None
    # Principled "Specular Tint" / the dielectric specular colour (default white).
    specular_tint: Optional[torch.Tensor] = None
    # Anisotropy controls (Glossy/Metallic/Principled). INERT in EEVEE mode --
    # EEVEE does not shade them (verified bit-identical on 5.2,
    # test_bsdf_anisotropic.py::test_eevee_ignores_anisotropy) -- and shaded by
    # the Cycles-aligned anisotropic GGX with render_full_shading(engine="CYCLES")
    # (render/cycles_ggx.py). ``tangent`` accepts per-pixel fields; unconnected
    # defaults to the radial-Z swirl in Cycles mode.
    anisotropy: Optional[torch.Tensor] = None
    anisotropy_rotation: Optional[torch.Tensor] = None
    tangent: Optional[torch.Tensor] = None
    # Conductor F82-tint edge colour (Metallic BSDF "Edge Tint", default white).
    edge_tint: Optional[torch.Tensor] = None
    # Principled clearcoat lobe (default weight 0 -> disabled).
    coat_weight: Optional[torch.Tensor] = None
    coat_roughness: Optional[torch.Tensor] = None
    coat_ior: Optional[torch.Tensor] = None
    coat_tint: Optional[torch.Tensor] = None
    coat_normal: Optional[torch.Tensor] = None
    # Principled / Sheen-BSDF microfiber sheen lobe (Zeltner 2022 LTC). Default
    # weight 0 -> disabled. ``sheen_roughness`` controls the LTC roughness and
    # ``sheen_tint`` colours the lobe. These are baked constants (non-diff by the
    # overrides) but still flow to the forward so the grazing-angle sheen renders.
    sheen_weight: Optional[torch.Tensor] = None
    sheen_roughness: Optional[torch.Tensor] = None
    sheen_tint: Optional[torch.Tensor] = None
    # Microfacet model: ``True`` applies the multiscatter energy compensation
    # (EEVEE's MULTI_GGX, the Blender default); ``False`` is single-scatter GGX.
    # EEVEE renders the Cycles-only BECKMANN / ASHIKHMIN_SHIRLEY distributions
    # identically to single-scatter GGX, so they map here to ``False``.
    multiscatter: bool = True
    # Conductor Fresnel model for the Metallic BSDF ("F82" tint, the default, or
    # "PHYSICAL_CONDUCTOR"). Recorded so the choice is never silently dropped;
    # the forward shader currently evaluates the F82-tint model for both (the
    # measured EEVEE gap to PHYSICAL_CONDUCTOR is ~0.016, a documented WIP-spec
    # approximation, not a silent fallback).
    fresnel_type: Optional[str] = None


# EEVEE supports only its own GGX microfacet model. The Cycles-only BECKMANN and
# ASHIKHMIN_SHIRLEY distributions render identically to single-scatter GGX
# (verified: oracle pairwise render diff == 0.000); MULTI_GGX adds multiscatter
# energy compensation (oracle diff vs GGX up to ~0.44 at high roughness). So the
# only render-affecting distinction is single- vs multi-scatter.
_MULTISCATTER_DISTRIBUTIONS = ("MULTI_GGX",)
_SINGLE_SCATTER_DISTRIBUTIONS = ("GGX", "BECKMANN", "ASHIKHMIN_SHIRLEY")


def resolve_multiscatter(distribution: Optional[str]) -> bool:
    """Map a BSDF ``distribution`` enum to the single/multi-scatter flag.

    Rejects unknown values loudly rather than silently falling back to a default
    microfacet model (which would mis-render the lobe with no signal).
    """
    if distribution is None or distribution in _MULTISCATTER_DISTRIBUTIONS:
        return True  # Blender's default for every GGX BSDF is MULTI_GGX
    if distribution in _SINGLE_SCATTER_DISTRIBUTIONS:
        return False
    raise NotImplementedError(
        f"BSDF distribution {distribution!r} is not a known microfacet model "
        f"(expected one of MULTI_GGX/GGX/BECKMANN/ASHIKHMIN_SHIRLEY)")


def resolve_fresnel_type(fresnel_type: Optional[str]) -> str:
    """Validate a Metallic-BSDF ``fresnel_type`` enum, rejecting unknowns."""
    ft = fresnel_type if fresnel_type is not None else "F82"
    if ft not in ("F82", "PHYSICAL_CONDUCTOR"):
        raise NotImplementedError(
            f"Metallic BSDF fresnel_type {ft!r} is not known (expected F82 or "
            f"PHYSICAL_CONDUCTOR)")
    return ft


class Closure:
    """Base class for shader-socket runtime values."""


@dataclass
class EmissionClosure(Closure):
    color: torch.Tensor      # (..., 3)
    strength: torch.Tensor   # (..., 1)


@dataclass
class BsdfClosure(Closure):
    kind: str                # 'principled' | 'diffuse' | 'glossy' | ...
    params: SurfaceParams


@dataclass
class MixClosure(Closure):
    fac: torch.Tensor        # (..., 1)
    a: Closure
    b: Closure


@dataclass
class AddClosure(Closure):
    a: Closure
    b: Closure
