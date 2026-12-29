"""Hand-authored overrides on top of the bpy-generated schema.

Keep this small: only list what the default rule gets wrong. Everything else is
derived automatically from ``generated.py``.
"""

from __future__ import annotations

import dataclasses

from diff_bpy.schema.spec import ParamPolicy, PropSpec

# Node types to drop from the EEVEE-facing schema (e.g. Cycles-only nodes that
# bpy still reports). bpy has no clean "supported by EEVEE" flag, so this list
# is maintained by hand. Empty for now; populated as we audit coverage.
EXCLUDE: set[str] = {
    # Volume shaders (user-confirmed out of scope).
    "ShaderNodeVolumeAbsorption", "ShaderNodeVolumeScatter",
    "ShaderNodeVolumePrincipled", "ShaderNodeVolumeCoefficients", "ShaderNodeVolumeInfo",
    # Hair (user-confirmed out of scope).
    "ShaderNodeBsdfHair", "ShaderNodeBsdfHairPrincipled", "ShaderNodeHairInfo",
    # OSL script, IES, Freestyle line nodes, image textures (user-confirmed skip).
    "ShaderNodeScript", "ShaderNodeTexIES",
    "ShaderNodeOutputLineStyle", "ShaderNodeUVAlongStroke",
    "ShaderNodeTexImage", "ShaderNodeTexEnvironment",
    # Sky texture: Nishita atmosphere / world-texture node with no meaningful
    # alignment target on the canonical flat-plane scene (user-confirmed skip).
    "ShaderNodeTexSky",
    # Attribute: reads named mesh/object attributes. The canonical flat-plane
    # scene carries no attributes, so it can only ever return Blender defaults --
    # no real function or optimizable data here (user-confirmed skip).
    "ShaderNodeAttribute",
    # Transmission BSDFs: these all depend on light arriving from *behind* the
    # surface (refraction / diffuse transmission / straight-through pass), which
    # the canonical opaque flat-plane scene cannot provide, so they have no
    # meaningful EEVEE alignment target here (user-confirmed skip).
    "ShaderNodeBsdfTransparent", "ShaderNodeBsdfGlass",
    "ShaderNodeBsdfRefraction", "ShaderNodeBsdfTranslucent",
    # Ray Portal BSDF: a ray-teleport transport closure, not a reflectance model;
    # has no analogue in the shared Lambert+GGX fold and no use on this scene
    # (user-confirmed skip).
    "ShaderNodeBsdfRayPortal",
    # Wireframe: outputs an edge-proximity Fac computed from the rasteriser's
    # per-triangle barycentric coordinates (GPU_MATFLAG_BARYCENTRIC) -- a
    # screen-space triangulation quantity the analytic flat-plane IR does not
    # carry, so it has no reproducible alignment target here. Strongly
    # geometry-bound and unused in practice (user-confirmed skip).
    "ShaderNodeWireframe",
    # Raycast (new in Blender 5.1): casts a ray against the scene BVH and returns
    # Is Hit / Self Hit / Hit Distance / Hit Position / Hit Normal. Scene-geometry-
    # bound -- on the canonical flat plane every ray trivially misses or self-hits,
    # so there is no meaningful forward and no EEVEE alignment target (same
    # rationale as Wireframe; user-confirmed skip).
    "ShaderNodeRaycast",
    # Join Bundle (new in Blender 5.1): a structural/data-routing node that packs
    # several values into one "bundle" socket for node-group/closure wiring. It
    # carries no per-pixel reflectance, so there is nothing to render or align
    # (structural node, like the closure/bundle infra; user-confirmed skip).
    "NodeJoinBundle",
}

# Per-node field overrides. Each value is a dict that may contain:
#   "policies": {socket_identifier: ParamPolicy(...)}   # differentiability/range
#   "surrogate": str | None
#   "notes": str
#   "default_output": str
# Shared explanation for the non-differentiable overrides below.
_NOT_OPT_NOTE = (
    "Unmodelled lobes / closure-mix Weight / flat-plane-inert inputs are not "
    "optimizable in the EEVEE-aligned model; marked non-differentiable so the "
    "contract reflects the implemented radiometric surface."
)

OVERRIDES: dict[str, dict] = {
    # Example (kept as documentation; harmless if the socket is absent):
    # "ShaderNodeMapping": {
    #     "policies": {"Scale": ParamPolicy(True, "log", 0.01, 100.0)},
    #     "notes": "Scale optimizes better in log space.",
    # },

    # These inputs have no radiometric effect in the canonical flat-plane
    # EEVEE scene, so exclude them from optimization.
    "ShaderNodeAmbientOcclusion": {
        "policies": {
            # On the canonical unoccluded flat plane AO == 1 identically, so neither
            # the ray-length Distance nor the hemisphere-orienting Normal can change
            # the output; genuinely inert here, not modellable.
            "Distance": ParamPolicy(False),
            "Normal": ParamPolicy(False),
        },
        "notes": _NOT_OPT_NOTE,
    },
    "ShaderNodeBsdfAnisotropic": {
        "policies": {
            # Cycles/EEVEE closure-mix weight; the closure model never threads it.
            "Weight": ParamPolicy(False),
            # The generated soft limits are +/-10000 (degenerate identity
            # transform); Blender's UI range is [-1, 1] and Cycles clamps to
            # +/-0.99. Optimizable in Cycles mode (EEVEE ignores the input).
            "Anisotropy": ParamPolicy(True, "linear", -1.0, 1.0),
        },
        "notes": _NOT_OPT_NOTE,
    },
    "ShaderNodeBsdfPrincipled": {
        "policies": {
            # Closure-mix weight: no SurfaceParams field, no radiometric effect.
            "Weight": ParamPolicy(False),
            # Oren-Nayar diffuse-roughness lobe is unmodelled (base folds to Lambert).
            "Diffuse Roughness": ParamPolicy(False),
            # Sheen (Zeltner 2022 LTC microfiber lobe) IS modelled in the forward
            # (render/sheen.py), driven by these three baked constants. They are
            # kept non-differentiable: the lobe is reconstructed from EEVEE-measured
            # 2-D tables (albedo + diagonal BRDF) sampled by bilinear interpolation,
            # so the gradient wrt Sheen Roughness is the table's piecewise-linear
            # slope rather than EEVEE's true derivative -- honest as a forward, not
            # trustworthy to optimize against. Weight/Tint stay baked for symmetry.
            "Sheen Weight": ParamPolicy(False),
            "Sheen Roughness": ParamPolicy(False),
            "Sheen Tint": ParamPolicy(False),
            # Default shading keeps the opaque Lambert fallback. The opt-in
            # SubsurfaceDiffusion scene reads Weight/Radius/Scale; optimize those
            # via linked semantic parameter nodes, without changing this default
            # schema contract. SSS IOR and anisotropy remain unmodelled.
            "Subsurface Weight": ParamPolicy(False),
            "Subsurface Radius": ParamPolicy(False),
            "Subsurface Scale": ParamPolicy(False),
            "Subsurface IOR": ParamPolicy(False),
            "Subsurface Anisotropy": ParamPolicy(False),
            # Thin-film interference is unmodelled (no interference term).
            "Thin Film IOR": ParamPolicy(False),
            "Thin Film Thickness": ParamPolicy(False),
        },
        "notes": _NOT_OPT_NOTE,
    },
    "ShaderNodeEeveeSpecular": {
        "policies": {
            # Closure-mix weight, same structural case as Principled.Weight.
            "Weight": ParamPolicy(False),
            # Clearcoat lobe is unmodelled (no coat BRDF in the fold).
            "Clear Coat": ParamPolicy(False),
            "Clear Coat Roughness": ParamPolicy(False),
            "Clear Coat Normal": ParamPolicy(False),
            # Opaque flat plane with no background to blend against: alpha is inert.
            "Transparency": ParamPolicy(False),
        },
        "notes": _NOT_OPT_NOTE,
    },
    "ShaderNodeSubsurfaceScattering": {
        "policies": {
            # Closure-mix weight: no shading meaning.
            "Weight": ParamPolicy(False),
            # SSS folds to Lambert on direct light; the screen-space diffusion-blur
            # profile params are near-no-ops on the uniform-albedo plane.
            "Scale": ParamPolicy(False),
            "Radius": ParamPolicy(False),
            "IOR": ParamPolicy(False),
            "Roughness": ParamPolicy(False),
            "Anisotropy": ParamPolicy(False),
        },
        "notes": _NOT_OPT_NOTE,
    },
    "ShaderNodeTexVoronoi": {
        "policies": {
            # Integer fBm octave-count, baked via detail.detach() (piecewise-constant
            # structure parameter, not a continuous value).
            "Detail": ParamPolicy(False),
            # Per-octave amplitude falloff, baked via roughness.detach(); only
            # reachable when Detail>0 -- an octave-structure param intentionally detached.
            "Roughness": ParamPolicy(False),
            # Per-octave frequency multiplier, inert at the default single octave.
            "Lacunarity": ParamPolicy(False),
        },
        "notes": _NOT_OPT_NOTE,
    },
}


# --- Forward-compatible enum-property back-fill ---------------------------- #
# A few node enum properties were added in a Blender point release *after* the
# checked-in ``generated.py`` was last probed. The forwards already implement
# them, but the tracer only bakes props that appear in the schema spec, so an
# un-probed prop would silently never reach the forward (the node would render at
# the prop's default). This back-fill declares those props so the spec carries
# them regardless of which Blender the schema was generated against; it is a
# strict no-op once ``generated.py`` is re-probed on the newer Blender (the prop
# is then already present and is left untouched). The values mirror bpy exactly.
#
# ShaderNodeNormalMap (Blender 5.1): ``convention`` (OPENGL/DIRECTX) selects the
# tangent-space green-channel orientation -- DirectX inverts the decoded Y, an
# effect EEVEE 5.1 applies and the forward reproduces; ``base`` (ORIGINAL/
# DISPLACED) selects the original vs displaced geometric normal, inert on the
# flat (un-displaced) canonical plane (see nodes/normal_map.py and the
# enum-coverage ``_BY_DESIGN`` note for ``base``).
_PROP_BACKFILL: dict[str, tuple[PropSpec, ...]] = {
    "ShaderNodeNormalMap": (
        PropSpec(name="convention", type="enum", default="OPENGL",
                 enum_items=("OPENGL", "DIRECTX")),
        PropSpec(name="base", type="enum", default="DISPLACED",
                 enum_items=("ORIGINAL", "DISPLACED")),
    ),
}


def _apply_prop_backfill() -> None:
    """Inject any missing back-filled props into ``generated.NODE_SPECS`` in place.

    Imported lazily to avoid an import cycle. Runs once at module import (before
    ``load_specs`` iterates ``generated.NODE_SPECS``); idempotent and a no-op when
    the prop is already present (e.g. after re-probing a newer Blender).
    """
    from diff_bpy.schema import generated

    for bl_idname, extra_props in _PROP_BACKFILL.items():
        spec = generated.NODE_SPECS.get(bl_idname)
        if spec is None:
            continue
        have = {p.name for p in spec.props}
        missing = tuple(p for p in extra_props if p.name not in have)
        if missing:
            generated.NODE_SPECS[bl_idname] = dataclasses.replace(
                spec, props=spec.props + missing)


_apply_prop_backfill()
