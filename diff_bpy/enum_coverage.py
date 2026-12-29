"""Enum-branch coverage probe.

Every shader node's behaviour is selected by *enum properties* (Math.operation,
MixRGB.blend_type, ValToRGB.interpolation, TexVoronoi.feature, TexWave.profile,
MapRange.interpolation_type, ...). A node forward can be missing a branch in two
ways: it *raises* (e.g. an unimplemented MixRGB blend mode) or it *silently
falls back* to another branch (e.g. ColorRamp B_SPLINE -> LINEAR before it was
implemented). Per-node alignment tests, which use default enum values, miss both.
The silent fallback is the *more dangerous* of the two: it ships a wrong result
with no signal. This probe exists to make those loud.

The command-line report probes the local ``bpy`` install live for enum options,
including extractor-backed nested enums such as ``node.color_ramp``. Library
calls default to the checked-in generated schema plus static nested fallbacks so
importing this module does not require bpy. In both modes, forward execution is
pure-torch (no render): for each registered node it runs the forward for every
enum option, then classifies the option as:

  - ``handled``   : it ran and produced output distinct from every other option
                    under at least one input/property context
  - ``ignored``   : it ran but produced output bit-identical to another option
                    under *every* context probed -- i.e. the branch is not
                    distinguished (a silent fallback, the dangerous case)
  - ``raises``    : the forward raised NotImplementedError for it (an explicit,
                    loud gap -- preferable to a silent fallback)
  - ``by-design`` : it coincides with another branch (or raises) *by design* --
                    unreachable in a shader tree, or degenerate under the
                    canonical scene (object matrix is identity, plane normal is
                    +Z). These are verified against the EEVEE oracle, not bugs.
  - ``error``     : some other exception (the probe couldn't exercise it)

The classifier is deliberately conservative against *false positives* (which
would cry wolf) and *false negatives* (which would hide a real fallback, as a
single under-sampled input once nearly did for ShaderNodeNormalMap): it probes
several input regimes AND varies co-dependent enum/bool props, comparing the
*whole* output dict. An option is only ``ignored`` if it collapses onto another
branch under EVERY one of those contexts.

Run as a script to (re)write ``docs/enum_coverage.md``::

    python -m diff_bpy.enum_coverage
    python -m diff_bpy.enum_coverage --offline
"""

from __future__ import annotations

import argparse
import itertools
import os
from typing import Literal, Optional

import torch

from diff_bpy.probe_cases import EXTRACTED_ENUM_PROBES, ExtractedEnumProbe

Source = Literal["generated", "live"]

# Input regimes -- the same probe is run under each so that branches which only
# diverge on a particular kind of input cannot hide. Adding a regime can only
# *reveal* distinctness (turn an ⚠️ into a ✅), never the reverse.
_REGIMES = (0, 1, 2)

# (bl_idname, prop, option) -> reason. These coincide with another branch, or
# raise, BY DESIGN -- they are not silent fallbacks:
#   * unreachable in a shader tree (no EEVEE oracle can ever exercise them),
#   * degenerate under the canonical scene (object matrix_world is the identity,
#     the plane normal is +Z), where EEVEE renders them identically too, or
#   * a distinction EEVEE itself does not make (verified: pairwise EEVEE render
#     diff == 0.000), so collapsing them is faithful, not a missing branch.
# Each is verified against the EEVEE oracle (see the cited node test / probe log).
_BY_DESIGN = {
    ("ShaderNodeMix", "data_type", "ROTATION"):
        "Geometry-Nodes-only mode; not assignable in a shader tree, no oracle",
    ("ShaderNodeVectorTransform", "convert_from", "WORLD"):
        "object matrix_world is identity in the canonical scene -> WORLD == OBJECT",
    ("ShaderNodeVectorTransform", "convert_from", "OBJECT"):
        "object matrix_world is identity in the canonical scene -> WORLD == OBJECT",
    ("ShaderNodeVectorTransform", "convert_to", "WORLD"):
        "object matrix_world is identity in the canonical scene -> WORLD == OBJECT",
    ("ShaderNodeVectorTransform", "convert_to", "OBJECT"):
        "object matrix_world is identity in the canonical scene -> WORLD == OBJECT",
    ("ShaderNodeTangent", "axis", "X"):
        "RADIAL X is purely Z-aligned on the flat plane (N=+Z) -> 0, matches EEVEE",
    ("ShaderNodeTangent", "axis", "Y"):
        "RADIAL Y is purely Z-aligned on the flat plane (N=+Z) -> 0, matches EEVEE",
    # Spatial spaces that coincide on the identity-matrix canonical plane.
    ("ShaderNodeDisplacement", "space", "OBJECT"):
        "object matrix_world is identity in the canonical scene -> OBJECT == WORLD",
    ("ShaderNodeDisplacement", "space", "WORLD"):
        "object matrix_world is identity in the canonical scene -> OBJECT == WORLD",
    ("ShaderNodeVectorDisplacement", "space", "OBJECT"):
        "object matrix_world is identity in the canonical scene -> OBJECT == WORLD",
    ("ShaderNodeVectorDisplacement", "space", "WORLD"):
        "object matrix_world is identity in the canonical scene -> OBJECT == WORLD",
    # Distinctions EEVEE itself does not render (oracle pairwise diff == 0.000):
    # EEVEE supports only its own GGX/multiscatter model and a screen-space SSS,
    # so the Cycles-only sheen/toon/SSS variants render identically.
    ("ShaderNodeBsdfSheen", "distribution", "ASHIKHMIN"):
        "EEVEE renders Sheen ASHIKHMIN == MICROFIBER (oracle diff 0.000)",
    ("ShaderNodeBsdfSheen", "distribution", "MICROFIBER"):
        "EEVEE renders Sheen ASHIKHMIN == MICROFIBER (oracle diff 0.000)",
    ("ShaderNodeBsdfToon", "component", "DIFFUSE"):
        "EEVEE renders Toon DIFFUSE == GLOSSY (oracle diff 0.000)",
    ("ShaderNodeBsdfToon", "component", "GLOSSY"):
        "EEVEE renders Toon DIFFUSE == GLOSSY (oracle diff 0.000)",
    ("ShaderNodeSubsurfaceScattering", "falloff", "BURLEY"):
        "EEVEE renders all SSS falloffs identically (oracle diff 0.000)",
    ("ShaderNodeSubsurfaceScattering", "falloff", "RANDOM_WALK"):
        "EEVEE renders all SSS falloffs identically (oracle diff 0.000)",
    ("ShaderNodeSubsurfaceScattering", "falloff", "RANDOM_WALK_SKIN"):
        "EEVEE renders all SSS falloffs identically (oracle diff 0.000)",
    ("ShaderNodeSubsurfaceScattering", "falloff", "RANDOM_WALK_LEGACY"):
        "EEVEE renders all SSS falloffs identically (oracle diff 0.000)",
    ("ShaderNodeBsdfPrincipled", "subsurface_method", "BURLEY"):
        "EEVEE renders all SSS methods identically (oracle diff 0.000)",
    ("ShaderNodeBsdfPrincipled", "subsurface_method", "RANDOM_WALK"):
        "EEVEE renders all SSS methods identically (oracle diff 0.000)",
    ("ShaderNodeBsdfPrincipled", "subsurface_method", "RANDOM_WALK_SKIN"):
        "EEVEE renders all SSS methods identically (oracle diff 0.000)",
    ("ShaderNodeBsdfPrincipled", "subsurface_method", "RANDOM_WALK_LEGACY"):
        "EEVEE renders all SSS methods identically (oracle diff 0.000)",
    # Single-scatter distributions render identically (EEVEE collapses BECKMANN /
    # ASHIKHMIN_SHIRLEY to GGX); MULTI_GGX is distinct (multiscatter, reads ✅).
    # On Principled (only GGX + MULTI_GGX) GGX has no single-scatter twin, so it
    # reads ✅ there -- only the nodes that list several single-scatter options
    # have a faithful intra-group coincidence.
    ("ShaderNodeBsdfAnisotropic", "distribution", "BECKMANN"):
        "EEVEE renders BECKMANN/GGX/ASHIKHMIN_SHIRLEY as single-scatter GGX (oracle diff 0.000)",
    ("ShaderNodeBsdfAnisotropic", "distribution", "GGX"):
        "EEVEE renders BECKMANN/GGX/ASHIKHMIN_SHIRLEY as single-scatter GGX (oracle diff 0.000)",
    ("ShaderNodeBsdfAnisotropic", "distribution", "ASHIKHMIN_SHIRLEY"):
        "EEVEE renders BECKMANN/GGX/ASHIKHMIN_SHIRLEY as single-scatter GGX (oracle diff 0.000)",
    ("ShaderNodeBsdfMetallic", "distribution", "BECKMANN"):
        "EEVEE renders BECKMANN/GGX as single-scatter GGX (oracle diff 0.000)",
    ("ShaderNodeBsdfMetallic", "distribution", "GGX"):
        "EEVEE renders BECKMANN/GGX as single-scatter GGX (oracle diff 0.000)",
    # ColorRamp hue modes are path selectors over a hue pair: NEAR/FAR alias one
    # of CW/CCW depending on the two stop hues, so no single fixture can make all
    # four options globally unique. Dedicated EEVEE alignment tests cover them in
    # HSV and HSL modes.
    ("ShaderNodeValToRGB", "color_ramp.hue_interpolation", "NEAR"):
        "ColorRamp NEAR aliases CW or CCW depending on stop hue distance",
    ("ShaderNodeValToRGB", "color_ramp.hue_interpolation", "FAR"):
        "ColorRamp FAR aliases CW or CCW depending on stop hue distance",
    ("ShaderNodeValToRGB", "color_ramp.hue_interpolation", "CW"):
        "ColorRamp CW is also selected by NEAR/FAR for some hue pairs",
    ("ShaderNodeValToRGB", "color_ramp.hue_interpolation", "CCW"):
        "ColorRamp CCW is also selected by NEAR/FAR for some hue pairs",
    # CurveMapping tone: EEVEE's shader curve nodes (Float/RGB/Vector) ignore the
    # tone enum entirely -- the FILMLIKE shoulder is applied only in Blender's
    # compositor / colour-management table path, never in the ShaderNode*Curve GLSL
    # codegen or CurveMapping.evaluate -- so STANDARD and FILMLIKE render
    # bit-identically (oracle diff 0.000) and neither is distinguishable. The
    # forward treats FILMLIKE as a faithful no-op (see nodes/_curve.py).
    ("ShaderNodeFloatCurve", "mapping.tone", "STANDARD"):
        "EEVEE shader curve nodes ignore tone -> STANDARD == FILMLIKE (oracle diff 0.000)",
    ("ShaderNodeFloatCurve", "mapping.tone", "FILMLIKE"):
        "EEVEE shader curve nodes ignore tone -> STANDARD == FILMLIKE (oracle diff 0.000)",
    ("ShaderNodeRGBCurve", "mapping.tone", "STANDARD"):
        "EEVEE shader curve nodes ignore tone -> STANDARD == FILMLIKE (oracle diff 0.000)",
    ("ShaderNodeRGBCurve", "mapping.tone", "FILMLIKE"):
        "EEVEE shader curve nodes ignore tone -> STANDARD == FILMLIKE (oracle diff 0.000)",
    ("ShaderNodeVectorCurve", "mapping.tone", "STANDARD"):
        "EEVEE shader curve nodes ignore tone -> STANDARD == FILMLIKE (oracle diff 0.000)",
    ("ShaderNodeVectorCurve", "mapping.tone", "FILMLIKE"):
        "EEVEE shader curve nodes ignore tone -> STANDARD == FILMLIKE (oracle diff 0.000)",
    # NormalMap: TANGENT is distinct (✅); the object/world and blender pairs
    # coincide only because the canonical object matrix_world is the identity
    # (the (2,-2,-2) blender decode keeps the two pairs distinct from each other).
    ("ShaderNodeNormalMap", "space", "OBJECT"):
        "object matrix_world is identity in the canonical scene -> OBJECT == WORLD",
    ("ShaderNodeNormalMap", "space", "WORLD"):
        "object matrix_world is identity in the canonical scene -> OBJECT == WORLD",
    ("ShaderNodeNormalMap", "space", "BLENDER_OBJECT"):
        "object matrix_world is identity -> BLENDER_OBJECT == BLENDER_WORLD",
    ("ShaderNodeNormalMap", "space", "BLENDER_WORLD"):
        "object matrix_world is identity -> BLENDER_OBJECT == BLENDER_WORLD",
    # NormalMap `base` (ORIGINAL vs DISPLACED) chooses the geometric normal the map
    # perturbs; the canonical plane carries no displacement, so the displaced normal
    # equals the original one and the two coincide exactly (scene-degenerate, like
    # OBJECT == WORLD). `convention` (OPENGL/DIRECTX) IS distinct -- DirectX flips
    # the decoded Y -- so it is not listed here and reads ✅.
    ("ShaderNodeNormalMap", "base", "ORIGINAL"):
        "flat canonical plane has no displacement -> ORIGINAL == DISPLACED",
    ("ShaderNodeNormalMap", "base", "DISPLACED"):
        "flat canonical plane has no displacement -> ORIGINAL == DISPLACED",
}

# Sink nodes whose forward returns no socket (the executor reads ir.output
# directly), so any enum on them -- e.g. the Output `target` (ALL/EEVEE/CYCLES)
# -- cannot affect the traced graph. Their enum options coincide trivially.
_SINK_NODES = {"ShaderNodeOutputMaterial", "ShaderNodeOutputWorld",
               "ShaderNodeOutputLight", "ShaderNodeOutputAOV"}


def _make_inputs(spec, ctx, regime, scalar_floats=False):
    """Build a representative ``{socket_id: tensor}`` for a node's inputs.

    ``regime`` selects a different spatially-varied field so that branches which
    only diverge on a particular input kind are still separated:

    * 0 -- parallel offsets (operands distinct, ordered); separates binary ops.
    * 1 -- a wide vector field spanning negatives/fractions/>1 and *mixed*
      per-channel operand ordering; separates abs/fract/sign/ceil and
      min/max-style colour blends (LIGHTEN vs MIX, DARKEN vs MIX).
    * 2 -- *varying slopes* per scalar socket so ratios like MapRange's factor
      sweep through (0,1), and Min/Max cross (inverted bounds); separates
      interpolation curves and Clamp MINMAX vs RANGE.

    ``scalar_floats`` feeds a single distinct constant for each float/int socket
    instead of a field, for nodes that reduce a scalar control input to a Python
    float (e.g. TexWave's ``Detail`` octave count). The Vector socket stays a
    field so spatial enum branches still diverge.
    """
    h, w = ctx.resolution
    base = torch.linspace(-1.3, 2.1, h * w).reshape(h, w, 1)
    inputs = {}
    fi = 0
    for s in spec.inputs:
        # Key by IDENTIFIER, not name: Math/VectorMath etc. have several inputs
        # all named "Value" (identifiers Value / Value_001 / ...); forwards read
        # them by identifier, so keying by name would collapse the operands.
        key = s.identifier
        if scalar_floats and s.type in ("float", "int"):
            inputs[key] = torch.tensor([0.6 + 0.3 * fi])
            fi += 1
            continue
        if s.type in ("vector", "rgba"):
            if s.identifier == "Vector":
                if regime == 1:
                    inputs[key] = 3.0 * ctx.generated - 1.2 + 0.07 * fi  # negatives/>1
                else:
                    inputs[key] = ctx.generated + 0.11 * fi
            else:
                if regime == 1:
                    sgn = 1.0 if fi % 2 == 0 else -1.0  # mixed per-channel ordering
                    inputs[key] = torch.cat(
                        [base + sgn * 0.25, base * 0.6 - sgn * 0.15,
                         base * -0.3 + 0.5 - sgn * 0.2], dim=-1)
                elif regime == 2:
                    inputs[key] = torch.cat(
                        [base * (1.0 + 0.3 * fi) - 0.2 * fi, base * 0.5 + 0.1 * fi,
                         base * -0.4 + 0.7], dim=-1)
                else:
                    inputs[key] = torch.cat(
                        [base + 0.3 * fi, base * 0.5 - 0.2 + 0.2 * fi,
                         base * -0.4 + 0.7], dim=-1)
            fi += 1
        elif s.type in ("float", "int"):
            if regime == 2:
                inputs[key] = base * (1.0 + 0.3 * fi) - 0.2 * fi  # varying slope
            else:
                inputs[key] = base + 0.37 * fi
            fi += 1
        elif s.type == "bool":
            inputs[key] = (base > 0.5).to(base.dtype)
            fi += 1
    return inputs


def _closure_sig(c):
    """Render-affecting signature of a shader Closure.

    Shader nodes return a :class:`Closure`, not a tensor, so a plain tensor
    comparison would make every distribution/fresnel option look identical (the
    bug that hid the single- vs multi-scatter distinction). This captures the
    fields the forward shader actually consumes -- including ``multiscatter`` and
    ``fresnel_type`` -- so a MULTI_GGX closure reads distinct from single-scatter.
    """
    from diff_bpy.closure import (AddClosure, BsdfClosure, EmissionClosure,
                                  MixClosure)
    if isinstance(c, BsdfClosure):
        p = c.params
        parts = [c.kind, getattr(p, "multiscatter", True), getattr(p, "fresnel_type", None)]
        for f in ("base_color", "metallic", "roughness", "normal", "edge_tint",
                  "anisotropy", "specular_ior_level", "ior"):
            parts.append(_value_sig(getattr(p, f, None)))
        return ("bsdf", tuple(parts))
    if isinstance(c, EmissionClosure):
        return ("emission", _value_sig(c.color), _value_sig(c.strength))
    if isinstance(c, MixClosure):
        return ("mix", _value_sig(c.fac), _closure_sig(c.a), _closure_sig(c.b))
    if isinstance(c, AddClosure):
        return ("add", _closure_sig(c.a), _closure_sig(c.b))
    return ("closure", type(c).__name__)


def _value_sig(v):
    from diff_bpy.closure import Closure
    if torch.is_tensor(v):
        return v.detach().clone()
    if isinstance(v, Closure):
        return _closure_sig(v)
    return ("scalar", v)


def _signature(out):
    """A comparison key over the *whole* output (all sockets, sorted).

    Comparing only the first socket would make scalar ops (VectorMath
    DOT_PRODUCT/LENGTH/DISTANCE, whose distinguishing output is the ``Value``
    socket while ``Vector`` is zero) look identical to one another.
    """
    if isinstance(out, dict):
        return tuple((k, _value_sig(out[k])) for k in sorted(out))
    return _value_sig(out)


def _sig_equal(a, b) -> bool:
    """Structural equality over the nested (tensor | tuple | scalar) signatures."""
    if torch.is_tensor(a) or torch.is_tensor(b):
        return (torch.is_tensor(a) and torch.is_tensor(b)
                and a.shape == b.shape and torch.equal(a, b))
    if isinstance(a, tuple) or isinstance(b, tuple):
        return (isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b)
                and all(_sig_equal(x, y) for x, y in zip(a, b)))
    return a == b


def _prop_combos(spec, tested_prop) -> list[dict]:
    """Settings of the *other* enum/bool props to vary while probing one prop.

    An option's effect can depend on a co-dependent prop (VectorTransform's
    vector_type only splits POINT from VECTOR when convert_to has a non-zero
    translation; MapRange's interpolation only shows when clamp is off). Varying
    them lets such an option read as ``handled`` instead of a false ⚠️. Capped to
    keep the cartesian product small.
    """
    axes = []
    for p in spec.props:
        if p.name == tested_prop.name:
            continue
        if p.type == "enum" and p.enum_items:
            axes.append((p.name, list(p.enum_items)))
        elif p.type == "bool":
            axes.append((p.name, [True, False]))
    total = 1
    for _, values in axes:
        total *= len(values)
    if total > 48:  # too many: restrict each other-prop to {default-ish, alt}
        axes = [(name, values[:2]) for name, values in axes]
    combos = [dict(zip([a[0] for a in axes], choice))
              for choice in itertools.product(*[a[1] for a in axes])] if axes else [{}]
    return combos


def _reclassify(bl_idname, prop, option, status):
    if status in ("ignored", "raises") and (bl_idname, prop, option) in _BY_DESIGN:
        return "by-design"
    return status


def _classify_enum_options(
    bl_idname: str,
    prop: str,
    prop_key: str,
    options: tuple[str, ...],
    fn,
    ctx,
    base_props: dict,
    mk_inputs,
    combos: list[dict],
):
    """Classify one enum property over a shared fixture."""
    inp0 = mk_inputs(0)
    default_status = {}
    for opt in options:
        props = dict(base_props)
        props[prop_key] = opt
        try:
            fn(inp0, props, ctx)
            default_status[opt] = "ran"
        except NotImplementedError:
            default_status[opt] = "raises"
        except Exception:
            default_status[opt] = "error"

    ran = [o for o in options if default_status[o] == "ran"]
    distinct = {o: False for o in ran}
    for regime in _REGIMES:
        inp = mk_inputs(regime)
        for combo in combos:
            sigs = {}
            for opt in ran:
                props = dict(base_props)
                props.update(combo)
                props[prop_key] = opt
                try:
                    sigs[opt] = _signature(fn(inp, props, ctx))
                except Exception:
                    pass
            for opt, sig in sigs.items():
                if not any(q != opt and _sig_equal(sig, qs) for q, qs in sigs.items()):
                    distinct[opt] = True

    records = []
    for opt in options:
        if default_status[opt] == "raises":
            st = "raises"
        elif default_status[opt] == "error":
            st = "error"
        elif distinct.get(opt):
            st = "handled"
        else:
            st = "ignored"
        records.append({"prop": prop, "option": opt,
                        "status": _reclassify(bl_idname, prop, opt, st)})
    return records


def probe_node(bl_idname, spec, fn, ctx) -> list[dict]:
    """Return one record per (enum prop, option): {prop, option, status}."""
    records = []
    base_props = {p.name: p.default for p in spec.props}
    for p in spec.props:
        if p.type != "enum" or not p.enum_items:
            continue
        if bl_idname in _SINK_NODES:
            # No output socket -> the enum cannot affect the traced graph.
            for opt in p.enum_items:
                records.append({"prop": p.name, "option": opt, "status": "by-design"})
            continue

        # Some nodes reduce a float control socket to a Python scalar (TexWave's
        # Detail octave count); a field input makes them raise. Detect that on
        # the default option and fall back to scalar float inputs for this node.
        scalar = False
        try:
            fn(_make_inputs(spec, ctx, 0), {**base_props, p.name: p.default}, ctx)
        except NotImplementedError:
            pass
        except Exception:
            scalar = True

        def mk(regime):
            return _make_inputs(spec, ctx, regime, scalar_floats=scalar)

        records.extend(_classify_enum_options(
            bl_idname,
            p.name,
            p.name,
            tuple(p.enum_items),
            fn,
            ctx,
            base_props,
            mk,
            _prop_combos(spec, p),
        ))
    return records


def _source_specs(source: Source):
    if source == "generated":
        from diff_bpy.schema import load_specs

        return load_specs()
    if source == "live":
        from diff_bpy.schema.probe import build_material_node_specs

        specs, _skipped, _metadata, _version = build_material_node_specs()
        return specs
    raise ValueError(f"unknown enum coverage source {source!r}")


def _path_enum_options(node, prop_path: str) -> tuple[str, ...]:
    obj = node
    parts = prop_path.split(".")
    for part in parts[:-1]:
        obj = getattr(obj, part)
    prop = obj.bl_rna.properties[parts[-1]]
    return tuple(item.identifier for item in prop.enum_items)


def _extracted_enum_options(source: Source) -> dict[ExtractedEnumProbe, tuple[str, ...]]:
    options = {probe: probe.fallback_options for probe in EXTRACTED_ENUM_PROBES}
    if source != "live":
        return options

    import bpy

    mat = bpy.data.materials.new("diffbpy_enum_probe")
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    try:
        for probe in EXTRACTED_ENUM_PROBES:
            node = nt.nodes.new(probe.bl_idname)
            try:
                options[probe] = _path_enum_options(node, probe.prop)
            finally:
                nt.nodes.remove(node)
    finally:
        bpy.data.materials.remove(mat)
    return options


def _color_ramp_base_props() -> dict:
    props = {
        "__ramp_n__": 3,
        "__ramp_pos_keys__": ("ramp_pos_0", "ramp_pos_1", "ramp_pos_2"),
        "__ramp_col_keys__": ("ramp_col_0", "ramp_col_1", "ramp_col_2"),
        "ramp_pos_0": torch.tensor([0.0]),
        "ramp_pos_1": torch.tensor([0.5]),
        "ramp_pos_2": torch.tensor([1.0]),
        "ramp_col_0": torch.tensor([0.05, 0.05, 0.5]),
        "ramp_col_1": torch.tensor([0.9, 0.05, 0.2]),
        "ramp_col_2": torch.tensor([1.0, 0.85, 0.1]),
        "interpolation": "LINEAR",
        "color_mode": "RGB",
        "hue_interpolation": "NEAR",
    }
    return props


def _color_ramp_inputs(ctx, regime):
    h, w = ctx.resolution
    if regime == 1:
        fac = torch.linspace(1.0, 0.0, h * w)
    elif regime == 2:
        fac = torch.linspace(-0.2, 1.2, h * w).clamp(0.0, 1.0)
    else:
        fac = torch.linspace(0.0, 1.0, h * w)
    return {"Fac": fac.reshape(h, w, 1)}


def _probe_extracted_enum(probe: ExtractedEnumProbe, options: tuple[str, ...], fn, ctx):
    if probe.fixture == "color_ramp":
        combos = ([{"color_mode": "HSV"}, {"color_mode": "HSL"}]
                  if probe.prop_key == "hue_interpolation" else [{}])
        return _classify_enum_options(
            probe.bl_idname,
            probe.prop,
            probe.prop_key,
            options,
            fn,
            ctx,
            _color_ramp_base_props(),
            lambda regime: _color_ramp_inputs(ctx, regime),
            combos,
        )
    if probe.fixture.startswith("curve_mapping_"):
        return _classify_enum_options(
            probe.bl_idname,
            probe.prop,
            probe.prop_key,
            options,
            fn,
            ctx,
            _curve_mapping_base_props(probe.fixture),
            lambda regime: _curve_mapping_inputs(probe.fixture, ctx, regime),
            [{}],
        )
    raise ValueError(f"unknown extracted enum fixture {probe.fixture!r}")


def _curve_mapping_base_props(fixture: str) -> dict:
    n_curves = {
        "curve_mapping_rgb": 4,
        "curve_mapping_vector": 3,
        "curve_mapping_float": 1,
    }[fixture]
    props = {
        "__curve_n__": n_curves,
        "__curve_point_keys__": [],
        "extend": "EXTRAPOLATED",
        "tone": "STANDARD",
    }
    for ci in range(n_curves):
        keys = []
        for pi, loc in enumerate(((0.0, 0.0), (0.5, 0.85), (1.0, 0.15))):
            key = f"curve_{ci}_{pi}"
            props[key] = torch.tensor(loc)
            keys.append(key)
        props["__curve_point_keys__"].append(keys)
    return props


def _curve_mapping_inputs(fixture: str, ctx, regime):
    h, w = ctx.resolution
    if regime == 1:
        base = torch.linspace(1.0, 0.0, h * w).reshape(h, w, 1)
    elif regime == 2:
        base = torch.linspace(-0.25, 1.25, h * w).reshape(h, w, 1)
    else:
        base = torch.linspace(0.0, 1.0, h * w).reshape(h, w, 1)

    if fixture == "curve_mapping_float":
        return {"Value": base, "Factor": torch.ones_like(base)}
    if fixture == "curve_mapping_rgb":
        color = torch.cat([base, (1.0 - base).clamp(0, 1), base * 0.5 + 0.2], dim=-1)
        return {"Color": color, "Fac": torch.ones_like(base)}
    if fixture == "curve_mapping_vector":
        vector = torch.cat([base, base * 0.3 + 0.2, 1.0 - base], dim=-1)
        return {"Vector": vector, "Fac": torch.ones_like(base)}
    raise ValueError(f"unknown curve fixture {fixture!r}")


def coverage_rows(source: Source = "generated") -> list[dict]:
    from diff_bpy.nodes import registry
    from diff_bpy.nodes._context import make_plane_context

    specs = _source_specs(source)
    extracted_options = _extracted_enum_options(source)
    extracted_by_node: dict[str, list[ExtractedEnumProbe]] = {}
    for probe in EXTRACTED_ENUM_PROBES:
        extracted_by_node.setdefault(probe.bl_idname, []).append(probe)

    ctx = make_plane_context(res=4)
    rows = []
    for bl_idname in sorted(registry.registered()):
        spec = specs.get(bl_idname)
        fn = registry.get(bl_idname)
        if spec is None or fn is None:
            continue
        recs = probe_node(bl_idname, spec, fn, ctx)
        for probe in extracted_by_node.get(bl_idname, []):
            recs.extend(_probe_extracted_enum(probe, extracted_options[probe], fn, ctx))
        if recs:
            rows.append({"bl_idname": bl_idname, "records": recs})
    return rows


_MARK = {"handled": "✅", "raises": "❌", "ignored": "⚠️",
         "by-design": "ℹ️", "error": "❓"}


def to_markdown(source: Source = "generated") -> str:
    rows = coverage_rows(source=source)
    n_opt = sum(len(r["records"]) for r in rows)
    n_bad = sum(1 for r in rows for x in r["records"] if x["status"] in ("raises", "ignored"))
    n_design = sum(1 for r in rows for x in r["records"] if x["status"] == "by-design")
    lines = [
        "# Enum-Branch Coverage",
        "",
        f"> Auto-generated by `python -m diff_bpy.enum_coverage` ({source} enum probe;",
        "> forward execution is pure-torch). For each node-level enum property and",
        "> extractor-backed nested enum case, every Blender option is run through the",
        "> forward under several input regimes and co-dependent property settings, and",
        "> classified by comparing the whole output dict. ✅ handled (distinct output) ·",
        "> ⚠️ silently falls back to another branch (none should remain — this is the",
        "> dangerous case) · ❌ raises NotImplementedError (a loud, explicit gap) ·",
        "> ℹ️ coincides/raises **by design** (unreachable in a shader tree, or degenerate",
        "> under the canonical scene — oracle-confirmed, not a fallback) · ❓ other error.",
        "",
        f"**{n_opt}** enum options across **{len(rows)}** nodes; "
        f"**{n_bad}** not distinctly handled (⚠️/❌), "
        f"**{n_design}** coincide by design (ℹ️).",
        "",
    ]
    for r in rows:
        by_prop: dict[str, list] = {}
        for x in r["records"]:
            by_prop.setdefault(x["prop"], []).append(x)
        chunks = []
        for prop, recs in by_prop.items():
            opts = " ".join(f"{_MARK[x['status']]}{x['option']}" for x in recs)
            chunks.append(f"`{prop}`: {opts}")
        if chunks:
            lines.append(f"- **{r['bl_idname']}** — " + " · ".join(chunks))
    return "\n".join(lines).rstrip() + "\n"


def write_markdown(path: Optional[str] = None, source: Source = "generated") -> str:
    if path is None:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(here, "docs", "enum_coverage.md")
    with open(path, "w") as f:
        f.write(to_markdown(source=source))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("live", "generated"), default="live",
                        help="enum universe to report; CLI defaults to live bpy probing")
    parser.add_argument("--offline", action="store_true",
                        help="alias for --source generated, useful without bpy installed")
    args = parser.parse_args()
    source = "generated" if args.offline else args.source
    out = write_markdown(source=source)
    print(f"[enum_coverage] wrote {out} (source={source})")
