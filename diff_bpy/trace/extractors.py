"""Per-node extractors for differentiable parameters that are not input sockets.

Some nodes carry optimizable data in node *properties* rather than input sockets:
ColorRamp stop positions/colors (``node.color_ramp.elements``) and the control
points of curve nodes (``node.mapping.curves[*].points``). The canonical tracer
calls the extractor registered for a node's ``bl_idname`` (if any); the extractor
adds :class:`Parameter` entries to the ParamStore and returns:

* ``param_props``: ``{key: InputBinding.from_param(pid)}`` merged into the IR
  node's ``param_props`` (the executor resolves these to tensors and passes them
  to the forward via ``props[key]``), and
* ``const_props``: ``{key: value}`` baked, non-differentiable structural data the
  forward needs (e.g. number of stops, interpolation mode) merged into ``props``.

This module imports bpy (it reads live node data); it is part of the trace layer.
"""

from __future__ import annotations

from typing import Callable

from diff_bpy.ir import InputBinding
from diff_bpy.params import Parameter, ParamAddress, ParamStore, ParamTransform

# extractor(node, store) -> (param_props, const_props)
Extractor = Callable[[object, ParamStore], tuple[dict, dict]]

_EXTRACTORS: dict[str, Extractor] = {}


def register_extractor(*bl_idnames: str):
    def deco(fn: Extractor) -> Extractor:
        for b in bl_idnames:
            _EXTRACTORS[b] = fn
        return fn

    return deco


def get_extractor(bl_idname: str):
    return _EXTRACTORS.get(bl_idname)


# Unit-interval transform: ColorRamp positions, colors, and curve coords all live
# in [0, 1] (curve x/y can exceed it, but optimizing in normalized [0,1] space is
# fine and keeps the optimizer well-conditioned for the common case).
_UNIT = ParamTransform(lo=0.0, hi=1.0, space="linear")
_FREE = ParamTransform()  # identity (unbounded), for curve coordinates


@register_extractor("ShaderNodeValToRGB")
def _extract_color_ramp(node, store: ParamStore) -> tuple[dict, dict]:
    ramp = node.color_ramp
    elements = list(ramp.elements)
    positions = []
    colors = []
    alphas = []
    param_props: dict = {}
    for i, e in enumerate(elements):
        # Position (scalar, [0,1]) -> differentiable parameter.
        ppid = f"{node.name}/ramp/{i}/position"
        store.add(ppid, Parameter.from_blender_value(
            float(e.position),
            ParamAddress(node.name, "colorramp_elem", f"{i}.position", None),
            _UNIT, "float"))
        param_props[f"ramp_pos_{i}"] = InputBinding.from_param(ppid)
        positions.append(f"ramp_pos_{i}")

        # Color (RGB, [0,1]) -> differentiable parameter.
        cpid = f"{node.name}/ramp/{i}/color"
        store.add(cpid, Parameter.from_blender_value(
            [float(c) for c in e.color][:3],
            ParamAddress(node.name, "colorramp_elem", f"{i}.color", None),
            _UNIT, "rgba"))
        param_props[f"ramp_col_{i}"] = InputBinding.from_param(cpid)
        colors.append(f"ramp_col_{i}")

        # Alpha (scalar, [0,1]) -> differentiable parameter; the forward
        # interpolates it exactly like the color channels (BKE out[3]).
        apid = f"{node.name}/ramp/{i}/alpha"
        store.add(apid, Parameter.from_blender_value(
            float(e.alpha),
            ParamAddress(node.name, "colorramp_elem", f"{i}.alpha", None),
            _UNIT, "float"))
        param_props[f"ramp_alpha_{i}"] = InputBinding.from_param(apid)
        alphas.append(f"ramp_alpha_{i}")

    const_props = {
        "__ramp_n__": len(elements),
        "__ramp_pos_keys__": positions,
        "__ramp_col_keys__": colors,
        "__ramp_alpha_keys__": alphas,
        "color_mode": ramp.color_mode,
        "interpolation": ramp.interpolation,
        "hue_interpolation": getattr(ramp, "hue_interpolation", "NEAR"),
    }
    return param_props, const_props


def _extract_curve_mapping(node, store: ParamStore, n_curves: int) -> tuple[dict, dict]:
    """Shared extractor for RGB/Vector/Float curve nodes (node.mapping.curves)."""
    mapping = node.mapping
    mapping.initialize()
    param_props: dict = {}
    curve_point_keys: list[list[str]] = []
    curve_handle_types: list[list[str]] = []
    for ci in range(n_curves):
        curve = mapping.curves[ci]
        keys = []
        handle_types = []
        for pi, pt in enumerate(curve.points):
            # x and y of each control point -> a 2-vector parameter (identity space).
            pid = f"{node.name}/curve/{ci}/{pi}"
            store.add(pid, Parameter.from_blender_value(
                [float(pt.location[0]), float(pt.location[1])],
                ParamAddress(node.name, "curve_pt", f"{ci}.{pi}", None),
                _FREE, "vec3"))
            key = f"curve_{ci}_{pi}"
            param_props[key] = InputBinding.from_param(pid)
            keys.append(key)
            # Per-point handle type (AUTO / AUTO_CLAMPED / VECTOR) -> baked
            # structural data; the bezier evaluator branches on it.
            handle_types.append(str(getattr(pt, "handle_type", "AUTO")))
        curve_point_keys.append(keys)
        curve_handle_types.append(handle_types)

    const_props = {
        "__curve_n__": n_curves,
        "__curve_point_keys__": curve_point_keys,
        "__curve_handle_types__": curve_handle_types,
        "extend": getattr(mapping, "extend", "EXTRAPOLATED"),
        "tone": getattr(mapping, "tone", "STANDARD"),
    }
    return param_props, const_props


@register_extractor("ShaderNodeRGBCurve")
def _extract_rgb_curve(node, store: ParamStore) -> tuple[dict, dict]:
    # curves: 0=R, 1=G, 2=B, 3=combined (C).
    return _extract_curve_mapping(node, store, 4)


@register_extractor("ShaderNodeVectorCurve")
def _extract_vector_curve(node, store: ParamStore) -> tuple[dict, dict]:
    return _extract_curve_mapping(node, store, 3)


@register_extractor("ShaderNodeFloatCurve")
def _extract_float_curve(node, store: ParamStore) -> tuple[dict, dict]:
    return _extract_curve_mapping(node, store, 1)
