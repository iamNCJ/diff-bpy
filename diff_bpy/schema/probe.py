"""Generate ``generated.py`` by introspecting bpy (Blender) shader nodes.

Run inside an environment that has bpy::

    python -m diff_bpy.schema.probe                 # writes diff_bpy/schema/generated.py
    python -m diff_bpy.schema.probe --out /tmp/x.py

This is the only schema module that imports bpy. The emitted file is checked in
and diffable; it captures, per shader node type, the input/output sockets (with
types, defaults, and soft/hard limits) and the configurable enum/bool/int/float
properties, plus the Blender version stamp.
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Optional

# bpy is imported lazily inside main() so that merely importing this module
# (e.g. for tooling) does not require Blender.

_LIM_INF = 1e30  # treat |limit| >= this as "unbounded" -> None

# Current Blender still accepts this legacy Python node id and canonicalizes it
# to ShaderNodeBsdfAnisotropic. Blender's alias map is not enumerable through
# bpy, so keep the verified compatibility ids here instead of making coverage
# depend on a Blender source checkout.
LEGACY_NODE_ALIASES = {
    "ShaderNodeBsdfGlossy": "ShaderNodeBsdfAnisotropic",
}


def _socket_type(bl_idname: str) -> str:
    if bl_idname.startswith("NodeSocketFloat"):
        return "float"
    if bl_idname.startswith("NodeSocketVector"):
        return "vector"
    if bl_idname == "NodeSocketColor":
        return "rgba"
    if bl_idname == "NodeSocketShader":
        return "shader"
    if bl_idname.startswith("NodeSocketInt"):
        return "int"
    if bl_idname.startswith("NodeSocketBool"):
        return "bool"
    if bl_idname.startswith("NodeSocketString"):
        return "string"
    return "other"


def _to_py(value: Any) -> Any:
    """Convert a bpy default_value into a plain python scalar/list."""
    try:
        return [float(x) for x in value]  # Vector / Color array
    except TypeError:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value
        return None


def _lim(x: Any) -> Optional[float]:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if x != x or abs(x) >= _LIM_INF:  # NaN or effectively unbounded
        return None
    return x


def _candidate_node_type_names(bpy, base_type) -> list[str]:
    """Return bpy type names that are concrete subclasses of ``base_type``."""
    candidates = []
    for name in dir(bpy.types):
        cls = getattr(bpy.types, name)
        try:
            is_candidate = (
                isinstance(cls, type)
                and issubclass(cls, base_type)
                and cls is not base_type
            )
        except TypeError:
            continue
        if is_candidate:
            candidates.append(name)
    return sorted(candidates)


def _node_spec_from_instance(node, base_props):
    from diff_bpy.schema.spec import NodeSpec, PropSpec, SocketSpec

    inputs = []
    for s in node.inputs:
        t = _socket_type(s.bl_idname)
        default = smin = smax = hmin = hmax = None
        if t in ("float", "vector", "rgba", "int", "bool") and hasattr(s, "default_value"):
            default = _to_py(s.default_value)
            try:
                prop = s.bl_rna.properties["default_value"]
                smin, smax = _lim(prop.soft_min), _lim(prop.soft_max)
                hmin, hmax = _lim(prop.hard_min), _lim(prop.hard_max)
            except Exception:
                pass
        inputs.append(SocketSpec(s.identifier, s.name, t, default, smin, smax, hmin, hmax))

    outputs = [SocketSpec(s.identifier, s.name, _socket_type(s.bl_idname)) for s in node.outputs]

    props = []
    for prop in node.bl_rna.properties:
        if prop.identifier in base_props or prop.is_readonly or getattr(prop, "is_array", False):
            continue
        if prop.type == "ENUM":
            items = tuple(i.identifier for i in prop.enum_items)
            props.append(PropSpec(prop.identifier, "enum", getattr(node, prop.identifier), items))
        elif prop.type in ("BOOLEAN", "INT", "FLOAT"):
            kind = {"BOOLEAN": "bool", "INT": "int", "FLOAT": "float"}[prop.type]
            props.append(PropSpec(prop.identifier, kind, getattr(node, prop.identifier)))

    return NodeSpec(
        bl_idname=node.bl_idname,
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        props=tuple(props),
        default_output=outputs[0].identifier if outputs else None,
    )


def _node_metadata(node, requested_id: str) -> dict[str, Any]:
    return {
        "requested_id": requested_id,
        "bl_idname": node.bl_idname,
        "bl_label": node.bl_label,
        "type": node.type,
        "python_class": type(node).__name__,
        "aliases": [],
    }


def build_node_specs():
    import bpy

    from diff_bpy.schema.spec import NodeSpec

    # Properties common to every node (location, name, inputs, ...). We only want
    # the config properties a specific node type adds on top of these.
    base_props = set(bpy.types.ShaderNode.bl_rna.properties.keys())

    # A scratch material to instantiate nodes in.
    mat = bpy.data.materials.new("diffbpy_probe")
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)

    # All concrete ShaderNode subclasses.
    candidates = _candidate_node_type_names(bpy, bpy.types.ShaderNode)

    specs: dict[str, NodeSpec] = {}
    skipped: list[str] = []
    for bl_idname in sorted(candidates):
        try:
            node = nt.nodes.new(bl_idname)
        except Exception:
            skipped.append(bl_idname)
            continue
        try:
            specs[bl_idname] = _node_spec_from_instance(node, base_props)
        finally:
            nt.nodes.remove(node)

    bpy.data.materials.remove(mat)
    return specs, skipped


def build_material_node_specs():
    """Probe every node class creatable in a material shader node tree.

    This is broader than ``build_node_specs``: it starts from ``bpy.types.Node``
    subclasses, then lets ``material.node_tree.nodes.new(type)`` decide whether a
    type is actually legal in a material tree. Coverage uses this live view so
    non-``ShaderNode*`` structural/closure nodes cannot be silently missed.
    """
    import bpy

    from diff_bpy.schema.spec import NodeSpec

    base_props = set(bpy.types.Node.bl_rna.properties.keys())

    mat = bpy.data.materials.new("diffbpy_material_probe")
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)

    specs: dict[str, NodeSpec] = {}
    metadata: dict[str, dict[str, Any]] = {}
    skipped: list[str] = []
    for requested_id in _candidate_node_type_names(bpy, bpy.types.Node):
        try:
            node = nt.nodes.new(requested_id)
        except Exception:
            skipped.append(requested_id)
            continue
        try:
            specs[node.bl_idname] = _node_spec_from_instance(node, base_props)
            metadata[node.bl_idname] = _node_metadata(node, requested_id)
        finally:
            nt.nodes.remove(node)

    for alias, expected in LEGACY_NODE_ALIASES.items():
        try:
            node = nt.nodes.new(alias)
        except Exception:
            continue
        try:
            if node.bl_idname == expected and node.bl_idname in metadata:
                metadata[node.bl_idname].setdefault("aliases", []).append(alias)
        finally:
            nt.nodes.remove(node)

    bpy.data.materials.remove(mat)
    return specs, skipped, metadata, bpy.app.version_string


def emit(path: str) -> None:
    import bpy

    specs, skipped = build_node_specs()
    version = bpy.app.version_string

    lines = [
        '"""AUTO-GENERATED by diff_bpy.schema.probe -- DO NOT EDIT BY HAND.',
        "",
        f"Generated from Blender {version}. Re-run `python -m diff_bpy.schema.probe`",
        "after a Blender version change; review the diff.",
        '"""',
        "",
        "from diff_bpy.schema.spec import NodeSpec, PropSpec, SocketSpec",
        "",
        f'BLENDER_VERSION = "{version}"',
        "",
        "NODE_SPECS = {",
    ]
    for bl_idname in sorted(specs):
        lines.append(f"    {bl_idname!r}: {specs[bl_idname]!r},")
    lines.append("}")
    lines.append("")

    with open(path, "w") as f:
        f.write("\n".join(lines))

    print(f"[probe] Blender {version}")
    print(f"[probe] wrote {len(specs)} node specs to {path}")
    if skipped:
        print(f"[probe] skipped {len(skipped)} non-instantiable types: {skipped[:8]}{'...' if len(skipped) > 8 else ''}")


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(here, "generated.py"))
    args = parser.parse_args()
    emit(args.out)


if __name__ == "__main__":
    main()
