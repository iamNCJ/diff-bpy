"""Coverage report: which material shader nodes have a registered PyTorch forward.

The command-line report probes the local ``bpy`` install live, using a material
node tree as the authority for which node types exist. Library calls default to
the checked-in generated schema so importing this module does not require bpy.
Nodes in ``overrides.EXCLUDE`` or ``MATERIAL_NODE_EXCLUDE`` are shown as
excluded-by-design and are not counted against the implementation target. Run as
a script to (re)write ``docs/coverage.md``::

    python -m diff_bpy.coverage
"""

from __future__ import annotations

import argparse
import os
from typing import Literal, Optional

_COLOR = {
    "ShaderNodeBlackbody", "ShaderNodeBrightContrast", "ShaderNodeValToRGB",
    "ShaderNodeGamma", "ShaderNodeHueSaturation", "ShaderNodeInvert",
    "ShaderNodeLightFalloff", "ShaderNodeMixRGB", "ShaderNodeRGBCurve",
    "ShaderNodeWavelength", "ShaderNodeCombineColor", "ShaderNodeSeparateColor",
    "ShaderNodeRGBToBW", "ShaderNodeShaderToRGB",
}
_VECTOR = {
    "ShaderNodeCombineXYZ", "ShaderNodeSeparateXYZ", "ShaderNodeMapping",
    "ShaderNodeNormal", "ShaderNodeVectorCurve", "ShaderNodeVectorRotate",
    "ShaderNodeVectorTransform", "ShaderNodeBump", "ShaderNodeDisplacement",
    "ShaderNodeNormalMap", "ShaderNodeVectorDisplacement", "ShaderNodeRadialTiling",
    "ShaderNodeVectorMath",
}
_CONVERTER = {
    "ShaderNodeMath", "ShaderNodeClamp", "ShaderNodeFloatCurve",
    "ShaderNodeMapRange", "ShaderNodeMix", "ShaderNodeSqueeze",
}
_INPUT = {
    "ShaderNodeTexCoord", "ShaderNodeValue", "ShaderNodeRGB", "ShaderNodeAttribute",
    "ShaderNodeNewGeometry", "ShaderNodeCameraData", "ShaderNodeFresnel",
    "ShaderNodeLayerWeight", "ShaderNodeLightPath", "ShaderNodeObjectInfo",
    "ShaderNodeParticleInfo", "ShaderNodePointInfo", "ShaderNodeTangent",
    "ShaderNodeUVMap", "ShaderNodeUVAlongStroke", "ShaderNodeWireframe",
    "ShaderNodeVertexColor", "ShaderNodeHairInfo", "ShaderNodeVolumeInfo",
    "ShaderNodeAmbientOcclusion", "ShaderNodeBevel",
}
_SHADER_EXTRA = {
    "ShaderNodeEmission", "ShaderNodeBackground", "ShaderNodeHoldout",
    "ShaderNodeMixShader", "ShaderNodeAddShader", "ShaderNodeEeveeSpecular",
    "ShaderNodeSubsurfaceScattering",
}

MATERIAL_NODE_EXCLUDE = {
    # Non-shader nodes that Blender allows in a material node tree, but diff-bpy
    # does not model as atomic forward nodes.
    "GeometryNodeMenuSwitch",
    "GeometryNodeRepeatInput",
    "GeometryNodeRepeatOutput",
    "NodeClosureInput",
    "NodeClosureOutput",
    "NodeCombineBundle",
    "NodeEvaluateClosure",
    "NodeFrame",
    "NodeGroupInput",
    "NodeGroupOutput",
    "NodeReroute",
    "NodeSeparateBundle",
    # New in Blender 5.2: Function/Geometry input + implicit-conversion utility
    # nodes now creatable in a material tree. Non-shading structural/value inputs
    # (constant bool/int/menu/vector, scene time, implicit type conversion) with
    # no EEVEE forward -- excluded like the other structural non-shader nodes.
    "FunctionNodeInputBool",
    "FunctionNodeInputInt",
    "FunctionNodeInputMenu",
    "FunctionNodeInputVector",
    "GeometryNodeInputSceneTime",
    "NodeImplicitConversion",
}

STRUCTURAL_HANDLED = {"ShaderNodeGroup"}

Source = Literal["generated", "live"]

CATEGORY_ORDER = [
    "Input", "Output", "Shader", "Texture", "Color", "Vector", "Converter",
    "Script & Group", "Closure & Bundle", "Geometry Structural", "Structural",
    "Other",
]


def category(bl_idname: str) -> str:
    if bl_idname in {"NodeClosureInput", "NodeClosureOutput", "NodeCombineBundle",
                     "NodeEvaluateClosure", "NodeSeparateBundle"}:
        return "Closure & Bundle"
    if bl_idname.startswith("GeometryNode"):
        return "Geometry Structural"
    if bl_idname in {"NodeFrame", "NodeGroupInput", "NodeGroupOutput", "NodeReroute"}:
        return "Structural"
    if "Output" in bl_idname:
        return "Output"
    if bl_idname.startswith("ShaderNodeTex"):
        return "Texture"
    # _INPUT must be checked before the Shader prefix tests: ShaderNodeVolumeInfo
    # is an Input node (Blender's own categorization) despite its name matching
    # the ShaderNodeVolume* closure prefix.
    if bl_idname in _INPUT:
        return "Input"
    if "Bsdf" in bl_idname or bl_idname.startswith("ShaderNodeVolume") or bl_idname in _SHADER_EXTRA:
        return "Shader"
    if bl_idname in _COLOR:
        return "Color"
    if bl_idname in _VECTOR:
        return "Vector"
    if bl_idname in _CONVERTER:
        return "Converter"
    if bl_idname in ("ShaderNodeScript", "ShaderNodeGroup", "ShaderNodeCustomGroup"):
        return "Script & Group"
    return "Other"


def _source_data(source: Source):
    if source == "generated":
        from diff_bpy.schema import generated

        return generated.NODE_SPECS, {}, generated.BLENDER_VERSION
    if source == "live":
        from diff_bpy.schema.probe import build_material_node_specs

        specs, _skipped, metadata, version = build_material_node_specs()
        return specs, metadata, version
    raise ValueError(f"unknown coverage source {source!r}")


def _coverage_rows_from_specs(specs: dict, metadata: dict[str, dict]) -> list[dict]:
    from diff_bpy.nodes import registry
    from diff_bpy.schema import overrides
    from diff_bpy.schema.spec import resolve

    implemented = set(registry.registered())
    # ShaderNodeGroup has no forward: it is inlined into the parent graph by the
    # tracer, so count it as implemented (handled, never executed directly).
    implemented.update(STRUCTURAL_HANDLED)
    rows = []
    for bl_idname, spec in sorted(specs.items()):
        rspec = resolve(spec, overrides.OVERRIDES.get(bl_idname))
        n_diff = sum(
            1
            for s in rspec.inputs
            if (pol := rspec.policies.get(s.identifier)) is not None and pol.differentiable
        )
        meta = metadata.get(bl_idname, {})
        rows.append({
            "bl_idname": bl_idname,
            "label": meta.get("bl_label"),
            "type": meta.get("type"),
            "aliases": tuple(meta.get("aliases", ())),
            "category": category(bl_idname),
            "implemented": bl_idname in implemented,
            "excluded": bl_idname in overrides.EXCLUDE or bl_idname in MATERIAL_NODE_EXCLUDE,
            "n_inputs": len(rspec.inputs),
            "n_diff_params": n_diff,
        })
    return rows


def coverage_rows(source: Source = "generated") -> list[dict]:
    """One row per probed material node, including excluded nodes."""
    specs, metadata, _version = _source_data(source)
    return _coverage_rows_from_specs(specs, metadata)


def summary(source: Source = "generated", rows: Optional[list[dict]] = None) -> tuple[int, int, int]:
    """Returns (implemented, target, excluded). target = total - excluded."""
    if rows is None:
        rows = coverage_rows(source=source)
    excluded = sum(1 for r in rows if r["excluded"])
    implemented = sum(1 for r in rows if r["implemented"] and not r["excluded"])
    return implemented, len(rows) - excluded, excluded


def to_markdown(source: Source = "generated") -> str:
    specs, metadata, version = _source_data(source)
    rows = _coverage_rows_from_specs(specs, metadata)
    impl, target, excluded = summary(source=source, rows=rows)
    docs_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)

    lines = [
        "# Node Coverage",
        "",
        f"> Auto-generated by `python -m diff_bpy.coverage` ({source} node probe ∩ registry),",
        "> grouped by Blender's material-node documentation categories. Each node links",
        "> to its per-node doc when one exists. ✅ implemented · — to do · 🚫 excluded by design.",
        "",
        f"**{impl} / {target}** target material shader node types implemented "
        f"(Blender {version}; {excluded} excluded by design).",
        "",
    ]
    for cat in CATEGORY_ORDER:
        cat_rows = by_cat.get(cat)
        if not cat_rows:
            continue
        c_impl = sum(1 for r in cat_rows if r["implemented"])
        c_target = sum(1 for r in cat_rows if not r["excluded"])
        lines.append(f"## {cat} ({c_impl}/{c_target})")
        lines.append("")
        lines.append("| Node | Status | Inputs | Differentiable params |")
        lines.append("| --- | :---: | ---: | ---: |")
        for r in cat_rows:
            bl = r["bl_idname"]
            status = "🚫" if r["excluded"] else ("✅" if r["implemented"] else "—")
            has_doc = os.path.exists(os.path.join(docs_dir, "nodes", f"{bl}.md"))
            name = f"[`{bl}`](nodes/{bl}.md)" if has_doc else f"`{bl}`"
            if r["aliases"]:
                name += f" (alias: {', '.join(f'`{a}`' for a in r['aliases'])})"
            lines.append(f"| {name} | {status} | {r['n_inputs']} | {r['n_diff_params']} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_markdown(path: Optional[str] = None, source: Source = "generated") -> str:
    if path is None:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(here, "docs", "coverage.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(to_markdown(source=source))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("live", "generated"), default="live",
                        help="node universe to report; CLI defaults to live bpy probing")
    parser.add_argument("--offline", action="store_true",
                        help="alias for --source generated, useful without bpy installed")
    args = parser.parse_args()
    source = "generated" if args.offline else args.source
    rows = coverage_rows(source=source)
    impl, target, excluded = summary(source=source, rows=rows)
    out = write_markdown(source=source)
    print(f"[coverage] {impl}/{target} implemented ({excluded} excluded, source={source}) -> {out}")
