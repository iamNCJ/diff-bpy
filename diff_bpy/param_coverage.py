"""Parameter-regime coverage report for implemented material shader nodes.

Enum coverage answers "does every discrete branch do something distinct?".
This module answers a different, lighter-weight question: for every non-enum
parameter axis we know about, what representative value regimes should tests and
galleries exercise?

The rows are derived from the same schema used by tracing:

* input sockets from ``bpy``/generated ``NodeSpec`` plus resolved
  differentiability policies,
* bool/int/float node properties from ``NodeSpec.props``,
* extractor-backed nested parameters such as ColorRamp stops and CurveMapping
  points from static metadata matching ``trace.extractors``.

This is intentionally not a proof that every continuous value is correct. It is
an auditable inventory of non-enum axes and the finite regimes that should be
represented by tests and gallery examples.

Run as a script to (re)write ``docs/param_coverage.md``::

    python -m diff_bpy.param_coverage
    python -m diff_bpy.param_coverage --offline
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Literal, Optional

Source = Literal["generated", "live"]


def _source_specs(source: Source):
    if source == "generated":
        from diff_bpy.schema import load_specs

        return load_specs(), "generated"
    if source == "live":
        from diff_bpy.schema import overrides, resolve
        from diff_bpy.schema.probe import build_material_node_specs

        specs, _skipped, _metadata, version = build_material_node_specs()
        return {
            bl_idname: resolve(spec, overrides.OVERRIDES.get(bl_idname))
            for bl_idname, spec in specs.items()
            if bl_idname not in overrides.EXCLUDE
        }, version
    raise ValueError(f"unknown parameter coverage source {source!r}")


def _unique(values):
    out = []
    for v in values:
        if v not in out:
            out.append(v)
    return tuple(out)


def _range_note(policy) -> str:
    if policy is None:
        return "no optimization policy"
    if policy.opt_lo is None or policy.opt_hi is None:
        return "identity transform (unbounded or intentionally wide range)"
    return f"{policy.space} transform in [{policy.opt_lo:g}, {policy.opt_hi:g}]"


def _socket_regimes(sock, policy) -> tuple[str, ...]:
    if sock.type == "float":
        regimes = ["default", "zero", "one", "negative", "fractional"]
        if policy is not None and policy.differentiable:
            regimes.append("field")
        return tuple(regimes)
    if sock.type == "vector":
        regimes = ["default", "zero", "unit", "mixed"]
        if policy is not None and policy.differentiable:
            regimes.append("field")
        return tuple(regimes)
    if sock.type == "rgba":
        regimes = ["default", "black", "white", "mixed-color"]
        if policy is not None and policy.differentiable:
            regimes.append("field")
        return tuple(regimes)
    if sock.type == "int":
        return ("default", "zero", "one", "neighbor")
    if sock.type == "bool":
        return ("false", "true")
    if sock.type == "shader":
        return ("linked-closure", "default-closure")
    if sock.type == "string":
        return ("default", "non-empty")
    return ("default",)


def _socket_sample_values(sock) -> tuple[Any, ...]:
    if sock.type == "float":
        default = float(sock.default) if sock.default is not None else 0.0
        return _unique((default, 0.0, 1.0, -1.0, 0.5))
    if sock.type == "vector":
        default = tuple(sock.default) if isinstance(sock.default, list) else (0.0, 0.0, 0.0)
        return _unique((default, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.2, -0.4, 1.3)))
    if sock.type == "rgba":
        default = tuple(sock.default[:3]) if isinstance(sock.default, list) else (0.0, 0.0, 0.0)
        return _unique((default, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (0.1, 0.7, 0.3)))
    if sock.type == "int":
        default = int(sock.default) if sock.default is not None else 0
        return _unique((default, 0, 1, default + 1))
    if sock.type == "bool":
        return (False, True)
    if sock.default is not None:
        return (sock.default,)
    return ()


def _prop_regimes(prop) -> tuple[str, ...]:
    if prop.type == "bool":
        return ("false", "true")
    if prop.type == "int":
        return ("default", "zero", "one", "neighbor")
    if prop.type == "float":
        return ("default", "zero", "one", "fractional")
    return ()


def _prop_sample_values(prop) -> tuple[Any, ...]:
    if prop.type == "bool":
        return (False, True)
    if prop.type == "int":
        default = int(prop.default) if prop.default is not None else 0
        return _unique((default, 0, 1, default + 1))
    if prop.type == "float":
        default = float(prop.default) if prop.default is not None else 0.0
        return _unique((default, 0.0, 1.0, 0.5))
    return ()


def _input_record(sock, policy) -> dict[str, Any]:
    differentiable = bool(policy.differentiable) if policy is not None else False
    return {
        "kind": "input",
        "identifier": sock.identifier,
        "name": sock.name,
        "type": sock.type,
        "default": sock.default,
        "differentiable": differentiable,
        "regimes": _socket_regimes(sock, policy),
        "sample_values": _socket_sample_values(sock),
        "policy": _range_note(policy),
    }


def _prop_record(prop) -> dict[str, Any]:
    return {
        "kind": "prop",
        "identifier": prop.name,
        "name": prop.name,
        "type": prop.type,
        "default": prop.default,
        "differentiable": False,
        "regimes": _prop_regimes(prop),
        "sample_values": _prop_sample_values(prop),
        "policy": "baked constant; not differentiable",
    }


_EXTRACTED_PARAM_RECORDS: dict[str, tuple[dict[str, Any], ...]] = {
    "ShaderNodeValToRGB": (
        {
            "kind": "extracted-param",
            "identifier": "color_ramp.elements[].position",
            "name": "ColorRamp stop position",
            "type": "float",
            "default": None,
            "differentiable": True,
            "regimes": ("default", "endpoint", "interior", "ordered-multiple"),
            "sample_values": (0.0, 0.5, 1.0),
            "policy": "linear transform in [0, 1]",
        },
        {
            "kind": "extracted-param",
            "identifier": "color_ramp.elements[].color",
            "name": "ColorRamp stop color",
            "type": "rgba",
            "default": None,
            "differentiable": True,
            "regimes": ("default", "black", "white", "mixed-color"),
            "sample_values": ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (0.1, 0.7, 0.3)),
            "policy": "linear transform in [0, 1]; alpha preserved on write-back",
        },
    ),
    "ShaderNodeRGBCurve": (
        {
            "kind": "extracted-param",
            "identifier": "mapping.curves[].points[].location",
            "name": "CurveMapping control point",
            "type": "vector",
            "default": None,
            "differentiable": True,
            "regimes": ("identity", "flat", "nonlinear", "multi-point"),
            "sample_values": (((0.0, 0.0), (1.0, 1.0)), ((0.0, 0.0), (0.5, 0.85), (1.0, 0.15))),
            "policy": "identity transform; common curve domain is [0, 1]",
        },
    ),
    "ShaderNodeVectorCurve": (
        {
            "kind": "extracted-param",
            "identifier": "mapping.curves[].points[].location",
            "name": "CurveMapping control point",
            "type": "vector",
            "default": None,
            "differentiable": True,
            "regimes": ("identity", "flat", "nonlinear", "multi-point"),
            "sample_values": (((0.0, 0.0), (1.0, 1.0)), ((0.0, 0.0), (0.5, 0.85), (1.0, 0.15))),
            "policy": "identity transform; common curve domain is [0, 1]",
        },
    ),
    "ShaderNodeFloatCurve": (
        {
            "kind": "extracted-param",
            "identifier": "mapping.curves[].points[].location",
            "name": "CurveMapping control point",
            "type": "vector",
            "default": None,
            "differentiable": True,
            "regimes": ("identity", "flat", "nonlinear", "multi-point"),
            "sample_values": (((0.0, 0.0), (1.0, 1.0)), ((0.0, 0.0), (0.5, 0.85), (1.0, 0.15))),
            "policy": "identity transform; common curve domain is [0, 1]",
        },
    ),
}


def _node_records(spec) -> list[dict[str, Any]]:
    records = []
    for sock in spec.inputs:
        records.append(_input_record(sock, spec.policies.get(sock.identifier)))
    for prop in spec.props:
        if prop.type == "enum":
            continue
        records.append(_prop_record(prop))
    records.extend(dict(r) for r in _EXTRACTED_PARAM_RECORDS.get(spec.bl_idname, ()))
    return records


def coverage_rows(source: Source = "generated") -> list[dict]:
    """One row per implemented node with at least one non-enum parameter axis."""
    from diff_bpy.nodes import registry

    specs, _version = _source_specs(source)
    rows = []
    for bl_idname in sorted(registry.registered()):
        spec = specs.get(bl_idname)
        if spec is None:
            continue
        records = _node_records(spec)
        if records:
            rows.append({"bl_idname": bl_idname, "records": records})
    return rows


def summary(source: Source = "generated", rows: Optional[list[dict]] = None) -> dict[str, int]:
    if rows is None:
        rows = coverage_rows(source=source)
    records = [r for row in rows for r in row["records"]]
    return {
        "nodes": len(rows),
        "axes": len(records),
        "inputs": sum(1 for r in records if r["kind"] == "input"),
        "props": sum(1 for r in records if r["kind"] == "prop"),
        "extracted": sum(1 for r in records if r["kind"] == "extracted-param"),
        "differentiable": sum(1 for r in records if r["differentiable"]),
    }


def to_markdown(source: Source = "generated") -> str:
    rows = coverage_rows(source=source)
    stats = summary(source=source, rows=rows)
    lines = [
        "# Parameter-Regime Coverage",
        "",
        f"> Auto-generated by `python -m diff_bpy.param_coverage` ({source} schema probe).",
        "> Inventory of every non-enum parameter axis plus its **executed contract**",
        "> status (`diff_bpy/param_contract.py`): each axis is run through its node",
        "> forward, every differentiable axis is autograd-connectivity-checked, and every",
        "> dtype-safe one is `gradcheck`ed. Exclusions are listed with a reason, never",
        "> silently dropped.",
        "",
        f"**{stats['axes']}** non-enum parameter axes across **{stats['nodes']}** implemented nodes: "
        f"**{stats['inputs']}** input sockets, **{stats['props']}** bool/int/float properties, "
        f"**{stats['extracted']}** extractor-backed nested parameter groups. "
        f"**{stats['differentiable']}** axes are differentiable.",
        "",
    ]
    # Lazy import to avoid the import cycle: param_contract imports
    # param_coverage.coverage_rows, so we can only reach the status helpers at call time.
    from collections import Counter

    from diff_bpy.param_contract import axis_reason, axis_status, axis_status_key

    tally: Counter = Counter()
    for row in rows:
        for rec in row["records"]:
            tally[axis_status_key(row["bl_idname"], rec)] += 1

    lines += [
        "**Contract status** (executed by `diff_bpy/param_contract.py`) — "
        f"✅ grad {tally['grad']} · 🟡 conn {tally['conn']} · ⚪ valid {tally['valid']} · "
        f"⏭️ skip {tally['skip']} · ⚠️ finding {tally['finding']}",
        "",
        "| Status | Meaning |",
        "| :---: | --- |",
        "| ✅ grad | validity + autograd connectivity + numeric `gradcheck` all pass |",
        "| 🟡 conn | validity + connectivity pass; numeric gradcheck waived (genuine float32 hardcast or discontinuity) — reason below |",
        "| ⚪ valid | validity only — non-differentiable axis, or extractor-backed ramp/curve param (gradient gradchecked in a dedicated node test) |",
        "| ⏭️ skip | structurally unexercisable — output sink, Rotation socket, closure-mix `Weight`, or a genuinely non-differentiable texture — reason below |",
        "| ⚠️ finding | schema marks it differentiable but the forward drops it (recorded NO-GRAD finding for the next phase) — reason below |",
        "",
    ]

    for row in rows:
        lines.append(f"## {row['bl_idname']}")
        lines.append("")
        lines.append("| Parameter | Kind | Type | Grad | Contract | Regimes |")
        lines.append("| --- | --- | --- | :---: | :---: | --- |")
        for rec in row["records"]:
            grad = "yes" if rec["differentiable"] else "no"
            regimes = ", ".join(rec["regimes"])
            contract = axis_status(row["bl_idname"], rec)
            lines.append(
                f"| `{rec['identifier']}` | {rec['kind']} | {rec['type']} | {grad} | "
                f"{contract} | {regimes} |"
            )
        lines.append("")

    # Reason appendix: keep the per-node tables scannable by moving the (long)
    # exclusion reasons here, grouped by status.
    sections = [
        ("finding", "## ⚠️ Findings — schema-differentiable but dropped by the forward (recorded, not fixed)"),
        ("conn", "## 🟡 Numeric-gradcheck waivers — connectivity verified, gradcheck skipped"),
        ("skip", "## ⏭️ Structural skips — unexercisable by design"),
    ]
    appendix: list[str] = []
    for status_key, title in sections:
        items = [
            (row["bl_idname"], rec["identifier"], axis_reason(row["bl_idname"], rec))
            for row in rows for rec in row["records"]
            if axis_status_key(row["bl_idname"], rec) == status_key
        ]
        if not items:
            continue
        appendix += [title, "", "| Node | Axis | Reason |", "| --- | --- | --- |"]
        for node, axis, reason in items:
            cell = reason.replace("|", "\\|").replace("\n", " ")
            appendix.append(f"| `{node}` | `{axis}` | {cell} |")
        appendix.append("")
    if appendix:
        lines += ["---", "", "# Contract exclusions & findings", ""] + appendix

    return "\n".join(lines).rstrip() + "\n"


def write_markdown(path: Optional[str] = None, source: Source = "generated") -> str:
    if path is None:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(here, "docs", "param_coverage.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(to_markdown(source=source))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("live", "generated"), default="live",
                        help="parameter universe to report; CLI defaults to live bpy probing")
    parser.add_argument("--offline", action="store_true",
                        help="alias for --source generated, useful without bpy installed")
    args = parser.parse_args()
    source = "generated" if args.offline else args.source
    rows = coverage_rows(source=source)
    stats = summary(source=source, rows=rows)
    out = write_markdown(source=source)
    print(f"[param_coverage] {stats['axes']} axes across {stats['nodes']} nodes (source={source}) -> {out}")
