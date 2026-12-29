"""Gallery-source coverage report.

This module audits committed documentation galleries without rendering anything:

* per-node docs in ``docs/nodes/<ShaderNode...>.md`` are scanned for bpy/torch/diff
  image triptychs,
* generator scripts under ``docs/nodes`` and ``scripts`` are scanned for
  ``build_node_gallery`` calls that mention a node id,
* graph-level gallery metadata is checked against ``tests/graphs/manifest.py``
  and ``tests/graphs/gen_gallery.py``.

The goal is to make gallery provenance visible. A node can have valid committed
images but no retained generator script; that is useful to know before we try to
extend coverage automatically.

Run as a script to (re)write ``docs/gallery_coverage.md``::

    python -m diff_bpy.gallery_coverage
"""

from __future__ import annotations

import importlib.util
import os
import re
from pathlib import Path
from typing import Optional


_REPO = Path(__file__).resolve().parents[1]
_NODE_DOCS = _REPO / "docs" / "nodes"
_GRAPH_IMG_DIR = _REPO / "docs" / "graph_gallery" / "images"
_IMG_LINK_RE = re.compile(r"!\[[^\]]*\]\((images/[^)]+)\)")
_TRIPTYCH_SUFFIXES = ("bpy", "torch", "diff")
_DIRECT_BUILD_TARGET_RE = re.compile(
    r"build_node_gallery\(\s*[\"'](ShaderNode[A-Za-z0-9_]+)[\"']",
    re.S,
)
_TUPLE_TARGET_RE = re.compile(r"\(\s*[\"'](ShaderNode[A-Za-z0-9_]+)[\"']\s*,")
_NO_STANDALONE_GALLERY = {
    "ShaderNodeOutputAOV",
    "ShaderNodeOutputLight",
    "ShaderNodeOutputMaterial",
    "ShaderNodeOutputWorld",
}


def _strip_suffix(name: str) -> tuple[str, str] | None:
    for suffix in _TRIPTYCH_SUFFIXES:
        tail = f"_{suffix}.png"
        if name.endswith(tail):
            return name[: -len(tail)], suffix
    return None


def _complete_triptychs(paths: list[Path | str]) -> tuple[set[str], tuple[str, ...]]:
    groups: dict[str, set[str]] = {}
    missing: list[str] = []
    for p in paths:
        path = Path(p)
        split = _strip_suffix(path.name)
        if split is None:
            continue
        base, kind = split
        groups.setdefault(base, set()).add(kind)

    complete = {base for base, kinds in groups.items() if set(_TRIPTYCH_SUFFIXES) <= kinds}
    for base, kinds in sorted(groups.items()):
        for kind in _TRIPTYCH_SUFFIXES:
            if kind not in kinds:
                missing.append(f"{base}_{kind}.png")
    return complete, tuple(missing)


def _node_doc_image_links(bl_idname: str, doc_path: Path) -> tuple[list[Path], tuple[str, ...]]:
    if not doc_path.exists():
        return [], ()
    links = []
    missing = []
    for rel in _IMG_LINK_RE.findall(doc_path.read_text()):
        if not rel.startswith(f"images/{bl_idname}/"):
            continue
        path = _NODE_DOCS / rel
        links.append(path)
        if not path.exists():
            missing.append(rel)
    return links, tuple(missing)


def _source_scripts() -> list[Path]:
    roots = [_NODE_DOCS, _REPO / "scripts"]
    scripts = []
    for root in roots:
        if not root.exists():
            continue
        scripts.extend(sorted(root.glob("*.py")))
    return scripts


def _generator_scripts_by_node(bl_idnames: set[str]) -> dict[str, tuple[str, ...]]:
    out: dict[str, list[str]] = {bl: [] for bl in bl_idnames}
    for script in _source_scripts():
        text = script.read_text()
        if "build_node_gallery" not in text:
            continue
        rel = script.relative_to(_REPO).as_posix()
        targets = set(_DIRECT_BUILD_TARGET_RE.findall(text))
        targets.update(_TUPLE_TARGET_RE.findall(text))
        for bl in targets & bl_idnames:
            out[bl].append(rel)
    return {bl: tuple(paths) for bl, paths in out.items()}


def _manifest_nodes() -> dict[str, str]:
    """Map each node with a manifest case file to its provenance path."""
    path = _REPO / "docs" / "nodes" / "manifest.py"
    if not path.exists():
        return {}
    import importlib.util
    spec = importlib.util.spec_from_file_location("diffbpy_node_manifest", path)
    if spec is None or spec.loader is None:
        return {}
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = {}
    for bl in getattr(mod, "CASES", {}):
        out[bl] = f"docs/nodes/galleries/{bl}.py"
    return out


def node_gallery_rows() -> list[dict]:
    """One row per implemented node, with doc image and generator provenance."""
    from diff_bpy.nodes import registry

    bl_idnames = set(registry.registered())
    scripts_by_node = _generator_scripts_by_node(bl_idnames)
    manifest = _manifest_nodes()
    for bl, prov in manifest.items():
        if bl in scripts_by_node:
            scripts_by_node[bl] = tuple(scripts_by_node[bl]) + (prov,)
        elif bl in bl_idnames:
            scripts_by_node[bl] = (prov,)
    rows = []
    for bl in sorted(bl_idnames):
        doc_path = _NODE_DOCS / f"{bl}.md"
        links, missing_link_files = _node_doc_image_links(bl, doc_path)
        triptychs, missing_triptych_members = _complete_triptychs(links)
        missing = tuple(sorted(set(missing_link_files + missing_triptych_members)))
        rows.append({
            "bl_idname": bl,
            "standalone_required": bl not in _NO_STANDALONE_GALLERY,
            "doc_exists": doc_path.exists(),
            "visual_section": doc_path.exists() and "## Visual comparison" in doc_path.read_text(),
            "triptychs": len(triptychs),
            "missing_files": missing,
            "generator_scripts": scripts_by_node.get(bl, ()),
        })
    return rows


def _load_graph_manifest_cases() -> list[dict]:
    path = _REPO / "tests" / "graphs" / "manifest.py"
    if not path.exists():
        return []
    spec = importlib.util.spec_from_file_location("diffbpy_graph_manifest", path)
    if spec is None or spec.loader is None:
        return []
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(getattr(mod, "CASES", []))


def graph_gallery_summary() -> dict:
    """Summarize graph gallery provenance and committed image triptychs."""
    images = list(_GRAPH_IMG_DIR.glob("*.png")) if _GRAPH_IMG_DIR.exists() else []
    triptychs, missing = _complete_triptychs(images)
    manifest_path = _REPO / "tests" / "graphs" / "manifest.py"
    generator_path = _REPO / "tests" / "graphs" / "gen_gallery.py"
    doc_path = _REPO / "docs" / "graph_gallery.md"
    return {
        "manifest_path": manifest_path.as_posix(),
        "generator_path": generator_path.as_posix(),
        "doc_path": doc_path.as_posix(),
        "doc_exists": doc_path.exists(),
        "manifest_cases": len(_load_graph_manifest_cases()),
        "image_triptychs": len(triptychs),
        "missing_files": missing,
    }


def summary(rows: Optional[list[dict]] = None) -> dict[str, int]:
    if rows is None:
        rows = node_gallery_rows()
    target = [r for r in rows if r["standalone_required"]]
    return {
        "nodes": len(rows),
        "target_nodes": len(target),
        "docs": sum(1 for r in rows if r["doc_exists"]),
        "with_triptychs": sum(1 for r in target if r["triptychs"] > 0),
        "with_generators": sum(1 for r in target if r["generator_scripts"]),
        "doc_only": sum(1 for r in target if r["triptychs"] > 0 and not r["generator_scripts"]),
        "missing_files": sum(len(r["missing_files"]) for r in rows),
    }


def to_markdown() -> str:
    rows = node_gallery_rows()
    stats = summary(rows)
    graph = graph_gallery_summary()
    lines = [
        "# Gallery Coverage",
        "",
        "> Auto-generated by `python -m diff_bpy.gallery_coverage`. This audits",
        "> committed docs/images and retained generator scripts; it does not render.",
        "",
        f"**{stats['with_triptychs']} / {stats['target_nodes']}** standalone-target nodes have",
        f"committed image triptychs; **{stats['with_generators']}** have retained",
        f"`build_node_gallery` source scripts; **{stats['doc_only']}** currently have",
        "gallery images but no discovered generator script. Output sink nodes are",
        "listed below but are not counted as standalone gallery targets.",
        "",
        "## Node Galleries",
        "",
        "| Node | Target | Doc | Triptychs | Missing files | Generator scripts |",
        "| --- | :---: | :---: | ---: | ---: | --- |",
    ]
    for row in rows:
        scripts = "<br>".join(f"`{p}`" for p in row["generator_scripts"]) or ""
        doc = "yes" if row["doc_exists"] else "no"
        target = "yes" if row["standalone_required"] else "no"
        lines.append(
            f"| `{row['bl_idname']}` | {target} | {doc} | {row['triptychs']} | "
            f"{len(row['missing_files'])} | {scripts} |"
        )

    lines += [
        "",
        "## Graph Gallery",
        "",
        f"- Manifest: `{Path(graph['manifest_path']).relative_to(_REPO).as_posix()}`",
        f"- Generator: `{Path(graph['generator_path']).relative_to(_REPO).as_posix()}`",
        f"- Gallery doc: `{Path(graph['doc_path']).relative_to(_REPO).as_posix()}`",
        f"- Manifest cases: {graph['manifest_cases']}",
        f"- Committed image triptychs: {graph['image_triptychs']}",
        f"- Missing graph image files: {len(graph['missing_files'])}",
        "",
    ]
    return "\n".join(lines).rstrip() + "\n"


def write_markdown(path: Optional[str] = None) -> str:
    if path is None:
        path = (_REPO / "docs" / "gallery_coverage.md").as_posix()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(to_markdown())
    return path


if __name__ == "__main__":
    out = write_markdown()
    stats = summary()
    graph = graph_gallery_summary()
    print(
        f"[gallery_coverage] {stats['with_triptychs']}/{stats['target_nodes']} node galleries, "
        f"{stats['with_generators']} scripted, {graph['manifest_cases']} graph cases -> {out}"
    )
