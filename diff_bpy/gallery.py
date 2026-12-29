"""Per-node visual comparison galleries: bpy (EEVEE) vs torch vs amplified diff.

Dev/doc tool used by the docs-gallery workflow. It imports bpy (via the oracle)
and writes PNGs with Pillow; the core layers never import it.

Typical use (one node, several parameter variations)::

    from diff_bpy.gallery import build_node_gallery

    def case(bright, contrast):
        def build(nt):
            tc = nt.nodes.new("ShaderNodeTexCoord")
            n = nt.nodes.new("ShaderNodeBrightContrast")
            em = nt.nodes.new("ShaderNodeEmission")
            out = nt.nodes.new("ShaderNodeOutputMaterial")
            nt.links.new(tc.outputs["Generated"], n.inputs["Color"])
            n.inputs["Bright"].default_value = bright
            n.inputs["Contrast"].default_value = contrast
            nt.links.new(n.outputs["Color"], em.inputs["Color"])
            nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return build

    build_node_gallery("ShaderNodeBrightContrast", [
        ("Bright=0, Contrast=0", case(0.0, 0.0)),
        ("Bright=0.2, Contrast=0.5", case(0.2, 0.5)),
    ])
"""

from __future__ import annotations

from collections import Counter
import math
import os
import re

import numpy as np
import torch

from diff_bpy.engine import execute
from diff_bpy.nodes._context import make_plane_context
from diff_bpy.render import render_value_preview
from diff_bpy.render.colorspace import linear_to_srgb
from diff_bpy.schema.generated import BLENDER_VERSION
from diff_bpy.scene import CanonicalScene


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "case"


def _srgb_u8(linear: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(np.ascontiguousarray(linear, dtype=np.float32))
    return (linear_to_srgb(t.clamp(0, 1)).numpy() * 255.0 + 0.5).astype(np.uint8)


def _save_png(path: str, u8: np.ndarray) -> None:
    from PIL import Image

    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(u8, "RGB").save(path)


def render_case(
    build_fn,
    res: int = 192,
    mode: str = "preview",
    supersample: int = 1,
    device: str | torch.device = "cpu",
    engine: str = "EEVEE",
):
    """Render one material build_fn both ways. Returns (bpy_linear, torch_linear).

    ``mode='preview'`` shows the node value (value-preview); ``mode='shaded'``
    folds the BSDF closure under the canonical lighting (full-shading).
    ``engine="CYCLES"`` (shaded mode) renders the oracle with Cycles and the
    forward with the Cycles-aligned anisotropic specular -- the ground truth
    for Anisotropy / Rotation / Tangent, which EEVEE does not shade.

    ``supersample`` (odd) > 1 selects the **AA mode**: EEVEE renders with its
    default ``filter_size=1.5`` Gaussian pixel filter and the forward is rendered
    at ``supersample*res`` then Gaussian-downsampled with the matching kernel, so
    the comparison is against a realistic (spatially-antialiased) render rather
    than a point sample. ``supersample=1`` keeps the point-sampled comparison.
    """
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import gaussian_downsample, render_full_shading
    from diff_bpy.trace import trace_material

    filter_size = 1.5 if supersample > 1 else 0.0
    mat = make_material(build_fn)
    ref = render_material(mat, CanonicalScene(resolution=res, filter_size=filter_size),
                          engine=engine)
    ir, store = trace_material(mat)
    store.to(device)
    ctx = make_plane_context(res=supersample * res, device=device)
    value = execute(ir, store, ctx)
    ours = (render_full_shading(value, ctx, engine=engine) if mode == "shaded"
            else render_value_preview(value, ctx))
    if supersample > 1:
        ours = gaussian_downsample(ours, supersample, filter_size)
    return ref, ours.detach().cpu().numpy()


def _metrics(ref: np.ndarray, ours: np.ndarray) -> dict:
    """Display-space (clamped [0,1]) error metrics. ``mean`` (and its PSNR) is the
    primary alignment signal -- a few outlier ``max`` pixels often don't matter --
    but all three are reported so a large local error stays visible, not hidden."""
    r = np.clip(ref, 0.0, 1.0)
    o = np.clip(ours, 0.0, 1.0)
    d = np.abs(r - o)
    mse = float(np.mean((r - o) ** 2))
    psnr = 10.0 * math.log10(1.0 / mse) if mse > 0 else 99.0
    return {"max": float(d.max()), "mean": float(d.mean()), "psnr": psnr}


def _normalize_cases(cases: list) -> list[tuple]:
    """Expand ``(label, build_fn)`` / ``(label, build_fn, engine)`` to 3-tuples.

    A per-case ``engine`` of ``"CYCLES"`` compares that case against the Cycles
    oracle (anisotropy ground truth) and tags its doc label ``[Cycles]``.
    """
    return [(c[0], c[1], c[2] if len(c) > 2 else "EEVEE") for c in cases]


def _case_slugs(cases: list) -> list[str]:
    """Return stable, unique filename slugs for ``(label, build_fn)`` cases."""
    bases = [_slug(c[0]) for c in cases]
    counts = Counter(bases)
    seen: Counter[str] = Counter()
    slugs = []
    for base in bases:
        if counts[base] == 1:
            slugs.append(base)
            continue
        seen[base] += 1
        slugs.append(f"{base}_{seen[base]}")
    return slugs


def _write_section(
    doc_path: str,
    node_name: str,
    rows: list,
    amp: int,
    mode: str,
    has_cycles: bool = False,
) -> None:
    head = "## Visual comparison"
    render_kind = "full-shading" if mode == "shaded" else "value-preview"
    caption = (
        f"bpy EEVEE vs our PyTorch forward ({render_kind}) on the canonical plane "
        f"(Blender {BLENDER_VERSION}), with the absolute difference amplified {amp}x. Errors are "
        f"display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is "
        f"the worst single pixel."
    )
    if has_cycles:
        caption += (
            " Cases tagged **[Cycles]** are compared against the Cycles oracle "
            "instead -- the ground truth for Anisotropy / Rotation / Tangent, "
            "which EEVEE does not shade at all."
        )
    lines = [
        head,
        "",
        caption,
        "",
        f"| Variation | bpy (EEVEE) | torch (ours) | {amp}x diff | mean | PSNR | max |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for label, rel, m in rows:
        lines.append(
            f"| {label} | ![]({rel['bpy']}) | ![]({rel['torch']}) | "
            f"![]({rel['diff']}) | {m['mean']:.4f} | {m['psnr']:.1f} | {m['max']:.4f} |"
        )
    section = "\n".join(lines) + "\n"

    if os.path.exists(doc_path):
        text = open(doc_path).read()
        # Drop any previous gallery section so re-runs don't duplicate it.
        text = re.sub(r"\n## Visual comparison.*?(?=\n## |\Z)", "\n", text, flags=re.S)
        text = text.rstrip() + "\n"
    else:
        text = f"# {node_name}\n"

    with open(doc_path, "w") as f:
        f.write(text + "\n" + section)


def build_node_gallery(
    node_name: str,
    cases: list,
    *,
    res: int = 192,
    amp: float = 5.0,
    mode: str = "preview",
    device: str | torch.device = "cpu",
    repo_root: str | None = None,
    docs_dir: str = "docs/nodes",
) -> list:
    """Render triptychs for each (label, build_fn) case and embed them in the doc.

    Writes PNGs to ``docs/nodes/images/<node_name>/`` and a "Visual comparison"
    section into ``docs/nodes/<node_name>.md``. Returns
    ``[(label, {"max", "mean", "psnr"})]`` (display-space metrics).
    """
    root = repo_root or os.getcwd()
    img_dir = os.path.join(root, docs_dir, "images", node_name)
    doc_path = os.path.join(root, docs_dir, f"{node_name}.md")
    amp_i = int(amp)

    cases = _normalize_cases(cases)
    slugs = _case_slugs(cases)
    rendered = []
    results = []
    # Render every case before touching committed outputs. A render failure then
    # leaves this node's previous gallery intact instead of half-refreshed.
    for (label, build_fn, engine), slug in zip(cases, slugs):
        ref, ours = render_case(build_fn, res, mode, device=device, engine=engine)
        if engine == "CYCLES":
            label = f"{label} [Cycles]"
        diff = np.abs(ref - ours)
        m = _metrics(ref, ours)
        images = {"bpy": ref, "torch": ours, "diff": np.clip(diff * amp, 0.0, 1.0)}
        rendered.append((label, slug, images, m))
        results.append((label, m))

    expected = {
        f"{slug}_{key}.png"
        for slug in slugs
        for key in ("bpy", "torch", "diff")
    }
    if os.path.isdir(img_dir):
        for fname in os.listdir(img_dir):
            if fname.endswith(("_bpy.png", "_torch.png", "_diff.png")) and fname not in expected:
                os.remove(os.path.join(img_dir, fname))

    rows = []
    for label, slug, images, m in rendered:
        rel = {}
        for key, arr in images.items():
            fname = f"{slug}_{key}.png"
            _save_png(os.path.join(img_dir, fname), _srgb_u8(arr))
            rel[key] = os.path.relpath(os.path.join(img_dir, fname),
                                       os.path.join(root, docs_dir))
        rows.append((label, rel, m))

    _write_section(doc_path, node_name, rows, amp_i, mode,
                   has_cycles=any(c[2] == "CYCLES" for c in cases))
    return results
