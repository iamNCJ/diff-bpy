"""Single source of truth for the per-node visual galleries.

Auto-discovers one case file per node under ``galleries/<ShaderNode*>.py``. Each
case file exports ``MODE`` ("preview" | "shaded") and ``CASES`` (a list of
``(label, build_fn)``). ``gen_gallery.py`` renders them; ``gallery_coverage``
reads ``CASES`` as provenance. Import-only (no bpy) so it is unit-testable.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_GALLERIES = Path(__file__).resolve().parent / "galleries"


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"node_gallery_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_cases() -> dict:
    """Discover every galleries/<ShaderNode*>.py into {bl_idname: {mode, cases}}."""
    out: dict[str, dict] = {}
    for path in sorted(_GALLERIES.glob("ShaderNode*.py")):
        mod = _load(path)
        out[path.stem] = {
            "mode": getattr(mod, "MODE", "preview"),
            "cases": list(getattr(mod, "CASES", [])),
        }
    return out


CASES = load_cases()
