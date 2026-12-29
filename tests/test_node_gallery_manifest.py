import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load_manifest():
    path = REPO / "docs" / "nodes" / "manifest.py"
    spec = importlib.util.spec_from_file_location("node_gallery_manifest", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_manifest_discovers_case_files_with_valid_shape():
    cases = _load_manifest().CASES
    assert "ShaderNodeGamma" in cases, "seed case file not discovered"
    entry = cases["ShaderNodeGamma"]
    assert entry["mode"] in ("preview", "shaded")
    assert entry["cases"], "Gamma must declare at least one case"
    for label, build_fn in entry["cases"]:
        assert isinstance(label, str) and label
        assert callable(build_fn)


def test_gen_gallery_index_rows_offline():
    import importlib.util
    path = REPO / "docs" / "nodes" / "gen_gallery.py"
    spec = importlib.util.spec_from_file_location("node_gen_gallery", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # index_markdown takes already-computed results -> no bpy/render needed.
    # Each case carries display-space metrics {max, mean, psnr}.
    md = mod.index_markdown([
        {"bl_idname": "ShaderNodeGamma", "mode": "preview",
         "cases": [("gamma=2.2", {"max": 0.0012, "mean": 0.0003, "psnr": 55.0})]},
    ])
    assert "# Node Gallery Index" in md
    assert "`ShaderNodeGamma`" in md
    assert "worst mean" in md and "PSNR" in md
    assert "0.0003" in md  # worst mean
    assert "0.0012" in md  # worst max


def test_gallery_case_slugs_are_unique_for_signed_values():
    from diff_bpy.gallery import _case_slugs

    cases = [
        ("width=5", None),
        ("width=-5", None),
        ("bright=-0.2, contrast=0.4", None),
        ("bright=0.2, contrast=-0.4", None),
    ]
    slugs = _case_slugs(cases)
    assert len(slugs) == len(set(slugs)) == len(cases)


def test_gallery_section_describes_shaded_mode(tmp_path):
    from diff_bpy.gallery import _write_section

    doc = tmp_path / "ShaderNodeBsdfDiffuse.md"
    _write_section(str(doc), "ShaderNodeBsdfDiffuse", [], 5, "shaded")
    text = doc.read_text()
    assert "(full-shading)" in text
    assert "(value-preview)" not in text
