def _row(rows, bl_idname):
    for row in rows:
        if row["bl_idname"] == bl_idname:
            return row
    raise AssertionError(f"missing gallery coverage row for {bl_idname}")


def test_node_gallery_coverage_finds_triptychs_and_source_scripts():
    from diff_bpy.gallery_coverage import node_gallery_rows

    rows = node_gallery_rows()
    ramp = _row(rows, "ShaderNodeValToRGB")
    bright = _row(rows, "ShaderNodeBrightContrast")

    assert ramp["doc_exists"] is True
    assert ramp["triptychs"] >= 5
    assert ramp["missing_files"] == ()
    # The legacy _gallery_blend_and_ramp.py was consolidated into the manifest;
    # provenance now comes from the per-node case file.
    assert any(
        "galleries/ShaderNodeValToRGB.py" in path
        for path in ramp["generator_scripts"]
    )

    assert bright["doc_exists"] is True
    assert bright["triptychs"] >= 4
    # BrightContrast had no scatter script, but now ships a manifest case file,
    # which registers as its generator provenance.
    assert any(
        "galleries/ShaderNodeBrightContrast.py" in path
        for path in bright["generator_scripts"]
    )


def test_gallery_coverage_markdown_summarizes_script_gaps():
    from diff_bpy.gallery_coverage import to_markdown

    md = to_markdown()

    assert "# Gallery Coverage" in md
    assert "## Node Galleries" in md
    assert "## Graph Gallery" in md
    assert "ShaderNodeBrightContrast" in md


def test_manifest_nodes_count_as_scripted():
    from diff_bpy.gallery_coverage import node_gallery_rows
    rows = {r["bl_idname"]: r for r in node_gallery_rows()}
    gamma = rows["ShaderNodeGamma"]
    assert gamma["generator_scripts"], "manifest case file must register as a generator"
    assert any("manifest" in p or "galleries/" in p for p in gamma["generator_scripts"])
