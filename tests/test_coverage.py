import pytest


def test_category_volume_info_is_input_not_shader():
    """Regression for audit #51: the ShaderNodeVolume* prefix test must not
    shadow the explicit _INPUT membership of ShaderNodeVolumeInfo."""
    from diff_bpy.coverage import category

    assert category("ShaderNodeVolumeInfo") == "Input"
    assert category("ShaderNodeHairInfo") == "Input"
    # Real volume closures and BSDFs stay in Shader.
    assert category("ShaderNodeVolumeScatter") == "Shader"
    assert category("ShaderNodeVolumeAbsorption") == "Shader"
    assert category("ShaderNodeVolumePrincipled") == "Shader"
    assert category("ShaderNodeBsdfDiffuse") == "Shader"


@pytest.mark.bpy
def test_live_coverage_discovers_non_shadernode_material_nodes_as_excluded():
    from diff_bpy.coverage import coverage_rows, summary

    rows = coverage_rows(source="live")
    by_id = {r["bl_idname"]: r for r in rows}

    assert "NodeEvaluateClosure" in by_id
    assert by_id["NodeEvaluateClosure"]["excluded"] is True
    assert by_id["NodeEvaluateClosure"]["implemented"] is False

    implemented, target, excluded = summary(source="live")
    assert implemented == target
    assert excluded >= 33


@pytest.mark.bpy
def test_live_coverage_markdown_reports_non_shadernode_exclusions():
    from diff_bpy.coverage import to_markdown

    markdown = to_markdown(source="live")

    assert "`NodeEvaluateClosure`" in markdown
    assert "`GeometryNodeMenuSwitch`" in markdown
    assert "excluded by design" in markdown
