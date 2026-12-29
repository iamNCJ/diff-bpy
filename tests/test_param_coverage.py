import pytest


@pytest.fixture(scope="module")
def generated_param_rows():
    from diff_bpy.param_coverage import coverage_rows

    return coverage_rows(source="generated")


def _records_for(rows, bl_idname):
    for row in rows:
        if row["bl_idname"] == bl_idname:
            return row["records"]
    return []


def test_param_coverage_reports_differentiable_socket_regimes(generated_param_rows):
    records = _records_for(generated_param_rows, "ShaderNodeMapRange")

    steps = next(
        r for r in records
        if r["kind"] == "input" and r["identifier"] == "Steps"
    )
    vector = next(
        r for r in records
        if r["kind"] == "input" and r["identifier"] == "Vector"
    )

    assert steps["type"] == "float"
    assert steps["differentiable"] is True
    assert set(steps["regimes"]) >= {"default", "zero", "one", "negative", "fractional", "field"}
    assert vector["type"] == "vector"
    assert vector["differentiable"] is True
    assert set(vector["regimes"]) >= {"default", "zero", "unit", "mixed", "field"}


def test_param_coverage_reports_non_enum_property_regimes(generated_param_rows):
    mixrgb = _records_for(generated_param_rows, "ShaderNodeMixRGB")
    texbrick = _records_for(generated_param_rows, "ShaderNodeTexBrick")

    use_clamp = next(
        r for r in mixrgb
        if r["kind"] == "prop" and r["identifier"] == "use_clamp"
    )
    offset_frequency = next(
        r for r in texbrick
        if r["kind"] == "prop" and r["identifier"] == "offset_frequency"
    )
    offset = next(
        r for r in texbrick
        if r["kind"] == "prop" and r["identifier"] == "offset"
    )

    assert use_clamp["type"] == "bool"
    assert tuple(use_clamp["sample_values"]) == (False, True)
    assert offset_frequency["type"] == "int"
    assert set(offset_frequency["regimes"]) >= {"default", "zero", "one", "neighbor"}
    assert offset["type"] == "float"
    assert set(offset["regimes"]) >= {"default", "zero", "one", "fractional"}


def test_param_coverage_excludes_enum_props_from_parameter_axes(generated_param_rows):
    records = _records_for(generated_param_rows, "ShaderNodeMixRGB")

    assert not any(r["identifier"] == "blend_type" for r in records)


def test_param_coverage_reports_extractor_backed_parameters(generated_param_rows):
    ramp = _records_for(generated_param_rows, "ShaderNodeValToRGB")
    curves = _records_for(generated_param_rows, "ShaderNodeFloatCurve")

    ramp_positions = next(
        r for r in ramp
        if r["kind"] == "extracted-param" and r["identifier"] == "color_ramp.elements[].position"
    )
    ramp_colors = next(
        r for r in ramp
        if r["kind"] == "extracted-param" and r["identifier"] == "color_ramp.elements[].color"
    )
    curve_points = next(
        r for r in curves
        if r["kind"] == "extracted-param" and r["identifier"] == "mapping.curves[].points[].location"
    )

    assert ramp_positions["type"] == "float"
    assert ramp_positions["differentiable"] is True
    assert set(ramp_positions["regimes"]) >= {"default", "endpoint", "interior", "ordered-multiple"}
    assert ramp_colors["type"] == "rgba"
    assert ramp_colors["differentiable"] is True
    assert set(ramp_colors["regimes"]) >= {"default", "black", "white", "mixed-color"}
    assert curve_points["type"] == "vector"
    assert curve_points["differentiable"] is True
    assert set(curve_points["regimes"]) >= {"identity", "flat", "nonlinear", "multi-point"}
