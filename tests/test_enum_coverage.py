import pytest


@pytest.fixture(scope="module")
def generated_enum_rows():
    from diff_bpy.enum_coverage import coverage_rows

    return coverage_rows(source="generated")


def _records_for(rows, bl_idname):
    for row in rows:
        if row["bl_idname"] == bl_idname:
            return row["records"]
    return []


def test_enum_coverage_includes_colorramp_interpolation_probe_case(generated_enum_rows):
    from diff_bpy.probe_cases import COLOR_RAMP_INTERPOLATIONS

    records = _records_for(generated_enum_rows, "ShaderNodeValToRGB")

    interp = [r for r in records if r["prop"] == "color_ramp.interpolation"]
    assert {r["option"] for r in interp} == set(COLOR_RAMP_INTERPOLATIONS)
    assert {r["status"] for r in interp} == {"handled"}


def test_enum_coverage_includes_mixrgb_alignment_modes(generated_enum_rows):
    from diff_bpy.probe_cases import MIXRGB_BLEND_MODES

    records = _records_for(generated_enum_rows, "ShaderNodeMixRGB")

    blend = [r for r in records if r["prop"] == "blend_type"]
    assert {r["option"] for r in blend} == set(MIXRGB_BLEND_MODES)
    assert {r["status"] for r in blend} == {"handled"}


def test_enum_coverage_marks_colorramp_color_modes_handled(generated_enum_rows):
    records = _records_for(generated_enum_rows, "ShaderNodeValToRGB")

    color_mode = {r["option"]: r["status"]
                  for r in records if r["prop"] == "color_ramp.color_mode"}
    hue = {r["option"]: r["status"]
           for r in records if r["prop"] == "color_ramp.hue_interpolation"}

    assert color_mode["RGB"] == "handled"
    assert color_mode["HSV"] == "handled"
    assert color_mode["HSL"] == "handled"
    assert hue["NEAR"] == "by-design"
    assert hue["FAR"] == "by-design"
    assert hue["CW"] == "by-design"
    assert hue["CCW"] == "by-design"


def test_enum_coverage_includes_curve_mapping_nested_enums(generated_enum_rows):
    for bl_idname in (
        "ShaderNodeRGBCurve",
        "ShaderNodeVectorCurve",
        "ShaderNodeFloatCurve",
    ):
        records = _records_for(generated_enum_rows, bl_idname)

        extend = {r["option"]: r["status"]
                  for r in records if r["prop"] == "mapping.extend"}
        tone = {r["option"]: r["status"]
                for r in records if r["prop"] == "mapping.tone"}

        assert extend["EXTRAPOLATED"] == "handled"
        assert extend["HORIZONTAL"] == "handled"
        # EEVEE's shader curve nodes ignore CurveMapping tone (the FILMLIKE shoulder
        # is compositor-only; oracle-confirmed STANDARD == FILMLIKE, diff 0.000), so
        # the two tone options coincide and neither is distinctly handled -> ℹ️.
        assert tone["STANDARD"] == "by-design"
        assert tone["FILMLIKE"] == "by-design"
