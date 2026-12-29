"""Shared probe/test case metadata for branch coverage and alignment tests."""

from __future__ import annotations

from dataclasses import dataclass


MIXRGB_BLEND_MODES = (
    "MIX", "DARKEN", "MULTIPLY", "BURN", "LIGHTEN", "SCREEN", "DODGE", "ADD",
    "OVERLAY", "SOFT_LIGHT", "LINEAR_LIGHT", "DIFFERENCE", "EXCLUSION",
    "SUBTRACT", "DIVIDE", "HUE", "SATURATION", "COLOR", "VALUE",
)

COLOR_RAMP_INTERPOLATIONS = ("LINEAR", "EASE", "B_SPLINE", "CONSTANT", "CARDINAL")

COLOR_RAMP_INTERPOLATION_ALIGNMENT = (
    ("LINEAR", 3e-3),
    ("EASE", 3e-3),
    ("B_SPLINE", 3e-3),
    ("CONSTANT", 3e-3),
    ("CARDINAL", 0.035),
)


@dataclass(frozen=True)
class ExtractedEnumProbe:
    """An enum carried by extractor-supplied props rather than node.bl_rna props."""

    bl_idname: str
    prop: str
    prop_key: str
    fallback_options: tuple[str, ...]
    fixture: str


EXTRACTED_ENUM_PROBES = (
    ExtractedEnumProbe(
        "ShaderNodeValToRGB",
        "color_ramp.interpolation",
        "interpolation",
        COLOR_RAMP_INTERPOLATIONS,
        "color_ramp",
    ),
    ExtractedEnumProbe(
        "ShaderNodeValToRGB",
        "color_ramp.color_mode",
        "color_mode",
        ("RGB", "HSV", "HSL"),
        "color_ramp",
    ),
    ExtractedEnumProbe(
        "ShaderNodeValToRGB",
        "color_ramp.hue_interpolation",
        "hue_interpolation",
        ("NEAR", "FAR", "CW", "CCW"),
        "color_ramp",
    ),
    ExtractedEnumProbe(
        "ShaderNodeRGBCurve",
        "mapping.extend",
        "extend",
        ("HORIZONTAL", "EXTRAPOLATED"),
        "curve_mapping_rgb",
    ),
    ExtractedEnumProbe(
        "ShaderNodeRGBCurve",
        "mapping.tone",
        "tone",
        ("STANDARD", "FILMLIKE"),
        "curve_mapping_rgb",
    ),
    ExtractedEnumProbe(
        "ShaderNodeVectorCurve",
        "mapping.extend",
        "extend",
        ("HORIZONTAL", "EXTRAPOLATED"),
        "curve_mapping_vector",
    ),
    ExtractedEnumProbe(
        "ShaderNodeVectorCurve",
        "mapping.tone",
        "tone",
        ("STANDARD", "FILMLIKE"),
        "curve_mapping_vector",
    ),
    ExtractedEnumProbe(
        "ShaderNodeFloatCurve",
        "mapping.extend",
        "extend",
        ("HORIZONTAL", "EXTRAPOLATED"),
        "curve_mapping_float",
    ),
    ExtractedEnumProbe(
        "ShaderNodeFloatCurve",
        "mapping.tone",
        "tone",
        ("STANDARD", "FILMLIKE"),
        "curve_mapping_float",
    ),
)
