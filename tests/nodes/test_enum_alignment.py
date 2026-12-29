"""EEVEE-alignment regression guards for the enum-heavy nodes.

Per-node alignment tests use default enum values, which misses the other
branches (the kind of gap that let ColorRamp B_SPLINE silently fall back to
LINEAR). These parametrized ``@pytest.mark.bpy`` tests render *every* branch of
the enum-heavy nodes value-preview and compare to the EEVEE oracle, so each
``blend_type`` / ``interpolation`` is proven correct, not just runnable.
"""

import numpy as np
import pytest

from diff_bpy.probe_cases import (COLOR_RAMP_INTERPOLATION_ALIGNMENT,
                                  MIXRGB_BLEND_MODES)
from diff_bpy.nodes._context import make_plane_context
from diff_bpy.scene import CanonicalScene

RES = 32


def _value_preview_gap(build) -> float:
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(build)
    ref = render_material(mat, CanonicalScene(resolution=RES))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    return float(np.abs(ours[2:-2, 2:-2] - ref[2:-2, 2:-2]).max())


# --------------------------------------------------------------------------- #
# MixRGB: all 19 blend modes (Color1 = a Generated gradient, Color2 = constant)
# --------------------------------------------------------------------------- #
@pytest.mark.bpy
@pytest.mark.parametrize("mode", MIXRGB_BLEND_MODES)
def test_mixrgb_blend_mode_alignment(mode):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        m = nt.nodes.new("ShaderNodeMixRGB")
        m.blend_type = mode
        m.inputs["Fac"].default_value = 0.65
        nt.links.new(tc.outputs["Generated"], m.inputs["Color1"])
        m.inputs["Color2"].default_value = (0.85, 0.25, 0.55, 1.0)
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(m.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    gap = _value_preview_gap(build)
    assert gap < 3e-3, f"MixRGB {mode}: max diff {gap:.4f}"


# --------------------------------------------------------------------------- #
# ColorRamp: all 5 interpolations. CARDINAL carries a small endpoint-clamp
# residual (Blender's idiosyncratic few-stop neighbour rule); the others exact.
# --------------------------------------------------------------------------- #
@pytest.mark.bpy
@pytest.mark.parametrize("interp,tol", COLOR_RAMP_INTERPOLATION_ALIGNMENT)
def test_colorramp_interp_alignment(interp, tol):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        cr = nt.nodes.new("ShaderNodeValToRGB")
        cr.color_ramp.interpolation = interp
        cr.color_ramp.elements[0].position = 0.0
        cr.color_ramp.elements[0].color = (0.05, 0.05, 0.5, 1.0)
        cr.color_ramp.elements[1].position = 1.0
        cr.color_ramp.elements[1].color = (1.0, 0.85, 0.1, 1.0)
        mid = cr.color_ramp.elements.new(0.5)
        mid.color = (0.9, 0.05, 0.2, 1.0)
        nt.links.new(sep.outputs["X"], cr.inputs["Fac"])
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(cr.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    gap = _value_preview_gap(build)
    assert gap < tol, f"ColorRamp {interp}: max diff {gap:.4f}"


# --------------------------------------------------------------------------- #
# ColorRamp nested enums: color_mode HSV/HSL and hue interpolation.
# --------------------------------------------------------------------------- #
@pytest.mark.bpy
@pytest.mark.parametrize("color_mode", ["HSV", "HSL"])
@pytest.mark.parametrize("hue_interp", ["NEAR", "FAR", "CW", "CCW"])
def test_colorramp_color_mode_hue_alignment(color_mode, hue_interp):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        cr = nt.nodes.new("ShaderNodeValToRGB")
        cr.color_ramp.color_mode = color_mode
        cr.color_ramp.hue_interpolation = hue_interp
        cr.color_ramp.elements[0].position = 0.0
        cr.color_ramp.elements[0].color = (1.0, 0.05, 0.15, 1.0)
        cr.color_ramp.elements[1].position = 1.0
        cr.color_ramp.elements[1].color = (0.08, 0.2, 1.0, 1.0)
        nt.links.new(sep.outputs["X"], cr.inputs["Fac"])
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(cr.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    gap = _value_preview_gap(build)
    assert gap < 4e-3, f"ColorRamp {color_mode}/{hue_interp}: max diff {gap:.4f}"
