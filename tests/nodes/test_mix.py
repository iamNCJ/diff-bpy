"""Tests for the new ``ShaderNodeMix`` node.

Three layers:

* pure-torch known-value asserts for FLOAT / VECTOR / RGBA (incl. clamps),
* ``torch.autograd.gradcheck`` on a differentiable interpolation (float64 CPU),
* a bpy-marked end-to-end alignment test against EEVEE (not run here).

The alignment test drives the spatially-varying input from the ``X`` channel of
the Texture Coordinate ``Generated`` output. ``X`` (the column / U axis) is
unaffected by the known ``make_plane_context`` vs EEVEE V-axis flip, so the
comparison is *direct* (no flip needed); see ``_build_mix`` and
``docs/nodes/ShaderNodeMix.md`` for details.
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.mix import mix
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


# --------------------------------------------------------------------------- #
# Pure-torch known values
# --------------------------------------------------------------------------- #
def test_float_lerp():
    a = torch.tensor([2.0])
    b = torch.tensor([6.0])
    out = mix({"A_Float": a, "B_Float": b, "Factor_Float": torch.tensor([0.25])},
              {"data_type": "FLOAT"}, None)["Result_Float"]
    assert out.shape == (1,)
    assert float(out) == pytest.approx(3.0, abs=1e-6)


def test_float_clamp_factor():
    a = torch.tensor([2.0])
    b = torch.tensor([6.0])
    # fac = 2 with clamp_factor -> clamped to 1 -> result == b
    out = mix({"A_Float": a, "B_Float": b, "Factor_Float": torch.tensor([2.0])},
              {"data_type": "FLOAT", "clamp_factor": True}, None)["Result_Float"]
    assert float(out) == pytest.approx(6.0, abs=1e-6)
    # without clamp -> linear extrapolation: 2 + 2*(6-2) = 10
    out = mix({"A_Float": a, "B_Float": b, "Factor_Float": torch.tensor([2.0])},
              {"data_type": "FLOAT", "clamp_factor": False}, None)["Result_Float"]
    assert float(out) == pytest.approx(10.0, abs=1e-6)


def test_float_clamp_result():
    # No factor clamp, big extrapolation, but clamp_result caps at 1.
    a = torch.tensor([0.0])
    b = torch.tensor([1.0])
    out = mix({"A_Float": a, "B_Float": b, "Factor_Float": torch.tensor([5.0])},
              {"data_type": "FLOAT", "clamp_factor": False, "clamp_result": True},
              None)["Result_Float"]
    assert float(out) == pytest.approx(1.0, abs=1e-6)


def test_vector_uniform():
    a = torch.tensor([0.0, 0.0, 0.0])
    b = torch.tensor([1.0, 2.0, 4.0])
    out = mix({"A_Vector": a, "B_Vector": b, "Factor_Float": torch.tensor([0.5])},
              {"data_type": "VECTOR", "factor_mode": "UNIFORM"}, None)["Result_Vector"]
    assert out.shape == (3,)
    assert torch.allclose(out, torch.tensor([0.5, 1.0, 2.0]), atol=1e-6)


def test_vector_non_uniform():
    a = torch.tensor([0.0, 0.0, 0.0])
    b = torch.tensor([1.0, 2.0, 4.0])
    fac = torch.tensor([0.0, 0.5, 1.0])
    out = mix({"A_Vector": a, "B_Vector": b, "Factor_Vector": fac},
              {"data_type": "VECTOR", "factor_mode": "NON_UNIFORM"},
              None)["Result_Vector"]
    assert torch.allclose(out, torch.tensor([0.0, 1.0, 4.0]), atol=1e-6)


def test_rgba_mix_matches_lerp():
    a = torch.tensor([0.0, 0.0, 0.0])
    b = torch.tensor([1.0, 1.0, 1.0])
    out = mix({"A_Color": a, "B_Color": b, "Factor_Float": torch.tensor([0.5])},
              {"data_type": "RGBA", "blend_type": "MIX"}, None)["Result_Color"]
    assert out.shape == (3,)
    assert torch.allclose(out, torch.full((3,), 0.5), atol=1e-6)


def test_rgba_multiply_full_factor():
    # fac=1 -> result == a * b (the blended color)
    a = torch.tensor([0.5, 0.5, 0.5])
    b = torch.tensor([0.5, 0.5, 0.5])
    out = mix({"A_Color": a, "B_Color": b, "Factor_Float": torch.tensor([1.0])},
              {"data_type": "RGBA", "blend_type": "MULTIPLY"}, None)["Result_Color"]
    assert torch.allclose(out, torch.full((3,), 0.25), atol=1e-6)


def test_rgba_clamp_result():
    # ADD with fac=1 -> 1.5, clamp_result caps to 1.
    a = torch.tensor([1.0, 1.0, 1.0])
    b = torch.tensor([0.5, 0.5, 0.5])
    out = mix({"A_Color": a, "B_Color": b, "Factor_Float": torch.tensor([1.0])},
              {"data_type": "RGBA", "blend_type": "ADD", "clamp_result": True},
              None)["Result_Color"]
    assert torch.allclose(out, torch.ones(3), atol=1e-6)


def test_rgba_matches_mixrgb():
    # The RGBA path must reproduce the legacy MixRGB exactly (same blends).
    from diff_bpy.nodes.color import mix_rgb

    a = torch.tensor([0.2, 0.4, 0.6])
    b = torch.tensor([0.7, 0.1, 0.9])
    fac = torch.tensor([0.35])
    for blend in ("MIX", "ADD", "MULTIPLY", "SUBTRACT", "SCREEN",
                  "DIFFERENCE", "DARKEN", "LIGHTEN", "DIVIDE"):
        new = mix({"A_Color": a, "B_Color": b, "Factor_Float": fac},
                  {"data_type": "RGBA", "blend_type": blend}, None)["Result_Color"]
        old = mix_rgb({"Color1": a, "Color2": b, "Fac": fac},
                      {"blend_type": blend}, None)["Color"]
        assert torch.allclose(new, old, atol=1e-6), blend


def test_rgba_divide_zero_divisor_falls_back_to_a():
    # Blender's DIVIDE leaves a channel at A when the B divisor channel is 0
    # (EEVEE 5.1.2 `mix_div_fallback` GLSL: `outcol = col1`, then only non-zero
    # channels are overwritten; Cycles svm_mix_div / CPU ramp_blend agree).
    # Oracle-confirmed for BOTH consumers: Mix RGBA DIVIDE and legacy MixRGB
    # with A=(0.6,0.6,0.6), B=(0,2,0) render (0.6, 0.3, 0.6) at Fac=1 and
    # (0.6, 0.45, 0.6) at Fac=0.5 -- zero-divisor channels stay at A even for
    # partial factors, NOT lerp(a, 0, fac).
    from diff_bpy.nodes.color import blend_colors, mix_rgb

    a = torch.tensor([0.6, 0.6, 0.6])
    b = torch.tensor([0.0, 2.0, 0.0])
    out = blend_colors("DIVIDE", a, b, torch.tensor([1.0]))
    assert torch.allclose(out, torch.tensor([0.6, 0.3, 0.6]), atol=1e-6)
    out = blend_colors("DIVIDE", a, b, torch.tensor([0.5]))
    assert torch.allclose(out, torch.tensor([0.6, 0.45, 0.6]), atol=1e-6)
    # Both consumers route through blend_colors and must show the fallback.
    out = mix({"A_Color": a, "B_Color": b, "Factor_Float": torch.tensor([1.0])},
              {"data_type": "RGBA", "blend_type": "DIVIDE"}, None)["Result_Color"]
    assert torch.allclose(out, torch.tensor([0.6, 0.3, 0.6]), atol=1e-6)
    out = mix_rgb({"Color1": a, "Color2": b, "Fac": torch.tensor([1.0])},
                  {"blend_type": "DIVIDE"}, None)["Color"]
    assert torch.allclose(out, torch.tensor([0.6, 0.3, 0.6]), atol=1e-6)


def test_mixrgb_clamps_factor():
    # Legacy MixRGB clamps the *factor* to [0, 1] before blending, always (the
    # GLSL `mix_*` helpers begin with `fac = clamp(fac, 0, 1)`); this is
    # independent of the `use_clamp` checkbox, which clamps the *result*.
    # Oracle-confirmed: EEVEE MixRGB(Fac=2, 0.2 -> 0.6) renders 0.6, not the
    # extrapolated lerp(0.2, 0.6, 2) = 1.0.
    from diff_bpy.nodes.color import mix_rgb

    a = torch.tensor([0.2, 0.2, 0.2])
    b = torch.tensor([0.6, 0.6, 0.6])
    out = mix_rgb({"Color1": a, "Color2": b, "Fac": torch.tensor([2.0])},
                  {"blend_type": "MIX"}, None)["Color"]
    assert torch.allclose(out, b, atol=1e-6)  # Fac clamped to 1 -> picks Color2
    # Negative factor clamps to 0 -> picks Color1.
    out = mix_rgb({"Color1": a, "Color2": b, "Fac": torch.tensor([-1.0])},
                  {"blend_type": "MIX"}, None)["Color"]
    assert torch.allclose(out, a, atol=1e-6)


def test_mix_and_lighten_distinct_when_a_greater():
    # The enum-coverage probe flags MixRGB MIX and LIGHTEN as "ignored" because
    # its representative input has B >= A in every channel, where LIGHTEN's
    # max(A, B) == B == MIX's blend function, so the two coincide bit-for-bit.
    # That is a probe artifact, not a forward bug: on an input where A > B in
    # some channel the two branches must diverge. LIGHTEN keeps the larger value
    # (here A), MIX interpolates toward B.
    from diff_bpy.nodes.color import blend_colors

    a = torch.tensor([0.8, 0.2, 0.5])  # ch0: a>b, ch1: a<b, ch2: a==b
    b = torch.tensor([0.1, 0.9, 0.5])
    fac = torch.tensor([0.7])
    mix_out = blend_colors("MIX", a, b, fac)
    lighten = blend_colors("LIGHTEN", a, b, fac)
    # MIX = lerp(a, b, fac); LIGHTEN = lerp(a, max(a, b), fac).
    assert torch.allclose(mix_out, torch.tensor([0.31, 0.69, 0.50]), atol=1e-6)
    assert torch.allclose(lighten, torch.tensor([0.80, 0.69, 0.50]), atol=1e-6)
    assert not torch.equal(mix_out, lighten)  # genuinely distinct branches


def test_only_active_output_returned():
    out = mix({"A_Float": torch.tensor([0.0]), "B_Float": torch.tensor([1.0])},
              {"data_type": "FLOAT"}, None)
    assert set(out) == {"Result_Float"}
    out = mix({"A_Vector": torch.zeros(3), "B_Vector": torch.ones(3)},
              {"data_type": "VECTOR"}, None)
    assert set(out) == {"Result_Vector"}
    out = mix({"A_Color": torch.zeros(3), "B_Color": torch.ones(3)},
              {"data_type": "RGBA"}, None)
    assert set(out) == {"Result_Color"}


def test_rotation_not_implemented():
    # ROTATION is a Geometry-Nodes-only mode; a shader ShaderNodeMix cannot be
    # set to it (the shader-tree runtime data_type enum is FLOAT/VECTOR/RGBA),
    # so it is unreachable from EEVEE and intentionally left raising. The message
    # must explain *why* (not a generic "not implemented") -- see mix.py.
    with pytest.raises(NotImplementedError) as ei:
        mix({}, {"data_type": "ROTATION"}, None)
    msg = str(ei.value)
    assert "Geometry-Nodes-only" in msg
    assert "quaternion" in msg.lower()


@pytest.mark.bpy
def test_rotation_not_assignable_in_shader_tree():
    """Lock the premise: a shader Mix node rejects data_type='ROTATION'.

    This is the reason the ROTATION forward is left raising rather than
    implemented -- there is no EEVEE oracle for it. If a future Blender version
    makes the mode assignable in a shader tree (giving us an oracle), this test
    will fail and prompt revisiting the forward.
    """
    import bpy

    mat = bpy.data.materials.new("rot_check")
    mx = mat.node_tree.nodes.new("ShaderNodeMix")
    with pytest.raises(TypeError):
        mx.data_type = "ROTATION"


def test_unsupported_blend_raises():
    a = torch.zeros(3)
    b = torch.ones(3)
    # All of Blender's real blend modes are implemented now; only an unknown
    # blend_type should raise.
    with pytest.raises(NotImplementedError):
        mix({"A_Color": a, "B_Color": b, "Factor_Float": torch.tensor([0.5])},
            {"data_type": "RGBA", "blend_type": "NOT_A_REAL_BLEND"}, None)


def test_defaults_no_inputs():
    # All sockets absent -> defaults (A=0, fac=0.5). FLOAT result = 0.
    out = mix({}, {"data_type": "FLOAT"}, None)["Result_Float"]
    assert float(out) == pytest.approx(0.0, abs=1e-6)


def test_spatial_broadcast_uniform_factor():
    # A scalar (H,W,1) factor broadcasts over (H,W,3) color fields.
    a = torch.zeros(4, 5, 3)
    b = torch.ones(4, 5, 3)
    fac = torch.full((4, 5, 1), 0.25)
    out = mix({"A_Color": a, "B_Color": b, "Factor_Float": fac},
              {"data_type": "RGBA", "blend_type": "MIX"}, None)["Result_Color"]
    assert out.shape == (4, 5, 3)
    assert torch.allclose(out, torch.full((4, 5, 3), 0.25), atol=1e-6)


# --------------------------------------------------------------------------- #
# Gradients
# --------------------------------------------------------------------------- #
def test_gradcheck_float():
    a = torch.rand(5, 1, dtype=torch.float64, requires_grad=True)
    b = torch.rand(5, 1, dtype=torch.float64, requires_grad=True)
    f = torch.rand(5, 1, dtype=torch.float64, requires_grad=True)

    def fn(x, y, fac):
        return mix({"A_Float": x, "B_Float": y, "Factor_Float": fac},
                   {"data_type": "FLOAT", "clamp_factor": False}, None)["Result_Float"]

    assert torch.autograd.gradcheck(fn, (a, b, f), eps=1e-6, atol=1e-4)


def test_gradcheck_rgba_mix():
    a = torch.rand(4, 3, dtype=torch.float64, requires_grad=True)
    b = torch.rand(4, 3, dtype=torch.float64, requires_grad=True)
    f = torch.rand(4, 1, dtype=torch.float64, requires_grad=True)

    def fn(x, y, fac):
        # MIX blend: result = lerp(a, b, fac); smooth in all three inputs.
        return mix({"A_Color": x, "B_Color": y, "Factor_Float": fac},
                   {"data_type": "RGBA", "blend_type": "MIX", "clamp_factor": False},
                   None)["Result_Color"]

    assert torch.autograd.gradcheck(fn, (a, b, f), eps=1e-6, atol=1e-4)


def test_gradcheck_vector_non_uniform():
    a = torch.rand(4, 3, dtype=torch.float64, requires_grad=True)
    b = torch.rand(4, 3, dtype=torch.float64, requires_grad=True)
    f = torch.rand(4, 3, dtype=torch.float64, requires_grad=True)

    def fn(x, y, fac):
        return mix({"A_Vector": x, "B_Vector": y, "Factor_Vector": fac},
                   {"data_type": "VECTOR", "factor_mode": "NON_UNIFORM",
                    "clamp_factor": False}, None)["Result_Vector"]

    assert torch.autograd.gradcheck(fn, (a, b, f), eps=1e-6, atol=1e-4)


def test_gradcheck_rgba_divide_zero_divisor():
    # DIVIDE with hard-zero divisor channels: the col1 fallback keeps the
    # output smooth in A and Factor (out == a on those channels) and the
    # double-where guard keeps every gradient finite. b is held fixed here:
    # w.r.t. b the op is a step discontinuity at 0, which finite differences
    # cannot probe.
    from diff_bpy.nodes.color import blend_colors

    a = torch.rand(4, 3, dtype=torch.float64, requires_grad=True)
    f = torch.rand(4, 1, dtype=torch.float64, requires_grad=True)
    b0 = torch.tensor([0.0, 0.7, 0.0], dtype=torch.float64).expand(4, 3)

    def fn(x, fac):
        return blend_colors("DIVIDE", x, b0, fac)

    assert torch.autograd.gradcheck(fn, (a, f), eps=1e-6, atol=1e-4)

    # Away from the b == 0 discontinuity the full triple is smooth.
    b = (0.5 + torch.rand(4, 3, dtype=torch.float64)).requires_grad_(True)

    def fn3(x, y, fac):
        return blend_colors("DIVIDE", x, y, fac)

    assert torch.autograd.gradcheck(fn3, (a, b, f), eps=1e-6, atol=1e-4)


def test_divide_zero_divisor_grads_finite():
    # Backward directly through b == 0: no NaN from the masked division
    # (double-where pattern). On zero-divisor channels out == a exactly, so
    # d(out)/d(a) = 1 regardless of fac, and d(out)/d(b) = 0 (the correct
    # piecewise convention at the step). Non-zero channel (b=2, fac=0.5):
    # d/da = 1 - fac + fac/b = 0.75, d/db = -fac*a/b^2 = -0.075,
    # d/dfac = a/b - a = -0.3.
    from diff_bpy.nodes.color import blend_colors

    a = torch.tensor([0.6, 0.6, 0.6], dtype=torch.float64, requires_grad=True)
    b = torch.tensor([0.0, 2.0, 0.0], dtype=torch.float64, requires_grad=True)
    f = torch.tensor([0.5], dtype=torch.float64, requires_grad=True)
    blend_colors("DIVIDE", a, b, f).sum().backward()
    assert torch.isfinite(a.grad).all()
    assert torch.isfinite(b.grad).all()
    assert torch.isfinite(f.grad).all()
    assert torch.allclose(
        a.grad, torch.tensor([1.0, 0.75, 1.0], dtype=torch.float64), atol=1e-12)
    assert torch.allclose(
        b.grad, torch.tensor([0.0, -0.075, 0.0], dtype=torch.float64), atol=1e-12)
    assert torch.allclose(
        f.grad, torch.tensor([-0.3], dtype=torch.float64), atol=1e-12)


# --------------------------------------------------------------------------- #
# bpy alignment (run centrally; do not run locally)
# --------------------------------------------------------------------------- #
def _isock(node, identifier):
    return next(s for s in node.inputs if s.identifier == identifier)


def _osock(node, identifier):
    return next(s for s in node.outputs if s.identifier == identifier)


def _specs_without_rotation():
    """Return a specs dict whose ShaderNodeMix has no ROTATION input sockets.

    The new Mix node always carries disabled ``A_Rotation`` / ``B_Rotation``
    sockets whose ``default_value`` is an ``Euler``. The canonical tracer
    iterates *all* sockets and cannot bake that Euler (it raises
    ``ValueError: could not convert string to float: Euler(...)``). The sockets
    cannot be removed from the live node either (``inputs.remove`` raises
    ``RuntimeError: Unable to remove socket from built-in node``). Dropping the
    rotation sockets from the *spec* makes the tracer treat them as unknown and
    skip them, keeping the standard trace -> execute path intact. This is a
    tracer/schema limitation, not a Mix issue (see docs/nodes/ShaderNodeMix.md).
    """
    import dataclasses

    from diff_bpy.schema import load_specs

    specs = dict(load_specs())
    spec = specs["ShaderNodeMix"]
    kept = tuple(i for i in spec.inputs if i.type != "other")
    specs["ShaderNodeMix"] = dataclasses.replace(spec, inputs=kept)
    return specs


def _build_mix(data_type, *, blend_type="MIX", factor_mode="UNIFORM",
               clamp_factor=True, clamp_result=False, factor=0.5,
               factor_vec=(0.2, 0.5, 0.8), b_value=(0.1, 0.8, 0.3, 1.0)):
    """Return a builder feeding a spatially-varying input into Mix.A.

    The varying signal is the ``X`` channel of the Texture Coordinate
    ``Generated`` output (via SeparateXYZ). ``X`` is the column / U axis and is
    *not* affected by the ``make_plane_context`` vs EEVEE V-axis flip, so the
    image comparison stays direct (no flip) while still exercising the full
    spatial trace -> execute -> render path. The scalar ``X`` broadcasts to the
    color / vector A input.
    """

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        gx = sep.outputs["X"]

        mx = nt.nodes.new("ShaderNodeMix")
        mx.data_type = data_type
        mx.blend_type = blend_type
        mx.factor_mode = factor_mode
        mx.clamp_factor = clamp_factor
        mx.clamp_result = clamp_result
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        if data_type == "FLOAT":
            _isock(mx, "Factor_Float").default_value = factor
            _isock(mx, "B_Float").default_value = float(b_value[0])
            nt.links.new(gx, _isock(mx, "A_Float"))
            result = _osock(mx, "Result_Float")
        elif data_type == "VECTOR":
            if factor_mode == "NON_UNIFORM":
                _isock(mx, "Factor_Vector").default_value = factor_vec
            else:
                _isock(mx, "Factor_Float").default_value = factor
            _isock(mx, "B_Vector").default_value = tuple(b_value[:3])
            nt.links.new(gx, _isock(mx, "A_Vector"))
            result = _osock(mx, "Result_Vector")
        else:  # RGBA
            _isock(mx, "Factor_Float").default_value = factor
            _isock(mx, "B_Color").default_value = tuple(b_value)
            nt.links.new(gx, _isock(mx, "A_Color"))
            result = _osock(mx, "Result_Color")

        nt.links.new(result, emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
@pytest.mark.parametrize(
    "kwargs",
    [
        {"data_type": "RGBA", "blend_type": "MIX", "factor": 0.5},
        {"data_type": "RGBA", "blend_type": "MULTIPLY", "factor": 1.0,
         "b_value": (0.5, 0.7, 0.9, 1.0)},
        {"data_type": "RGBA", "blend_type": "ADD", "factor": 0.6,
         "b_value": (0.2, 0.2, 0.2, 1.0)},
        # DIVIDE with zero-divisor channels: EEVEE's mix_div_fallback leaves
        # R/B at A (the raw X ramp) and only divides G (lerp(x, x/0.5, 0.7)).
        {"data_type": "RGBA", "blend_type": "DIVIDE", "factor": 0.7,
         "b_value": (0.0, 0.5, 0.0, 1.0)},
        {"data_type": "FLOAT", "factor": 0.5, "b_value": (1.0, 0.0, 0.0, 1.0)},
        {"data_type": "VECTOR", "factor": 0.5, "b_value": (1.0, 0.0, 0.5, 1.0)},
        {"data_type": "VECTOR", "factor_mode": "NON_UNIFORM",
         "factor_vec": (0.2, 0.5, 0.8), "b_value": (1.0, 0.0, 0.5, 1.0)},
    ],
)
def test_mix_alignment(kwargs):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    specs = _specs_without_rotation()
    mat = make_material(_build_mix(**kwargs))
    ir, store = trace_material(mat, specs=specs)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(
        execute(ir, store, ctx, specs=specs), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop the AA border (partial-coverage edge pixels)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 3e-3, f"{kwargs} interior max diff {max_diff}"


# --------------------------------------------------------------------------- #
# Legacy MixRGB: MIX vs LIGHTEN alignment on a discriminating input.
#
# The enum-coverage probe marks MixRGB MIX and LIGHTEN as silently-ignored
# because its representative input has B >= A in every channel (LIGHTEN's
# max(A,B) collapses onto B == MIX). This test exercises both branches against
# EEVEE on an input where A crosses B (Color1 ramps 0..1, Color2 = 0.5), so the
# two are genuinely distinct -- proving the probe flag is an artifact, not a bug.
# --------------------------------------------------------------------------- #
def _build_mixrgb(blend_type, b_value=(0.5, 0.5, 0.5, 1.0), factor=0.7):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        mr = nt.nodes.new("ShaderNodeMixRGB")
        mr.blend_type = blend_type
        mr.inputs["Fac"].default_value = factor
        # Drive Color1 from the X channel (0..1, column axis -> no V-flip needed).
        nt.links.new(sep.outputs["X"], mr.inputs["Color1"])
        mr.inputs["Color2"].default_value = b_value
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(mr.outputs["Color"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
@pytest.mark.parametrize("blend_type", ["MIX", "LIGHTEN"])
def test_mixrgb_mix_lighten_alignment(blend_type):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_build_mixrgb(blend_type))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 3e-3, f"{blend_type} interior max diff {max_diff}"


@pytest.mark.bpy
def test_mixrgb_factor_above_one_alignment():
    # A Fac > 1 must align with EEVEE, which clamps the factor to [0, 1]. Color1
    # ramps 0..1 across X, Color2 = 0.5, Fac = 2.0 -> EEVEE picks Color2 (0.5)
    # everywhere; an unclamped lerp would extrapolate to 2*0.5 - Color1 and go
    # negative on the bright side (this is the bk_procedural_groun moss bug).
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_build_mixrgb("MIX", factor=2.0))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    m = 2
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 3e-3, f"Fac>1 interior max diff {max_diff}"


@pytest.mark.bpy
def test_mixrgb_divide_zero_divisor_alignment():
    # Legacy MixRGB DIVIDE with zero-divisor channels in Color2: EEVEE 5.1.2
    # renders the col1 fallback for this node too (oracle-confirmed identical
    # to the new Mix node), so R/B show the raw X ramp while G shows
    # lerp(x, x/0.5, 0.7) = 1.7x. Before the fallback fix the forward rendered
    # lerp(x, 0, 0.7) = 0.3x on R/B: mean abs err 0.233 vs the oracle on this
    # exact material; with the fix it is 8.5e-5 (half-float readback floor).
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(
        _build_mixrgb("DIVIDE", b_value=(0.0, 0.5, 0.0, 1.0), factor=0.7))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 3e-3, f"DIVIDE zero-divisor interior max diff {max_diff}"


@pytest.mark.bpy
def test_mixrgb_mix_lighten_differ_in_oracle():
    # Sanity: MIX and LIGHTEN are not the same render in EEVEE on this input
    # (Color1 crosses Color2), confirming the probe's coincidence is an artifact.
    from diff_bpy.oracle import make_material, render_material

    ref_mix = render_material(make_material(_build_mixrgb("MIX")), CFG)
    ref_lighten = render_material(make_material(_build_mixrgb("LIGHTEN")), CFG)
    assert float(np.abs(ref_mix - ref_lighten).max()) > 1e-2
