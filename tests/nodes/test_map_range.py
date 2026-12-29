"""Tests for ShaderNodeMapRange.

Covers (a) pure-torch known-value asserts for every interpolation mode, the
zero-denominator and Steps<=0 guards, the clamp option, and the FLOAT_VECTOR
path; (b) autograd gradcheck on the LINEAR remap; (c) bpy-marked EEVEE alignment
tests for the FLOAT and FLOAT_VECTOR data types (not run in the non-bpy suite).
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.map_range import map_range
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


def _float(value, from_min, from_max, to_min, to_max,
           steps=4.0, interpolation_type="LINEAR", clamp=True):
    inputs = {
        "Value": torch.as_tensor(value, dtype=torch.float32).reshape(-1),
        "From Min": torch.as_tensor(from_min, dtype=torch.float32).reshape(-1),
        "From Max": torch.as_tensor(from_max, dtype=torch.float32).reshape(-1),
        "To Min": torch.as_tensor(to_min, dtype=torch.float32).reshape(-1),
        "To Max": torch.as_tensor(to_max, dtype=torch.float32).reshape(-1),
        "Steps": torch.as_tensor(steps, dtype=torch.float32).reshape(-1),
    }
    props = {"interpolation_type": interpolation_type, "clamp": clamp,
             "data_type": "FLOAT"}
    return map_range(inputs, props, None)["Result"]


# ---------------------------------------------------------------------------
# LINEAR
# ---------------------------------------------------------------------------


def test_linear_basic_remap():
    # factor = (0.25 - 0)/(0.5 - 0) = 0.5 -> out = 0 + 0.5*(10 - 0) = 5.
    out = _float(0.25, 0.0, 0.5, 0.0, 10.0, clamp=False)
    assert float(out) == pytest.approx(5.0, abs=1e-6)
    assert out.shape == (1,)


def test_linear_offset_target_range():
    # factor = 0.5 -> out = ToMin + 0.5*(ToMax-ToMin) = 1 + 0.5*(3-1) = 2.
    out = _float(0.5, 0.0, 1.0, 1.0, 3.0, clamp=False)
    assert float(out) == pytest.approx(2.0, abs=1e-6)


def test_clamp_limits_output_to_target_range():
    # factor = 2 (Value beyond FromMax) -> LINEAR out = 20 unclamped.
    assert float(_float(1.0, 0.0, 0.5, 0.0, 10.0, clamp=False)) == pytest.approx(20.0)
    # Clamped to [min(ToMin,ToMax), max(ToMin,ToMax)] = [0, 10].
    assert float(_float(1.0, 0.0, 0.5, 0.0, 10.0, clamp=True)) == pytest.approx(10.0)
    # Clamp also catches values below the low end (factor < 0).
    assert float(_float(-1.0, 0.0, 0.5, 0.0, 10.0, clamp=True)) == pytest.approx(0.0)


def test_clamp_with_inverted_target_range():
    # ToMin > ToMax: clamp bounds use min/max, so output stays within [2, 8].
    # factor = 2 -> out = 8 + 2*(2-8) = -4, clamped up to 2.
    assert float(_float(1.0, 0.0, 0.5, 8.0, 2.0, clamp=True)) == pytest.approx(2.0)


def test_zero_denominator_guard():
    # Uniform inputs are constant-folded by Blender's CPU path, whose
    # safe_divide factor is 0 and therefore returns ToMin.
    out = _float(0.7, 0.5, 0.5, 3.0, 9.0, clamp=False)
    assert float(out) == pytest.approx(3.0, abs=1e-6)


def test_zero_denominator_constant_clamp_keeps_to_min():
    # Constant-folded values are already ToMin; the clamp is a no-op there.
    assert float(_float(0.7, 0.5, 0.5, 3.0, 9.0, clamp=True)) == pytest.approx(3.0)
    assert float(_float(0.7, 0.5, 0.5, -4.0, 9.0, clamp=True)) == pytest.approx(-4.0)
    assert float(_float(0.7, 0.5, 0.5, 0.25, 0.75, interpolation_type="STEPPED",
                        clamp=True)) == pytest.approx(0.25)


def test_zero_denominator_constant_smoothstep_keeps_to_min():
    for interp in ("SMOOTHSTEP", "SMOOTHERSTEP"):
        out = _float(0.7, 0.3, 0.3, 0.25, 0.75, interpolation_type=interp,
                     clamp=True)
        assert float(out) == pytest.approx(0.25, abs=1e-6), interp


def test_zero_denominator_spatial_field_uses_gpu_semantics():
    value = torch.full((2, 3, 1), 0.7)
    common = {
        "Value": value,
        "From Min": torch.tensor([0.3]),
        "From Max": torch.tensor([0.3]),
        "To Min": torch.tensor([0.25]),
        "To Max": torch.tensor([0.75]),
        "Steps": torch.tensor([4.0]),
    }
    for interp in ("SMOOTHSTEP", "SMOOTHERSTEP"):
        out = map_range(common, {"interpolation_type": interp, "clamp": True,
                                 "data_type": "FLOAT"}, None)["Result"]
        assert torch.equal(out, torch.zeros_like(value)), interp
    # LINEAR receives Blender's separate clamp_range link, so the varying
    # branch's raw zero is clamped up to ToMin.
    linear = map_range(common, {"interpolation_type": "LINEAR", "clamp": True,
                                "data_type": "FLOAT"}, None)["Result"]
    assert torch.equal(linear, torch.full_like(value, 0.25))


def test_inactive_vector_field_does_not_select_varying_float_path():
    # Blender ignores the FLOAT_VECTOR socket family when data_type is FLOAT.
    # A retained link on a now-hidden Vector socket must not prevent the active,
    # all-uniform scalar subgraph from taking its CPU-folded ToMin result.
    inputs = {
        "Value": torch.tensor([0.7]),
        "From Min": torch.tensor([0.3]),
        "From Max": torch.tensor([0.3]),
        "To Min": torch.tensor([0.25]),
        "To Max": torch.tensor([0.75]),
        "Steps": torch.tensor([4.0]),
        "Vector": torch.zeros(2, 3, 3),  # inactive spatial socket
    }
    out = map_range(
        inputs,
        {"interpolation_type": "SMOOTHSTEP", "clamp": True,
         "data_type": "FLOAT"},
        None,
    )["Result"]
    assert torch.equal(out, torch.tensor([0.25]))


def test_smoothstep_clamp_noop_when_not_degenerate():
    # Dropping the trailing clamp is behavior-preserving off the degenerate
    # case: the factor clamp already bounds output within [ToMin, ToMax].
    for interp in ("SMOOTHSTEP", "SMOOTHERSTEP"):
        # factor > 1 -> ToMax; factor < 0 -> ToMin, with or without clamp.
        assert float(_float(2.0, 0.0, 0.5, 0.25, 0.75, interpolation_type=interp,
                            clamp=True)) == pytest.approx(0.75)
        assert float(_float(-1.0, 0.0, 0.5, 0.25, 0.75, interpolation_type=interp,
                            clamp=True)) == pytest.approx(0.25)


def test_zero_denominator_gradients_finite():
    # The degenerate branch discards the factor; grads must stay finite.
    fmin = torch.tensor([0.5], requires_grad=True)
    tmin = torch.tensor([3.0], requires_grad=True)
    out = map_range(
        {"Value": torch.tensor([0.7]), "From Min": fmin, "From Max": fmin * 1.0,
         "To Min": tmin, "To Max": torch.tensor([9.0]),
         "Steps": torch.full((1,), 4.0)},
        {"interpolation_type": "LINEAR", "clamp": False, "data_type": "FLOAT"},
        None,
    )["Result"]
    out.backward()
    assert torch.isfinite(fmin.grad).all() and torch.isfinite(tmin.grad).all()


def test_vector_zero_denominator_keeps_to_min():
    # The FLOAT_VECTOR GLSL uses safe_divide, so a degenerate component
    # collapses to its ToMin (verified against an EEVEE render) -- the scalar
    # and vector paths intentionally differ.
    inputs = {
        "Vector": torch.tensor([0.5, 0.5, 0.5]),
        "From_Min_FLOAT3": torch.tensor([0.3, 0.0, 0.0]),
        "From_Max_FLOAT3": torch.tensor([0.3, 1.0, 1.0]),
        "To_Min_FLOAT3": torch.tensor([0.2, 0.1, 0.1]),
        "To_Max_FLOAT3": torch.tensor([0.8, 0.9, 0.9]),
        "Steps_FLOAT3": torch.full((3,), 4.0),
    }
    props = {"interpolation_type": "LINEAR", "clamp": False,
             "data_type": "FLOAT_VECTOR"}
    out = map_range(inputs, props, None)["Vector"]
    assert torch.allclose(out, torch.tensor([0.2, 0.5, 0.5]), atol=1e-6)


# ---------------------------------------------------------------------------
# SMOOTHSTEP / SMOOTHERSTEP
# ---------------------------------------------------------------------------


def test_smoothstep_midpoint_and_clamp():
    # c = clamp01(0.5) = 0.5 -> t = 0.25*(3 - 1) = 0.5 -> out = 0.5.
    assert float(_float(0.5, 0.0, 1.0, 0.0, 1.0,
                        interpolation_type="SMOOTHSTEP", clamp=False)) == pytest.approx(0.5)
    # factor > 1 clamps to 1 -> t = 1 -> out = ToMax.
    assert float(_float(2.0, 0.0, 1.0, 0.0, 1.0,
                        interpolation_type="SMOOTHSTEP", clamp=False)) == pytest.approx(1.0)
    # factor < 0 clamps to 0 -> t = 0 -> out = ToMin.
    assert float(_float(-1.0, 0.0, 1.0, 0.0, 1.0,
                        interpolation_type="SMOOTHSTEP", clamp=False)) == pytest.approx(0.0)


def test_smoothstep_quarter():
    # c = 0.25 -> t = 0.0625*(3 - 0.5) = 0.15625.
    c = 0.25
    expected = c * c * (3.0 - 2.0 * c)
    out = _float(0.25, 0.0, 1.0, 0.0, 1.0,
                 interpolation_type="SMOOTHSTEP", clamp=False)
    assert float(out) == pytest.approx(expected, abs=1e-6)


def test_smootherstep_quarter():
    c = 0.25
    expected = c * c * c * (c * (c * 6.0 - 15.0) + 10.0)
    out = _float(0.25, 0.0, 1.0, 0.0, 1.0,
                 interpolation_type="SMOOTHERSTEP", clamp=False)
    assert float(out) == pytest.approx(expected, abs=1e-6)


def test_smootherstep_endpoints():
    assert float(_float(0.0, 0.0, 1.0, 0.0, 1.0,
                        interpolation_type="SMOOTHERSTEP", clamp=False)) == pytest.approx(0.0)
    assert float(_float(1.0, 0.0, 1.0, 0.0, 1.0,
                        interpolation_type="SMOOTHERSTEP", clamp=False)) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# STEPPED
# ---------------------------------------------------------------------------


def test_stepped_quantizes_factor():
    # factor = 0.5, Steps = 4 -> t = floor(0.5*5)/4 = floor(2.5)/4 = 2/4 = 0.5.
    out = _float(0.5, 0.0, 1.0, 0.0, 1.0, steps=4.0,
                 interpolation_type="STEPPED", clamp=False)
    assert float(out) == pytest.approx(0.5, abs=1e-6)


def test_stepped_one_step():
    # Steps = 1 -> t = floor(factor*2)/1; factor=0.7 -> floor(1.4)=1 -> t=1 -> out=ToMax.
    out = _float(0.7, 0.0, 1.0, 0.0, 1.0, steps=1.0,
                 interpolation_type="STEPPED", clamp=False)
    assert float(out) == pytest.approx(1.0, abs=1e-6)
    # factor=0.4 -> floor(0.8)=0 -> t=0 -> out=ToMin.
    out = _float(0.4, 0.0, 1.0, 0.0, 1.0, steps=1.0,
                 interpolation_type="STEPPED", clamp=False)
    assert float(out) == pytest.approx(0.0, abs=1e-6)


def test_stepped_zero_steps_guard():
    # Steps <= 0 -> t forced to 0 -> out == ToMin (no division by zero).
    out = _float(0.6, 0.0, 1.0, 2.0, 9.0, steps=0.0,
                 interpolation_type="STEPPED", clamp=False)
    assert float(out) == pytest.approx(2.0, abs=1e-6)
    assert torch.isfinite(out).all()
    # Negative Steps also hits the guard.
    out = _float(0.6, 0.0, 1.0, 2.0, 9.0, steps=-3.0,
                 interpolation_type="STEPPED", clamp=False)
    assert float(out) == pytest.approx(2.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Shapes / broadcasting / FLOAT_VECTOR
# ---------------------------------------------------------------------------


def test_spatial_scalar_field():
    value = torch.rand(4, 5, 1)
    out = _float(0.0, 0.0, 1.0, 0.0, 1.0, clamp=False)  # warm-up shape check
    assert out.shape == (1,)
    out = map_range(
        {"Value": value, "From Min": torch.zeros(1), "From Max": torch.ones(1),
         "To Min": torch.zeros(1), "To Max": torch.full((1,), 2.0),
         "Steps": torch.full((1,), 4.0)},
        {"interpolation_type": "LINEAR", "clamp": False, "data_type": "FLOAT"}, None,
    )["Result"]
    assert out.shape == (4, 5, 1)
    assert torch.allclose(out, value * 2.0, atol=1e-6)


def test_float_vector_per_component():
    # Each component is remapped independently with its own From/To range.
    value = torch.tensor([0.5, 0.25, 1.0])
    inputs = {
        "Vector": value,
        "From_Min_FLOAT3": torch.zeros(3),
        "From_Max_FLOAT3": torch.ones(3),
        "To_Min_FLOAT3": torch.zeros(3),
        "To_Max_FLOAT3": torch.tensor([1.0, 4.0, 10.0]),
        "Steps_FLOAT3": torch.full((3,), 4.0),
    }
    props = {"interpolation_type": "LINEAR", "clamp": False,
             "data_type": "FLOAT_VECTOR"}
    out = map_range(inputs, props, None)["Vector"]
    expected = torch.tensor([0.5 * 1.0, 0.25 * 4.0, 1.0 * 10.0])
    assert torch.allclose(out, expected, atol=1e-6)
    assert out.shape == (3,)


def test_float_vector_spatial_field():
    value = torch.rand(3, 3, 3)
    inputs = {
        "Vector": value,
        "From_Min_FLOAT3": torch.zeros(3),
        "From_Max_FLOAT3": torch.ones(3),
        "To_Min_FLOAT3": torch.zeros(3),
        "To_Max_FLOAT3": torch.full((3,), 2.0),
        "Steps_FLOAT3": torch.full((3,), 4.0),
    }
    props = {"interpolation_type": "LINEAR", "clamp": False,
             "data_type": "FLOAT_VECTOR"}
    out = map_range(inputs, props, None)["Vector"]
    assert out.shape == (3, 3, 3)
    assert torch.allclose(out, value * 2.0, atol=1e-6)


# ---------------------------------------------------------------------------
# gradcheck (float64 CPU)
# ---------------------------------------------------------------------------


def test_gradcheck_linear():
    # LINEAR has no kinks; gradients flow through Value, From*, To*.
    value = 0.3 + 0.4 * torch.rand(6, 1, dtype=torch.float64, requires_grad=True)
    from_min = torch.full((1,), -0.5, dtype=torch.float64, requires_grad=True)
    from_max = torch.full((1,), 1.5, dtype=torch.float64, requires_grad=True)
    to_min = torch.full((1,), 0.2, dtype=torch.float64, requires_grad=True)
    to_max = torch.full((1,), 3.0, dtype=torch.float64, requires_grad=True)

    def f(v, fmin, fmax, tmin, tmax):
        return map_range(
            {"Value": v, "From Min": fmin, "From Max": fmax,
             "To Min": tmin, "To Max": tmax,
             "Steps": torch.full((1,), 4.0, dtype=torch.float64)},
            {"interpolation_type": "LINEAR", "clamp": False, "data_type": "FLOAT"},
            None,
        )["Result"]

    assert torch.autograd.gradcheck(
        f, (value, from_min, from_max, to_min, to_max), eps=1e-6, atol=1e-4)


def test_gradcheck_smootherstep_interior():
    # Keep factor strictly inside (0, 1) so the clamp01 kinks are not hit.
    value = 0.3 + 0.4 * torch.rand(6, 1, dtype=torch.float64, requires_grad=True)
    to_max = torch.full((1,), 2.0, dtype=torch.float64, requires_grad=True)

    def f(v, tmax):
        return map_range(
            {"Value": v, "From Min": torch.zeros(1, dtype=torch.float64),
             "From Max": torch.ones(1, dtype=torch.float64),
             "To Min": torch.zeros(1, dtype=torch.float64), "To Max": tmax,
             "Steps": torch.full((1,), 4.0, dtype=torch.float64)},
            {"interpolation_type": "SMOOTHERSTEP", "clamp": False,
             "data_type": "FLOAT"},
            None,
        )["Result"]

    assert torch.autograd.gradcheck(f, (value, to_max), eps=1e-6, atol=1e-4)


# ---------------------------------------------------------------------------
# bpy-marked EEVEE alignment tests (not run in the non-bpy suite).
# ---------------------------------------------------------------------------


def _map_range_float_material(interpolation_type, clamp, from_max, to_min, to_max,
                              steps=4.0):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mr = nt.nodes.new("ShaderNodeMapRange")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        mr.data_type = "FLOAT"
        mr.interpolation_type = interpolation_type
        mr.clamp = clamp
        # Vary Value spatially: Generated (vector) -> Value (float) averages XYZ.
        nt.links.new(tc.outputs["Generated"], mr.inputs["Value"])
        mr.inputs["From Min"].default_value = 0.0
        mr.inputs["From Max"].default_value = from_max
        mr.inputs["To Min"].default_value = to_min
        mr.inputs["To Max"].default_value = to_max
        # The Steps socket only exists in STEPPED interpolation mode.
        if "Steps" in mr.inputs:
            mr.inputs["Steps"].default_value = steps
        nt.links.new(mr.outputs["Result"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


def _run_alignment(build_fn):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(build_fn)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA-blended border pixels (render artifact, not node error)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 3e-3, (
        f"interior max diff {max_diff}; ours[c]={ours[RES // 2, RES // 2]} "
        f"ref[c]={ref[RES // 2, RES // 2]}"
    )


@pytest.mark.bpy
def test_map_range_linear_clamp_alignment():
    # FromMax=0.4 makes factor exceed 1 over part of the plane, exercising clamp.
    _run_alignment(_map_range_float_material(
        "LINEAR", clamp=True, from_max=0.4, to_min=0.1, to_max=0.9))


@pytest.mark.bpy
def test_map_range_smoothstep_alignment():
    _run_alignment(_map_range_float_material(
        "SMOOTHSTEP", clamp=False, from_max=0.6, to_min=0.0, to_max=1.0))


@pytest.mark.bpy
def test_map_range_smootherstep_alignment():
    _run_alignment(_map_range_float_material(
        "SMOOTHERSTEP", clamp=False, from_max=0.6, to_min=0.0, to_max=1.0))


@pytest.mark.bpy
def test_map_range_stepped_alignment():
    _run_alignment(_map_range_float_material(
        "STEPPED", clamp=False, from_max=0.6, to_min=0.0, to_max=1.0, steps=4.0))


def _map_range_vector_material():
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mr = nt.nodes.new("ShaderNodeMapRange")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        mr.data_type = "FLOAT_VECTOR"
        mr.interpolation_type = "LINEAR"
        mr.clamp = True
        # The FLOAT_VECTOR sockets share display names with the FLOAT ones, so
        # they must be addressed by identifier, not by name.
        def _set_by_id(ident, val):
            for s in mr.inputs:
                if s.identifier == ident:
                    s.default_value = val
                    return

        nt.links.new(tc.outputs["Generated"], mr.inputs["Vector"])
        _set_by_id("From_Min_FLOAT3", (0.0, 0.0, 0.0))
        _set_by_id("From_Max_FLOAT3", (0.5, 0.5, 1.0))
        _set_by_id("To_Min_FLOAT3", (0.0, 0.1, 0.0))
        _set_by_id("To_Max_FLOAT3", (1.0, 0.8, 0.5))
        nt.links.new(mr.outputs["Vector"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
def test_map_range_vector_alignment():
    _run_alignment(_map_range_vector_material())


# ---------------------------------------------------------------------------
# Degenerate From Min == From Max (finding #46). EEVEE constant-folds
# all-constant graphs on the CPU (safe_divide -> ToMin), while the GLSL that
# runs for varying inputs returns 0.0 on the scalar path -- so Value is routed
# through floor(Generated.x) + const to force the per-pixel GLSL. Constants
# are chosen from the exactly round-tripping set (0.25, +/-1, 2, ...) so the
# traced forward evaluates the identical numbers.
# ---------------------------------------------------------------------------


def _constant_degenerate_float_material(interpolation_type="SMOOTHSTEP"):
    def build(nt):
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.data_type = "FLOAT"
        mr.interpolation_type = interpolation_type
        mr.clamp = True
        mr.inputs["Value"].default_value = 0.25
        mr.inputs["From Min"].default_value = 0.3
        mr.inputs["From Max"].default_value = 0.3
        mr.inputs["To Min"].default_value = 0.25
        mr.inputs["To Max"].default_value = 0.75
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(mr.outputs["Result"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
def test_map_range_constant_degenerate_uses_cpu_fold_alignment():
    # Blender constant-folds this uniform graph: safe_divide -> factor 0 ->
    # ToMin. The varying GLSL path tested below intentionally returns raw 0.
    _run_alignment(_constant_degenerate_float_material())


def _varying_value(nt, value):
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    fl = nt.nodes.new("ShaderNodeMath")
    fl.operation = "FLOOR"
    nt.links.new(sep.outputs["X"], fl.inputs[0])
    add = nt.nodes.new("ShaderNodeMath")
    add.operation = "ADD"
    nt.links.new(fl.outputs["Value"], add.inputs[0])
    add.inputs[1].default_value = value
    return add.outputs["Value"]


def _degenerate_float_material(clamp, to_min, to_max, remap=None,
                               interpolation_type="LINEAR"):
    def build(nt):
        mr = nt.nodes.new("ShaderNodeMapRange")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        mr.data_type = "FLOAT"
        mr.interpolation_type = interpolation_type
        mr.clamp = clamp
        nt.links.new(_varying_value(nt, 0.25), mr.inputs["Value"])
        mr.inputs["From Min"].default_value = 0.3
        mr.inputs["From Max"].default_value = 0.3
        mr.inputs["To Min"].default_value = to_min
        mr.inputs["To Max"].default_value = to_max
        # The Steps socket only exists in STEPPED interpolation mode.
        if "Steps" in mr.inputs:
            mr.inputs["Steps"].default_value = 4.0
        src = mr.outputs["Result"]
        if remap is not None:
            r = nt.nodes.new("ShaderNodeMath")
            r.operation = "MULTIPLY_ADD"
            nt.links.new(src, r.inputs[0])
            r.inputs[1].default_value = remap[0]
            r.inputs[2].default_value = remap[1]
            src = r.outputs["Value"]
        nt.links.new(src, emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
def test_map_range_degenerate_float_alignment():
    # From Min == From Max, clamp off: EEVEE GLSL renders 0.0, not ToMin.
    _run_alignment(_degenerate_float_material(clamp=False, to_min=0.25, to_max=0.75))


@pytest.mark.bpy
def test_map_range_degenerate_float_clamp_alignment():
    # Clamp on with ToMin < 0 < ToMax keeps the degenerate 0. The output is
    # remapped by *0.25 + 1 so a wrong (negative) forward value cannot hide
    # behind the preview's non-negative radiance clamp.
    _run_alignment(_degenerate_float_material(clamp=True, to_min=-4.0, to_max=8.0,
                                              remap=(0.25, 1.0)))


@pytest.mark.bpy
@pytest.mark.parametrize("interp", ["SMOOTHSTEP", "SMOOTHERSTEP"])
def test_map_range_degenerate_smoothstep_clamp_skipped_alignment(interp):
    # Discriminating to-range (0 outside [0.25, 0.75]): Blender links the FLOAT
    # clamp_range only for LINEAR/STEPPED, so with clamp on the smoothstep
    # family renders the raw degenerate 0.0 in EEVEE, not clamp(0) = 0.25.
    _run_alignment(_degenerate_float_material(
        clamp=True, to_min=0.25, to_max=0.75, interpolation_type=interp))


@pytest.mark.bpy
def test_map_range_degenerate_stepped_clamp_alignment():
    # STEPPED does get the clamp_range link: the degenerate 0.0 clamps up to
    # ToMin = 0.25 in EEVEE (same discriminating to-range as above).
    _run_alignment(_degenerate_float_material(
        clamp=True, to_min=0.25, to_max=0.75, interpolation_type="STEPPED"))


def _degenerate_vector_material():
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        fl = nt.nodes.new("ShaderNodeVectorMath")
        fl.operation = "FLOOR"
        nt.links.new(tc.outputs["Generated"], fl.inputs[0])
        add = nt.nodes.new("ShaderNodeVectorMath")
        add.operation = "ADD"
        nt.links.new(fl.outputs["Vector"], add.inputs[0])
        add.inputs[1].default_value = (0.25, 0.25, 0.25)

        mr = nt.nodes.new("ShaderNodeMapRange")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        mr.data_type = "FLOAT_VECTOR"
        mr.interpolation_type = "LINEAR"
        mr.clamp = False

        def _set_by_id(ident, val):
            for s in mr.inputs:
                if s.identifier == ident:
                    s.default_value = val
                    return

        nt.links.new(add.outputs["Vector"], mr.inputs["Vector"])
        _set_by_id("From_Min_FLOAT3", (0.3, 0.0, 0.0))
        _set_by_id("From_Max_FLOAT3", (0.3, 1.0, 1.0))
        _set_by_id("To_Min_FLOAT3", (0.25, 0.25, 0.25))
        _set_by_id("To_Max_FLOAT3", (0.75, 0.75, 0.75))
        nt.links.new(mr.outputs["Vector"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
def test_map_range_degenerate_vector_keeps_to_min_alignment():
    # The vector path's safe_divide keeps ToMin on the degenerate x component
    # even on the varying GLSL path; y/z remap normally.
    _run_alignment(_degenerate_vector_material())
