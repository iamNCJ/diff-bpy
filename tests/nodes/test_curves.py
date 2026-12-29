"""Tests for the curve nodes (Float/RGB/Vector Curve).

The Float Curve forward reproduces Blender's auto-handle BEZIER evaluation
(``BKE_curvemapping`` in ``colortools.cc``), so it aligns with EEVEE for genuinely
curved control points as well as the identity/linear cases, while staying
differentiable in the control points. RGB/Vector curves use the same evaluator
per channel.
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes.float_curve import eval_float_curve, float_curve
from diff_bpy.nodes.rgb_curve import rgb_curve
from diff_bpy.nodes.vector_curve import vector_curve


def _curve_props(points_per_curve, handle_types=None, dtype=torch.float32):
    """points_per_curve: list of curves; each a list of (x, y) control points.
    handle_types (optional): matching list of per-point handle-type lists."""
    keys = []
    p = {"__curve_n__": len(points_per_curve)}
    for ci, pts in enumerate(points_per_curve):
        ck = []
        for pi, (x, y) in enumerate(pts):
            k = f"curve_{ci}_{pi}"
            p[k] = torch.tensor([float(x), float(y)], dtype=dtype)
            ck.append(k)
        keys.append(ck)
    p["__curve_point_keys__"] = keys
    if handle_types is not None:
        p["__curve_handle_types__"] = handle_types
    return p


# The bug-audit repro curve (findings #36/#37): a zigzag whose first-point
# handle re-aim clips the start tangent vertical.
_AUDIT_PTS = [(0.0, 0.0), (0.3, 0.8), (0.7, 0.2), (1.0, 1.0)]


def test_float_curve_identity():
    p = _curve_props([[(0, 0), (1, 1)]])
    v = torch.tensor([[0.0], [0.3], [0.7], [1.0]])
    out = float_curve({"Value": v, "Factor": torch.ones(1)}, p, None)["Value"]
    assert torch.allclose(out, v, atol=1e-6)


def test_float_curve_factor_blends():
    # A curve that maps everything to 0; Factor=0.5 -> halfway to 0.
    p = _curve_props([[(0, 0), (1, 0)]])
    v = torch.tensor([[0.8]])
    out = float_curve({"Value": v, "Factor": torch.tensor([0.5])}, p, None)["Value"]
    assert torch.allclose(out, torch.tensor([[0.4]]), atol=1e-5)


def test_float_curve_linear_segment_exact():
    # Two-point line from (0,0) to (1,2): exact slope-2 mapping.
    p = _curve_props([[(0, 0), (1, 2)]])
    v = torch.tensor([[0.25], [0.5]])
    out = float_curve({"Value": v, "Factor": torch.ones(1)}, p, None)["Value"]
    assert torch.allclose(out, torch.tensor([[0.5], [1.0]]), atol=1e-5)


def test_rgb_curve_identity():
    p = _curve_props([[(0, 0), (1, 1)]] * 4)
    c = torch.tensor([[0.2, 0.5, 0.8]])
    out = rgb_curve({"Color": c, "Fac": torch.ones(1)}, p, None)["Color"]
    assert torch.allclose(out, c, atol=1e-5)


def test_vector_curve_identity():
    p = _curve_props([[(0, 0), (1, 1)]] * 3)
    v = torch.tensor([[0.1, 0.5, 0.9]])
    out = vector_curve({"Vector": v, "Fac": torch.ones(1)}, p, None)["Vector"]
    assert torch.allclose(out, v, atol=1e-5)


def test_float_curve_horizontal_extend_holds_endpoints():
    # Control points span only [0.25, 0.75]; HORIZONTAL extend holds the endpoint
    # y flat outside that range (Blender curvemap_calc_extend with
    # CUMA_EXTEND_EXTRAPOLATE off returns first[1]/last[1]), unlike EXTRAPOLATED
    # which continues along the endpoint tangent.
    p = _curve_props([[(0.25, 0.2), (0.75, 0.8)]])
    p["extend"] = "HORIZONTAL"
    v = torch.tensor([[-0.5], [0.0], [0.25], [0.5], [0.75], [1.0], [1.5]])
    out = float_curve({"Value": v, "Factor": torch.ones(1)}, p, None)["Value"]
    expected = torch.tensor([[0.2], [0.2], [0.2], [0.5], [0.8], [0.8], [0.8]])
    assert torch.allclose(out, expected, atol=2e-3), out


def test_float_curve_extrapolated_extends_along_tangent():
    # Contrast guard: the DEFAULT extend (EXTRAPOLATED) continues the tangent past
    # the endpoints, so below x=0.25 it drops below the endpoint y (slope 1.2 ->
    # 0.2 - 1.2*0.25 = -0.1), proving the HORIZONTAL branch is a real distinction.
    p = _curve_props([[(0.25, 0.2), (0.75, 0.8)]])  # extend defaults to EXTRAPOLATED
    out = float_curve({"Value": torch.tensor([[0.0]]), "Factor": torch.ones(1)}, p, None)["Value"]
    assert out.item() < 0.0, out


def test_float_curve_filmlike_tone_is_noop():
    # EEVEE's shader curve nodes ignore CurveMapping tone (the filmlike shoulder is
    # applied only in the compositor/color-management table path, oracle-confirmed
    # diff 0.000), so FILMLIKE must produce output bit-identical to STANDARD.
    pts = [[(0.0, 0.0), (0.5, 0.9), (1.0, 1.0)]]
    v = torch.tensor([[0.2], [0.5], [0.8]])
    std = float_curve({"Value": v, "Factor": torch.ones(1)}, _curve_props(pts), None)["Value"]
    p_film = _curve_props(pts)
    p_film["tone"] = "FILMLIKE"
    film = float_curve({"Value": v, "Factor": torch.ones(1)}, p_film, None)["Value"]
    assert torch.equal(std, film)


def test_rgb_curve_horizontal_extend_holds_endpoints():
    # RGB curves route through the same evaluator, so HORIZONTAL holds per channel.
    p = _curve_props([[(0.25, 0.2), (0.75, 0.8)]] * 4)
    p["extend"] = "HORIZONTAL"
    c = torch.tensor([[0.0, 0.5, 1.0]])
    out = rgb_curve({"Color": c, "Fac": torch.ones(1)}, p, None)["Color"]
    # below-range channel (0.0) -> 0.2, in-range (0.5) -> 0.5, above-range (1.0) -> 0.8
    assert torch.allclose(out, torch.tensor([[0.2, 0.5, 0.8]]), atol=2e-3), out


def test_horizontal_extend_curve_points_are_differentiable():
    # The endpoint y is still a live differentiable parameter under HORIZONTAL.
    y1 = torch.tensor([0.8], requires_grad=True)
    p = {"__curve_n__": 1, "__curve_point_keys__": [["c0", "c1"]],
         "extend": "HORIZONTAL",
         "c0": torch.tensor([0.25, 0.2]),
         "c1": torch.cat([torch.tensor([0.75]), y1])}
    # Evaluate in the flat above-range region: output should track the endpoint y.
    out = float_curve({"Value": torch.tensor([[1.0]]), "Factor": torch.ones(1)}, p, None)["Value"]
    out.sum().backward()
    assert y1.grad is not None and torch.isfinite(y1.grad).all() and float(y1.grad.abs()) > 0


def test_curve_points_are_differentiable():
    y1 = torch.tensor([1.0], requires_grad=True)
    p = {"__curve_n__": 1, "__curve_point_keys__": [["c0", "c1"]],
         "c0": torch.tensor([0.0, 0.0]),
         "c1": torch.cat([torch.tensor([1.0]), y1])}
    out = float_curve({"Value": torch.tensor([[0.5]]), "Factor": torch.ones(1)}, p, None)["Value"]
    out.sum().backward()
    assert y1.grad is not None and torch.isfinite(y1.grad).all() and float(y1.grad.abs()) > 0


# ---------------------------------------------------------------------------
# Per-point handle types (finding #36): VECTOR / AUTO_CLAMPED vs bpy 5.1.2
# CurveMapping.evaluate pins, and the table-start boundary (finding #37).
# ---------------------------------------------------------------------------


def _eval_audit(xq, handle_types, pts=_AUDIT_PTS):
    # eval_float_curve directly: the float_curve wrapper coerces to float32
    # (Blender's own precision); float64 here keeps the bpy pins tight.
    p = _curve_props([pts], handle_types=[handle_types], dtype=torch.float64)
    v = torch.tensor([[x] for x in xq], dtype=torch.float64)
    return eval_float_curve(v, p, 0).reshape(-1)


def test_float_curve_vector_handle_known_values():
    # bpy 5.1.2 CurveMapping.evaluate pins: with point 1 set to VECTOR its
    # handles lie on the straight lines to the neighbours, so the first segment
    # degenerates to the chord (0,0)->(0.3,0.8): evaluate(0.1) = 0.8/3.
    out = _eval_audit([0.1, 0.25, 0.5, 0.9], ["AUTO", "VECTOR", "AUTO", "AUTO"])
    ref = torch.tensor([0.2666667, 0.6666667, 0.3060226, 0.3362100], dtype=torch.float64)
    assert torch.allclose(out, ref, atol=5e-6), out


def test_float_curve_auto_clamped_known_values():
    # bpy 5.1.2 pins: point 1 (0.3, 0.8) is a local y-maximum, so AUTO_CLAMPED
    # (HD_AUTO_ANIM) makes its handles horizontal.
    out = _eval_audit([0.1, 0.25, 0.5], ["AUTO", "AUTO_CLAMPED", "AUTO", "AUTO"])
    ref = torch.tensor([0.6790367, 0.7947206, 0.4913750], dtype=torch.float64)
    assert torch.allclose(out, ref, atol=5e-6), out


def test_float_curve_auto_clamped_monotonic_neighbor_clamp():
    # Monotonic AUTO_CLAMPED point: not an extremum, so the handle y is clamped
    # to the neighbouring knot's y (the AUTO handle here would dip to y=-0.088
    # below prev y=0). bpy 5.1.2 pins.
    out = _eval_audit([0.25, 0.55], ["AUTO", "AUTO_CLAMPED", "AUTO"],
                      pts=[(0.0, 0.0), (0.5, 0.05), (0.6, 1.0)])
    ref = torch.tensor([0.0047951, 0.1797622], dtype=torch.float64)
    assert torch.allclose(out, ref, atol=5e-6), out


def test_float_curve_all_auto_stays_exact():
    # Regression pin: with all-AUTO handles the evaluator matched bpy to 5
    # decimals before the handle-type change and must keep doing so.
    out = _eval_audit([0.1, 0.25], ["AUTO"] * 4)
    ref = torch.tensor([0.6637900, 0.7893259], dtype=torch.float64)
    assert torch.allclose(out, ref, atol=5e-6), out
    # Omitting the handle-type prop entirely (older IRs) means all-AUTO.
    p = _curve_props([_AUDIT_PTS], dtype=torch.float64)
    v = torch.tensor([[0.1], [0.25]], dtype=torch.float64)
    out2 = eval_float_curve(v, p, 0).reshape(-1)
    assert torch.allclose(out2, ref, atol=5e-6), out2


def test_float_curve_unknown_handle_type_raises():
    p = _curve_props([_AUDIT_PTS], handle_types=[["AUTO", "FREE", "AUTO", "AUTO"]])
    with pytest.raises(NotImplementedError):
        float_curve({"Value": torch.tensor([[0.5]]), "Factor": torch.ones(1)}, p, None)


def test_float_curve_table_start_boundary_not_poisoned():
    # Finding #37: the endpoint handle re-aim clips this curve's start tangent
    # vertical (ext_in = (0, -1)); Blender's table walk still interpolates AT
    # cur_x == first_x, so table entry 0 is exactly first_y. The old inclusive
    # mask wrote first_y + ext_in[1]*1e4 = -10000 into it (evaluate(0.0) gave
    # -10000.0, evaluate(0.001) gave -7439.9). bpy 5.1.2 pins: 0.0 / 0.0592277.
    out = _eval_audit([0.0, 0.001], ["AUTO"] * 4)
    ref = torch.tensor([0.0, 0.0592277], dtype=torch.float64)
    assert torch.isfinite(out).all(), out
    assert torch.allclose(out, ref, atol=5e-6), out


def test_float_curve_table_start_gradient_flows_to_first_point():
    # At x == first knot x the output equals the first point's y, so its
    # gradient must be ~1 there (the pre-fix degenerate 1e4 path broke this).
    y0 = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    p = {"__curve_n__": 1, "__curve_point_keys__": [["c0", "c1", "c2", "c3"]],
         "c0": torch.cat([torch.zeros(1, dtype=torch.float64), y0]),
         "c1": torch.tensor([0.3, 0.8], dtype=torch.float64),
         "c2": torch.tensor([0.7, 0.2], dtype=torch.float64),
         "c3": torch.tensor([1.0, 1.0], dtype=torch.float64)}
    out = eval_float_curve(torch.zeros(1, 1, dtype=torch.float64), p, 0)
    out.sum().backward()
    assert torch.isfinite(y0.grad).all()
    assert abs(float(y0.grad) - 1.0) < 1e-4, y0.grad


def _gradcheck_ys(handle_types, pts=_AUDIT_PTS, xq=(0.1, 0.4, 0.85)):
    """gradcheck the curve output w.r.t. the control-point y coordinates."""
    ys = torch.tensor([y for _, y in pts], dtype=torch.float64, requires_grad=True)
    xs = [x for x, _ in pts]
    v = torch.tensor([[x] for x in xq], dtype=torch.float64)

    def f(ys_):
        p = {"__curve_n__": 1,
             "__curve_point_keys__": [[f"c{i}" for i in range(len(pts))]],
             "__curve_handle_types__": [list(handle_types)]}
        for i, x in enumerate(xs):
            p[f"c{i}"] = torch.stack([torch.tensor(x, dtype=torch.float64), ys_[i]])
        return eval_float_curve(v, p, 0)

    assert torch.autograd.gradcheck(f, (ys,), eps=1e-6, atol=1e-4)


def test_float_curve_vector_handle_gradcheck():
    _gradcheck_ys(["AUTO", "VECTOR", "AUTO", "AUTO"])


def test_float_curve_auto_clamped_gradcheck():
    # Point 1 takes the horizontal-extremum branch (ydiffs -0.8/-0.6, far from
    # the branch boundary so gradcheck's eps cannot flip it).
    _gradcheck_ys(["AUTO", "AUTO_CLAMPED", "AUTO", "AUTO"])


def test_float_curve_auto_clamped_monotonic_gradcheck():
    # Exercises the neighbour-y clamp branch (torch.maximum path is active:
    # the AUTO handle y -0.088 is clamped to prev y 0.0).
    _gradcheck_ys(["AUTO", "AUTO_CLAMPED", "AUTO"],
                  pts=[(0.0, 0.0), (0.5, 0.05), (0.6, 1.0)], xq=(0.2, 0.55))


@pytest.mark.bpy
def test_float_curve_identity_alignment():
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        fc = nt.nodes.new("ShaderNodeFloatCurve")
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], fc.inputs["Value"])
        nt.links.new(fc.outputs["Value"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=32)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=32))
    m = 2
    assert float(np.abs(ours[m:-m, m:-m] - ref[m:-m, m:-m]).max()) < 5e-3


@pytest.mark.bpy
def test_float_curve_auto_handle_alignment():
    """A genuinely curved (AUTO-handle) curve: the forward reproduces Blender's
    auto-handle bezier table (calchandle_curvemap -> correct_bezpart ->
    forward-diff bezier -> uniform-x resample), so it aligns with EEVEE."""
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        fc = nt.nodes.new("ShaderNodeFloatCurve")
        fc.mapping.curves[0].points.new(0.5, 0.8)
        fc.mapping.update()
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], fc.inputs["Value"])
        nt.links.new(fc.outputs["Value"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=32)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=32))
    m = 2
    # Measured max diff ~2.4e-4 with the bezier table reproduction (was ~0.131
    # with the old piecewise-linear approximation). Bound has comfortable margin.
    assert float(np.abs(ours[m:-m, m:-m] - ref[m:-m, m:-m]).max()) < 1e-3


@pytest.mark.bpy
def test_rgb_curve_auto_handle_alignment():
    """RGB Curves use the same auto-handle bezier mapping as Float Curve."""
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        combine = nt.nodes.new("ShaderNodeCombineColor")
        rgb = nt.nodes.new("ShaderNodeRGBCurve")
        rgb.mapping.curves[3].points.new(0.5, 0.8)
        rgb.mapping.update()
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], combine.inputs["Red"])
        nt.links.new(sep.outputs["X"], combine.inputs["Green"])
        nt.links.new(sep.outputs["X"], combine.inputs["Blue"])
        nt.links.new(combine.outputs["Color"], rgb.inputs["Color"])
        nt.links.new(rgb.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=32)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=32))
    m = 2
    assert float(np.abs(ours[m:-m, m:-m] - ref[m:-m, m:-m]).max()) < 2e-3


@pytest.mark.bpy
def test_float_curve_horizontal_extend_alignment():
    """HORIZONTAL extend holds the endpoint y flat outside the control-point x
    range; with points spanning only [0.25, 0.75] the Generated ramp sweeps into
    both flat tails, so this exercises the new branch against EEVEE."""
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        fc = nt.nodes.new("ShaderNodeFloatCurve")
        fc.mapping.extend = "HORIZONTAL"
        cv = fc.mapping.curves[0]
        cv.points[0].location = (0.25, 0.2)
        cv.points[1].location = (0.75, 0.8)
        fc.mapping.update()
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], fc.inputs["Value"])
        nt.links.new(fc.outputs["Value"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=32)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=32))
    m = 2
    assert float(np.abs(ours[m:-m, m:-m] - ref[m:-m, m:-m]).max()) < 2e-3


@pytest.mark.bpy
def test_rgb_curve_horizontal_extend_alignment():
    """RGB curves route through the same evaluator, so HORIZONTAL holds per
    channel; combined-curve points at [0.25, 0.75] sweep into both flat tails."""
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        combine = nt.nodes.new("ShaderNodeCombineColor")
        rgb = nt.nodes.new("ShaderNodeRGBCurve")
        rgb.mapping.extend = "HORIZONTAL"
        cv = rgb.mapping.curves[3]
        cv.points[0].location = (0.25, 0.2)
        cv.points[1].location = (0.75, 0.8)
        rgb.mapping.update()
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], combine.inputs["Red"])
        nt.links.new(sep.outputs["X"], combine.inputs["Green"])
        nt.links.new(sep.outputs["X"], combine.inputs["Blue"])
        nt.links.new(combine.outputs["Color"], rgb.inputs["Color"])
        nt.links.new(rgb.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=32)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=32))
    m = 2
    assert float(np.abs(ours[m:-m, m:-m] - ref[m:-m, m:-m]).max()) < 2e-3


def _run_alignment(build):
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=32)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=32))
    m = 2
    return ours[m:-m, m:-m], ref[m:-m, m:-m]


def _build_audit_float_curve(nt, handle1=None, scale=None):
    """TexCoord X (optionally scaled) -> Float Curve with the audit zigzag."""
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    fc = nt.nodes.new("ShaderNodeFloatCurve")
    cv = fc.mapping.curves[0]
    cv.points.new(0.3, 0.8)
    cv.points.new(0.7, 0.2)
    for p, (x, y) in zip(cv.points, _AUDIT_PTS):
        p.location = (x, y)
    if handle1 is not None:
        cv.points[1].handle_type = handle1
    fc.mapping.update()
    em = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    src = sep.outputs["X"]
    if scale is not None:
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = scale
        nt.links.new(src, mul.inputs[0])
        src = mul.outputs["Value"]
    nt.links.new(src, fc.inputs["Value"])
    nt.links.new(fc.outputs["Value"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])


@pytest.mark.bpy
def test_float_curve_vector_handle_alignment():
    """Finding #36: a VECTOR handle on the audit zigzag's second point. The
    tracer records per-point handle types and the forward reproduces
    calchandle_curvemap's HD_VECT branch. Measured max diff 2.4e-4 (mean-abs
    6.1e-5) vs the EEVEE oracle; before the fix (all handles treated as AUTO)
    the mean-abs error was 0.119."""
    o, r = _run_alignment(lambda nt: _build_audit_float_curve(nt, handle1="VECTOR"))
    assert float(np.abs(o - r).max()) < 1e-3


@pytest.mark.bpy
def test_float_curve_auto_clamped_alignment():
    """Finding #36: AUTO_CLAMPED (HD_AUTO_ANIM) handle at a local extremum.
    Measured max diff 2.4e-4 (mean-abs 8.7e-5) vs EEVEE; before the fix the
    mean-abs error was 5.1e-3."""
    o, r = _run_alignment(lambda nt: _build_audit_float_curve(nt, handle1="AUTO_CLAMPED"))
    assert float(np.abs(o - r).max()) < 1e-3


@pytest.mark.bpy
def test_float_curve_first_table_cell_alignment():
    """Finding #37: input scaled into the first table cell [0, 1/256). The
    audit curve's clipped-vertical start tangent used to poison table entry 0
    with -10000 (forward rendered mean-abs 0.089 vs EEVEE); fixed forward
    measures mean-abs 2.3e-4 / max 4.7e-4."""
    o, r = _run_alignment(lambda nt: _build_audit_float_curve(nt, scale=0.003))
    assert float(np.abs(o - r).max()) < 2e-3


@pytest.mark.bpy
def test_rgb_curve_vector_handle_alignment():
    """RGB Curves thread the same handle-type props through the shared bezier
    evaluator (combined curve here), so a VECTOR point must align too."""
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        combine = nt.nodes.new("ShaderNodeCombineColor")
        rgb = nt.nodes.new("ShaderNodeRGBCurve")
        cv = rgb.mapping.curves[3]
        cv.points.new(0.3, 0.8)
        cv.points.new(0.7, 0.2)
        for p, (x, y) in zip(cv.points, _AUDIT_PTS):
            p.location = (x, y)
        cv.points[1].handle_type = "VECTOR"
        rgb.mapping.update()
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], combine.inputs["Red"])
        nt.links.new(sep.outputs["X"], combine.inputs["Green"])
        nt.links.new(sep.outputs["X"], combine.inputs["Blue"])
        nt.links.new(combine.outputs["Color"], rgb.inputs["Color"])
        nt.links.new(rgb.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    o, r = _run_alignment(build)
    assert float(np.abs(o - r).max()) < 1e-3


@pytest.mark.bpy
def test_float_curve_filmlike_tone_matches_eevee():
    """tone=FILMLIKE is a no-op for the shader curve nodes (the filmlike shoulder
    is compositor-only): EEVEE renders it identically to STANDARD, so the forward
    (which treats it as STANDARD) still aligns with the oracle on a curved map."""
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        fc = nt.nodes.new("ShaderNodeFloatCurve")
        fc.mapping.tone = "FILMLIKE"
        fc.mapping.curves[0].points.new(0.5, 0.85)  # genuinely non-identity
        fc.mapping.update()
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], fc.inputs["Value"])
        nt.links.new(fc.outputs["Value"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=32)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=32))
    m = 2
    assert float(np.abs(ours[m:-m, m:-m] - ref[m:-m, m:-m]).max()) < 2e-3
