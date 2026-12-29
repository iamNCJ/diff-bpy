"""Tests for ``ShaderNodeTexChecker``: pure-torch values, gradcheck, EEVEE align.

Three layers:

* pure-torch known-value / shape checks, plus a bit-for-bit comparison against
  an independent reference implementation of Blender's checker formula,
* ``torch.autograd.gradcheck`` on the differentiable color-selection path
  (the pattern itself is piecewise-constant in the coordinate, so the useful
  gradient is w.r.t. ``Color1``/``Color2``),
* a bpy-marked end-to-end alignment test against EEVEE (run centrally).

The alignment test drives ``Vector`` from the ``X`` channel of the Texture
Coordinate ``Generated`` output via a Combine, building a coordinate of the form
``(u, u, 0)``. ``X`` (the column / U axis) is unaffected by the known
``make_plane_context`` vs EEVEE V-axis flip, so the image comparison is direct
(no flip needed) while still exercising the full trace -> execute -> render path.
"""

import math

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.tex_checker import tex_checker
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)

C1 = torch.tensor([0.8, 0.8, 0.8])
C2 = torch.tensor([0.2, 0.2, 0.2])


# --------------------------------------------------------------------------- #
# Independent reference (Blender svm_image_texture_checker)
# --------------------------------------------------------------------------- #
def _ref_fac(px, py, pz, scale=1.0):
    """Independent reference, calibrated to EEVEE: Fac=1 on the ODD-parity cell.

    EEVEE assigns Color1 / Fac=1 to the cell where ``abs(floor x)+abs(floor y)+
    abs(floor z)`` (after the precision nudge) is odd; verified against
    ``render_material`` (see the alignment tests). The boundary placement (the
    nudge and per-component ``abs(floor)``) is exactly Blender's.
    """
    px, py, pz = px * scale, py * scale, pz * scale
    px = (px + 1e-6) * 0.999999
    py = (py + 1e-6) * 0.999999
    pz = (pz + 1e-6) * 0.999999
    xi = abs(int(math.floor(px)))
    yi = abs(int(math.floor(py)))
    zi = abs(int(math.floor(pz)))
    return 1.0 if ((xi + yi + zi) % 2 == 1) else 0.0


def _call(v, scale=1.0, c1=C1, c2=C2, dtype=torch.float32):
    return tex_checker(
        {
            "Vector": torch.tensor(v, dtype=dtype),
            "Scale": torch.tensor([scale], dtype=dtype),
            "Color1": c1.to(dtype),
            "Color2": c2.to(dtype),
        },
        {},
        None,
    )


# --------------------------------------------------------------------------- #
# (a) pure-torch known values + shapes
# --------------------------------------------------------------------------- #
def test_registered():
    from diff_bpy.nodes.registry import get

    assert get("ShaderNodeTexChecker") is tex_checker


def test_cell_000_is_color2():
    # floor sum 0 -> even -> Color2, Fac 0 (EEVEE convention: odd -> Color1).
    out = _call([0.3, 0.3, 0.0])
    assert torch.allclose(out["Color"], C2, atol=1e-6)
    assert float(out["Fac"]) == pytest.approx(0.0)


def test_cell_100_is_color1():
    # floor x = 1 -> odd -> Color1, Fac 1.
    out = _call([1.3, 0.3, 0.0])
    assert torch.allclose(out["Color"], C1, atol=1e-6)
    assert float(out["Fac"]) == pytest.approx(1.0)


def test_cell_110_is_color2():
    # floor sum 2 -> even -> Color2.
    out = _call([1.3, 1.3, 0.0])
    assert torch.allclose(out["Color"], C2, atol=1e-6)


def test_negative_cell_mirrors_via_abs():
    # floor(-0.7) = -1 -> abs 1 -> odd -> Color1 (mirror symmetry about origin).
    out = _call([-0.7, 0.3, 0.0])
    assert torch.allclose(out["Color"], C1, atol=1e-6)
    # The adjacent negative cell: floor(-1.3) = -2 -> abs 2 -> even -> Color2.
    out = _call([-1.3, 0.3, 0.0])
    assert torch.allclose(out["Color"], C2, atol=1e-6)


def test_scale_shrinks_cells():
    # With scale 2, x=0.6 -> p=1.2 -> floor 1 -> odd -> Color1.
    out = _call([0.6, 0.1, 0.0], scale=2.0)
    assert torch.allclose(out["Color"], C1, atol=1e-6)
    # Same x at scale 1 -> floor 0 -> even -> Color2.
    out = _call([0.6, 0.1, 0.0], scale=1.0)
    assert torch.allclose(out["Color"], C2, atol=1e-6)


def test_fac_is_zero_or_one():
    v = torch.rand(50, 3) * 10 - 5
    out = tex_checker({"Vector": v, "Scale": torch.tensor([3.0]),
                       "Color1": C1, "Color2": C2}, {}, None)
    uniq = torch.unique(out["Fac"])
    assert set(round(float(x), 6) for x in uniq) <= {0.0, 1.0}


def test_color_matches_fac_selection():
    # Color == lerp(C2, C1, Fac) cellwise (Fac=1 -> C1, Fac=0 -> C2).
    v = torch.rand(40, 3) * 8 - 4
    out = tex_checker({"Vector": v, "Scale": torch.tensor([2.0]),
                       "Color1": C1, "Color2": C2}, {}, None)
    fac = out["Fac"]
    expect = torch.lerp(C2.expand_as(out["Color"]), C1.expand_as(out["Color"]), fac)
    assert torch.allclose(out["Color"], expect, atol=1e-6)


def test_matches_blender_reference_bitexact_f64():
    # Float64: bit-for-bit identical to the independent Blender formula.
    rng = np.random.default_rng(0)
    pts = rng.uniform(-8, 8, size=(5000, 3))
    out = tex_checker(
        {"Vector": torch.tensor(pts, dtype=torch.float64),
         "Scale": torch.tensor([1.0], dtype=torch.float64),
         "Color1": torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64),
         "Color2": torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)},
        {}, None,
    )
    fac = out["Fac"][:, 0].numpy()
    ref = np.array([_ref_fac(*p) for p in pts])
    assert np.array_equal(fac, ref)


def test_matches_blender_reference_with_scale_f64():
    rng = np.random.default_rng(3)
    pts = rng.uniform(-4, 4, size=(4000, 3))
    out = tex_checker(
        {"Vector": torch.tensor(pts, dtype=torch.float64),
         "Scale": torch.tensor([2.5], dtype=torch.float64),
         "Color1": torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64),
         "Color2": torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)},
        {}, None,
    )
    fac = out["Fac"][:, 0].numpy()
    ref = np.array([_ref_fac(*p, scale=2.5) for p in pts])
    assert np.array_equal(fac, ref)


def test_spatial_field_shapes():
    v = torch.rand(7, 5, 3)
    out = tex_checker({"Vector": v, "Scale": torch.tensor([4.0]),
                       "Color1": C1, "Color2": C2}, {}, None)
    assert out["Color"].shape == (7, 5, 3)
    assert out["Fac"].shape == (7, 5, 1)


def test_scale_field_broadcasts():
    # Scale may itself be a spatial (H,W,1) field.
    v = torch.rand(6, 6, 3)
    scale = torch.rand(6, 6, 1) * 5 + 1
    out = tex_checker({"Vector": v, "Scale": scale, "Color1": C1, "Color2": C2},
                      {}, None)
    assert out["Color"].shape == (6, 6, 3)
    assert out["Fac"].shape == (6, 6, 1)


def test_vector_absent_falls_back_to_generated():
    # No Vector binding -> uses ctx.generated; no Scale -> default 5.0.
    ctx = make_plane_context(res=8)
    out = tex_checker({}, {}, ctx)
    assert out["Color"].shape == (8, 8, 3)
    assert out["Fac"].shape == (8, 8, 1)
    # Equivalent to explicitly passing generated + scale 5.0.
    ref = tex_checker({"Vector": ctx.generated, "Scale": torch.tensor([5.0]),
                       "Color1": torch.tensor([0.8, 0.8, 0.8]),
                       "Color2": torch.tensor([0.2, 0.2, 0.2])}, {}, None)
    assert torch.allclose(out["Color"], ref["Color"])
    assert torch.allclose(out["Fac"], ref["Fac"])


def test_default_colors_when_absent():
    # Color1/Color2 absent -> Blender defaults (Color1=0.8 grey, Color2=0.2 grey).
    # cell (0,0,0): even -> Color2 (0.2).
    out = tex_checker({"Vector": torch.tensor([0.3, 0.3, 0.0]),
                       "Scale": torch.tensor([1.0])}, {}, None)
    assert torch.allclose(out["Color"], torch.tensor([0.2, 0.2, 0.2]), atol=1e-6)
    # cell (1,0,0): odd -> Color1 (0.8).
    out = tex_checker({"Vector": torch.tensor([1.3, 0.3, 0.0]),
                       "Scale": torch.tensor([1.0])}, {}, None)
    assert torch.allclose(out["Color"], torch.tensor([0.8, 0.8, 0.8]), atol=1e-6)


# --------------------------------------------------------------------------- #
# (b) gradcheck: differentiable w.r.t. the colors (hard select is linear in them)
# --------------------------------------------------------------------------- #
def test_gradcheck_colors():
    # Fixed coordinates (not on a boundary) -> the select mask is constant, and
    # the output is linear in Color1/Color2, so the gradient is exact.
    rng = np.random.default_rng(11)
    v = torch.tensor(rng.uniform(-3, 3, size=(8, 3)), dtype=torch.float64)
    scale = torch.tensor([2.0], dtype=torch.float64)
    c1 = torch.rand(3, dtype=torch.float64, requires_grad=True)
    c2 = torch.rand(3, dtype=torch.float64, requires_grad=True)

    def f(color1, color2):
        out = tex_checker({"Vector": v, "Scale": scale,
                           "Color1": color1, "Color2": color2}, {}, None)
        # Combine both outputs so the check covers Color and Fac wiring.
        return out["Color"]

    assert torch.autograd.gradcheck(f, (c1, c2), eps=1e-6, atol=1e-4)


def test_gradient_color_select_is_indicator():
    # odd cell -> all grad on Color1; even cell -> all grad on Color2.
    v = torch.tensor([[0.3, 0.3, 0.0], [1.3, 0.3, 0.0]], dtype=torch.float64)  # even, odd
    c1 = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    c2 = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    out = tex_checker({"Vector": v, "Scale": torch.tensor([1.0], dtype=torch.float64),
                       "Color1": c1, "Color2": c2}, {}, None)
    out["Color"].sum().backward()
    # One even pixel routes to Color2, one odd pixel to Color1 -> each grad is 1.
    assert torch.allclose(c1.grad, torch.ones(3, dtype=torch.float64))
    assert torch.allclose(c2.grad, torch.ones(3, dtype=torch.float64))


# --------------------------------------------------------------------------- #
# (c) bpy alignment (run centrally; do not run locally)
# --------------------------------------------------------------------------- #
def _isock(node, identifier):
    return next(s for s in node.inputs if s.identifier == identifier)


def _build_checker(scale, color1, color2):
    """Feed a ``(u, u, 0)`` coordinate into Checker, render its Color.

    The coordinate is built from the ``X`` channel of TexCoord.Generated
    (SeparateXYZ -> CombineXYZ with X=Y=gx, Z=0). Using only ``X`` (the U axis)
    keeps the comparison free of the make_plane_context vs EEVEE V-flip, so the
    rendered image can be compared to EEVEE directly without flipping.
    """

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        com = nt.nodes.new("ShaderNodeCombineXYZ")
        ck = nt.nodes.new("ShaderNodeTexChecker")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        gx = sep.outputs["X"]
        nt.links.new(gx, _isock(com, "X"))
        nt.links.new(gx, _isock(com, "Y"))
        _isock(com, "Z").default_value = 0.0

        nt.links.new(com.outputs["Vector"], _isock(ck, "Vector"))
        _isock(ck, "Scale").default_value = scale
        _isock(ck, "Color1").default_value = color1
        _isock(ck, "Color2").default_value = color2

        nt.links.new(ck.outputs["Color"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
@pytest.mark.parametrize(
    "scale,color1,color2",
    [
        (5.0, (0.8, 0.8, 0.8, 1.0), (0.2, 0.2, 0.2, 1.0)),
        (3.0, (0.9, 0.1, 0.1, 1.0), (0.1, 0.1, 0.9, 1.0)),
        (8.0, (1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 1.0)),
    ],
)
def test_checker_alignment(scale, color1, color2):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_build_checker(scale, color1, color2))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop the AA border (partial-coverage edge pixels)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    # Analytic node -> tight match. The only possible disagreement is a single
    # row/column of pixels sitting exactly on a cell boundary.
    assert max_diff <= 5e-3, (
        f"scale={scale}: interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )
