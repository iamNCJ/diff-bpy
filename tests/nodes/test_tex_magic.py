"""Tests for ShaderNodeTexMagic: pure-torch values, gradcheck, EEVEE alignment.

The Magic texture is an analytic sin/cos cascade, so the EEVEE alignment is
expected to be tight (asserted ``atol <= 5e-3``; in practice the only error is
EEVEE's half-float framebuffer quantization, ~5e-4).

Two EEVEE-semantics points are pinned here:

* the ``mod(co * scale, 2*pi)`` wrap EEVEE applies before the trig cascade
  (keeps extreme coordinates finite; a no-op up to float rounding elsewhere
  because the trig multiplier 5 is an integer), and
* a *linked* all-zero Vector is a real coordinate: the texture evaluates at
  the origin and yields a uniform color (only an *absent* Vector input falls
  back to the Generated coordinate).
"""

import math

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.tex_magic import magic_color, tex_magic
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


# --------------------------------------------------------------------------- #
# Independent numpy reference (transcribed from Blender's `magic` cascade).
# --------------------------------------------------------------------------- #
def _ref_magic(co, scale, distortion, depth, wrap=True):
    co = np.asarray(co, dtype=np.float64)
    p = co * scale
    if wrap:
        # EEVEE: p = mod(co * scale, 2.0 * M_PI) -- GLSL floor-mod.
        p = np.mod(p, 2.0 * np.pi)
    px, py, pz = p[..., 0], p[..., 1], p[..., 2]
    x = np.sin((px + py + pz) * 5.0)
    y = np.cos((-px + py - pz) * 5.0)
    z = -np.cos((-px - py + pz) * 5.0)
    d = float(distortion)
    if depth > 0:
        x *= d
        y *= d
        z *= d
        y = -np.cos(x - y + z) * d
        if depth > 1:
            x = np.cos(x - y - z) * d
            if depth > 2:
                z = np.sin(-x - y - z) * d
                if depth > 3:
                    x = -np.cos(-x + y - z) * d
                    if depth > 4:
                        y = -np.sin(-x + y + z) * d
                        if depth > 5:
                            y = -np.cos(-x + y + z) * d
                            if depth > 6:
                                x = np.cos(x + y + z) * d
                                if depth > 7:
                                    z = np.sin(x + y - z) * d
                                    if depth > 8:
                                        x = -np.cos(-x - y + z) * d
                                        if depth > 9:
                                            y = -np.sin(x - y + z) * d
    if d != 0.0:
        dd = d * 2.0
        x /= dd
        y /= dd
        z /= dd
    return np.stack([0.5 - x, 0.5 - y, 0.5 - z], axis=-1)


def _co_grid(n):
    """Generated-style coordinate grid (u, v, 0.5), matching the plane context."""
    c = (np.arange(n) + 0.5) / n
    v, u = np.meshgrid(c, c, indexing="ij")
    z = np.full_like(u, 0.5)
    return np.stack([u, v, z], axis=-1)


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape checks
# --------------------------------------------------------------------------- #
def test_distortion_zero_is_flat_gray():
    # distortion == 0 zeroes x/y/z (the depth>0 block multiplies by 0 and the
    # final divide is skipped) -> Color is flat 0.5, Fac == 0.5.
    co = torch.tensor([0.123, -0.456, 0.789])
    out = tex_magic(
        {"Vector": co, "Scale": torch.tensor([5.0]), "Distortion": torch.tensor([0.0])},
        {"turbulence_depth": 2},
        None,
    )
    assert torch.allclose(out["Color"], torch.full((3,), 0.5), atol=1e-6)
    assert torch.allclose(out["Fac"], torch.tensor([0.5]), atol=1e-6)


def test_fac_is_mean_of_color():
    co = torch.tensor([0.3, 0.7, 0.1])
    out = tex_magic(
        {"Vector": co, "Scale": torch.tensor([4.0]), "Distortion": torch.tensor([1.3])},
        {"turbulence_depth": 5},
        None,
    )
    assert torch.allclose(out["Fac"], out["Color"].mean(dim=-1, keepdim=True), atol=1e-7)


@pytest.mark.parametrize("depth", [0, 1, 2, 3, 5, 7, 10])
@pytest.mark.parametrize("scale,distortion", [(5.0, 1.0), (2.0, 1.5), (3.3, 0.7)])
def test_matches_numpy_reference(depth, scale, distortion):
    co_np = _co_grid(12)
    ref = _ref_magic(co_np, scale, distortion, depth)
    co = torch.tensor(co_np, dtype=torch.float64)
    got = magic_color(
        co, torch.tensor([scale], dtype=torch.float64),
        torch.tensor([distortion], dtype=torch.float64), depth,
    ).numpy()
    assert np.allclose(got, ref, atol=1e-12), (depth, scale, distortion,
                                               float(np.abs(got - ref).max()))


def test_depth_increases_iterations_change_output():
    # Higher turbulence_depth runs more feedback steps -> generally different.
    co = torch.tensor([0.4, 0.2, 0.6])
    d0 = tex_magic({"Vector": co, "Scale": torch.tensor([5.0]),
                    "Distortion": torch.tensor([1.0])}, {"turbulence_depth": 0}, None)["Color"]
    d5 = tex_magic({"Vector": co, "Scale": torch.tensor([5.0]),
                    "Distortion": torch.tensor([1.0])}, {"turbulence_depth": 5}, None)["Color"]
    assert not torch.allclose(d0, d5)


def test_field_shapes():
    field = torch.rand(6, 8, 3)
    out = tex_magic(
        {"Vector": field, "Scale": torch.tensor([3.0]), "Distortion": torch.tensor([1.1])},
        {"turbulence_depth": 5},
        None,
    )
    assert out["Color"].shape == (6, 8, 3)
    assert out["Fac"].shape == (6, 8, 1)


def test_per_pixel_scale_and_distortion_fields():
    # Scale / Distortion may themselves be (...,1) fields and must broadcast.
    field = torch.rand(4, 5, 3)
    scale = torch.rand(4, 5, 1) * 3 + 1
    dist = torch.rand(4, 5, 1) + 0.5
    out = tex_magic(
        {"Vector": field, "Scale": scale, "Distortion": dist},
        {"turbulence_depth": 4},
        None,
    )
    assert out["Color"].shape == (4, 5, 3)
    assert out["Fac"].shape == (4, 5, 1)


def test_default_scale_distortion_when_missing():
    # Missing Scale/Distortion fall back to Blender defaults (5.0 / 1.0).
    co = torch.tensor([0.2, 0.5, 0.5])
    out = tex_magic({"Vector": co}, {"turbulence_depth": 2}, None)
    ref = magic_color(co, torch.tensor([5.0]), torch.tensor([1.0]), 2)
    assert torch.allclose(out["Color"], ref, atol=1e-6)


def test_unconnected_vector_falls_back_to_generated():
    # No Vector binding at all -> use ctx.generated.
    ctx = make_plane_context(res=8)
    out = tex_magic(
        {"Scale": torch.tensor([5.0]), "Distortion": torch.tensor([1.0])},
        {"turbulence_depth": 2},
        ctx,
    )
    ref = magic_color(ctx.generated, torch.tensor([5.0]), torch.tensor([1.0]), 2)
    assert out["Color"].shape == (8, 8, 3)
    assert torch.allclose(out["Color"], ref, atol=1e-6)


def test_linked_zero_vector_evaluates_at_origin():
    # A *linked* (3,) all-zero Vector is a legitimate coordinate: the texture
    # evaluates at the origin and yields a uniform color, exactly as EEVEE
    # does (live 5.1.2 oracle render of CombineXYZ(0,0,0) -> Magic.Vector:
    # (0.08282471, 0.29174805, 1.0), i.e. this value to half-float
    # framebuffer precision). It must NOT be treated as "unconnected".
    ctx = make_plane_context(res=8)
    out = tex_magic(
        {"Vector": torch.zeros(3), "Scale": torch.tensor([5.0]),
         "Distortion": torch.tensor([1.0])},
        {"turbulence_depth": 2},
        ctx,
    )
    # Closed form at the origin, depth=2, distortion=1:
    #   x=sin0=0, y=cos0=1, z=-cos0=-1
    #   y=-cos(0-1-1) -> 0.41614684, x=cos(0-0.41614684+1)=0.83434482
    #   /2 -> Color = (0.5-0.41717241, 0.5-0.20807342, 0.5+0.5)
    expected = torch.tensor([0.08282759, 0.29192658, 1.0])
    assert out["Color"].shape == (3,)
    assert torch.allclose(out["Color"], expected, atol=1e-6)
    ref = magic_color(torch.zeros(3), torch.tensor([5.0]), torch.tensor([1.0]), 2)
    assert torch.allclose(out["Color"], ref, atol=0.0)


def test_explicit_zero_field_is_a_real_coordinate():
    # A spatial (H,W,3) all-zero field is a real coordinate too: uniform
    # origin color everywhere, never the Generated-coordinate fallback.
    ctx = make_plane_context(res=4)
    zeros_field = torch.zeros(4, 4, 3)
    out = tex_magic(
        {"Vector": zeros_field, "Scale": torch.tensor([5.0]),
         "Distortion": torch.tensor([1.0])},
        {"turbulence_depth": 2},
        ctx,
    )
    ref = magic_color(zeros_field, torch.tensor([5.0]), torch.tensor([1.0]), 2)
    assert torch.allclose(out["Color"], ref, atol=1e-6)
    gen = magic_color(ctx.generated, torch.tensor([5.0]), torch.tensor([1.0]), 2)
    assert not torch.allclose(out["Color"], gen)


# --------------------------------------------------------------------------- #
# (a') the EEVEE coordinate wrap: p = mod(co * scale, 2*pi)
# --------------------------------------------------------------------------- #
def test_wrap_is_bitwise_noop_for_small_coordinates():
    # For 0 <= co*scale < 2*pi the floor-mod is exactly the identity (exact
    # fmod of x < y is x), so the wrap does not perturb the common case at
    # all: the wrapped p is bitwise equal to the unwrapped co*scale ...
    co = torch.rand(16, 3)  # co*5 in [0, 5] < 2*pi
    p = co * torch.tensor([5.0])
    assert torch.equal(torch.remainder(p, 2.0 * math.pi), p)
    # ... hence the forward equals the unwrapped closed form to float32
    # precision.
    wrapped = magic_color(co, torch.tensor([5.0]), torch.tensor([1.0]), 2)
    ref = torch.tensor(
        _ref_magic(co.numpy().astype(np.float64), 5.0, 1.0, 2, wrap=False),
        dtype=torch.float64,
    )
    assert torch.allclose(wrapped.to(torch.float64), ref, atol=1e-6)


def test_wrap_is_noop_in_exact_arithmetic():
    # The trig multiplier 5 is an integer, so removing whole 2*pi periods
    # never changes the output in exact arithmetic: the wrapped forward must
    # match the *unwrapped* closed form for moderate coordinates (float64),
    # including negative components and |co*scale| > 2*pi.
    co = (torch.rand(64, 3, dtype=torch.float64) - 0.5) * 40.0
    got = magic_color(
        co, torch.tensor([3.7], dtype=torch.float64),
        torch.tensor([1.2], dtype=torch.float64), 5,
    ).numpy()
    ref = _ref_magic(co.numpy(), 3.7, 1.2, 5, wrap=False)
    assert np.allclose(got, ref, atol=1e-11), float(np.abs(got - ref).max())


@pytest.mark.parametrize("scale", [1.3, 2.7])
def test_matches_numpy_reference_large_and_negative_coords(scale):
    # Coordinates well beyond [0, 2*pi) and negative: torch floor-mod must
    # agree with the numpy floor-mod reference (float64).
    co_np = (_co_grid(10) - 0.5) * 2.0e4  # spans roughly [-1e4, 1e4]
    ref = _ref_magic(co_np, scale, 1.0, 2)
    co = torch.tensor(co_np, dtype=torch.float64)
    got = magic_color(
        co, torch.tensor([scale], dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64), 2,
    ).numpy()
    assert np.allclose(got, ref, atol=1e-11), float(np.abs(got - ref).max())


def test_extreme_coordinates_stay_finite():
    # Without the wrap, (px+py+pz)*5 overflows float32 to Inf and sin(Inf)
    # is NaN. EEVEE's wrap keeps this finite; so must we (finding #27).
    co = torch.full((4, 4, 3), 2.0e38, dtype=torch.float32)
    out = tex_magic(
        {"Vector": co, "Scale": torch.tensor([1.0]),
         "Distortion": torch.tensor([1.0])},
        {"turbulence_depth": 2},
        None,
    )
    assert torch.isfinite(out["Color"]).all()
    assert torch.isfinite(out["Fac"]).all()


# --------------------------------------------------------------------------- #
# (b) gradcheck on the differentiable output (float64, CPU)
# --------------------------------------------------------------------------- #
def test_gradcheck_color_wrt_coord_scale_distortion():
    co = torch.rand(5, 3, dtype=torch.float64, requires_grad=True)
    scale = (torch.rand(5, 1, dtype=torch.float64) + 0.5).requires_grad_(True)
    dist = (torch.rand(5, 1, dtype=torch.float64) + 0.5).requires_grad_(True)

    def f(c, s, d):
        return magic_color(c, s, d, depth=5)

    assert torch.autograd.gradcheck(f, (co, scale, dist), eps=1e-6, atol=1e-4)


def test_gradcheck_full_depth():
    # depth = turbulence_depth max (10): every feedback step participates.
    co = torch.rand(4, 3, dtype=torch.float64, requires_grad=True)
    scale = (torch.rand(4, 1, dtype=torch.float64) + 0.5).requires_grad_(True)
    dist = (torch.rand(4, 1, dtype=torch.float64) + 0.5).requires_grad_(True)

    def f(c, s, d):
        return magic_color(c, s, d, depth=10)

    assert torch.autograd.gradcheck(f, (co, scale, dist), eps=1e-6, atol=1e-4)


def test_gradcheck_beyond_wrap_boundary():
    # Coordinates with |co*scale| > 2*pi exercise the mod's non-identity
    # region. sin(5 * mod(x, 2*pi)) is mathematically smooth in x (the mod
    # removes whole periods), and remainder's a.e. unit derivative keeps the
    # autograd graph connected, so gradcheck must pass here too.
    co = (torch.rand(4, 3, dtype=torch.float64) * 3.0 + 8.0).requires_grad_(True)
    scale = (torch.rand(4, 1, dtype=torch.float64) + 0.75).requires_grad_(True)
    dist = (torch.rand(4, 1, dtype=torch.float64) + 0.5).requires_grad_(True)

    def f(c, s, d):
        return magic_color(c, s, d, depth=5)

    assert torch.autograd.gradcheck(f, (co, scale, dist), eps=1e-6, atol=1e-4)


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy). Not run in the fast suite; the central run handles
# bpy-marked tests. Analytic node -> tight tolerance.
# --------------------------------------------------------------------------- #
def _magic_material(scale, distortion, depth):
    """TexCoord.Generated -> TexMagic.Vector; TexMagic.Color -> Emission -> Output."""

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mg = nt.nodes.new("ShaderNodeTexMagic")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        mg.turbulence_depth = depth
        mg.inputs["Scale"].default_value = scale
        mg.inputs["Distortion"].default_value = distortion

        nt.links.new(tc.outputs["Generated"], mg.inputs["Vector"])
        nt.links.new(mg.outputs["Color"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
@pytest.mark.parametrize(
    "scale,distortion,depth",
    [
        (5.0, 1.0, 2),
        (2.0, 1.0, 2),
        (3.0, 1.5, 5),
        (5.0, 1.0, 0),
    ],
)
def test_magic_alignment(scale, distortion, depth):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_magic_material(scale, distortion, depth))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border (plane fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, (
        f"scale={scale} dist={distortion} depth={depth}: interior max diff "
        f"{max_diff}; ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )


def _magic_const_material(co, scale):
    """CombineXYZ(co) -> TexMagic.Vector; TexMagic.Color -> Emission -> Output.

    A *linked*, spatially-constant coordinate: EEVEE evaluates the texture at
    ``co`` and outputs one uniform color across the plane.
    """

    def build(nt):
        cx = nt.nodes.new("ShaderNodeCombineXYZ")
        cx.inputs["X"].default_value = co[0]
        cx.inputs["Y"].default_value = co[1]
        cx.inputs["Z"].default_value = co[2]
        mg = nt.nodes.new("ShaderNodeTexMagic")
        mg.inputs["Scale"].default_value = scale
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(cx.outputs["Vector"], mg.inputs["Vector"])
        nt.links.new(mg.outputs["Color"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


def _run_alignment(mat):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    ref = render_material(mat, CFG)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2
    return ours[m:-m, m:-m], ref[m:-m, m:-m]


@pytest.mark.bpy
def test_magic_linked_zero_vector_alignment():
    # Finding #25: a linked all-zero Vector (CombineXYZ defaults) is a real
    # coordinate. EEVEE evaluates Magic at the origin -> one uniform color
    # ((0.0828, 0.2917, 1.0) at defaults); it must NOT be treated as an
    # unconnected socket (which would render the Generated-coordinate
    # pattern; before the fix the interior max diff here was 0.9999).
    from diff_bpy.oracle import make_material

    mat = make_material(_magic_const_material((0.0, 0.0, 0.0), 5.0))
    o, r = _run_alignment(mat)
    assert float(r.std(axis=(0, 1)).max()) <= 1e-4  # EEVEE really is uniform
    assert float(o.std(axis=(0, 1)).max()) <= 1e-4  # and so are we
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, f"interior max diff {max_diff}"


@pytest.mark.bpy
@pytest.mark.parametrize(
    "co,scale",
    [
        ((10.0, 0.0, 0.0), 1.3),          # |co*scale| just past 2*pi
        ((1000.0, 500.0, -250.0), 1.3),   # moderately large, negative comp.
        ((10000.0, -7777.0, 3333.0), 1.3),  # reachable extreme (~1e4)
    ],
)
def test_magic_large_coordinate_alignment(co, scale):
    # Finding #27: EEVEE wraps co*scale to [0, 2*pi) before the trig cascade.
    # At these (linked, constant) coordinates the wrapped forward tracks the
    # EEVEE render to framebuffer precision (measured 2.4e-4..6.2e-4 interior
    # max, ~ the half-float ulp of the values involved).
    from diff_bpy.oracle import make_material

    mat = make_material(_magic_const_material(co, scale))
    o, r = _run_alignment(mat)
    assert np.isfinite(o).all()
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, f"co={co} scale={scale}: interior max diff {max_diff}"


@pytest.mark.bpy
def test_magic_extreme_coordinate_stays_finite_like_eevee():
    # Finding #27, NaN regime: at co ~ 2e38 the unwrapped cascade overflows
    # (px+py+pz)*5 to Inf and returns NaN, while EEVEE's wrap keeps the
    # render finite. Only finiteness is comparable here: at this magnitude
    # EEVEE's float32 `mod` retains no significant digits (ulp(2e38) >> 2*pi),
    # so its finite value is itself precision noise (cf. svm/magic.h comment).
    from diff_bpy.oracle import make_material

    mat = make_material(_magic_const_material((2.0e38, 2.0e38, 2.0e38), 1.0))
    o, r = _run_alignment(mat)
    assert np.isfinite(r).all()  # EEVEE stays finite
    assert np.isfinite(o).all()  # so must we (was NaN before the wrap)
