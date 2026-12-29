"""Tests for ShaderNodeNormalMap: pure-torch values, gradcheck, EEVEE alignment.

The Blender 5.0 EEVEE forward for this node is::

    n      = 2*Color - 1
    mapped = M @ n                              # identity on the canonical plane
    out    = normalize( N_geom + (mapped - N_geom) * Strength )

which was confirmed empirically (a few known colors/strengths reproduce the
EEVEE-emitted normal to ~1e-3). The reference helper below encodes exactly that.

The Blender 5.1 ``convention`` (OPENGL/DIRECTX) and ``base`` (ORIGINAL/DISPLACED)
props are exercised too: DIRECTX negates the decoded normal's Y (verified against
EEVEE), and ORIGINAL == DISPLACED on the flat plane (no displacement).
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.normal_map import normal_map
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


# --------------------------------------------------------------------------- #
# numpy reference (independent of the implementation)
# --------------------------------------------------------------------------- #
def _normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else np.zeros(3)


def _directx_flip_y(decoded):
    """DirectX convention: negate the Y of an already-decoded tangent-space normal."""
    out = np.asarray(decoded, float).copy()
    out[1] = -out[1]
    return out


def _ref_tangent(color, strength, geom=(0.0, 0.0, 1.0), T=(1.0, 0.0, 0.0),
                 B=(0.0, 1.0, 0.0), convention="OPENGL"):
    """Reference for the TANGENT path (``node_normal_map``).

    texnormal = 2*color-1; (DirectX flips texnormal.y first); texnormal.xy *= strength;
    texnormal.z = mix(1, z, saturate(strength));
    out = normalize(tx*T + ty*B + tz*N).
    """
    tn = 2.0 * np.asarray(color, float) - 1.0
    if convention == "DIRECTX":
        tn = _directx_flip_y(tn)
    s_sat = float(np.clip(strength, 0.0, 1.0))
    tx, ty = tn[0] * strength, tn[1] * strength
    tz = 1.0 + (tn[2] - 1.0) * s_sat
    T, B, N = np.asarray(T, float), np.asarray(B, float), np.asarray(geom, float)
    return _normalize(tx * T + ty * B + tz * N)


def _ref_mix(color, strength, geom=(0.0, 0.0, 1.0), blender=False, convention="OPENGL"):
    """Reference for the OBJECT/WORLD path (``node_normal_map_mix``).

    newnormal = 2*color-1  (or (2,-2,-2)*color-1 for BLENDER_* spaces); DirectX then
    negates newnormal.y; out = normalize(mix(N, newnormal, max(0, strength))).
    Object->world is the identity on the canonical plane, so OBJECT == WORLD here.
    """
    scale = np.array([2.0, -2.0, -2.0]) if blender else np.array([2.0, 2.0, 2.0])
    nn = scale * np.asarray(color, float) - 1.0
    if convention == "DIRECTX":
        nn = _directx_flip_y(nn)
    g = np.asarray(geom, float)
    f = max(0.0, float(strength))
    return _normalize(g + (nn - g) * f)


# Back-compat alias: for z==1 colors the two paths coincide, and several legacy
# known-value tests below exercise exactly those.
_ref = _ref_tangent


def _call(color, strength, space="TANGENT", geom=(0.0, 0.0, 1.0), dtype=torch.float64,
          convention="OPENGL", base="DISPLACED"):
    """Invoke the forward with a one-pixel geometric normal in ctx."""

    class _Ctx:
        normal = torch.tensor(geom, dtype=dtype)

    return normal_map(
        {"Color": torch.tensor(color, dtype=dtype),
         "Strength": torch.tensor([strength], dtype=dtype)},
        {"space": space, "convention": convention, "base": base},
        _Ctx(),
    )["Normal"]


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape tests
# --------------------------------------------------------------------------- #
def test_default_color_is_geometric_normal():
    # Color (0.5,0.5,1.0) decodes to (0,0,1) == geom normal; strength is moot.
    out = _call((0.5, 0.5, 1.0), 1.0)
    assert torch.allclose(out, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64), atol=1e-12)


def test_strength_zero_returns_geometric_normal():
    # Any color, strength 0 -> normalize(geom) == geom.
    out = _call((0.9, 0.1, 0.3), 0.0)
    assert torch.allclose(out, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64), atol=1e-12)


def test_output_is_unit_length():
    for color, strength in [((0.7, 0.5, 1.0), 1.0), ((0.7, 0.6, 1.0), 2.0),
                            ((0.2, 0.9, 0.6), 0.7), ((1.0, 0.5, 0.5), 1.0)]:
        out = _call(color, strength)
        assert float(torch.linalg.vector_norm(out)) == pytest.approx(1.0, abs=1e-9)


def test_known_value_tangent_x_tilt():
    # color (0.7,0.5,1.0) -> decode (0.4,0,1), strength 1 -> normalize(0.4,0,1).
    out = _call((0.7, 0.5, 1.0), 1.0).numpy()
    assert np.allclose(out, _ref((0.7, 0.5, 1.0), 1.0), atol=1e-10)
    assert np.allclose(out, [0.371391, 0.0, 0.928477], atol=1e-5)


def test_strength_blends_in_decoded_space():
    # The lerp uses the un-normalized decoded vector; check the half-strength case.
    out = _call((0.7, 0.5, 1.0), 0.5).numpy()
    assert np.allclose(out, _ref((0.7, 0.5, 1.0), 0.5), atol=1e-10)
    # decode (0.4,0,1), mixed (0.2,0,1), normalized:
    assert np.allclose(out, [0.196116, 0.0, 0.980581], atol=1e-5)


def test_negative_strength_not_clamped():
    # Strength is used as-is: -1 reflects the tangent tilt to the other side.
    out = _call((0.7, 0.5, 1.0), -1.0).numpy()
    assert np.allclose(out, _ref((0.7, 0.5, 1.0), -1.0), atol=1e-10)
    assert out[0] < 0  # x flipped relative to the +strength case


def test_matches_numpy_reference_random():
    rng = np.random.default_rng(11)
    for _ in range(60):
        color = rng.uniform(0.0, 1.0, 3)
        strength = rng.uniform(-2.0, 3.0)
        out = _call(color, strength).numpy()
        ref = _ref(color, strength)
        assert np.allclose(out, ref, atol=1e-10), (color, strength, out, ref)


def test_object_world_are_scene_identical():
    # object_to_world is the identity on the canonical plane, so OBJECT == WORLD
    # (and BLENDER_OBJECT == BLENDER_WORLD) bit-for-bit. They are NOT equal to
    # TANGENT in general -- the strength model differs (see below).
    color, strength = (0.6, 0.3, 0.9), 1.3
    o = _call(color, strength, space="OBJECT")
    w = _call(color, strength, space="WORLD")
    bo = _call(color, strength, space="BLENDER_OBJECT")
    bw = _call(color, strength, space="BLENDER_WORLD")
    assert torch.allclose(o, w, atol=1e-12)
    assert torch.allclose(bo, bw, atol=1e-12)


def test_world_matches_mix_reference():
    # WORLD uses node_normal_map_mix: normalize(mix(N, 2c-1, max(0, s))).
    for color, strength in [((0.7, 0.6, 0.6), 0.5), ((0.7, 0.6, 0.6), 2.0),
                            ((0.3, 0.8, 0.9), 1.0)]:
        out = _call(color, strength, space="WORLD").numpy()
        assert np.allclose(out, _ref_mix(color, strength), atol=1e-10)


def test_blender_space_flips_yz():
    # BLENDER_* decode is (2,-2,-2)*color - 1, so the Y/Z components flip sign
    # relative to WORLD; verify against the dedicated reference.
    color, strength = (0.6, 0.2, 0.1), 1.0
    out = _call(color, strength, space="BLENDER_WORLD").numpy()
    assert np.allclose(out, _ref_mix(color, strength, blender=True), atol=1e-10)
    # The non-BLENDER decode keeps Y/Z positive-ish; BLENDER drives them negative.
    plain = _call(color, strength, space="WORLD").numpy()
    assert out[2] < 0 and plain[2] < 0  # both negative here, but...
    assert out[1] < plain[1]            # BLENDER pushes Y more negative


def test_world_negative_strength_clamps_to_geom():
    # node_normal_map_mix clamps the factor at 0: negative strength -> geom normal.
    out = _call((0.7, 0.6, 0.6), -1.0, space="WORLD")
    assert torch.allclose(out, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64), atol=1e-12)


def test_tangent_strength_is_componentwise_not_lerp():
    # The TANGENT and WORLD paths diverge whenever z != 1 and strength != 1,
    # because TANGENT scales xy by strength and saturate-mixes z, while WORLD
    # lerps the whole vector. This case is exactly where the old single-lerp
    # implementation was wrong against EEVEE.
    color, strength = (0.7, 0.6, 0.6), 2.0
    t = _call(color, strength, space="TANGENT").numpy()
    w = _call(color, strength, space="WORLD").numpy()
    assert not np.allclose(t, w, atol=1e-3)
    assert np.allclose(t, _ref_tangent(color, strength), atol=1e-10)


# --------------------------------------------------------------------------- #
# (a2) convention (OPENGL/DIRECTX) -- DirectX flips the decoded normal's Y
# --------------------------------------------------------------------------- #
def test_directx_convention_flips_decoded_y():
    # DirectX (+Y down) negates the Y of the decoded normal before the tangent
    # frame / strength. Assert DIRECTX output equals the OPENGL output recomputed
    # with the decoded-normal Y flipped -- via an independent numpy reference that
    # negates the decoded Y directly (works for the (2,-2,-2) BLENDER decode too,
    # where an input-green flip could not express it).
    cases = [((0.7, 0.6, 0.6), 1.0), ((0.3, 0.8, 0.9), 1.3), ((0.6, 0.2, 0.1), 0.5)]
    for color, strength in cases:
        for space in ("TANGENT", "OBJECT", "WORLD", "BLENDER_OBJECT", "BLENDER_WORLD"):
            dx = _call(color, strength, space=space, convention="DIRECTX").numpy()
            if space == "TANGENT":
                ref = _ref_tangent(color, strength, convention="DIRECTX")
            else:
                ref = _ref_mix(color, strength,
                               blender=space.startswith("BLENDER"),
                               convention="DIRECTX")
            assert np.allclose(dx, ref, atol=1e-10), (space, color, strength, dx, ref)


def test_directx_equals_opengl_with_decoded_y_negated():
    # Implementation-independent cross-check that the *only* effect of DIRECTX is
    # negating the decoded Y: for the non-BLENDER 2c-1 decode that is also a plain
    # input-green inversion (g -> 1-g), since 2*(1-g)-1 = -(2g-1). Verify DIRECTX(c)
    # == OPENGL(c with green flipped) for the affine-decode spaces.
    for color, strength in [((0.7, 0.6, 0.6), 1.0), ((0.3, 0.8, 0.9), 1.3)]:
        for space in ("TANGENT", "OBJECT", "WORLD"):
            dx = _call(color, strength, space=space, convention="DIRECTX")
            gl_flipped = _call((color[0], 1.0 - color[1], color[2]), strength,
                               space=space, convention="OPENGL")
            assert torch.allclose(dx, gl_flipped, atol=1e-12), (space, color, strength)


def test_directx_differs_from_opengl_when_y_off_center():
    # Sanity: when the green channel is not 0.5 the flip is observable -- DirectX
    # and OpenGL must differ, and only in the sign of the Y-driven tilt.
    color, strength = (0.7, 0.8, 1.0), 1.0  # green 0.8 -> decoded y = +0.6
    gl = _call(color, strength, convention="OPENGL")
    dx = _call(color, strength, convention="DIRECTX")
    assert not torch.allclose(gl, dx, atol=1e-3)
    # X and Z unchanged; Y flips sign (TANGENT frame T=+X, B=+Y, N=+Z).
    assert gl[0] == pytest.approx(float(dx[0]), abs=1e-12)
    assert gl[2] == pytest.approx(float(dx[2]), abs=1e-12)
    assert gl[1] == pytest.approx(-float(dx[1]), abs=1e-12)


def test_directx_noop_when_green_is_centered():
    # Green 0.5 decodes to Y=0; flipping a zero is a no-op, so DirectX == OpenGL.
    color, strength = (0.7, 0.5, 1.0), 1.0
    assert torch.allclose(_call(color, strength, convention="OPENGL"),
                          _call(color, strength, convention="DIRECTX"), atol=1e-12)


# --------------------------------------------------------------------------- #
# (a3) base (ORIGINAL/DISPLACED) -- identical on the flat (un-displaced) plane
# --------------------------------------------------------------------------- #
def test_base_original_equals_displaced_on_flat_plane():
    # The canonical plane has no displacement, so the displaced normal equals the
    # original geometric normal: ORIGINAL and DISPLACED must produce identical
    # output (a scene-degenerate coincidence, not a fabricated difference).
    for space in ("TANGENT", "WORLD", "BLENDER_WORLD"):
        for color, strength in [((0.7, 0.6, 0.6), 1.0), ((0.3, 0.8, 0.9), 1.3)]:
            for convention in ("OPENGL", "DIRECTX"):
                orig = _call(color, strength, space=space, base="ORIGINAL",
                             convention=convention)
                disp = _call(color, strength, space=space, base="DISPLACED",
                             convention=convention)
                assert torch.equal(orig, disp), (space, color, strength, convention)


def test_base_default_matches_displaced_via_field_context():
    # On the real plane context too (H,W,3 field), base is inert: the default
    # (DISPLACED) and ORIGINAL coincide bit-for-bit.
    ctx = make_plane_context(res=6)
    color = torch.rand(6, 6, 3, dtype=torch.float64)
    inp = {"Color": color, "Strength": torch.full((1,), 1.3, dtype=torch.float64)}
    a = normal_map(inp, {"space": "TANGENT", "base": "ORIGINAL"}, ctx)["Normal"]
    b = normal_map(inp, {"space": "TANGENT", "base": "DISPLACED"}, ctx)["Normal"]
    c = normal_map(inp, {"space": "TANGENT"}, ctx)["Normal"]  # default == DISPLACED
    assert torch.equal(a, b)
    assert torch.equal(b, c)


def test_spatial_field_shape_preserved():
    # A (H,W,3) color field with the real plane context stays (H,W,3) and unit.
    ctx = make_plane_context(res=8)
    color = torch.rand(8, 8, 3)
    out = normal_map({"Color": color, "Strength": torch.full((1,), 1.0)},
                     {"space": "TANGENT"}, ctx)["Normal"]
    assert out.shape == (8, 8, 3)
    lens = torch.linalg.vector_norm(out, dim=-1)
    assert torch.allclose(lens, torch.ones(8, 8), atol=1e-5)


def test_constant_color_broadcasts_over_plane_geom():
    # Constant (3,) color + (H,W,3) geom normal -> (H,W,3) output.
    ctx = make_plane_context(res=6)
    out = normal_map({"Color": torch.tensor([0.7, 0.5, 1.0]), "Strength": torch.ones(1)},
                     {"space": "TANGENT"}, ctx)["Normal"]
    assert out.shape == (6, 6, 3)
    # Uniform tilt everywhere on the flat plane.
    assert torch.allclose(out, out[0, 0].expand_as(out), atol=1e-6)


def test_missing_inputs_use_defaults():
    ctx = make_plane_context(res=4)
    out = normal_map({}, {"space": "TANGENT"}, ctx)["Normal"]
    assert out.shape == (4, 4, 3)
    # Defaults decode to +Z everywhere.
    expected = torch.zeros(4, 4, 3)
    expected[..., 2] = 1.0
    assert torch.allclose(out, expected, atol=1e-6)


def test_zero_length_mixed_is_safe():
    # Construct a degenerate mix: geom = -mapped so the lerp at strength 2 hits 0.
    # color (0,0,0)->decode (-1,-1,-1); pick geom and strength to cancel.
    out = _call((0.5, 0.5, 0.5), 1.0, geom=(0.0, 0.0, 0.0))  # mapped=(0,0,0)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, torch.zeros(3, dtype=torch.float64))


# --------------------------------------------------------------------------- #
# (b) gradcheck on a differentiable output (float64, CPU)
# --------------------------------------------------------------------------- #
def test_gradcheck_color_and_strength():
    # Keep the mix away from the zero-length cusp so the gradient is well defined.
    color = (torch.rand(5, 3, dtype=torch.float64) * 0.6 + 0.2).requires_grad_(True)
    strength = (torch.rand(5, 1, dtype=torch.float64) + 0.3).requires_grad_(True)
    geom = torch.zeros(5, 3, dtype=torch.float64)
    geom[..., 2] = 1.0

    class _Ctx:
        normal = geom

    def f(c, s):
        return normal_map({"Color": c, "Strength": s}, {"space": "TANGENT"}, _Ctx())["Normal"]

    assert torch.autograd.gradcheck(f, (color, strength), eps=1e-6, atol=1e-4)


def test_gradcheck_directx_convention():
    # DirectX only negates the decoded Y, so the output stays differentiable in
    # Color/Strength; gradcheck the DIRECTX path too.
    color = (torch.rand(4, 3, dtype=torch.float64) * 0.6 + 0.2).requires_grad_(True)
    strength = (torch.rand(4, 1, dtype=torch.float64) + 0.3).requires_grad_(True)
    geom = torch.zeros(4, 3, dtype=torch.float64)
    geom[..., 2] = 1.0

    class _Ctx:
        normal = geom

    def f(c, s):
        return normal_map({"Color": c, "Strength": s},
                          {"space": "TANGENT", "convention": "DIRECTX"}, _Ctx())["Normal"]

    assert torch.autograd.gradcheck(f, (color, strength), eps=1e-6, atol=1e-4)


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy). Central run handles bpy-marked tests.
# --------------------------------------------------------------------------- #
def _normal_map_material(color, strength, space="TANGENT", convention="OPENGL"):
    """NormalMap (constant color) -> Emission.Color -> Output.

    The Normal output is a world-space unit vector; fed to Emission it renders as
    a (negative-clamped) color, so the rendered image is the world normal. We use
    a constant color rather than TexCoord here: the canonical plane's tangent
    frame is uniform, so the perturbed normal is uniform and the test reads it
    directly. (TexCoord.Generated would push the color out of the usual encoded
    range, which is still valid but harder to reason about.)
    """

    def build(nt):
        nm = nt.nodes.new("ShaderNodeNormalMap")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nm.space = space
        nm.convention = convention
        nm.inputs["Strength"].default_value = strength
        nm.inputs["Color"].default_value = (color[0], color[1], color[2], 1.0)
        nt.links.new(nm.outputs["Normal"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
@pytest.mark.parametrize(
    "color,strength,space,convention",
    [
        ((0.7, 0.5, 1.0), 1.0, "TANGENT", "OPENGL"),
        ((0.7, 0.5, 1.0), 0.5, "TANGENT", "OPENGL"),
        ((0.7, 0.6, 1.0), 2.0, "TANGENT", "OPENGL"),
        # z != 1 with strength != 1: the componentwise-vs-lerp distinction. These
        # fail against EEVEE under the old single-lerp formula (~0.02-0.22 diff).
        ((0.7, 0.6, 0.6), 2.0, "TANGENT", "OPENGL"),
        ((0.6, 0.3, 0.9), 1.3, "TANGENT", "OPENGL"),
        ((0.3, 0.8, 0.9), 1.0, "WORLD", "OPENGL"),
        ((0.7, 0.6, 0.6), 0.5, "WORLD", "OPENGL"),
        ((0.3, 0.8, 0.9), 1.0, "OBJECT", "OPENGL"),  # scene-identical to WORLD
        # BLENDER_* spaces: the (2,-2,-2) Y/Z flip -- rendered black under the old
        # code, which ignored the flip (~0.74 diff).
        ((0.6, 0.2, 0.1), 1.0, "BLENDER_WORLD", "OPENGL"),
        ((0.6, 0.2, 0.1), 1.0, "BLENDER_OBJECT", "OPENGL"),
        # DirectX convention: green channel inverted, so the Y-driven tilt flips
        # sign vs OpenGL. Green is off-center here so the flip is observable. The
        # _mix (WORLD/BLENDER) spaces also carry the flip into newnormal.
        ((0.7, 0.8, 1.0), 1.0, "TANGENT", "DIRECTX"),
        ((0.7, 0.8, 0.6), 1.3, "TANGENT", "DIRECTX"),
        ((0.3, 0.8, 0.9), 1.0, "WORLD", "DIRECTX"),
        ((0.6, 0.8, 0.1), 1.0, "BLENDER_WORLD", "DIRECTX"),
    ],
)
def test_normal_map_alignment(color, strength, space, convention):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_normal_map_material(color, strength, space, convention))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border (plane fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, (
        f"{space}/{convention} color={color} strength={strength}: "
        f"interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )
