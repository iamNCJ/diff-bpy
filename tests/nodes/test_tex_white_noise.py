"""Tests for ShaderNodeTexWhiteNoise: pure-torch values, non-differentiability,
EEVEE alignment.

White Noise hashes the IEEE-754 bit pattern of the (scaled) coordinate -- it is
a per-exact-coordinate pseudo-random value with no spatial coherence. We check
the forward against an *independent* numpy transcription of Blender's lookup3
hash, the dimension semantics (which inputs each ``noise_dimensions`` uses), the
``[0, 1]`` range, and that the output is genuinely non-differentiable (no
``grad_fn``). The bpy alignment test measures the EEVEE residual; the GPU runs the
*same* integer hash on the *same* float32 coordinate, so it is expected to be
tight (no Perlin lattice rounding to diverge on), but it is a noise-based node so
the assertion is conservative / honest per the workflow contract.
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.tex_white_noise import tex_white_noise, white_noise
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


# --------------------------------------------------------------------------- #
# Independent numpy reference: Blender's lookup3 hash + white-noise assembly.
# (Transcribed straight from blenlib/intern/noise.cc; uses uint64 + 0xffffffff.)
# --------------------------------------------------------------------------- #
_U = np.uint64(0xFFFFFFFF)


def _rot(x, k):
    return ((x << np.uint64(k)) | (x >> np.uint64(32 - k))) & _U


def _mix(a, b, c):
    a = (a - c) & _U; a ^= _rot(c, 4); c = (c + b) & _U
    b = (b - a) & _U; b ^= _rot(a, 6); a = (a + c) & _U
    c = (c - b) & _U; c ^= _rot(b, 8); b = (b + a) & _U
    a = (a - c) & _U; a ^= _rot(c, 16); c = (c + b) & _U
    b = (b - a) & _U; b ^= _rot(a, 19); a = (a + c) & _U
    c = (c - b) & _U; c ^= _rot(b, 4); b = (b + a) & _U
    return a, b, c


def _final(a, b, c):
    c ^= b; c = (c - _rot(b, 14)) & _U
    a ^= c; a = (a - _rot(c, 11)) & _U
    b ^= a; b = (b - _rot(a, 25)) & _U
    c ^= b; c = (c - _rot(b, 16)) & _U
    a ^= c; a = (a - _rot(c, 4)) & _U
    b ^= a; b = (b - _rot(a, 14)) & _U
    c ^= b; c = (c - _rot(b, 24)) & _U
    return c


def _seed(n):
    return np.uint64((0xDEADBEEF + (n << 2) + 13) & 0xFFFFFFFF)


def _h1(kx):
    # Blender: a = b = c = seed; a += kx (b and c stay at the seed).
    s = _seed(1)
    a, b, c = s.copy(), s.copy(), s.copy()
    a = (a + kx) & _U
    return _final(a, b, c)


def _h2(kx, ky):
    s = _seed(2)
    a, b, c = s.copy(), s.copy(), s.copy()
    b = (b + ky) & _U
    a = (a + kx) & _U
    return _final(a, b, c)


def _h3(kx, ky, kz):
    s = _seed(3)
    a, b, c = s.copy(), s.copy(), s.copy()
    c = (c + kz) & _U
    b = (b + ky) & _U
    a = (a + kx) & _U
    return _final(a, b, c)


def _h4(kx, ky, kz, kw):
    s = _seed(4)
    a, b, c = s.copy(), s.copy(), s.copy()
    a = (a + kx) & _U
    b = (b + ky) & _U
    c = (c + kz) & _U
    a, b, c = _mix(a, b, c)
    a = (a + kw) & _U
    return _final(a, b, c)


def _fau(f):
    """float_as_uint on a float32 array -> uint64 holding the 32 bits."""
    a = np.asarray(f, dtype=np.float32)
    return a.view(np.uint32).astype(np.uint64)


def _u01(h):
    return h.astype(np.float64) / float(0xFFFFFFFF)


def _ref_white_noise(dim, x, y, z, w):
    """Independent reference -> (value, color) numpy float64 arrays.

    The uint64 lookup3 arithmetic wraps at 2**32 (immediately re-masked by
    ``& _U``); numpy warns on scalar overflow, so suppress it -- the wraparound
    is the intended uint32 behaviour.
    """
    with np.errstate(over="ignore"):
        return _ref_white_noise_impl(dim, x, y, z, w)


def _ref_white_noise_impl(dim, x, y, z, w):
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    z = np.asarray(z, dtype=np.float32)
    w = np.asarray(w, dtype=np.float32)
    xu, yu, zu, wu = _fau(x), _fau(y), _fau(z), _fau(w)
    one = _fau(np.ones_like(x))
    two = _fau(np.full_like(x, 2.0))
    if dim == 1:
        val = _u01(_h1(wu))
        col = np.stack([val, _u01(_h2(wu, _fau(np.ones_like(w)))),
                        _u01(_h2(wu, _fau(np.full_like(w, 2.0))))], axis=-1)
    elif dim == 2:
        val = _u01(_h2(xu, yu))
        col = np.stack([val, _u01(_h3(xu, yu, one)), _u01(_h3(xu, yu, two))], axis=-1)
    elif dim == 3:
        val = _u01(_h3(xu, yu, zu))
        col = np.stack([val, _u01(_h4(xu, yu, zu, one)),
                        _u01(_h4(xu, yu, zu, two))], axis=-1)
    else:  # 4D: xyzw, zxwy, wzyx
        val = _u01(_h4(xu, yu, zu, wu))
        col = np.stack([val, _u01(_h4(zu, xu, wu, yu)),
                        _u01(_h4(wu, zu, yu, xu))], axis=-1)
    return val, col


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape checks
# --------------------------------------------------------------------------- #
def test_registered():
    from diff_bpy.nodes.registry import get

    assert get("ShaderNodeTexWhiteNoise") is tex_white_noise


def test_hash_uint_matches_blender_reference():
    """Pin ``hash_uint`` to values from a verbatim transcription of Blender's
    ``BLI_hash.h`` / ``noise.cc`` ``hash_uint`` (a = b = c = seed; a += kx;
    final). Guards the 1D seeding bug where b/c were seeded with seed+kx
    (audit finding #14): e.g. the buggy code returned 168303905 for
    0x3F800000 instead of 637203474."""
    from diff_bpy.nodes.tex_white_noise import hash_uint

    expected = {
        0x00000000: 2501500005,
        0x00000001: 1255655072,
        0x3F800000: 637203474,   # float_as_uint(1.0)
        0x40000000: 3800560320,  # float_as_uint(2.0)
        0x7FFFFFFF: 1029973575,
        0xDEADBEEF: 4085631497,
        0xFFFFFFFF: 1116397369,
        0x00003039: 263687204,   # 12345
    }
    for kx, ref in expected.items():
        got = int(hash_uint(torch.tensor([kx], dtype=torch.int64))[0])
        assert got == ref, f"hash_uint({kx:#010x}) = {got}, Blender = {ref}"


def test_known_value_1d():
    # 1D Value at W=1.0 is hash_uint(0x3F800000)/0xFFFFFFFF = 0.14836049...;
    # EEVEE renders 0.14831543 (half-float framebuffer). The pre-fix code
    # produced 0.03918631 here.
    out = tex_white_noise({"W": torch.tensor([1.0])},
                          {"noise_dimensions": "1D"}, None)
    assert abs(float(out["Value"][0]) - 637203474 / 0xFFFFFFFF) < 1e-6
    assert abs(float(out["Value"][0]) - 0.14836049502444465) < 1e-6
    # Color.r is the same hash; g/b use hash_uint2 (unchanged by the fix).
    assert abs(float(out["Color"][0]) - 0.14836049502444465) < 1e-6


def test_known_value_3d():
    # Independent reference value at a fixed coordinate (the default dimension).
    co = torch.tensor([0.5, 0.25, 0.75])
    out = tex_white_noise({"Vector": co}, {"noise_dimensions": "3D"}, None)
    val, col = _ref_white_noise(3, 0.5, 0.25, 0.75, 0.0)
    assert out["Value"].shape == (1,)
    assert out["Color"].shape == (3,)
    assert abs(float(out["Value"][0]) - float(val)) < 1e-6
    assert np.allclose(out["Color"].numpy(), col, atol=1e-6)


@pytest.mark.parametrize("dim_name,dim", [("1D", 1), ("2D", 2), ("3D", 3), ("4D", 4)])
def test_matches_numpy_reference_grid(dim_name, dim):
    rng = np.random.default_rng(0)
    co_np = (rng.random((9, 7, 3)).astype(np.float32) * 6.0 - 3.0)
    w_np = (rng.random((9, 7)).astype(np.float32) * 4.0 - 2.0)
    ref_v, ref_c = _ref_white_noise(dim, co_np[..., 0], co_np[..., 1],
                                    co_np[..., 2], w_np)
    out = tex_white_noise(
        {"Vector": torch.from_numpy(co_np), "W": torch.from_numpy(w_np[..., None])},
        {"noise_dimensions": dim_name},
        None,
    )
    assert np.allclose(out["Value"][..., 0].numpy(), ref_v, atol=1e-6), (
        dim_name, float(np.abs(out["Value"][..., 0].numpy() - ref_v).max()))
    assert np.allclose(out["Color"].numpy(), ref_c, atol=1e-6), (
        dim_name, float(np.abs(out["Color"].numpy() - ref_c).max()))


def test_value_equals_color_red_channel():
    # Blender: Value and Color.r are the same hash for every dimension.
    field = torch.rand(5, 6, 3)
    wf = torch.rand(5, 6, 1)
    for dim in ("1D", "2D", "3D", "4D"):
        out = tex_white_noise({"Vector": field, "W": wf},
                              {"noise_dimensions": dim}, None)
        assert torch.allclose(out["Value"][..., 0], out["Color"][..., 0], atol=1e-7)


def test_output_range_is_unit_interval():
    out = tex_white_noise({"Vector": torch.rand(40, 40, 3) * 20 - 10},
                          {"noise_dimensions": "3D"}, None)
    assert float(out["Color"].min()) >= 0.0
    assert float(out["Color"].max()) <= 1.0
    assert float(out["Value"].min()) >= 0.0
    assert float(out["Value"].max()) <= 1.0


def test_field_shapes():
    field = torch.rand(6, 8, 3)
    out = tex_white_noise({"Vector": field}, {"noise_dimensions": "3D"}, None)
    assert out["Value"].shape == (6, 8, 1)
    assert out["Color"].shape == (6, 8, 3)


def test_deterministic():
    co = torch.tensor([0.137, -0.42, 0.9])
    a = tex_white_noise({"Vector": co}, {"noise_dimensions": "3D"}, None)["Color"]
    b = tex_white_noise({"Vector": co}, {"noise_dimensions": "3D"}, None)["Color"]
    assert torch.equal(a, b)


def test_1d_uses_only_w():
    # 1D ignores Vector entirely; the value/color depend only on W.
    w = torch.tensor([0.37])
    a = tex_white_noise({"Vector": torch.tensor([1.0, 2.0, 3.0]), "W": w},
                        {"noise_dimensions": "1D"}, None)
    b = tex_white_noise({"Vector": torch.tensor([8.0, 8.0, 8.0]), "W": w},
                        {"noise_dimensions": "1D"}, None)
    assert torch.allclose(a["Color"], b["Color"])
    ref_v, _ = _ref_white_noise(1, 0.0, 0.0, 0.0, 0.37)
    assert abs(float(a["Value"][0]) - float(ref_v)) < 1e-6


def test_3d_ignores_w_but_4d_uses_it():
    co = torch.tensor([0.1, 0.2, 0.3])
    v3a = tex_white_noise({"Vector": co, "W": torch.tensor([0.0])},
                          {"noise_dimensions": "3D"}, None)["Value"]
    v3b = tex_white_noise({"Vector": co, "W": torch.tensor([5.0])},
                          {"noise_dimensions": "3D"}, None)["Value"]
    assert torch.allclose(v3a, v3b)  # 3D never reads W
    v4a = tex_white_noise({"Vector": co, "W": torch.tensor([0.0])},
                          {"noise_dimensions": "4D"}, None)["Value"]
    v4b = tex_white_noise({"Vector": co, "W": torch.tensor([5.0])},
                          {"noise_dimensions": "4D"}, None)["Value"]
    assert not torch.allclose(v4a, v4b)  # 4D mixes in W


def test_distinct_coords_give_distinct_values():
    # Spatial incoherence: neighbouring distinct coords are uncorrelated, so the
    # field has high variance (sanity check that it is not constant).
    ctx = make_plane_context(res=32)
    out = tex_white_noise({"Vector": ctx.generated}, {"noise_dimensions": "3D"}, None)
    assert float(out["Value"].std()) > 0.1


def test_unconnected_vector_falls_back_to_generated():
    ctx = make_plane_context(res=8)
    un = tex_white_noise({}, {"noise_dimensions": "3D"}, ctx)
    gen = tex_white_noise({"Vector": ctx.generated}, {"noise_dimensions": "3D"}, ctx)
    assert un["Color"].shape == (8, 8, 3)
    assert torch.allclose(un["Color"], gen["Color"])


def test_linked_zero_vector_evaluates_at_origin():
    """A present (3,) zero vector is a genuine coordinate, not an
    'unconnected' sentinel (audit finding #25). EEVEE evaluates the texture at
    the origin and outputs one uniform color (verified: linked default
    CombineXYZ and an externally-unlinked group input both render the uniform
    origin color [0.6108, 0.1029, 0.8647], never the Generated pattern)."""
    ctx = make_plane_context(res=8)
    out = tex_white_noise({"Vector": torch.zeros(3)}, {"noise_dimensions": "3D"}, ctx)
    ref_v, ref_c = _ref_white_noise(3, 0.0, 0.0, 0.0, 0.0)
    assert np.allclose(out["Color"].numpy(), ref_c, atol=1e-6)
    assert abs(float(out["Value"][..., 0]) - float(ref_v)) < 1e-6
    # ... and it must NOT be the spatially-varying Generated field.
    gen = tex_white_noise({"Vector": ctx.generated}, {"noise_dimensions": "3D"}, ctx)
    assert not torch.allclose(out["Color"], gen["Color"])


def test_explicit_zero_field_not_treated_as_sentinel():
    # A spatial (H,W,3) all-zero field is a genuine coordinate (all hashes of 0).
    ctx = make_plane_context(res=4)
    zeros_field = torch.zeros(4, 4, 3)
    out = tex_white_noise({"Vector": zeros_field}, {"noise_dimensions": "3D"}, ctx)
    ref_v, ref_c = _ref_white_noise(3, np.zeros((4, 4)), np.zeros((4, 4)),
                                    np.zeros((4, 4)), np.zeros((4, 4)))
    assert np.allclose(out["Color"].numpy(), ref_c, atol=1e-6)
    # All pixels identical (every coord is (0,0,0)).
    assert torch.allclose(out["Color"], out["Color"][0, 0])


def test_default_dimension_is_3d():
    co = torch.tensor([0.3, 0.6, 0.9])
    default = tex_white_noise({"Vector": co}, {}, None)
    explicit = tex_white_noise({"Vector": co}, {"noise_dimensions": "3D"}, None)
    assert torch.allclose(default["Color"], explicit["Color"])


# --------------------------------------------------------------------------- #
# (b) Differentiability: NOT applicable. White Noise hashes the float bit
# pattern, so it is piecewise-constant (zero analytic derivative a.e.) and the
# bit reinterpretation detaches autograd. We assert that honestly instead of
# running gradcheck (which is meaningless for a hash of bits).
# --------------------------------------------------------------------------- #
def test_output_is_non_differentiable():
    co = torch.rand(4, 3, dtype=torch.float64, requires_grad=True)
    w = torch.rand(4, 1, dtype=torch.float64, requires_grad=True)
    out = tex_white_noise({"Vector": co, "W": w}, {"noise_dimensions": "4D"}, None)
    # The hash detaches the graph: outputs carry no grad_fn / requires_grad.
    assert out["Value"].grad_fn is None
    assert out["Color"].grad_fn is None
    assert not out["Value"].requires_grad
    assert not out["Color"].requires_grad


def test_no_grad_does_not_raise():
    # Forward works inside and outside a grad context; output never needs grad.
    co = torch.rand(3, 3, requires_grad=True)
    with torch.no_grad():
        out = tex_white_noise({"Vector": co}, {"noise_dimensions": "3D"}, None)
    assert not out["Color"].requires_grad


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy). Not run in the fast suite; the central run handles
# bpy-marked tests.
#
# White Noise is the extreme noise-based case. There is no Perlin lattice / fade,
# so the GPU runs the *same* integer hash as this path -- but the hash is a hash
# of the coordinate's float *bits*, and the texture has zero spatial coherence,
# so any sub-ULP difference in the coordinate flips a pixel to a totally
# different (uncorrelated) value. The coordinate fed to the node is EEVEE's
# rasterizer-interpolated Generated attribute; whether it bit-matches our
# analytic ``(i+0.5)/n`` grid depends on the resolution:
#
#   * Power-of-two resolutions (16/32/64/128/256): ``(i+0.5)/n`` is exactly
#     representable and the GPU reproduces it bit-for-bit -> the match is TIGHT
#     (interior max diff ~4.9e-4, just the half-float framebuffer quantization).
#     ``test_white_noise_alignment`` runs at RES=32 and asserts <= 5e-3.
#   * Non-power-of-two resolutions (e.g. 48/96/192): the fraction of coordinates
#     whose low bits differ depends on the rasterizer/backend and can approach the
#     whole image. Those pixels mismatch entirely -> interior max diff ~0.99.
#     ``test_white_noise_alignment_non_pow2`` is xfail-marked and measures this;
#     it is the inherent noise-basis non-reproducibility the workflow contract
#     anticipates, NOT an algorithm error (the hash is verified bit-exact against
#     an independent reference in the pure-torch tests above).
# --------------------------------------------------------------------------- #
def _white_noise_material(scale, dim):
    """TexCoord.Generated -> Mapping(scale) -> WhiteNoise.Vector; Color -> Emission."""

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        wn = nt.nodes.new("ShaderNodeTexWhiteNoise")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        wn.noise_dimensions = dim
        if scale == 1.0:
            nt.links.new(tc.outputs["Generated"], wn.inputs["Vector"])
        else:
            mp = nt.nodes.new("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = (scale, scale, scale)
            nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
            nt.links.new(mp.outputs["Vector"], wn.inputs["Vector"])

        nt.links.new(wn.outputs["Color"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
@pytest.mark.parametrize(
    "scale,dim",
    [
        (1.0, "3D"),
        (5.0, "3D"),
        (10.0, "3D"),
        (5.0, "2D"),
    ],
)
def test_white_noise_alignment(scale, dim):
    """Tight at RES=32 (power-of-two): the coordinate bit-matches EEVEE, so the
    only residual is the half-float framebuffer quantization (~4.9e-4)."""
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_white_noise_material(scale, dim))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border (plane fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, (
        f"scale={scale} dim={dim}: interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )


@pytest.mark.bpy
@pytest.mark.parametrize("w", [1.0, -2.5])
def test_white_noise_alignment_1d(w):
    """1D exercises ``hash_uint`` (audit finding #14) -- the plain pot
    alignment test only reaches hash_uint2/3 via 2D/3D, which is why the
    seeding bug went unseen there. W is a nonzero exactly-representable
    float32 so the coordinate bits match EEVEE bit-for-bit; pre-fix the
    interior mean-abs error at W=1.0 was 0.0366 (R channel uniformly 0.0392
    vs EEVEE 0.1483), post-fix 0.00029."""
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    def build(nt):
        wn = nt.nodes.new("ShaderNodeTexWhiteNoise")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        wn.noise_dimensions = "1D"
        wn.inputs["W"].default_value = w
        nt.links.new(wn.outputs["Color"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    m = 2
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, (
        f"W={w}: interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )


@pytest.mark.bpy
def test_white_noise_alignment_linked_zero_vector():
    """A linked all-zero Vector (default CombineXYZ) is a genuine coordinate
    (audit finding #25): EEVEE evaluates at the origin and renders one uniform
    color, NOT the Generated pattern. Pre-fix the sentinel substituted
    ctx.generated (interior mean-abs 0.342, max 0.897); post-fix 0.00021."""
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    def build(nt):
        cx = nt.nodes.new("ShaderNodeCombineXYZ")  # defaults (0, 0, 0)
        wn = nt.nodes.new("ShaderNodeTexWhiteNoise")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        wn.noise_dimensions = "3D"
        nt.links.new(cx.outputs["Vector"], wn.inputs["Vector"])
        nt.links.new(wn.outputs["Color"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    m = 2
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    # EEVEE's interior is spatially uniform (single origin color) ...
    assert float(r.reshape(-1, 3).std(axis=0).max()) < 1e-4
    # ... and we must match it, not render the Generated pattern.
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, f"interior max diff {max_diff}"


@pytest.mark.bpy
def test_white_noise_alignment_group_unlinked_input():
    """Corner of finding #25: a group-inner Vector fed by an externally
    unlinked group input. EEVEE (5.1.2, measured) renders the uniform origin
    color here too -- group flattening does NOT re-trigger the Generated
    default -- so the tracer's baked (0,0,0) const must be evaluated as a
    real coordinate, exactly like the linked-CombineXYZ case."""
    import bpy

    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    def build(nt):
        gt = bpy.data.node_groups.new("wn_group_unlinked", "ShaderNodeTree")
        gt.interface.new_socket("Vector", in_out="INPUT",
                                socket_type="NodeSocketVector")
        gt.interface.new_socket("Color", in_out="OUTPUT",
                                socket_type="NodeSocketColor")
        gi = gt.nodes.new("NodeGroupInput")
        go = gt.nodes.new("NodeGroupOutput")
        wn = gt.nodes.new("ShaderNodeTexWhiteNoise")
        wn.noise_dimensions = "3D"
        gt.links.new(gi.outputs["Vector"], wn.inputs["Vector"])
        gt.links.new(wn.outputs["Color"], go.inputs["Color"])

        grp = nt.nodes.new("ShaderNodeGroup")
        grp.node_tree = gt
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(grp.outputs["Color"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    m = 2
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    assert float(r.reshape(-1, 3).std(axis=0).max()) < 1e-4  # uniform in EEVEE
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, f"interior max diff {max_diff}"


@pytest.mark.bpy
@pytest.mark.xfail(
    reason="Noise-basis float rounding, not an algorithm error. The Generated "
    "coordinate is (i+0.5)/res. At a power-of-two res the divisor is 2**k, so "
    "the division is an exact binary rescale of the half-integer (i+0.5) and is "
    "bit-exact in float32 -- EEVEE's rasterizer reproduces it, hash matches. At a "
    "non-power-of-two res (here 96) (i+0.5)/res is generally NOT representable in "
    "float32, so our analytic division and EEVEE's barycentric coordinate "
    "interpolation round differently in the low mantissa bits. White noise hashes "
    "those bits and has zero spatial coherence, so a backend-dependent fraction "
    "of interior pixels flip to uncorrelated values (max diff ~0.99). The hash is "
    "verified bit-exact vs an independent lookup3 reference in the pure-torch "
    "tests, and the power-of-two alignment tests pass at <=5e-3. The divergence is "
    "in the upstream coordinate, not this node -- unfixable from the node forward.",
    strict=False,
)
def test_white_noise_alignment_non_pow2():
    """Honest measurement of the noise-basis limit at a non-power-of-two res.

    Expected to xfail: a backend-dependent fraction of pixels get an
    uncorrelated hash because the GPU-interpolated Generated coordinate is not
    bit-identical to ours there.
    """
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    res = 96  # non-power-of-two
    mat = make_material(_white_noise_material(5.0, "3D"))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=res)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=res))

    m = 2
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    # This assertion is expected to FAIL (xfail) -- it documents the residual.
    assert max_diff <= 5e-3, f"non-pow2 interior max diff {max_diff}"
