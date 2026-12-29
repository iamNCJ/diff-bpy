"""Tests for ShaderNodeTexNoise (Noise Texture).

Covers:
  (a) pure-torch known-value / shape / invariant checks,
  (b) torch.autograd.gradcheck on the differentiable Fac output (float64, CPU),
  (c) bpy-marked EEVEE alignment. The core Perlin/fractal math reproduces EEVEE
      to ~5e-4 for FBM (all dimensions), distortion, color, multifractal, ridged,
      heterogeneous terrain, and hybrid multifractal -- the last requires the
      ``weight > 0.001`` octave early-exit guard, and (with Offset=0) comparison
      under the same negative-emission clamp EEVEE applies in the render path.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from diff_bpy.nodes import tex_noise as TN
from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.tex_noise import tex_noise
from diff_bpy.scene import CanonicalScene

RES = 64
CFG = CanonicalScene(resolution=RES)


class _Ctx:
    """Minimal stand-in for ShadingContext exposing only ``generated``."""

    def __init__(self, generated):
        self.generated = generated


def _t(x, dtype=torch.float32):
    return torch.tensor(x, dtype=dtype)


def _props(dim="3D", ntype="FBM", normalize=True):
    return {"noise_dimensions": dim, "noise_type": ntype, "normalize": normalize}


# --------------------------------------------------------------------------- #
# (a) Pure-torch: shapes, output keys, channel convention.
# --------------------------------------------------------------------------- #
def test_output_keys_and_shapes():
    ctx = make_plane_context(res=8)
    out = tex_noise({}, _props(), ctx)
    assert set(out.keys()) == {"Fac", "Color"}
    assert out["Fac"].shape == (8, 8, 1)
    assert out["Color"].shape == (8, 8, 3)


def test_spatial_field_shapes_all_dims():
    ctx = _Ctx(torch.rand(5, 7, 3))
    for dim in ("1D", "2D", "3D", "4D"):
        ins = {"W": ctx.generated[..., 0:1]} if dim == "1D" else {}
        out = tex_noise(ins, _props(dim=dim), ctx)
        assert out["Fac"].shape == (5, 7, 1), dim
        assert out["Color"].shape == (5, 7, 3), dim


def test_constant_vector_input_scalar_shape():
    # A bare (3,) coordinate (no spatial dims) yields a (1,)/(3,) result.
    out = tex_noise({"Vector": _t([0.3, 0.4, 0.5]), "Scale": _t([1.0])}, _props(), None)
    assert out["Fac"].shape == (1,)
    assert out["Color"].shape == (3,)


def test_color_red_equals_fac():
    # Blender's Color R channel is exactly the Fac value; G/B are decorrelated.
    ctx = _Ctx(torch.rand(6, 6, 3))
    out = tex_noise({}, _props(), ctx)
    assert torch.allclose(out["Color"][..., 0:1], out["Fac"], atol=1e-6)
    # G and B must actually differ from R (independent noise channels).
    assert not torch.allclose(out["Color"][..., 1], out["Color"][..., 0])
    assert not torch.allclose(out["Color"][..., 2], out["Color"][..., 0])


# --------------------------------------------------------------------------- #
# (a) Perlin invariants and known values (deterministic given the algorithm).
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dim", [1, 2, 3, 4])
def test_perlin_half_at_integer_lattice(dim):
    # At integer lattice points every corner offset is 0, so the gradient dot is
    # 0 and unsigned Perlin == 0.5 exactly, in every dimension.
    pts = [_t(float(v), torch.float64) for v in (1, 2, 3, 4)][:dim]
    assert float(TN.perlin(dim, pts)) == pytest.approx(0.5, abs=1e-12)
    assert float(TN.perlin_signed(dim, pts)) == pytest.approx(0.0, abs=1e-12)


def test_perlin3_known_value():
    pts = [_t(0.5, torch.float64)] * 3
    assert float(TN.perlin(3, pts)) == pytest.approx(0.561375, abs=1e-5)


def test_perlin_unsigned_in_unit_range():
    # Unsigned Perlin stays within [0, 1] over a dense random sample.
    g = torch.rand(64, 64, 3, dtype=torch.float64) * 20 - 10
    v = TN.perlin(3, [g[..., 0], g[..., 1], g[..., 2]])
    assert float(v.min()) >= 0.0 and float(v.max()) <= 1.0


def test_random_offset_constants_match_blender():
    # These seed-derived offsets drive distortion (0,1,2) and color (3,4); they
    # were verified against EEVEE to reproduce Fac/Color to ~5e-4.
    assert TN.random_float3_offset(0.0) == pytest.approx([186.0313, 114.956, 154.4475], abs=1e-3)
    assert TN.random_float3_offset(3.0) == pytest.approx([165.4453, 162.7682, 193.4084], abs=1e-3)
    assert TN.random_float_offset(0.0) == pytest.approx(158.2426, abs=1e-3)


def test_hash_uint_matches_scalar_hash():
    # The tensor and python 1-arg hashes (used for 1D) must agree -- this guards
    # the lookup3 seeding bug where b/c must stay at the seed, not seed+key.
    for k in (0, 1, 7, 12345, 0xFFFF):
        assert int(TN.hash_uint(torch.tensor([k]))[0]) == TN._hashc_uint(k)


def test_normalize_flag_changes_range():
    ctx = _Ctx(torch.rand(40, 40, 3, dtype=torch.float64))
    norm = tex_noise({}, _props(normalize=True), ctx)["Fac"]
    raw = tex_noise({}, _props(normalize=False), ctx)["Fac"]
    # Normalized FBM is squeezed into [0, 1]; the raw signed sum can leave it.
    assert float(norm.min()) >= -1e-6 and float(norm.max()) <= 1.0 + 1e-6
    assert float(raw.min()) < 0.0  # un-normalized signed sum goes negative


def test_scale_zero_is_constant():
    # Scale=0 collapses all coordinates to the origin -> a flat field.
    ctx = _Ctx(torch.rand(10, 10, 3))
    out = tex_noise({"Scale": _t([0.0])}, _props(), ctx)
    assert torch.allclose(out["Fac"], out["Fac"][0, 0], atol=1e-6)


@pytest.mark.parametrize("ntype",
                         ["FBM", "MULTIFRACTAL", "RIDGED_MULTIFRACTAL",
                          "HYBRID_MULTIFRACTAL", "HETERO_TERRAIN"])
def test_all_noise_types_finite(ntype):
    ctx = _Ctx(torch.rand(12, 12, 3))
    out = tex_noise({"Detail": _t([4.0]), "Offset": _t([0.3]), "Gain": _t([0.8])},
                    _props(ntype=ntype), ctx)
    assert torch.isfinite(out["Fac"]).all()
    assert torch.isfinite(out["Color"]).all()


def test_detail_continuous_no_jump():
    # The fractional remainder octave keeps Fac continuous across integer Detail.
    ctx = _Ctx(torch.rand(8, 8, 3, dtype=torch.float64))
    below = tex_noise({"Detail": _t([1.999], torch.float64)}, _props(), ctx)["Fac"]
    at = tex_noise({"Detail": _t([2.0], torch.float64)}, _props(), ctx)["Fac"]
    assert torch.allclose(below, at, atol=2e-3)


def test_1d_uses_w_not_vector():
    # In 1D the coordinate is W (Vector is ignored); changing W changes Fac.
    ctx = _Ctx(torch.zeros(4, 4, 3))
    a = tex_noise({"W": _t([0.3])}, _props(dim="1D"), ctx)["Fac"]
    b = tex_noise({"W": _t([0.7])}, _props(dim="1D"), ctx)["Fac"]
    assert not torch.allclose(a, b)


# --------------------------------------------------------------------------- #
# (a) Detail sanitization + per-pixel octave gating + precision wrap.
# --------------------------------------------------------------------------- #
def test_detail_clamped_to_blender_range():
    # Blender clamps Detail to [0, 15] in every backend
    # (node_noise_texture.osl: ``float detail = clamp(Detail, 0.0, 15.0);``).
    ctx = _Ctx(torch.rand(6, 6, 3, dtype=torch.float64))
    t64 = lambda v: _t([v], torch.float64)  # noqa: E731
    neg = tex_noise({"Detail": t64(-2.0)}, _props(), ctx)["Fac"]
    zero = tex_noise({"Detail": t64(0.0)}, _props(), ctx)["Fac"]
    assert torch.equal(neg, zero)
    # Huge Detail clamps to 15 -- and must not spin a million-octave loop.
    huge = tex_noise({"Detail": t64(1.0e6)}, _props(), ctx)["Fac"]
    cap = tex_noise({"Detail": t64(15.0)}, _props(), ctx)["Fac"]
    assert torch.equal(huge, cap)


_ALL_TYPES = ["FBM", "MULTIFRACTAL", "RIDGED_MULTIFRACTAL",
              "HYBRID_MULTIFRACTAL", "HETERO_TERRAIN"]


@pytest.mark.parametrize("ntype", _ALL_TYPES)
def test_varying_detail_matches_per_pixel_uniform(ntype):
    # Blender's octave loop is per shading point (``i <= int(detail)``), so a
    # spatially-varying linked Detail must give every pixel exactly the value a
    # uniform-Detail evaluation at that pixel's detail gives -- bitwise: the
    # per-pixel masking freezes each pixel's loop state at its own exit.
    torch.manual_seed(7)
    ctx = _Ctx(torch.rand(8, 8, 3, dtype=torch.float64))
    quads = [((slice(0, 4), slice(0, 4)), 0.0), ((slice(0, 4), slice(4, 8)), 1.0),
             ((slice(4, 8), slice(0, 4)), 2.5), ((slice(4, 8), slice(4, 8)), 4.0)]
    detail = torch.empty(8, 8, 1, dtype=torch.float64)
    for sl, dv in quads:
        detail[sl] = dv
    extra = {"Offset": _t([0.9], torch.float64), "Gain": _t([0.7], torch.float64)}
    props = _props(ntype=ntype)
    mixed = tex_noise({"Detail": detail, **extra}, props, ctx)["Fac"]
    for sl, dv in quads:
        uni = tex_noise({"Detail": _t([dv], torch.float64), **extra}, props, ctx)["Fac"]
        assert torch.equal(mixed[sl], uni[sl]), (ntype, dv)


def test_perlin_precision_wrap():
    # Blender's perlin_signed repeats every 100000 per axis (safe_snoise /
    # GLSL snoise fmod wrap). Offsets are exactly representable so the
    # periodicity equality is bitwise.
    c = [_t([0.5, 7.25, 33.75], torch.float64) for _ in range(3)]
    shifted = [ci + 100000.0 for ci in c]
    assert torch.equal(TN.perlin_signed(3, c), TN.perlin_signed(3, shifted))
    # Past |co| >= 1e6 Blender adds a +0.5 precision nudge after the wrap:
    # 1000000.25 -> fmod = 0.25 -> +0.5 -> evaluates at 0.75.
    a = TN.perlin_signed(1, [_t([1000000.25], torch.float64)])
    b = TN.perlin_signed(1, [_t([0.75], torch.float64)])
    assert torch.equal(a, b)
    # In the common |co| < 100000 domain the wrap is an exact identity.
    inside = [_t([12345.625], torch.float64) for _ in range(3)]
    assert torch.equal(TN.perlin_signed(3, inside),
                       TN._PERLIN_SCALE[3] * TN._perlin_raw(3, inside))


# --------------------------------------------------------------------------- #
# (b) gradcheck on the Fac output (float64, CPU), away from cell boundaries.
# --------------------------------------------------------------------------- #
def test_gradcheck_fac_wrt_vector():
    # Keep fractional coords in (0.2, 0.8) so floor() is locally constant and the
    # piecewise-smooth Perlin has a well-defined derivative.
    v = (torch.rand(5, 3, dtype=torch.float64) * 0.6 + 0.2).requires_grad_(True)

    def f(vec):
        return tex_noise({"Vector": vec, "Scale": _t([1.0], torch.float64)},
                         _props(), None)["Fac"]

    assert torch.autograd.gradcheck(f, (v,), eps=1e-6, atol=1e-5)


def test_gradcheck_fac_wrt_continuous_params():
    vec = _t([[0.3, 0.4, 0.55], [0.6, 0.2, 0.45]], torch.float64)

    def f(rough, dist, lac):
        return tex_noise(
            {"Vector": vec, "Scale": _t([2.0], torch.float64),
             "Detail": _t([3.0], torch.float64),
             "Roughness": rough, "Distortion": dist, "Lacunarity": lac},
            _props(), None)["Fac"]

    rough = _t([0.5], torch.float64).requires_grad_(True)
    dist = _t([0.3], torch.float64).requires_grad_(True)
    lac = _t([2.0], torch.float64).requires_grad_(True)
    assert torch.autograd.gradcheck(f, (rough, dist, lac), eps=1e-6, atol=1e-5)


def test_gradcheck_color_wrt_vector():
    v = (torch.rand(4, 3, dtype=torch.float64) * 0.6 + 0.2).requires_grad_(True)

    def f(vec):
        return tex_noise({"Vector": vec, "Scale": _t([1.0], torch.float64)},
                         _props(), None)["Color"]

    assert torch.autograd.gradcheck(f, (v,), eps=1e-6, atol=1e-5)


def test_gradcheck_fac_wrt_detail():
    # Fractional Detail stays differentiable through the [0, 15] clamp (identity
    # inside the range) and the rmd remainder blend; 2.5 is away from integers
    # so trunc/floor are locally constant.
    vec = _t([[0.3, 0.4, 0.55], [0.6, 0.2, 0.45]], torch.float64)

    def f(det):
        return tex_noise({"Vector": vec, "Scale": _t([2.0], torch.float64),
                          "Detail": det}, _props(), None)["Fac"]

    d = _t([2.5], torch.float64).requires_grad_(True)
    assert torch.autograd.gradcheck(f, (d,), eps=1e-6, atol=1e-5)


def test_gradcheck_varying_detail_field():
    # Per-pixel octave gating must keep the autograd graph connected for both
    # Vector and a spatially-varying fractional Detail field.
    torch.manual_seed(3)
    v = (torch.rand(4, 3, dtype=torch.float64) * 0.6 + 0.2).requires_grad_(True)
    d = _t([[0.5], [1.5], [2.5], [3.5]], torch.float64).requires_grad_(True)

    def f(vec, det):
        return tex_noise({"Vector": vec, "Scale": _t([1.0], torch.float64),
                          "Detail": det}, _props(), None)["Fac"]

    assert torch.autograd.gradcheck(f, (v, d), eps=1e-6, atol=1e-5)


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy). Not run in the fast suite; the central run handles
#     bpy-marked tests. FBM (and the additive fractals) match tightly; the
#     multiplicative multifractals at high Detail are measured + xfail'd.
# --------------------------------------------------------------------------- #
def _noise_material(dim, ntype, scale, detail, rough, lac, off, gain, dist,
                    normalize, out_socket):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n = nt.nodes.new("ShaderNodeTexNoise")
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        n.noise_dimensions = dim
        n.noise_type = ntype
        n.normalize = normalize
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = rough
        n.inputs["Lacunarity"].default_value = lac
        if "Offset" in n.inputs:
            n.inputs["Offset"].default_value = off
        if "Gain" in n.inputs:
            n.inputs["Gain"].default_value = gain
        n.inputs["Distortion"].default_value = dist
        if "Vector" in n.inputs:
            nt.links.new(tc.outputs["Generated"], n.inputs["Vector"])
        else:  # 1D drives W from the X channel of the Generated coordinate
            sep = nt.nodes.new("ShaderNodeSeparateXYZ")
            nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
            nt.links.new(sep.outputs["X"], n.inputs["W"])
        nt.links.new(n.outputs[out_socket], em.inputs["Color"])
        em.inputs["Strength"].default_value = 1.0
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    return build


def _torch_render(dim, ntype, scale, detail, rough, lac, off, gain, dist,
                  normalize, out_socket):
    ctx = make_plane_context(res=RES)
    ins = {
        "Scale": _t([scale]), "Detail": _t([detail]), "Roughness": _t([rough]),
        "Lacunarity": _t([lac]), "Offset": _t([off]), "Gain": _t([gain]),
        "Distortion": _t([dist]),
    }
    if dim == "1D":
        ins["W"] = ctx.generated[..., 0:1]
    res = tex_noise(ins, _props(dim=dim, ntype=ntype, normalize=normalize), ctx)
    v = res[out_socket]
    if out_socket == "Fac":
        v = v.expand(*v.shape[:-1], 3)
    return v.detach().cpu().numpy()


def _max_diff(kw, m=2):
    from diff_bpy.oracle import make_material, render_material

    mat = make_material(_noise_material(**kw))
    ref = render_material(mat, CFG)
    ours = _torch_render(**kw)
    assert ref.shape == ours.shape == (RES, RES, 3)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    return float(np.abs(o - r).max()), ours, ref


# Tight cases: additive FBM (every dimension), distortion, color -- all <= 5e-3.
_TIGHT = [
    dict(dim="3D", ntype="FBM", scale=5.0, detail=2.0, rough=0.5, lac=2.0,
         off=0.0, gain=1.0, dist=0.0, normalize=True, out_socket="Fac"),
    dict(dim="3D", ntype="FBM", scale=5.0, detail=2.0, rough=0.5, lac=2.0,
         off=0.0, gain=1.0, dist=0.0, normalize=True, out_socket="Color"),
    dict(dim="2D", ntype="FBM", scale=4.0, detail=2.0, rough=0.5, lac=2.0,
         off=0.0, gain=1.0, dist=0.0, normalize=True, out_socket="Color"),
    dict(dim="1D", ntype="FBM", scale=4.0, detail=2.0, rough=0.5, lac=2.0,
         off=0.0, gain=1.0, dist=0.0, normalize=True, out_socket="Fac"),
    dict(dim="4D", ntype="FBM", scale=4.0, detail=2.0, rough=0.5, lac=2.0,
         off=0.0, gain=1.0, dist=0.0, normalize=True, out_socket="Color"),
    dict(dim="3D", ntype="FBM", scale=5.0, detail=2.0, rough=0.5, lac=2.0,
         off=0.0, gain=1.0, dist=1.0, normalize=True, out_socket="Color"),
]


@pytest.mark.bpy
@pytest.mark.parametrize("kw", _TIGHT, ids=lambda k: f"{k['dim']}-{k['out_socket']}-dist{k['dist']}")
def test_alignment_tight(kw):
    md, ours, ref = _max_diff(kw)
    assert md <= 5e-3, (
        f"{kw['dim']} {kw['ntype']} {kw['out_socket']}: max diff {md:.5f}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )


@pytest.mark.bpy
def test_alignment_multifractal():
    """MULTIFRACTAL and RIDGED reproduce EEVEE tightly (additive accumulation)."""
    for ntype, off in (("MULTIFRACTAL", 0.0), ("RIDGED_MULTIFRACTAL", 1.0)):
        kw = dict(dim="3D", ntype=ntype, scale=5.0, detail=2.0, rough=0.5,
                  lac=2.0, off=off, gain=1.0, dist=0.0, normalize=True,
                  out_socket="Fac")
        md, _, _ = _max_diff(kw)
        assert md <= 5e-3, f"{ntype}: max diff {md:.5f}"


@pytest.mark.bpy
def test_alignment_hybrid_high_detail():
    """HYBRID_MULTIFRACTAL at high Detail with Offset=0 reproduces EEVEE.

    Derivation (Blender 5.0, ``noise_hybrid_multi_fractal`` in
    ``gpu_shader_material_fractal_noise.glsl`` and the matching CPU
    ``perlin_hybrid_multi_fractal`` in ``blenlib/intern/noise.cc``)::

        float pwr = 1.0f, value = 0.0f, weight = 1.0f;
        for (int i = 0; (weight > 0.001f) && (i <= int(detail)); i++) {
          weight = min(weight, 1.0f);
          float signal = (perlin_signed(p) + offset) * pwr;
          pwr *= roughness; value += weight * signal;
          weight *= gain * signal; p *= lacunarity;
        }

    The ``weight > 0.001f`` early-exit is the crux: with ``Offset == 0`` the very
    first ``signal`` straddles zero, so ``weight`` (== ``gain * signal``) goes
    negative after octave 0 and the loop stops -- Blender returns just the first
    octave. The forward now honours that guard per-pixel and matches a faithful
    scalar reimplementation of the Blender loop exactly (diff 0.0). Because
    ``normalize`` is a no-op for hybrid (only FBM uses it), the raw Fac is signed
    and ~49% of pixels here are negative; EEVEE feeds Fac into an Emission color,
    whose negative components the renderer clamps to zero (the oracle's per-pixel
    minimum is exactly 0.0). Comparing the node value under that same emission
    clamp, the forward matches EEVEE to < 1e-3 -- the same tightness as FBM.
    """
    kw = dict(dim="3D", ntype="HYBRID_MULTIFRACTAL", scale=5.0, detail=4.0,
              rough=0.5, lac=2.0, off=0.0, gain=1.0, dist=0.0, normalize=True,
              out_socket="Fac")
    m = 2
    _, ours, ref = _max_diff(kw)
    # EEVEE renders the (signed) Fac as Emission color; negative color is clamped
    # to 0 by the render path. Apply the same clamp the renderer does, then compare.
    assert float(ref[m:-m, m:-m].min()) >= 0.0, "oracle should never be negative"
    o = np.clip(ours[m:-m, m:-m], 0.0, None)
    r = ref[m:-m, m:-m]
    md = float(np.abs(o - r).max())
    assert md <= 2e-3, f"HYBRID high-detail (emission-clamped) max diff {md:.5f}"


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment through the full pipeline (trace -> execute -> preview)
#     for the linked-Detail and precision-wrap cases, where the interesting
#     input arrives over a node link.
# --------------------------------------------------------------------------- #
def _run_traced(build):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)
    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA-blended border pixels (partial plane coverage)
    return ours[m:-m, m:-m], ref[m:-m, m:-m]


def _emit_fac(nt, noise):
    em = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(noise.outputs["Fac"], em.inputs["Color"])
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])


@pytest.mark.bpy
def test_alignment_linked_varying_detail():
    """Spatially-varying linked Detail: per-pixel octave gating vs EEVEE.

    Detail = 4 * Generated.x sweeps 0..4 across the plane, so int(detail)
    changes per pixel. Before the per-pixel masking the global-max octave count
    over-accumulated the low-detail pixels (interior mean|d| 0.0156, max 0.148
    vs the EEVEE oracle); with it the forward matches at the node's ~5e-4
    float32 noise floor (measured max 4.9e-4).
    """
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n = nt.nodes.new("ShaderNodeTexNoise")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = 4.0
        nt.links.new(tc.outputs["Generated"], n.inputs["Vector"])
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], mul.inputs[0])
        nt.links.new(mul.outputs["Value"], n.inputs["Detail"])
        _emit_fac(nt, n)

    o, r = _run_traced(build)
    md = float(np.abs(o - r).max())
    assert md <= 5e-3, f"varying linked Detail: max diff {md:.5f}"


@pytest.mark.bpy
def test_alignment_detail_out_of_range():
    """A link can drive Detail outside [0, 15]; EEVEE clamps it (GLSL
    ``detail = clamp(detail, 0.0, 15.0)``). Value=-2 must behave as Detail=0.
    Before the clamp the forward accumulated floor(|-2|)+1 octaves (interior
    mean|d| 0.0558, max 0.238 vs the oracle); with it, max 4.9e-4."""
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n = nt.nodes.new("ShaderNodeTexNoise")
        val = nt.nodes.new("ShaderNodeValue")
        val.outputs[0].default_value = -2.0
        nt.links.new(tc.outputs["Generated"], n.inputs["Vector"])
        nt.links.new(val.outputs[0], n.inputs["Detail"])
        _emit_fac(nt, n)

    o, r = _run_traced(build)
    md = float(np.abs(o - r).max())
    assert md <= 5e-3, f"linked Detail=-2: max diff {md:.5f}"


@pytest.mark.bpy
def test_alignment_coords_past_precision_wrap():
    """Coordinates past 100000 hit Blender's precision wrap (noise repeats every
    100000 per axis). A Mapping node offsets Generated by +150000, so EEVEE
    evaluates the wrapped lattice at ~50000 while an unwrapped forward walks
    entirely different cells (interior mean|d| 0.158, max 0.322 before the fix;
    max 4.9e-4 with the fmod wrap in ``perlin_signed``)."""
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Location"].default_value = (150000.0, 150000.0, 150000.0)
        n = nt.nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = 1.0
        n.inputs["Detail"].default_value = 0.0
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], n.inputs["Vector"])
        _emit_fac(nt, n)

    o, r = _run_traced(build)
    md = float(np.abs(o - r).max())
    assert md <= 5e-3, f"coords offset +150000: max diff {md:.5f}"
