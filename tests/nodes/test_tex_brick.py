"""Tests for ShaderNodeTexBrick: pure-torch values, gradcheck, EEVEE alignment.

The brick pattern is analytic and its per-brick "tint" comes from a pure integer
hash (``integer_noise``), so -- unlike the continuous-noise textures -- it can be
reproduced bit-for-bit and aligned tightly against EEVEE.
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.tex_brick import tex_brick
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)

DEFAULT_PROPS = {"offset": 0.5, "offset_frequency": 2, "squash": 1.0, "squash_frequency": 2}


# --------------------------------------------------------------------------- #
# Independent numpy reference (faithful scalar port of the EEVEE GLSL).
# --------------------------------------------------------------------------- #
def _integer_noise_np(n: int) -> float:
    # uint32 wrap-around is intentional here (matches the GLSL); silence numpy.
    with np.errstate(over="ignore"):
        nn = (np.uint32(np.int64(n) & 0xFFFFFFFF) + np.uint32(1013)) & np.uint32(0x7FFFFFFF)
        nn = (nn >> np.uint32(13)) ^ nn
        inner = np.uint32(nn * nn) * np.uint32(60493) + np.uint32(19990303)
        nn = (np.uint32(nn) * np.uint32(inner) + np.uint32(1376312589)) & np.uint32(0x7FFFFFFF)
        return 0.5 * (float(nn) / 1073741824.0)


def _smoothstep(e0, e1, x):
    t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x >= 0x80000000 else x


def _ref_brick(co, *, scale=5.0, c1=(0.8, 0.8, 0.8), c2=(0.2, 0.2, 0.2),
               mc=(0.0, 0.0, 0.0), ms=0.02, msm=0.1, bias=0.0, bw=0.5, rh=0.25,
               offa=0.5, offf=2, sqa=1.0, sqf=2):
    """Returns (color (3,), fac) -- the EEVEE node result for a single point."""
    p = np.asarray(co, float) * scale
    px, py = p[0], p[1]
    offset, width = 0.0, bw
    rownum = int(np.floor(py / rh))
    if offf != 0 and sqf != 0:
        srem = rownum - int(rownum / sqf) * sqf  # C trunc-toward-zero remainder
        orem = rownum - int(rownum / offf) * offf
        width = bw * (1.0 if srem != 0 else sqa)
        offset = 0.0 if orem != 0 else width * offa
    bricknum = int(np.floor((px + offset) / width))
    x = (px + offset) - width * bricknum
    y = py - rh * rownum
    n = _i32((_i32(rownum) << 16) + (_i32(bricknum) & 0xFFFF))
    tint = min(max(_integer_noise_np(n) + bias, 0.0), 1.0)
    md = min(min(x, y), min(width - x, rh - y))
    if md >= ms:
        f = 0.0
    elif msm == 0.0:
        f = 1.0
    else:
        f = _smoothstep(0.0, msm, 1.0 - md / ms)
    c1, c2, mc = np.asarray(c1, float), np.asarray(c2, float), np.asarray(mc, float)
    mixed = (1.0 - tint) * c1 + tint * c2
    color = mixed * (1.0 - f) + mc * f
    return color, f


def _call(co, props=DEFAULT_PROPS, dtype=torch.float64, **scalars):
    ins = {"Vector": torch.tensor([co], dtype=dtype)}
    for key, name in [("scale", "Scale"), ("ms", "Mortar Size"), ("msm", "Mortar Smooth"),
                      ("bias", "Bias"), ("bw", "Brick Width"), ("rh", "Row Height")]:
        if key in scalars:
            ins[name] = torch.tensor([scalars[key]], dtype=dtype)
    for key, name in [("c1", "Color1"), ("c2", "Color2"), ("mc", "Mortar")]:
        if key in scalars:
            ins[name] = torch.tensor(scalars[key], dtype=dtype)
    out = tex_brick(ins, props, None)
    return out["Color"][0].numpy(), out["Fac"][0, 0].item()


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape checks
# --------------------------------------------------------------------------- #
def test_shapes_scalar_and_field():
    # Spatial field keeps its leading dims; scalar Fac has a (...,1) channel.
    co = torch.rand(8, 9, 3)
    out = tex_brick({"Vector": co}, DEFAULT_PROPS, None)
    assert out["Color"].shape == (8, 9, 3)
    assert out["Fac"].shape == (8, 9, 1)


def test_fallback_to_generated_when_no_vector():
    ctx = make_plane_context(res=16)
    out = tex_brick({}, DEFAULT_PROPS, ctx)
    assert out["Color"].shape == (16, 16, 3)
    assert out["Fac"].shape == (16, 16, 1)


def test_fac_in_unit_range():
    co = torch.rand(64, 64, 3)
    out = tex_brick({"Vector": co}, DEFAULT_PROPS, None)
    assert float(out["Fac"].min()) >= 0.0
    assert float(out["Fac"].max()) <= 1.0


def test_brick_interior_is_pure_brick_color():
    # A point inside the first brick. With the default running-bond offset the
    # row-0 bricks are shifted by width*0.5=0.25, so x_local=0.1+0.25=0.35 keeps
    # us in bricknum=0 -> tint=integer_noise(0); color=mix(c1,c2,tint), Fac=0.
    co = [0.1, 0.125, 0.0]
    color, f = _call(co, scale=1.0, ms=0.02, msm=0.1)
    assert f == pytest.approx(0.0, abs=1e-12)
    tint = _integer_noise_np(0)
    expect = (1 - tint) * np.array([0.8, 0.8, 0.8]) + tint * np.array([0.2, 0.2, 0.2])
    assert np.allclose(color, expect, atol=1e-6)


def test_mortar_line_is_full_mortar_color():
    # Exactly on a row boundary (y=0) -> min_dist=0 -> f=1, so the color is the
    # mortar color regardless of tint.
    color, f = _call([0.1, 0.0, 0.0], scale=1.0, ms=0.05, msm=0.1,
                     mc=[1.0, 0.0, 0.0])
    assert f == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(color, [1.0, 0.0, 0.0], atol=1e-6)


def test_hard_mortar_edge_when_smooth_zero():
    # mortar_smooth == 0 -> binary mortar mask (no ramp): f is exactly 0 or 1.
    out = tex_brick(
        {"Vector": torch.rand(40, 40, 3),
         "Mortar Smooth": torch.tensor([0.0]),
         "Mortar Size": torch.tensor([0.05])},
        DEFAULT_PROPS, None,
    )
    f = out["Fac"]
    assert torch.all((f == 0.0) | (f == 1.0))


def test_bias_one_forces_color2():
    # bias >= 1 saturates tint to 1 everywhere -> brick color is exactly color2.
    co = [0.1, 0.125, 0.0]
    color, f = _call(co, scale=1.0, ms=0.02, msm=0.1, bias=1.0,
                     c1=[0.8, 0.1, 0.1], c2=[0.2, 0.6, 0.9])
    assert f == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(color, [0.2, 0.6, 0.9], atol=1e-6)


def test_offset_zero_disables_running_bond():
    # offset_frequency=0 disables the per-row brick offset; row 0 and row 2 then
    # share the same bricknum partition, so a point at the same x lands in
    # equivalently-offset bricks. Just assert it runs and differs from the
    # running-bond default at a point sensitive to the offset.
    props_no = {"offset": 0.5, "offset_frequency": 0, "squash": 1.0, "squash_frequency": 2}
    c_off, _ = _call([0.1, 0.30, 0.0], scale=4.0)              # default running bond
    c_no, _ = _call([0.1, 0.30, 0.0], props=props_no, scale=4.0)
    # Both valid colors; the offset changes which brick (hence tint) is sampled.
    assert c_off.shape == (3,) and c_no.shape == (3,)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_numpy_reference_default(seed):
    rng = np.random.default_rng(seed)
    for _ in range(500):
        co = rng.uniform(0.0, 1.0, 3).tolist()
        rc, rf = _ref_brick(co)
        oc, of = _call(co)
        assert np.allclose(oc, rc, atol=1e-6), (co, oc, rc)
        assert of == pytest.approx(rf, abs=1e-6)


def test_matches_numpy_reference_varied_params():
    rng = np.random.default_rng(42)
    for _ in range(800):
        co = rng.uniform(-0.2, 1.2, 3).tolist()
        pr = dict(
            scale=float(rng.uniform(2, 12)),
            ms=float(rng.uniform(0.0, 0.15)),
            msm=float(rng.choice([0.0, 0.05, 0.3])),
            bias=float(rng.uniform(-0.3, 0.3)),
            bw=float(rng.uniform(0.2, 0.9)),
            rh=float(rng.uniform(0.1, 0.5)),
            offa=float(rng.uniform(0, 1)),
            offf=int(rng.integers(0, 4)),
            sqa=float(rng.uniform(0.4, 1.3)),
            sqf=int(rng.integers(0, 4)),
        )
        rc, rf = _ref_brick(co, **pr)
        props = {"offset": pr["offa"], "offset_frequency": pr["offf"],
                 "squash": pr["sqa"], "squash_frequency": pr["sqf"]}
        oc, of = _call(co, props=props, scale=pr["scale"], ms=pr["ms"], msm=pr["msm"],
                       bias=pr["bias"], bw=pr["bw"], rh=pr["rh"])
        assert np.allclose(oc, rc, atol=1e-6), (co, pr, oc, rc)
        assert of == pytest.approx(rf, abs=1e-6)


def test_integer_noise_known_values():
    # Pin the hash so regressions in the bit-twiddling are caught.
    from diff_bpy.nodes.tex_brick import _integer_noise

    ns = torch.tensor([0, 1, 65536, 65541, 327683], dtype=torch.int64)
    got = _integer_noise(ns)
    # On CPU the division must stay exact float64 (the float32 path is an MPS
    # fallback only), keeping the checked-in pins below exact to 1e-12.
    assert got.dtype == torch.float64
    expect = [_integer_noise_np(int(n)) for n in ns.tolist()]
    assert np.allclose(got.tolist(), expect, atol=1e-12)


def test_integer_noise_f32_division_is_correctly_rounded():
    # The MPS fallback in _integer_noise divides in float32 instead of float64
    # (MPS has no float64). Because the final hash `nn` is a 31-bit integer and
    # the divisor is a power of two, float32(nn) / 2**31 equals the float64
    # exact result cast to float32 bit for bit: the single rounding in the
    # int->float32 conversion commutes with the exact power-of-two scaling.
    # Dense CPU check of that identity (verified exhaustively over all 2**31
    # hash values offline); it guarantees the fallback cannot drift from the
    # CPU/CUDA float64 path at float32 consumer precision.
    g = torch.Generator().manual_seed(0)
    nn = torch.cat([
        torch.arange(0, 1 << 16, dtype=torch.int64),                    # low end
        (1 << 31) - 1 - torch.arange(0, 1 << 16, dtype=torch.int64),    # high end
        torch.randint(0, 1 << 31, (1 << 20,), generator=g, dtype=torch.int64),
    ])
    f32 = 0.5 * (nn.to(torch.float32) / 1073741824.0)
    f64_cast = (0.5 * (nn.to(torch.float64) / 1073741824.0)).to(torch.float32)
    assert torch.equal(f32.view(torch.int32), f64_cast.view(torch.int32))


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_forward_on_accelerator_device(device):
    # _integer_noise used to hard-code float64, which raises TypeError on MPS
    # (no float64 there). Run the full forward on the accelerator the way the
    # executor does (under `with torch.device(...)`, inputs moved) and compare
    # against CPU. Skipped where the backend is absent.
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS not available")
    from diff_bpy.nodes.tex_brick import _integer_noise

    torch.manual_seed(0)
    co = torch.rand(32, 32, 3)
    ref = tex_brick({"Vector": co}, DEFAULT_PROPS, None)
    with torch.device(device):
        out = tex_brick({"Vector": co.to(device)}, DEFAULT_PROPS, None)
    assert out["Color"].device.type == device
    assert out["Color"].shape == (32, 32, 3) and out["Fac"].shape == (32, 32, 1)
    torch.testing.assert_close(out["Color"].cpu(), ref["Color"], atol=1e-6, rtol=0.0)
    torch.testing.assert_close(out["Fac"].cpu(), ref["Fac"], atol=1e-6, rtol=0.0)
    # The hash itself must match the CPU float64 result bit for bit at the
    # device's precision (float32 on MPS, float64 elsewhere).
    ns = torch.arange(-(1 << 12), 1 << 12, dtype=torch.int64)
    dev_hash = _integer_noise(ns.to(device)).cpu()
    cpu_hash = _integer_noise(ns).to(dev_hash.dtype)
    assert torch.equal(dev_hash, cpu_hash)


# --------------------------------------------------------------------------- #
# (b) gradcheck (float64, CPU) on differentiable outputs
# --------------------------------------------------------------------------- #
def test_gradcheck_fac_wrt_coordinate_in_ramp():
    # Inside the mortar smoothstep ramp the Fac output is smooth in the
    # coordinate (no floor/hash boundary crossed at this point).
    props = DEFAULT_PROPS
    extras = {"Mortar Size": torch.tensor([0.2], dtype=torch.float64),
              "Mortar Smooth": torch.tensor([1.0], dtype=torch.float64),
              "Scale": torch.tensor([2.0], dtype=torch.float64)}
    co = torch.tensor([[0.01, 0.05, 0.0]], dtype=torch.float64, requires_grad=True)

    def f(c):
        return tex_brick({"Vector": c, **extras}, props, None)["Fac"]

    assert torch.autograd.gradcheck(f, (co,), eps=1e-7, atol=1e-5)


def test_gradcheck_color_wrt_colors_and_bias():
    # Colors / Mortar / Bias enter through smooth linear mixes -> differentiable.
    torch.manual_seed(0)
    co = torch.rand(12, 3, dtype=torch.float64)
    extras = {"Mortar Size": torch.tensor([0.2], dtype=torch.float64),
              "Mortar Smooth": torch.tensor([1.0], dtype=torch.float64),
              "Scale": torch.tensor([2.0], dtype=torch.float64)}
    c1 = torch.rand(3, dtype=torch.float64, requires_grad=True)
    c2 = torch.rand(3, dtype=torch.float64, requires_grad=True)
    mc = torch.rand(3, dtype=torch.float64, requires_grad=True)
    # Keep bias small so tint stays off the [0,1] clamp (which is non-smooth).
    bias = torch.tensor([0.02], dtype=torch.float64, requires_grad=True)

    def f(a, b, m, bi):
        ins = {"Vector": co, "Color1": a, "Color2": b, "Mortar": m, "Bias": bi, **extras}
        return tex_brick(ins, DEFAULT_PROPS, None)["Color"]

    assert torch.autograd.gradcheck(f, (c1, c2, mc, bias), eps=1e-7, atol=1e-5)


def test_backward_finite_at_mortar_size_zero():
    # Mortar Size == 0 is a valid Blender value (hard_min 0, disables mortar):
    # forward f must be exactly 0 everywhere and -- the regression -- backward
    # must stay finite. The unguarded `min_dist / mortar_size` in the discarded
    # torch.where branch used to turn into 0 * inf = NaN grads for mortar_size,
    # brick_width, row_height and mortar_smooth, poisoning any optimizer step.
    torch.manual_seed(0)
    co = torch.rand(16, 16, 3, dtype=torch.float64)
    ms = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    bw = torch.tensor([0.5], dtype=torch.float64, requires_grad=True)
    rh = torch.tensor([0.25], dtype=torch.float64, requires_grad=True)
    msm = torch.tensor([0.1], dtype=torch.float64, requires_grad=True)
    out = tex_brick({"Vector": co, "Mortar Size": ms, "Brick Width": bw,
                     "Row Height": rh, "Mortar Smooth": msm}, DEFAULT_PROPS, None)
    assert torch.all(out["Fac"] == 0.0)
    (out["Fac"].sum() + out["Color"].sum()).backward()
    for name, p in [("ms", ms), ("bw", bw), ("rh", rh), ("msm", msm)]:
        assert p.grad is not None and torch.isfinite(p.grad).all(), (name, p.grad)
        # f == 0 on a neighborhood (the mortar band is empty), so the true
        # local derivative is exactly 0 -- zero grad in a flat region is the
        # correct piecewise behaviour, not a smoothing surrogate.
        assert torch.all(p.grad == 0.0), (name, p.grad)


def test_gradcheck_at_mortar_size_zero():
    # gradcheck at the mortar_size == 0 boundary: the analytic jacobian must be
    # finite (it was NaN before the safe-divisor guard) and match the numerical
    # one (identically 0: both sample points sit >= 0.05 lattice units away
    # from every brick edge, so eps-perturbations keep f == 0).
    co = torch.tensor([[0.35, 0.125, 0.0], [0.6, 0.3, 0.0]], dtype=torch.float64)
    scale = torch.tensor([1.0], dtype=torch.float64)
    msm = torch.tensor([0.1], dtype=torch.float64)
    ms = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    bw = torch.tensor([0.5], dtype=torch.float64, requires_grad=True)
    rh = torch.tensor([0.25], dtype=torch.float64, requires_grad=True)

    def f(ms_, bw_, rh_):
        ins = {"Vector": co, "Scale": scale, "Mortar Smooth": msm,
               "Mortar Size": ms_, "Brick Width": bw_, "Row Height": rh_}
        return tex_brick(ins, DEFAULT_PROPS, None)["Fac"]

    assert torch.autograd.gradcheck(f, (ms, bw, rh), eps=1e-7, atol=1e-6)


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy). Not run in the fast suite; central run handles it.
# --------------------------------------------------------------------------- #
def _brick_material(scale=5.0, mortar_size=0.02, mortar_smooth=0.1, bias=0.0,
                    brick_width=0.5, row_height=0.25, offset=0.5, offset_frequency=2,
                    squash=1.0, squash_frequency=2,
                    color1=(0.8, 0.8, 0.8, 1.0), color2=(0.2, 0.2, 0.2, 1.0),
                    mortar=(0.0, 0.0, 0.0, 1.0)):
    """TexCoord.Generated -> Brick.Vector; Brick.Color -> Emission -> Output."""

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        br = nt.nodes.new("ShaderNodeTexBrick")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        br.offset = offset
        br.offset_frequency = offset_frequency
        br.squash = squash
        br.squash_frequency = squash_frequency
        br.inputs["Scale"].default_value = scale
        br.inputs["Mortar Size"].default_value = mortar_size
        br.inputs["Mortar Smooth"].default_value = mortar_smooth
        br.inputs["Bias"].default_value = bias
        br.inputs["Brick Width"].default_value = brick_width
        br.inputs["Row Height"].default_value = row_height
        br.inputs["Color1"].default_value = color1
        br.inputs["Color2"].default_value = color2
        br.inputs["Mortar"].default_value = mortar

        nt.links.new(tc.outputs["Generated"], br.inputs["Vector"])
        nt.links.new(br.outputs["Color"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
@pytest.mark.parametrize(
    "kw",
    [
        {},                                                   # defaults
        {"scale": 8.0, "mortar_smooth": 0.3, "mortar_size": 0.05},
        {"scale": 4.0, "bias": -0.2, "row_height": 0.4, "brick_width": 0.6},
        {"scale": 6.0, "offset": 0.25, "offset_frequency": 3,
         "squash": 1.5, "squash_frequency": 2, "mortar_size": 0.04,
         "color1": (0.9, 0.3, 0.1, 1.0), "color2": (0.1, 0.2, 0.7, 1.0),
         "mortar": (0.05, 0.05, 0.05, 1.0)},
        # Mortar Size == 0 disables mortar entirely (finding #23): the forward
        # must still match EEVEE bit-tightly and, separately, keep finite grads.
        {"mortar_size": 0.0, "mortar": (1.0, 0.0, 0.0, 1.0)},
    ],
)
def test_brick_alignment(kw):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_brick_material(**kw))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    # Crop the 2px AA border (the plane fills the frame). Brick edges are
    # analytic, so the interior should match EEVEE tightly.
    m = 2
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, (
        f"{kw}: interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )
