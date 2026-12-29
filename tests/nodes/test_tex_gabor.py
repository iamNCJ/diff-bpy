"""Tests for ShaderNodeTexGabor: pure-torch values, gradcheck, EEVEE alignment.

Gabor is a noise-based texture, but its random basis is Blender's float-bit
Jenkins hash, which we reproduce bit-for-bit. We pin the hash and the full
Value/Phase/Intensity against an independent pure-python transcription of
Blender's ``noise.cc`` algorithm (2D) and the EEVEE GLSL hash permutation (3D).
Because the basis is reproduced exactly, the EEVEE alignment is actually tight
(asserted ``atol <= 5e-3``; in practice the only error is EEVEE's half-float
framebuffer quantization, ~5e-4 -- the same as the analytic textures).

The 3D kernel-centre hash uses EEVEE's *GLSL* float4->float3 permutation
``(xyzw, zxwy, wzyx)`` (``gpu_shader_common_hash``), which differs from the CPU
``noise.cc`` permutation; EEVEE is the render oracle, so the GLSL order is the
correct target. This is verified below against the GLSL-order reference.
"""

import math
import struct

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.tex_gabor import (
    _STD_2D,
    _STD_3D,
    _gabor_noise_2d,
    _gabor_noise_3d,
    _hash_f3_to_f,
    _hash_f4_to_f,
    _orientation_3d,
    _outputs,
    tex_gabor,
)
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)
_PI = math.pi
_TWO_PI = 2.0 * math.pi


# --------------------------------------------------------------------------- #
# Independent pure-python reference for Blender's float-bit Jenkins hash and the
# full Gabor value. Pins the noise basis bit-for-bit.
# --------------------------------------------------------------------------- #
_M = 0xFFFFFFFF


def _rot(x, k):
    return ((x << k) | (x >> (32 - k))) & _M


def _final(a, b, c):
    a &= _M; b &= _M; c &= _M
    c = (c ^ b) & _M; c = (c - _rot(b, 14)) & _M
    a = (a ^ c) & _M; a = (a - _rot(c, 11)) & _M
    b = (b ^ a) & _M; b = (b - _rot(a, 25)) & _M
    c = (c ^ b) & _M; c = (c - _rot(b, 16)) & _M
    a = (a ^ c) & _M; a = (a - _rot(c, 4)) & _M
    b = (b ^ a) & _M; b = (b - _rot(a, 14)) & _M
    c = (c ^ b) & _M; c = (c - _rot(b, 24)) & _M
    return a, b, c


def _mix(a, b, c):
    a = (a - c) & _M; a = (a ^ _rot(c, 4)) & _M; c = (c + b) & _M
    b = (b - a) & _M; b = (b ^ _rot(a, 6)) & _M; a = (a + c) & _M
    c = (c - b) & _M; c = (c ^ _rot(b, 8)) & _M; b = (b + a) & _M
    a = (a - c) & _M; a = (a ^ _rot(c, 16)) & _M; c = (c + b) & _M
    b = (b - a) & _M; b = (b ^ _rot(a, 19)) & _M; a = (a + c) & _M
    c = (c - b) & _M; c = (c ^ _rot(b, 4)) & _M; b = (b + a) & _M
    return a, b, c


def _f2u(f):
    return struct.unpack("<I", struct.pack("<f", float(f)))[0]


def _hash3(x, y, z):
    init = (0xDEADBEEF + (3 << 2) + 13) & _M
    a = b = c = init
    c = (c + (_f2u(z) & _M)) & _M
    b = (b + (_f2u(y) & _M)) & _M
    a = (a + (_f2u(x) & _M)) & _M
    _, _, c = _final(a, b, c)
    return c


def _hash4(x, y, z, w):
    init = (0xDEADBEEF + (4 << 2) + 13) & _M
    a = b = c = init
    a = (a + (_f2u(x) & _M)) & _M
    b = (b + (_f2u(y) & _M)) & _M
    c = (c + (_f2u(z) & _M)) & _M
    a, b, c = _mix(a, b, c)
    a = (a + (_f2u(w) & _M)) & _M
    _, _, c = _final(a, b, c)
    return c


def _h3f(x, y, z):
    return _hash3(x, y, z) / float(_M)


def _h3f2(x, y, z):
    return (_h3f(x, y, z), _h3f(z, x, y))


def _h4f(x, y, z, w):
    return _hash4(x, y, z, w) / float(_M)


def _h4f2(x, y, z, w):
    return (_h4f(x, y, z, w), _h4f(z, x, w, y))


def _h4f3(x, y, z, w):
    # EEVEE GLSL hash_vec4_to_vec3 permutation: (xyzw, zxwy, wzyx).
    return (_h4f(x, y, z, w), _h4f(z, x, w, y), _h4f(w, z, y, x))


def _kernel2d(px, py, freq, orient):
    r2 = px * px + py * py
    win = math.exp(-_PI * r2) * (0.5 + 0.5 * math.cos(_PI * r2))
    fx, fy = freq * math.cos(orient), freq * math.sin(orient)
    ang = _TWO_PI * (px * fx + py * fy)
    return win * math.cos(ang), win * math.sin(ang)


def _ref_gabor2d(cx, cy, freq, iso, base):
    fcx, fcy = math.floor(cx), math.floor(cy)
    lx, ly = cx - fcx, cy - fcy
    sre = sim = 0.0
    for j in (-1, 0, 1):
        for i in (-1, 0, 1):
            ccx, ccy = fcx + i, fcy + j
            pcx, pcy = lx - i, ly - j
            for q in range(8):
                h = _h3f(float(ccx), float(ccy), float(q * 3))
                orient = base + (h - 0.5) * _PI * iso
                kcx, kcy = _h3f2(float(ccx), float(ccy), float(q * 3 + 1))
                px, py = pcx - kcx, pcy - kcy
                hw = _h3f(float(ccx), float(ccy), float(q * 3 + 2))
                w = -1.0 if hw < 0.5 else 1.0
                if px * px + py * py >= 1.0:
                    continue
                re, im = _kernel2d(px, py, freq, orient)
                sre += w * re
                sim += w * im
    return sre, sim


def _ref_orient3d(base, iso, cx, cy, cz, q):
    # Blender's compute_3d_orientation: early return BEFORE the spherical
    # round-trip when isotropy == 0 (the round-trip is not the identity on the
    # y == 0, x < 0 half-plane, so this is semantic).
    if iso == 0.0:
        return base
    ox, oy, oz = base
    incl = math.acos(max(-1.0, min(1.0, oz)))
    # GLSL/C++ sign(): sign(0) == 0 (NOT +1), verified in the bpy 5.1.2 GLSL.
    sign_oy = float(oy > 0) - float(oy < 0)
    azim = sign_oy * math.acos(max(-1.0, min(1.0, ox / math.hypot(ox, oy))))
    ra, rb = _h4f2(float(cx), float(cy), float(cz), float(q * 3))
    incl += ra * _PI * iso
    azim += rb * _PI * iso
    return (math.sin(incl) * math.cos(azim), math.sin(incl) * math.sin(azim), math.cos(incl))


def _kernel3d(px, py, pz, freq, od):
    r2 = px * px + py * py + pz * pz
    win = math.exp(-_PI * r2) * (0.5 + 0.5 * math.cos(_PI * r2))
    fx, fy, fz = freq * od[0], freq * od[1], freq * od[2]
    ang = _TWO_PI * (px * fx + py * fy + pz * fz)
    return win * math.cos(ang), win * math.sin(ang)


def _ref_gabor3d(cx, cy, cz, freq, iso, base):
    fcx, fcy, fcz = math.floor(cx), math.floor(cy), math.floor(cz)
    lx, ly, lz = cx - fcx, cy - fcy, cz - fcz
    sre = sim = 0.0
    for k in (-1, 0, 1):
        for j in (-1, 0, 1):
            for i in (-1, 0, 1):
                ccx, ccy, ccz = fcx + i, fcy + j, fcz + k
                pcx, pcy, pcz = lx - i, ly - j, lz - k
                for q in range(8):
                    od = _ref_orient3d(base, iso, ccx, ccy, ccz, q)
                    kc = _h4f3(float(ccx), float(ccy), float(ccz), float(q * 3 + 1))
                    px, py, pz = pcx - kc[0], pcy - kc[1], pcz - kc[2]
                    hw = _h4f(float(ccx), float(ccy), float(ccz), float(q * 3 + 2))
                    w = -1.0 if hw < 0.5 else 1.0
                    if px * px + py * py + pz * pz >= 1.0:
                        continue
                    re, im = _kernel3d(px, py, pz, freq, od)
                    sre += w * re
                    sim += w * im
    return sre, sim


def _ref_outputs(re, im, std):
    norm = 6.0 * std
    value = (im / norm) * 0.5 + 0.5
    phase = (math.atan2(im, re) + _PI) / _TWO_PI
    intensity = math.hypot(re, im) / norm
    return value, phase, intensity


# --------------------------------------------------------------------------- #
# (a.0) Hash basis reproduced bit-for-bit.
# --------------------------------------------------------------------------- #
def test_hash_f3_to_f_matches_reference():
    pts = [(0.0, 0.0, 0.0), (1.0, 2.0, 3.0), (-1.0, 5.0, -7.0),
           (123.0, -456.0, 789.0), (0.0, 1.0, 21.0)]
    for x, y, z in pts:
        ref = _h3f(x, y, z)
        got = _hash_f3_to_f(torch.tensor([x], dtype=torch.float64),
                            torch.tensor([y], dtype=torch.float64),
                            torch.tensor([z], dtype=torch.float64),
                            torch.float64, "cpu").item()
        assert abs(got - ref) < 1e-12, (x, y, z, got, ref)


def test_hash_f4_to_f_matches_reference():
    pts = [(0.0, 1.0, 2.0, 3.0), (5.0, -3.0, 7.0, 1.0), (10.0, 20.0, 30.0, 4.0)]
    for x, y, z, w in pts:
        ref = _h4f(x, y, z, w)
        got = _hash_f4_to_f(torch.tensor([x], dtype=torch.float64),
                            torch.tensor([y], dtype=torch.float64),
                            torch.tensor([z], dtype=torch.float64),
                            torch.tensor([w], dtype=torch.float64),
                            torch.float64, "cpu").item()
        assert abs(got - ref) < 1e-12, (x, y, z, w, got, ref)


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape checks.
# --------------------------------------------------------------------------- #
def test_output_keys_and_shapes():
    ctx = make_plane_context(res=8)
    out = tex_gabor({"Scale": torch.tensor([5.0])}, {"gabor_type": "2D"}, ctx)
    assert set(out) == {"Value", "Phase", "Intensity"}
    for k in out:
        assert out[k].shape == (8, 8, 1), (k, out[k].shape)


def test_field_shapes_3d():
    field = torch.rand(6, 7, 3)
    out = tex_gabor({"Vector": field, "Scale": torch.tensor([4.0])},
                    {"gabor_type": "3D"}, None)
    for k in ("Value", "Phase", "Intensity"):
        assert out[k].shape == (6, 7, 1)


def test_value_phase_in_unit_interval():
    field = torch.rand(300, 3, dtype=torch.float64) * 4 - 2
    for gtype in ("2D", "3D"):
        out = tex_gabor({"Vector": field, "Scale": torch.tensor([3.0], dtype=torch.float64)},
                        {"gabor_type": gtype}, None)
        assert float(out["Value"].min()) >= -1e-9
        assert float(out["Value"].max()) <= 1.0 + 1e-9
        assert float(out["Phase"].min()) >= -1e-9
        assert float(out["Phase"].max()) <= 1.0 + 1e-9
        assert float(out["Intensity"].min()) >= -1e-9


def test_value_phase_intensity_identity():
    # Blender's decomposition: Value = Intensity * sin(Phase*2pi - pi) * 0.5 + 0.5
    # (the imaginary part of the phasor written in magnitude/angle form).
    field = torch.rand(64, 3, dtype=torch.float64)
    for gtype in ("2D", "3D"):
        out = tex_gabor({"Vector": field, "Scale": torch.tensor([4.0], dtype=torch.float64)},
                        {"gabor_type": gtype}, None)
        v = out["Value"].squeeze(-1)
        p = out["Phase"].squeeze(-1)
        i = out["Intensity"].squeeze(-1)
        recon = i * torch.sin(p * _TWO_PI - _PI) * 0.5 + 0.5
        assert torch.allclose(v, recon, atol=1e-9)


@pytest.mark.parametrize("freq,aniso,base", [(2.0, 1.0, _PI / 4),
                                             (3.5, 0.0, 0.3),
                                             (1.2, 0.5, -0.7)])
def test_matches_python_reference_2d(freq, aniso, base):
    rng = np.random.default_rng(7)
    v = rng.uniform(-1.5, 1.5, (20, 3))
    scale = 5.0
    iso = 1.0 - min(max(aniso, 0.0), 1.0)
    out = tex_gabor(
        {"Vector": torch.tensor(v, dtype=torch.float64),
         "Scale": torch.tensor([scale], dtype=torch.float64),
         "Frequency": torch.tensor([freq], dtype=torch.float64),
         "Anisotropy": torch.tensor([aniso], dtype=torch.float64),
         "Orientation 2D": torch.tensor([base], dtype=torch.float64)},
        {"gabor_type": "2D"}, None)
    gv = out["Value"].squeeze(-1).numpy()
    gp = out["Phase"].squeeze(-1).numpy()
    gi = out["Intensity"].squeeze(-1).numpy()
    for n in range(v.shape[0]):
        cx, cy = v[n, 0] * scale, v[n, 1] * scale
        sre, sim = _ref_gabor2d(cx, cy, max(0.001, freq), iso, base)
        rv, rp, ri = _ref_outputs(sre, sim, _STD_2D)
        assert abs(gv[n] - rv) < 1e-10, ("value", gv[n], rv)
        assert abs(gp[n] - rp) < 1e-10, ("phase", gp[n], rp)
        assert abs(gi[n] - ri) < 1e-10, ("intensity", gi[n], ri)


@pytest.mark.parametrize("freq,aniso,o3", [
    (2.0, 1.0, (math.sqrt(2.0), math.sqrt(2.0), 0.0)),
    (3.0, 0.0, (math.sqrt(2.0), math.sqrt(2.0), 0.0)),
    (1.5, 0.6, (math.sqrt(2.0), math.sqrt(2.0), 0.0)),
    # y == 0, x < 0 half-plane: the spherical round-trip is NOT the identity
    # there (sign(0) == 0), so these exercise Blender's isotropy==0 early
    # return (aniso=1.0) and the sign(0)-collapsed round-trip (aniso=0.5).
    (2.0, 1.0, (-1.0, 0.0, 0.0)),
    (2.0, 1.0, (-0.6, 0.0, 0.8)),
    (2.0, 0.5, (-1.0, 0.0, 0.0)),
])
def test_matches_python_reference_3d(freq, aniso, o3):
    rng = np.random.default_rng(13)
    v = rng.uniform(-1.0, 1.0, (16, 3))
    scale = 5.0
    iso = 1.0 - min(max(aniso, 0.0), 1.0)
    o3 = np.array(o3)
    base = tuple(o3 / np.linalg.norm(o3))
    out = tex_gabor(
        {"Vector": torch.tensor(v, dtype=torch.float64),
         "Scale": torch.tensor([scale], dtype=torch.float64),
         "Frequency": torch.tensor([freq], dtype=torch.float64),
         "Anisotropy": torch.tensor([aniso], dtype=torch.float64),
         "Orientation 3D": torch.tensor(list(o3), dtype=torch.float64)},
        {"gabor_type": "3D"}, None)
    gv = out["Value"].squeeze(-1).numpy()
    for n in range(v.shape[0]):
        cx, cy, cz = v[n] * scale
        sre, sim = _ref_gabor3d(cx, cy, cz, max(0.001, freq), iso, base)
        rv, _, _ = _ref_outputs(sre, sim, _STD_3D)
        assert abs(gv[n] - rv) < 1e-10, (gv[n], rv)


def test_anisotropy_changes_output():
    field = torch.rand(40, 3, dtype=torch.float64)
    a0 = tex_gabor({"Vector": field, "Scale": torch.tensor([4.0], dtype=torch.float64),
                    "Anisotropy": torch.tensor([0.0], dtype=torch.float64)},
                   {"gabor_type": "2D"}, None)["Value"]
    a1 = tex_gabor({"Vector": field, "Scale": torch.tensor([4.0], dtype=torch.float64),
                    "Anisotropy": torch.tensor([1.0], dtype=torch.float64)},
                   {"gabor_type": "2D"}, None)["Value"]
    assert not torch.allclose(a0, a1)


def test_frequency_clamped_to_min():
    # Frequency is clamped to >= 0.001 (Blender ``sanitized_frequency``).
    field = torch.rand(20, 3, dtype=torch.float64)
    z = tex_gabor({"Vector": field, "Scale": torch.tensor([4.0], dtype=torch.float64),
                   "Frequency": torch.tensor([0.0], dtype=torch.float64)},
                  {"gabor_type": "2D"}, None)["Value"]
    c = tex_gabor({"Vector": field, "Scale": torch.tensor([4.0], dtype=torch.float64),
                   "Frequency": torch.tensor([0.001], dtype=torch.float64)},
                  {"gabor_type": "2D"}, None)["Value"]
    assert torch.allclose(z, c, atol=1e-12)


def test_unconnected_vector_falls_back_to_generated():
    ctx = make_plane_context(res=8)
    out = tex_gabor({"Scale": torch.tensor([3.0])}, {"gabor_type": "2D"}, ctx)
    explicit = tex_gabor({"Vector": ctx.generated, "Scale": torch.tensor([3.0])},
                         {"gabor_type": "2D"}, ctx)
    assert out["Value"].shape == (8, 8, 1)
    assert torch.allclose(out["Value"], explicit["Value"])


def test_linked_zero_vector_is_origin_coordinate():
    # A linked constant (3,)-(0,0,0) is a legitimate coordinate (e.g. a default
    # CombineXYZ): EEVEE evaluates the texture at the origin and outputs one
    # uniform value. Unconnected is detected via *absent* input only (the
    # tracer leaves unconnected Tex* Vector sockets unbound).
    ctx = make_plane_context(res=8)
    out = tex_gabor({"Vector": torch.zeros(3, dtype=torch.float64),
                     "Scale": torch.tensor([5.0], dtype=torch.float64)},
                    {"gabor_type": "2D"}, ctx)["Value"]
    # Uniform, equal to the independent python reference at the origin with
    # the socket defaults (freq=2, aniso=1 -> iso=0, orientation 2D = pi/4).
    sre, sim = _ref_gabor2d(0.0, 0.0, 2.0, 0.0, _PI / 4)
    rv, _, _ = _ref_outputs(sre, sim, _STD_2D)
    assert float(out.min()) == float(out.max())
    assert abs(float(out.max()) - rv) < 1e-10
    # ... and it is NOT the spatially-varying Generated fallback.
    gen = tex_gabor({"Scale": torch.tensor([5.0], dtype=torch.float64)},
                    {"gabor_type": "2D"}, ctx)["Value"]
    assert not torch.allclose(out.expand_as(gen).to(gen.dtype), gen)


def test_zero_vector_field_is_real_coordinate():
    # A spatial (H,W,3) all-zero field is likewise a real coordinate.
    ctx = make_plane_context(res=4)
    zeros_field = torch.zeros(4, 4, 3)
    out = tex_gabor({"Vector": zeros_field, "Scale": torch.tensor([5.0])},
                    {"gabor_type": "2D"}, ctx)
    # All pixels share coordinate (0,0,0) -> identical value, and it is NOT the
    # spatially-varying Generated result.
    assert torch.allclose(out["Value"], out["Value"][0, 0].expand_as(out["Value"]))
    gen = tex_gabor({"Vector": ctx.generated, "Scale": torch.tensor([5.0])},
                    {"gabor_type": "2D"}, ctx)["Value"]
    assert not torch.allclose(out["Value"], gen)


# --------------------------------------------------------------------------- #
# (a.1) 3D orientation semantics (Blender's compute_3d_orientation).
# --------------------------------------------------------------------------- #
def test_orientation_3d_verbatim_at_isotropy_zero():
    # isotropy == 0 (Anisotropy = 1, the socket default) early-returns the
    # orientation verbatim -- including the y == 0, x < 0 half-plane where the
    # spherical round-trip would flip the direction to +x.
    cx = torch.tensor([2.0], dtype=torch.float64)
    iso = torch.tensor([0.0], dtype=torch.float64)
    for base in ((-1.0, 0.0, 0.0), (-0.6, 0.0, 0.8), (0.0, 0.0, 1.0),
                 (0.0, 0.0, -1.0), (0.6, -0.8, 0.0)):
        bd = torch.tensor(base, dtype=torch.float64)
        got = _orientation_3d(bd, iso, cx, cx, cx, 0, torch.float64, "cpu")
        assert torch.allclose(got, bd.expand_as(got), atol=0.0), (base, got)


def test_orientation_3d_per_element_isotropy_field():
    # GLSL evaluates the early return per shading point: a mixed isotropy
    # field must select verbatim / round-trip per element.
    bd = torch.tensor([-1.0, 0.0, 0.0], dtype=torch.float64)
    cx = torch.tensor([2.0, 2.0], dtype=torch.float64)
    iso = torch.tensor([0.0, 0.5], dtype=torch.float64)
    got = _orientation_3d(bd, iso, cx, cx, cx, 0, torch.float64, "cpu")
    ref0 = _ref_orient3d((-1.0, 0.0, 0.0), 0.0, 2.0, 2.0, 2.0, 0)
    ref1 = _ref_orient3d((-1.0, 0.0, 0.0), 0.5, 2.0, 2.0, 2.0, 0)
    assert torch.allclose(got[0], torch.tensor(ref0, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(got[1], torch.tensor(ref1, dtype=torch.float64), atol=1e-12)


def test_orientation_3d_mirror_identity_at_anisotropy_one():
    # With isotropy == 0 the phasor angle flips sign under o -> -o, so
    # Value(-o) == 1 - Value(o) and Intensity is unchanged (exact identity).
    v = torch.rand(40, 3, dtype=torch.float64)
    common = {"Scale": torch.tensor([5.0], dtype=torch.float64),
              "Anisotropy": torch.tensor([1.0], dtype=torch.float64)}
    neg = tex_gabor({"Vector": v, **common,
                     "Orientation 3D": torch.tensor([-1.0, 0.0, 0.0], dtype=torch.float64)},
                    {"gabor_type": "3D"}, None)
    pos = tex_gabor({"Vector": v, **common,
                     "Orientation 3D": torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)},
                    {"gabor_type": "3D"}, None)
    assert torch.allclose(neg["Value"], 1.0 - pos["Value"], atol=1e-12)
    assert torch.allclose(neg["Intensity"], pos["Intensity"], atol=1e-12)
    # The buggy round-trip mapped (-1,0,0) to (+1,0,0): outputs must differ.
    assert not torch.allclose(neg["Value"], pos["Value"])


# --------------------------------------------------------------------------- #
# (b) gradcheck (float64, CPU) on the differentiable outputs.
# --------------------------------------------------------------------------- #
def test_gradcheck_2d_all_continuous_inputs():
    vec = (0.1 + 0.6 * torch.rand(5, 3, dtype=torch.float64)).requires_grad_(True)
    scale = torch.tensor([3.0], dtype=torch.float64, requires_grad=True)
    freq = torch.tensor([2.0], dtype=torch.float64, requires_grad=True)
    aniso = torch.tensor([0.5], dtype=torch.float64, requires_grad=True)
    base = torch.tensor([0.7], dtype=torch.float64, requires_grad=True)

    def f(vec, scale, freq, aniso, base):
        coords = (vec * scale)[..., :2]
        iso = 1.0 - aniso.clamp(0.0, 1.0)
        re, im = _gabor_noise_2d(coords, freq[..., 0], iso[..., 0], base[..., 0],
                                 torch.float64, "cpu")
        v, p, i = _outputs(re, im, _STD_2D)
        return torch.stack([v, p, i], dim=-1)

    assert torch.autograd.gradcheck(f, (vec, scale, freq, aniso, base),
                                    eps=1e-6, atol=1e-5, rtol=1e-3)


def test_gradcheck_3d_all_continuous_inputs():
    vec = (0.1 + 0.6 * torch.rand(4, 3, dtype=torch.float64)).requires_grad_(True)
    scale = torch.tensor([2.0], dtype=torch.float64, requires_grad=True)
    freq = torch.tensor([2.0], dtype=torch.float64, requires_grad=True)
    aniso = torch.tensor([0.4], dtype=torch.float64, requires_grad=True)
    o3 = torch.tensor([1.0, 1.0, 0.3], dtype=torch.float64, requires_grad=True)

    def f(vec, scale, freq, aniso, o3):
        coords = vec * scale
        iso = 1.0 - aniso.clamp(0.0, 1.0)
        base_dir = torch.nn.functional.normalize(o3, dim=-1, eps=1e-12)
        re, im = _gabor_noise_3d(coords, freq[..., 0], iso[..., 0], base_dir,
                                 torch.float64, "cpu")
        v, p, i = _outputs(re, im, _STD_3D)
        return torch.stack([v, p, i], dim=-1)

    assert torch.autograd.gradcheck(f, (vec, scale, freq, aniso, o3),
                                    eps=1e-6, atol=1e-5, rtol=1e-3)


def test_gradient_finite_at_anisotropy_one():
    # isotropy == 0 short-circuits the random orientation; gradient still finite.
    vec = (0.13 + 0.5 * torch.rand(8, 3, dtype=torch.float64)).requires_grad_(True)
    out = tex_gabor({"Vector": vec, "Scale": torch.tensor([2.5], dtype=torch.float64),
                     "Anisotropy": torch.tensor([1.0], dtype=torch.float64)},
                    {"gabor_type": "2D"}, None)["Value"]
    out.sum().backward()
    assert torch.isfinite(vec.grad).all()


def test_gradcheck_3d_isotropy_zero_branch():
    # Blender's isotropy == 0 early return selects the verbatim orientation;
    # the output must stay differentiable in Vector / Scale / Frequency /
    # Orientation 3D through that branch -- including the y == 0, x < 0
    # half-plane the round-trip would have mangled.
    vec = (0.1 + 0.6 * torch.rand(4, 3, dtype=torch.float64)).requires_grad_(True)
    scale = torch.tensor([2.0], dtype=torch.float64, requires_grad=True)
    freq = torch.tensor([2.0], dtype=torch.float64, requires_grad=True)
    o3 = torch.tensor([-1.0, 0.0, 0.0], dtype=torch.float64, requires_grad=True)

    def f(vec, scale, freq, o3):
        coords = vec * scale
        iso = torch.zeros(1, dtype=torch.float64)
        base_dir = torch.nn.functional.normalize(o3, dim=-1, eps=1e-12)
        re, im = _gabor_noise_3d(coords, freq[..., 0], iso[..., 0], base_dir,
                                 torch.float64, "cpu")
        v, p, i = _outputs(re, im, _STD_3D)
        return torch.stack([v, p, i], dim=-1)

    assert torch.autograd.gradcheck(f, (vec, scale, freq, o3),
                                    eps=1e-6, atol=1e-5, rtol=1e-3)


def test_gradient_finite_at_pole_orientation_isotropy_zero():
    # Orientation straight up/down (xy_len == 0) with Anisotropy = 1: the
    # discarded round-trip branch must not leak NaN/inf into the gradients
    # (double-where hygiene around acos / sqrt).
    for base in ((0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (-1.0, 0.0, 0.0)):
        o3 = torch.tensor(base, dtype=torch.float64, requires_grad=True)
        an = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
        vec = (0.1 + 0.5 * torch.rand(6, 3, dtype=torch.float64)).requires_grad_(True)
        out = tex_gabor({"Vector": vec, "Scale": torch.tensor([3.0], dtype=torch.float64),
                         "Anisotropy": an, "Orientation 3D": o3},
                        {"gabor_type": "3D"}, None)["Value"]
        out.sum().backward()
        assert torch.isfinite(o3.grad).all(), base
        assert torch.isfinite(an.grad).all(), base
        assert torch.isfinite(vec.grad).all(), base


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy). Not run in the fast suite; the central run handles
# bpy-marked tests. The hash basis is reproduced bit-for-bit (incl. EEVEE's GLSL
# float4 permutations), so the match is tight (asserted atol <= 5e-3).
# --------------------------------------------------------------------------- #
def _gabor_material(scale, gabor_type, out_socket="Value", frequency=2.0,
                    anisotropy=1.0, orientation_2d=_PI / 4, orientation_3d=None):
    """TexCoord.Generated -> TexGabor.Vector; Gabor.<socket> -> Emission -> Output."""

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        g = nt.nodes.new("ShaderNodeTexGabor")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        g.gabor_type = gabor_type
        g.inputs["Scale"].default_value = scale
        g.inputs["Frequency"].default_value = frequency
        g.inputs["Anisotropy"].default_value = anisotropy
        if gabor_type == "2D":
            g.inputs["Orientation 2D"].default_value = orientation_2d
        if orientation_3d is not None:
            g.inputs["Orientation 3D"].default_value = orientation_3d

        nt.links.new(tc.outputs["Generated"], g.inputs["Vector"])
        nt.links.new(g.outputs[out_socket], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


def _render_pair(build_fn):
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
    m = 2  # crop AA border (plane fills the frame)
    return ours[m:-m, m:-m], ref[m:-m, m:-m]


@pytest.mark.bpy
@pytest.mark.parametrize(
    "scale,gabor_type,out_socket,anisotropy",
    [
        (5.0, "2D", "Value", 1.0),
        (8.0, "2D", "Value", 0.0),
        (5.0, "2D", "Phase", 1.0),
        (5.0, "2D", "Intensity", 1.0),
        (5.0, "3D", "Value", 1.0),
        (6.0, "3D", "Value", 0.5),
    ],
)
def test_gabor_alignment(scale, gabor_type, out_socket, anisotropy):
    # The float-bit hash basis (and EEVEE's GLSL float4 permutations) are
    # reproduced exactly, so the match is tight despite Gabor being noise-based.
    o, r = _render_pair(_gabor_material(scale, gabor_type, out_socket,
                                        anisotropy=anisotropy))
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, (
        f"{gabor_type}/{out_socket}/scale={scale}/aniso={anisotropy}: "
        f"max diff {max_diff}"
    )


@pytest.mark.bpy
@pytest.mark.parametrize(
    "orientation_3d,anisotropy,out_socket",
    [
        # y == 0, x < 0 half-plane, Anisotropy at its socket default 1.0
        # (isotropy == 0): Blender early-returns the orientation verbatim; the
        # spherical round-trip would flip it to +x and mirror Value.
        ((-1.0, 0.0, 0.0), 1.0, "Value"),
        ((-0.6, 0.0, 0.8), 1.0, "Phase"),
        # Same half-plane with isotropy > 0: the round-trip path (with GLSL's
        # sign(0) == 0 azimuth collapse) is what EEVEE evaluates.
        ((-1.0, 0.0, 0.0), 0.5, "Value"),
    ],
)
def test_gabor_alignment_orientation_3d_edge(orientation_3d, anisotropy, out_socket):
    o, r = _render_pair(_gabor_material(5.0, "3D", out_socket,
                                        anisotropy=anisotropy,
                                        orientation_3d=orientation_3d))
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, (
        f"3D/{out_socket}/orient={orientation_3d}/aniso={anisotropy}: "
        f"max diff {max_diff}"
    )


@pytest.mark.bpy
def test_gabor_alignment_linked_zero_vector():
    # A linked all-zero Vector (default CombineXYZ) is a real coordinate:
    # EEVEE evaluates the Gabor at the origin -> one uniform value, NOT the
    # Generated-coordinate pattern the old unconnected-socket sentinel used.
    def build(nt):
        cmb = nt.nodes.new("ShaderNodeCombineXYZ")
        g = nt.nodes.new("ShaderNodeTexGabor")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        g.gabor_type = "2D"
        g.inputs["Scale"].default_value = 5.0
        nt.links.new(cmb.outputs["Vector"], g.inputs["Vector"])
        nt.links.new(g.outputs["Value"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    o, r = _render_pair(build)
    assert float(r.std()) < 1e-6, "EEVEE reference should be uniform (origin eval)"
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, f"linked zero vector: max diff {max_diff}"
