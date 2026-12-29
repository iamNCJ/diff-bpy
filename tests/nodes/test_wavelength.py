"""Tests for ShaderNodeWavelength: pure-torch values, gradcheck, EEVEE alignment.

The Wavelength node maps a wavelength (nm) to a linear Rec.709 color via the CIE
1931 color-matching table and the XYZ->scene-linear matrix, reproducing
Blender's EEVEE GPU path (a 257-texel ramp sampled bilinearly, scaled by
``1/2.52`` and clamped to ``[0, 1]``). We verify against an independent numpy
reimplementation of that exact bake + lookup, gradcheck the differentiable
``Wavelength -> Color`` path, and (under bpy) align against EEVEE.
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.wavelength import wavelength
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


# --------------------------------------------------------------------------- #
# Independent numpy reference: bake the 257-texel ramp and sample it exactly as
# Blender does (wavelength_to_xyz -> XYZ_TO_REC709 -> max(0); GL_LINEAR lookup at
# t=(wl-380)/400; *1/2.52; clamp(0,1)).
# --------------------------------------------------------------------------- #
_CIE = np.array([
    (0.0014, 0.0000, 0.0065), (0.0022, 0.0001, 0.0105), (0.0042, 0.0001, 0.0201),
    (0.0076, 0.0002, 0.0362), (0.0143, 0.0004, 0.0679), (0.0232, 0.0006, 0.1102),
    (0.0435, 0.0012, 0.2074), (0.0776, 0.0022, 0.3713), (0.1344, 0.0040, 0.6456),
    (0.2148, 0.0073, 1.0391), (0.2839, 0.0116, 1.3856), (0.3285, 0.0168, 1.6230),
    (0.3483, 0.0230, 1.7471), (0.3481, 0.0298, 1.7826), (0.3362, 0.0380, 1.7721),
    (0.3187, 0.0480, 1.7441), (0.2908, 0.0600, 1.6692), (0.2511, 0.0739, 1.5281),
    (0.1954, 0.0910, 1.2876), (0.1421, 0.1126, 1.0419), (0.0956, 0.1390, 0.8130),
    (0.0580, 0.1693, 0.6162), (0.0320, 0.2080, 0.4652), (0.0147, 0.2586, 0.3533),
    (0.0049, 0.3230, 0.2720), (0.0024, 0.4073, 0.2123), (0.0093, 0.5030, 0.1582),
    (0.0291, 0.6082, 0.1117), (0.0633, 0.7100, 0.0782), (0.1096, 0.7932, 0.0573),
    (0.1655, 0.8620, 0.0422), (0.2257, 0.9149, 0.0298), (0.2904, 0.9540, 0.0203),
    (0.3597, 0.9803, 0.0134), (0.4334, 0.9950, 0.0087), (0.5121, 1.0000, 0.0057),
    (0.5945, 0.9950, 0.0039), (0.6784, 0.9786, 0.0027), (0.7621, 0.9520, 0.0021),
    (0.8425, 0.9154, 0.0018), (0.9163, 0.8700, 0.0017), (0.9786, 0.8163, 0.0014),
    (1.0263, 0.7570, 0.0011), (1.0567, 0.6949, 0.0010), (1.0622, 0.6310, 0.0008),
    (1.0456, 0.5668, 0.0006), (1.0026, 0.5030, 0.0003), (0.9384, 0.4412, 0.0002),
    (0.8544, 0.3810, 0.0002), (0.7514, 0.3210, 0.0001), (0.6424, 0.2650, 0.0000),
    (0.5419, 0.2170, 0.0000), (0.4479, 0.1750, 0.0000), (0.3608, 0.1382, 0.0000),
    (0.2835, 0.1070, 0.0000), (0.2187, 0.0816, 0.0000), (0.1649, 0.0610, 0.0000),
    (0.1212, 0.0446, 0.0000), (0.0874, 0.0320, 0.0000), (0.0636, 0.0232, 0.0000),
    (0.0468, 0.0170, 0.0000), (0.0329, 0.0119, 0.0000), (0.0227, 0.0082, 0.0000),
    (0.0158, 0.0057, 0.0000), (0.0114, 0.0041, 0.0000), (0.0081, 0.0029, 0.0000),
    (0.0058, 0.0021, 0.0000), (0.0041, 0.0015, 0.0000), (0.0029, 0.0010, 0.0000),
    (0.0020, 0.0007, 0.0000), (0.0014, 0.0005, 0.0000), (0.0010, 0.0004, 0.0000),
    (0.0007, 0.0002, 0.0000), (0.0005, 0.0002, 0.0000), (0.0003, 0.0001, 0.0000),
    (0.0002, 0.0001, 0.0000), (0.0002, 0.0001, 0.0000), (0.0001, 0.0000, 0.0000),
    (0.0001, 0.0000, 0.0000), (0.0001, 0.0000, 0.0000), (0.0000, 0.0000, 0.0000),
])
_M = np.array([
    (3.2409699, -1.5373832, -0.4986108),
    (-0.9692436, 1.8759675, 0.0415551),
    (0.0556301, -0.2039770, 1.0569715),
])
_WIDTH = 257


def _ref_xyz(wl):
    ii = (wl - 380.0) / 5.0
    i = int(np.floor(ii))
    if i < 0 or i >= 80:
        return np.zeros(3)
    f = ii - i
    return _CIE[i] + f * (_CIE[i + 1] - _CIE[i])


def _ref_ramp():
    rows = []
    for i in range(_WIDTH):
        wl = 380.0 + 400.0 / _WIDTH * i
        rgb = np.maximum(_M @ _ref_xyz(wl), 0.0)
        rows.append(rgb)
    return np.stack(rows)


_RAMP = _ref_ramp()


def _ref_one(wl):
    t = (wl - 380.0) / 400.0
    n = _WIDTH
    u = np.clip(t * n - 0.5, 0.0, n - 1.0)
    i0 = int(np.floor(u))
    i1 = min(i0 + 1, n - 1)
    f = u - i0
    rgb = _RAMP[i0] + f * (_RAMP[i1] - _RAMP[i0])
    rgb = rgb * (1.0 / 2.52)
    return np.clip(rgb, 0.0, 1.0)


def _ref(wls):
    return np.stack([_ref_one(float(w)) for w in np.ravel(wls)])


def _call(wls, dtype=torch.float64):
    t = torch.tensor(wls, dtype=dtype).reshape(-1, 1)
    return wavelength({"Wavelength": t}, {}, None)["Color"]


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape asserts
# --------------------------------------------------------------------------- #
def test_matches_numpy_reference_across_range():
    wls = np.linspace(380.0, 780.0, 400)
    out = _call(wls).numpy()
    ref = _ref(wls)
    assert out.shape == (400, 3)
    assert np.allclose(out, ref, atol=1e-6), (np.abs(out - ref).max(),)


def test_matches_numpy_reference_out_of_range():
    wls = np.array([100.0, 300.0, 379.0, 781.0, 900.0, 2000.0])
    out = _call(wls).numpy()
    ref = _ref(wls)
    assert np.allclose(out, ref, atol=1e-6)


def test_output_in_unit_range_and_finite():
    wls = np.linspace(200.0, 1200.0, 1000)
    out = _call(wls)
    assert torch.isfinite(out).all()
    assert (out >= 0.0).all() and (out <= 1.0).all()


def test_blue_dominates_around_450():
    r, g, b = _call([450.0]).numpy()[0]
    assert b > r and b > g and b > 0.5


def test_green_dominates_around_530():
    r, g, b = _call([530.0]).numpy()[0]
    assert g > r and g > b


def test_red_dominates_around_610():
    r, g, b = _call([610.0]).numpy()[0]
    assert r > g and r > b


def test_780_is_essentially_black():
    # t = 1.0 -> u = 256.5 -> clamped to the last texel (~779.45 nm), whose CIE
    # response is essentially zero (a residual ~4e-5 in red). So 780 nm renders
    # as (near) black, and matches the numpy reference exactly.
    out = _call([780.0]).numpy()[0]
    assert np.allclose(out, _ref([780.0])[0], atol=1e-9)
    assert np.all(out < 1e-3)


def test_below_380_clamps_to_edge():
    # t < 0 -> sampler clamps to texel 0; 100, 300, 379 nm all give the same color.
    a = _call([100.0]).numpy()[0]
    b = _call([300.0]).numpy()[0]
    assert np.allclose(a, b, atol=1e-9)


def test_channel_convention_spatial_field():
    wl = torch.rand(4, 5, 1, dtype=torch.float64) * 400.0 + 380.0
    out = wavelength({"Wavelength": wl}, {}, None)["Color"]
    assert out.shape == (4, 5, 3)


def test_missing_input_uses_default():
    out = wavelength({}, {}, None)["Color"]
    assert out.shape == (3,)
    assert torch.isfinite(out).all()


def test_multichannel_input_collapsed_to_scalar():
    # Defensive path: a 3-channel input is averaged to a scalar wavelength.
    wl = torch.tensor([[550.0, 550.0, 550.0]], dtype=torch.float64)
    out = wavelength({"Wavelength": wl}, {}, None)["Color"]
    assert np.allclose(out.numpy(), _ref([550.0]), atol=1e-6)


# --------------------------------------------------------------------------- #
# (b) gradcheck on the differentiable Wavelength -> Color path (float64 CPU)
# --------------------------------------------------------------------------- #
def test_gradcheck_interior():
    # Wavelengths chosen inside a single ramp interval (no texel-boundary kink)
    # and where the active components are strictly in (0, 1) (clamp inactive),
    # so finite-difference gradcheck is well defined.
    wl = torch.tensor([[472.3], [555.4], [595.2]], dtype=torch.float64, requires_grad=True)

    def f(x):
        return wavelength({"Wavelength": x}, {}, None)["Color"]

    assert torch.autograd.gradcheck(f, (wl,), eps=1e-5, atol=1e-5, rtol=1e-3)


def test_gradient_flows():
    wl = torch.tensor([[512.5]], dtype=torch.float64, requires_grad=True)
    out = wavelength({"Wavelength": wl}, {}, None)["Color"]
    out.sum().backward()
    assert wl.grad is not None
    assert torch.isfinite(wl.grad).all()
    assert float(wl.grad.abs().sum()) > 0.0


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy). Central run handles bpy-marked tests.
#
# Wavelength is varied spatially as 380 + Generated.x * span, so the rendered
# image is the wavelength color across pixels. Blender bakes the same ramp and
# samples it on the GPU. Verified against a live Blender 5.0.1 EEVEE render: the
# interior max diff is ~5e-4 (mean ~5e-5), so the match is tight and we assert
# atol < 5e-3 directly (no xfail).
# --------------------------------------------------------------------------- #
def _wavelength_material(wl_min=380.0, wl_span=400.0):
    """TexCoord.Generated.x -> (wl_min + x*wl_span) -> Wavelength -> Emission -> Out."""

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        mul = nt.nodes.new("ShaderNodeMath")
        add = nt.nodes.new("ShaderNodeMath")
        wl = nt.nodes.new("ShaderNodeWavelength")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = wl_span
        add.operation = "ADD"
        add.inputs[1].default_value = wl_min

        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], mul.inputs[0])
        nt.links.new(mul.outputs["Value"], add.inputs[0])
        nt.links.new(add.outputs["Value"], wl.inputs["Wavelength"])
        nt.links.new(wl.outputs["Color"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
def test_wavelength_alignment():
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_wavelength_material(wl_min=380.0, wl_span=400.0))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border (plane fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 5e-3, (
        f"interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )
