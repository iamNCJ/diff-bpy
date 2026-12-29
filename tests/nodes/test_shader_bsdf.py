"""Tests for shader/BSDF closure nodes and the Principled EEVEE-forward physics.

Pure-torch known-value + gradient tests for the audited eevee_forward fixes:

* #8  dielectric F0 honours the IOR input (F0 = ((ior-1)/(ior+1))^2 * 2*level),
* #9  Coat Tint absorbs the layers *beneath* the coat; the coat highlight is white,
* #10 Transmission Weight never attenuates the conductor (metallic) lobe,
* #11 Mix/Add Shader albedo previews fold an unconnected (None) child as black,
* #13 the Principled conductor F82 edge tint is driven by Specular Tint.

All formulas are pinned against the EEVEE GLSL embedded in the bpy 5.1.2 binary
(node_bsdf_principled); the oracle alignment lives in tests/test_full_shading.py.
"""

import torch

from diff_bpy.closure import AddClosure, BsdfClosure, EmissionClosure, MixClosure, SurfaceParams
from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.shader_bsdf import mix_shader
from diff_bpy.render import LightParams, render_full_shading, render_value_preview
from diff_bpy.render.eevee_forward import (
    _closure_albedo,
    _dielectric_f0,
    _env_ab,
    _f0_from_ior,
    _f82_tint,
)
from diff_bpy.render.sheen import sheen_layer


def test_mix_shader_clamps_factor_to_unit_interval():
    fac = torch.tensor([[-1.0], [0.5], [2.0]])
    out = mix_shader({"Fac": fac, "Shader": "a", "Shader_001": "b"}, {}, None)
    assert torch.allclose(out["Shader"].fac, torch.tensor([[0.0], [0.5], [1.0]]))


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _principled(**kw):
    base = kw.pop("base_color", torch.full((3,), 0.8))
    return BsdfClosure("principled", SurfaceParams(
        base_color=base,
        metallic=kw.pop("metallic", torch.zeros(1)),
        roughness=kw.pop("roughness", torch.full((1,), 0.5)),
        **kw,
    ))


def _params(**kw):
    return _principled(**kw).params


# ---------------------------------------------------------------------------
# #11 -- Mix/Add Shader albedo preview with an unconnected (None) child
# ---------------------------------------------------------------------------


def test_preview_mix_shader_none_child_folds_black():
    # EEVEE renders an empty Mix Shader input as black; the preview must not
    # raise TypeError (regression: _closure_albedo had no None branch).
    ctx = make_plane_context(res=4)
    red = EmissionClosure(color=torch.tensor([1.0, 0.0, 0.0]), strength=torch.ones(1))
    img = render_value_preview(MixClosure(fac=torch.full((1,), 0.5), a=red, b=None), ctx)
    assert torch.allclose(img[0, 0], torch.tensor([0.5, 0.0, 0.0]), atol=1e-6)
    img = render_value_preview(MixClosure(fac=torch.full((1,), 0.5), a=None, b=red), ctx)
    assert torch.allclose(img[0, 0], torch.tensor([0.5, 0.0, 0.0]), atol=1e-6)


def test_preview_add_shader_none_child_folds_black():
    ctx = make_plane_context(res=4)
    red = EmissionClosure(color=torch.tensor([1.0, 0.0, 0.0]), strength=torch.ones(1))
    img = render_value_preview(AddClosure(a=None, b=red), ctx)
    assert torch.allclose(img[0, 0], torch.tensor([1.0, 0.0, 0.0]), atol=1e-6)
    # Both children empty (also nested inside a Mix) -> black, not a crash.
    img = render_value_preview(MixClosure(fac=torch.full((1,), 0.25),
                                          a=AddClosure(a=None, b=None), b=None), ctx)
    assert torch.allclose(img, torch.zeros(4, 4, 3), atol=1e-6)


def test_preview_mix_none_child_keeps_fac_gradient():
    ctx = make_plane_context(res=4)
    fac = torch.full((1,), 0.5, requires_grad=True)
    red = EmissionClosure(color=torch.tensor([1.0, 0.0, 0.0]), strength=torch.ones(1))
    render_value_preview(MixClosure(fac=fac, a=red, b=None), ctx).sum().backward()
    assert fac.grad is not None and torch.isfinite(fac.grad).all()
    assert float(fac.grad.abs().sum()) > 0.0


def test_preview_fully_empty_closures_preserve_float64_dtype():
    """A black value synthesized for an empty shader must follow its graph."""
    ctx64 = make_plane_context(res=3, dtype=torch.float64)
    fac64 = torch.full((1,), 0.25, dtype=torch.float64)
    closures = (
        MixClosure(fac=fac64, a=None, b=None),
        AddClosure(a=None, b=None),
        MixClosure(fac=fac64, a=AddClosure(a=None, b=None), b=None),
    )
    for closure in closures:
        folded = _closure_albedo(closure, like=ctx64.normal)
        assert folded.dtype == torch.float64
        assert folded.device == ctx64.normal.device
        assert torch.equal(folded, torch.zeros_like(folded))

        # The public value model intentionally normalizes previews to float32;
        # reaching it without a dtype mismatch is the public-path regression.
        img = render_value_preview(closure, ctx64)
        assert img.device == ctx64.normal.device
        assert torch.equal(img, torch.zeros_like(img))

    # A real closure tensor is the stronger reference than a float32 context,
    # including when the empty branch is itself a nested closure.
    red64 = EmissionClosure(
        color=torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64),
        strength=torch.ones(1, dtype=torch.float64),
    )
    nested = MixClosure(
        fac=fac64,
        a=AddClosure(a=None, b=None),
        b=red64,
    )
    folded = _closure_albedo(nested, like=red64.color)
    assert folded.dtype == torch.float64
    assert torch.allclose(folded, torch.tensor([0.25, 0.0, 0.0], dtype=torch.float64))
    img = render_value_preview(nested, make_plane_context(res=3))
    assert torch.allclose(img[0, 0], torch.tensor([0.25, 0.0, 0.0]))

    # Concrete closure leaves outrank an incidental factor dtype in a nested
    # empty branch, so lerp's two endpoints always agree.
    red32 = EmissionClosure(color=torch.tensor([1.0, 0.0, 0.0]), strength=torch.ones(1))
    nested_empty64 = MixClosure(fac=fac64, a=None, b=None)
    mixed = MixClosure(fac=torch.full((1,), 0.5), a=nested_empty64, b=red32)
    img = render_value_preview(mixed, make_plane_context(res=3))
    assert img.dtype == torch.float32
    assert torch.allclose(img[0, 0], torch.tensor([0.5, 0.0, 0.0]))


# ---------------------------------------------------------------------------
# #8 -- dielectric F0 from IOR * Specular IOR Level (EEVEE 5.1 GLSL:
#       f0 = F0_from_ior(ior); f0 *= 2*level; F0 = clamp(f0*tint, 0, 1))
# ---------------------------------------------------------------------------


def test_f0_from_ior_known_values():
    ior = torch.tensor([1.5, 2.0, 1.0])
    f0 = _f0_from_ior(ior)
    assert torch.allclose(f0, torch.tensor([0.04, 1.0 / 9.0, 0.0]), atol=1e-7)


def test_f0_from_ior_gradcheck():
    ior = torch.tensor([1.3, 1.5, 2.4], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(_f0_from_ior, (ior,), eps=1e-6, atol=1e-4)


def test_dielectric_f0_uses_ior_with_specular_level():
    like = torch.ones(3)
    # IOR 2.0, level 0.5 -> ((2-1)/(2+1))^2 * 2*0.5 = 1/9 (the audit repro:
    # the old code returned 0.08*0.5 = 0.04 regardless of IOR).
    p = _params(specular_ior_level=torch.full((1,), 0.5), ior=torch.full((1,), 2.0))
    assert torch.allclose(_dielectric_f0(p, like), torch.full((3,), 1.0 / 9.0), atol=1e-6)
    # Default IOR 1.5 keeps the familiar 0.08*level (default materials render
    # unchanged; ((1.5-1)/(1.5+1))^2 * 2 == 0.08 to float precision).
    p = _params(specular_ior_level=torch.full((1,), 0.5), ior=torch.full((1,), 1.5))
    assert torch.allclose(_dielectric_f0(p, like), torch.full((3,), 0.04), atol=1e-7)
    p = _params(specular_ior_level=torch.full((1,), 1.0), ior=torch.full((1,), 1.5))
    assert torch.allclose(_dielectric_f0(p, like), torch.full((3,), 0.08), atol=1e-7)
    # IOR 1.0 -> no dielectric specular at all, whatever the level says.
    p = _params(specular_ior_level=torch.full((1,), 0.5), ior=torch.ones(1))
    assert torch.allclose(_dielectric_f0(p, like), torch.zeros(3), atol=1e-7)
    # Specular Tint scales F0 per channel.
    p = _params(specular_ior_level=torch.full((1,), 0.5), ior=torch.full((1,), 1.5),
                specular_tint=torch.tensor([1.0, 0.5, 0.0]))
    assert torch.allclose(_dielectric_f0(p, like), torch.tensor([0.04, 0.02, 0.0]), atol=1e-7)


def test_dielectric_f0_ior_gradient_flows():
    # The finding's optimizer symptom: IOR's gradient was permanently zero.
    like = torch.ones(3)
    ior = torch.full((1,), 2.0, requires_grad=True)
    level = torch.full((1,), 0.5, requires_grad=True)
    p = _params(specular_ior_level=level, ior=ior)
    _dielectric_f0(p, like).sum().backward()
    assert ior.grad is not None and torch.isfinite(ior.grad).all()
    assert float(ior.grad.abs()) > 0.0
    assert level.grad is not None and float(level.grad.abs()) > 0.0


def test_principled_render_responds_to_ior():
    # Regression for the audit repro: IOR=1.5 vs IOR=2.0 rendered exactly equal.
    ctx = make_plane_context(res=8)

    def render(ior):
        c = _principled(roughness=torch.full((1,), 0.4),
                        specular_ior_level=torch.full((1,), 0.5),
                        ior=torch.full((1,), ior))
        return render_full_shading(c, ctx)

    r15, r20 = render(1.5), render(2.0)
    assert not torch.equal(r15, r20)
    # Higher IOR -> higher F0 -> brighter specular (diffuse is IOR-independent).
    assert float((r20 - r15).min()) >= 0.0
    assert float((r20 - r15).max()) > 0.0


# ---------------------------------------------------------------------------
# #10 -- Transmission Weight must not attenuate the conductor lobe
# ---------------------------------------------------------------------------


def test_full_metal_ignores_transmission_weight():
    # EEVEE splits the metallic lobe FIRST (weight *= (1-metallic) precedes the
    # transmission split): a full metal renders identically at any Transmission
    # Weight (oracle-verified: identical EXRs at Transmission 0 and 1).
    ctx = make_plane_context(res=8)

    def render(transmission):
        kw = dict(base_color=torch.tensor([0.9, 0.7, 0.3]),
                  metallic=torch.ones(1), roughness=torch.full((1,), 0.3))
        if transmission is not None:
            kw["transmission_weight"] = torch.full((1,), transmission)
        return render_full_shading(_principled(**kw), ctx)

    r_t0, r_t1, r_none = render(0.0), render(1.0), render(None)
    assert torch.equal(r_t0, r_t1)
    assert torch.equal(r_t0, r_none)
    # With the bug, Metallic=1 + Transmission=1 rendered pitch black.
    assert float(r_t1.sum()) > 0.0


def test_half_metal_transmission_removes_only_the_diffuse():
    # At any Metallic, Transmission Weight must remove ONLY the diffuse lobe
    # (weighted (1-metallic)); the conductor lobe is untouched. So the
    # transmission-dependence at Metallic=0.5 is exactly half the dependence
    # at Metallic=0 -- every other lobe cancels inside each difference. (The
    # bug also scaled the metal lobe by (1-transmission), breaking this.)
    ctx = make_plane_context(res=8)
    base = torch.tensor([0.9, 0.7, 0.3])

    def render(metallic, transmission):
        return render_full_shading(_principled(
            base_color=base, metallic=torch.full((1,), metallic),
            roughness=torch.full((1,), 0.3),
            transmission_weight=torch.full((1,), transmission),
            specular_ior_level=torch.zeros(1), ior=torch.full((1,), 1.5)), ctx)

    dep_half = render(0.5, 0.0) - render(0.5, 1.0)
    dep_zero = render(0.0, 0.0) - render(0.0, 1.0)
    assert float(dep_half.abs().max()) > 1e-3  # transmission does something...
    assert torch.allclose(dep_half, dep_zero * 0.5, atol=1e-5)  # ...diffuse only


# ---------------------------------------------------------------------------
# #13 -- Principled conductor F82 tint comes from Specular Tint
# ---------------------------------------------------------------------------


def test_f82_tint_matches_eevee_formula():
    # Direct transcription of EEVEE's angular F82-tint Fresnel: white edge
    # reduces to Schlick; a coloured edge subtracts b*cos*(1-cos)^6.
    f0 = torch.tensor([0.9, 0.6, 0.3])
    edge = torch.tensor([1.0, 0.5, 0.0])
    cos = torch.tensor([0.3])
    f = 6.0 / 7.0
    schlick82 = f0 + (1.0 - f0) * f ** 5
    b = schlick82 * (7.0 / f ** 6) * (1.0 - edge)
    expected = (f0 + (1.0 - f0) * 0.7 ** 5 - b * 0.3 * 0.7 ** 6).clamp(min=0.0)
    assert torch.allclose(_f82_tint(f0, edge, cos), expected, atol=1e-6)
    # White edge == plain Schlick.
    schlick = f0 + (1.0 - f0) * 0.7 ** 5
    assert torch.allclose(_f82_tint(f0, torch.ones(3), cos), schlick, atol=1e-6)


def test_f82_tint_gradcheck():
    f0 = torch.rand(4, 3, dtype=torch.float64) * 0.8 + 0.1
    edge = (torch.rand(4, 3, dtype=torch.float64) * 0.8 + 0.1).requires_grad_(True)
    cos = torch.rand(4, 1, dtype=torch.float64) * 0.8 + 0.1

    def f(e):
        return _f82_tint(f0, e, cos)

    assert torch.autograd.gradcheck(f, (edge,), eps=1e-6, atol=1e-4)


def test_principled_specular_tint_drives_conductor_edge():
    # A grazing light makes v_dot_h < 1, where the F82 edge term is visible.
    # EEVEE: brdf_f82_tint_lut(F0 = base_color, F82 = specular_tint) -- a red
    # Specular Tint dims the green/blue grazing reflectance of a full metal
    # and leaves red untouched. (The old code dropped the tint entirely.)
    ctx = make_plane_context(res=8)
    light = LightParams(location=(2.5, 0.0, 0.1))

    def render(tint):
        return render_full_shading(_principled(
            base_color=torch.full((3,), 0.8), metallic=torch.ones(1),
            roughness=torch.full((1,), 0.5),
            specular_tint=torch.tensor(tint)), ctx, light=light)

    r_red = render([1.0, 0.0, 0.0])
    r_white = render([1.0, 1.0, 1.0])
    diff = r_white - r_red
    assert float(diff.abs().max()) > 1e-5          # the tint has an effect...
    assert float(diff[..., 0].abs().max()) < 1e-7  # ...none on the red channel,
    assert float(diff[..., 1:].min()) >= 0.0       # and it only DIMS green/blue.
    assert float(diff[..., 1:].max()) > 1e-5


def test_principled_specular_tint_no_effect_at_normal_incidence():
    # On the canonical flat plane (view == normal, near-normal light) EEVEE
    # renders red and white Specular Tint metals byte-identically (verified on
    # the oracle: mean|d| == 0.0); the forward's F82 edge term must likewise
    # vanish at normal incidence.
    ctx = make_plane_context(res=8)

    def render(tint):
        return render_full_shading(_principled(
            base_color=torch.full((3,), 0.8), metallic=torch.ones(1),
            roughness=torch.full((1,), 0.4),
            specular_tint=torch.tensor(tint)), ctx)

    d = (render([1.0, 0.0, 0.0]) - render([1.0, 1.0, 1.0])).abs()
    assert float(d.max()) < 1e-5


def test_metallic_bsdf_edge_tint_still_honoured():
    # The Metallic BSDF's own Edge Tint input keeps driving the F82 term for
    # kind == "metallic" (Specular Tint is a Principled-only socket).
    ctx = make_plane_context(res=8)
    light = LightParams(location=(2.5, 0.0, 0.1))

    def render(edge):
        return render_full_shading(BsdfClosure("metallic", SurfaceParams(
            base_color=torch.full((3,), 0.8), metallic=torch.ones(1),
            roughness=torch.full((1,), 0.5),
            edge_tint=torch.tensor(edge))), ctx, light=light)

    diff = render([1.0, 1.0, 1.0]) - render([1.0, 0.0, 0.0])
    assert float(diff[..., 1:].max()) > 1e-5
    assert float(diff[..., 0].abs().max()) < 1e-7


# ---------------------------------------------------------------------------
# #9 -- Coat: white highlight; base layers attenuated by (1 - w*reflectance)
#       and tinted by the absorption mix(1, tint^(1/NT), w)
# ---------------------------------------------------------------------------

_COAT_ROUGH = 0.2


def _coat_render(ctx, base, tint, coat_weight=1.0, **kw):
    return render_full_shading(_principled(
        base_color=torch.full((3,), base),
        roughness=torch.full((1,), 0.5),
        specular_ior_level=torch.zeros(1),    # isolate: no dielectric F0
        ior=torch.full((1,), 1.5),
        coat_weight=torch.full((1,), coat_weight),
        coat_roughness=torch.full((1,), _COAT_ROUGH),
        coat_ior=torch.full((1,), 1.5),
        coat_tint=None if tint is None else torch.tensor(tint),
        **kw), ctx)


def test_coat_tint_absorbs_base_but_not_highlight():
    # Red Coat Tint at weight 1, flat plane (NV=1 -> NT=1 -> absorption=tint):
    # green/blue of everything under the coat is fully absorbed, so those
    # channels must equal the pure white coat lobe -- the highlight itself is
    # NOT tinted. (The old code tinted the coat's F0 red and left the base
    # unabsorbed: layer colors inverted.)
    ctx = make_plane_context(res=8)
    r_red = _coat_render(ctx, base=0.8, tint=[1.0, 0.0, 0.0])
    # Recover the pure (white) coat lobe algebraically: a black-base render
    # minus its attenuated under-layers (the F0=0 dielectric leaves a tiny
    # split-sum-bias residual under the coat, so subtract it exactly).
    r0_coat = _coat_render(ctx, base=0.0, tint=None)
    r0_nocoat = _coat_render(ctx, base=0.0, tint=None, coat_weight=0.0)
    a, b = _env_ab(torch.full((1,), _COAT_ROUGH), torch.ones(1))
    coat_lobe = r0_coat - r0_nocoat * (1.0 - (0.04 * a + b))
    # In G/B everything under the red coat is fully absorbed -> only the
    # (white) coat lobe remains: the highlight itself is NOT tinted.
    assert torch.allclose(r_red[..., 1:], coat_lobe[..., 1:], atol=1e-6)
    # The red channel keeps the base diffuse shining through the coat.
    assert float((r_red[..., 0] - coat_lobe[..., 0]).min()) > 0.0


def test_coat_attenuates_base_by_one_minus_w_reflectance():
    # EEVEE: weight *= (1 - coat_weight * reflectance) for the layers beneath.
    # With a white tint the whole effect is that scalar attenuation plus the
    # additive coat lobe, so: r_coat == r_nocoat * atten + coat_lobe, where
    # coat_lobe is recovered from the black-base render the same way.
    ctx = make_plane_context(res=8)
    r_coat = _coat_render(ctx, base=0.8, tint=[1.0, 1.0, 1.0])
    r_nocoat = _coat_render(ctx, base=0.8, tint=[1.0, 1.0, 1.0], coat_weight=0.0)
    r0_coat = _coat_render(ctx, base=0.0, tint=[1.0, 1.0, 1.0])
    r0_nocoat = _coat_render(ctx, base=0.0, tint=[1.0, 1.0, 1.0], coat_weight=0.0)

    rough = torch.full((1,), _COAT_ROUGH)
    a, b = _env_ab(rough, torch.ones(1))          # flat plane: coat NV == 1
    atten = 1.0 - (0.04 * a + b)                  # 1 - w*reflectance at w=1
    coat_lobe = r0_coat - r0_nocoat * atten
    assert torch.allclose(r_coat, r_nocoat * atten + coat_lobe, atol=1e-6)
    # And the attenuation genuinely dims the base (reflectance > 0).
    assert float(atten) < 1.0


def test_coat_weight_zero_is_identity():
    ctx = make_plane_context(res=8)
    with_coat0 = _coat_render(ctx, base=0.8, tint=[1.0, 0.2, 0.2], coat_weight=0.0)
    no_coat = render_full_shading(_principled(
        base_color=torch.full((3,), 0.8), roughness=torch.full((1,), 0.5),
        specular_ior_level=torch.zeros(1), ior=torch.full((1,), 1.5)), ctx)
    assert torch.equal(with_coat0, no_coat)


def test_emission_sits_beneath_the_coat():
    # EEVEE: emission_data.emission = coat_tint * emission, weight taken after
    # the coat attenuation -- a green emission under a red coat is invisible.
    ctx = make_plane_context(res=8)
    emis = dict(emission_color=torch.tensor([0.0, 1.0, 0.0]),
                emission_strength=torch.full((1,), 2.0))
    r_emis = _coat_render(ctx, base=0.0, tint=[1.0, 0.0, 0.0], **emis)
    r_none = _coat_render(ctx, base=0.0, tint=[1.0, 0.0, 0.0])
    assert torch.allclose(r_emis, r_none, atol=1e-6)  # fully absorbed
    # Without the coat the same emission is plainly visible.
    r_emis_nc = _coat_render(ctx, base=0.0, tint=[1.0, 0.0, 0.0], coat_weight=0.0, **emis)
    r_none_nc = _coat_render(ctx, base=0.0, tint=[1.0, 0.0, 0.0], coat_weight=0.0)
    assert float((r_emis_nc - r_none_nc)[..., 1].min()) > 1.9  # ~= strength 2


def test_coat_tint_gradients_finite_and_flowing():
    # Absorption pow(tint, 1/NT) with a zero channel and a tilted shading
    # normal (NV < 1 -> exponent > 1) must stay NaN-free and keep the graph
    # connected for coat_tint and coat_weight.
    ctx = make_plane_context(res=4)
    tint = torch.tensor([0.7, 0.0, 0.3], requires_grad=True)
    weight = torch.full((1,), 0.8, requires_grad=True)
    c = _principled(
        base_color=torch.full((3,), 0.8), roughness=torch.full((1,), 0.5),
        normal=torch.tensor([0.3, 0.0, 0.95]),
        coat_weight=weight, coat_roughness=torch.full((1,), 0.1),
        coat_ior=torch.full((1,), 1.5), coat_tint=tint)
    render_full_shading(c, ctx).sum().backward()
    assert torch.isfinite(tint.grad).all() and float(tint.grad.abs().sum()) > 0.0
    assert torch.isfinite(weight.grad).all() and float(weight.grad.abs().sum()) > 0.0


def test_emission_uses_accumulated_coat_and_sheen_attenuation():
    """Emission is at the bottom of both Principled top-layer folds."""
    dtype = torch.float64
    ctx = make_plane_context(res=4, dtype=dtype)
    coat_weight = torch.tensor([0.75], dtype=dtype)
    coat_rough = torch.tensor([0.2], dtype=dtype)
    coat_ior = torch.tensor([1.5], dtype=dtype)
    sheen_weight = torch.tensor([0.8], dtype=dtype)
    sheen_rough = torch.tensor([1.0], dtype=dtype)
    sheen_tint = torch.tensor([0.8, 0.4, 0.2], dtype=dtype)
    emission_color = torch.tensor([0.3, 0.7, 1.1], dtype=dtype)
    emission_strength = torch.tensor([1.6], dtype=dtype)

    common = dict(
        base_color=torch.full((3,), 0.35, dtype=dtype),
        metallic=torch.zeros(1, dtype=dtype),
        roughness=torch.full((1,), 0.45, dtype=dtype),
        coat_weight=coat_weight,
        coat_roughness=coat_rough,
        coat_ior=coat_ior,
        coat_tint=torch.ones(3, dtype=dtype),
        sheen_weight=sheen_weight,
        sheen_roughness=sheen_rough,
        sheen_tint=sheen_tint,
    )
    without = render_full_shading(_principled(**common), ctx)
    with_emission = render_full_shading(_principled(
        **common,
        emission_color=emission_color,
        emission_strength=emission_strength,
    ), ctx)

    nv = torch.ones((4, 4, 1), dtype=dtype)
    ca, cb = _env_ab(coat_rough, nv)
    coat_reflectance = _f0_from_ior(coat_ior) * ca + cb
    coat_atten = (1.0 - coat_weight * coat_reflectance).clamp(min=0.0)
    sheen_atten, _ = sheen_layer(
        sheen_weight=sheen_weight,
        sheen_roughness=sheen_rough,
        sheen_tint=sheen_tint,
        n_dot_v=nv,
        n_dot_l=nv,
        light_dir=ctx.normal,
        view=ctx.view,
        normal=ctx.normal,
        irr=torch.zeros_like(ctx.normal),
        ambient=torch.zeros_like(ctx.normal),
    )
    expected_delta = emission_color * emission_strength * coat_atten * sheen_atten
    # Runtime socket conversion intentionally evaluates at float32, even when
    # geometry uses float64, hence the small cast-level tolerance.
    assert torch.allclose(with_emission - without, expected_delta, atol=1e-7, rtol=1e-7)
    # Both layers genuinely attenuate this configuration; the assertion above
    # must not pass accidentally with an all-ones factor.
    assert float(coat_atten.max()) < 1.0
    assert float(sheen_atten.max()) < 1.0


def _isolated_sheen(weight, tint):
    dtype = torch.float64
    scalar = torch.ones((1, 1, 1), dtype=dtype)
    rgb = torch.ones((1, 1, 3), dtype=dtype)
    return sheen_layer(
        sheen_weight=scalar * weight,
        sheen_roughness=scalar,
        sheen_tint=torch.as_tensor(tint, dtype=dtype).reshape(1, 1, 3),
        n_dot_v=scalar,
        n_dot_l=scalar,
        light_dir=rgb,
        view=rgb,
        normal=rgb,
        irr=rgb,
        ambient=torch.zeros_like(rgb),
    )


def test_linked_sheen_weight_and_tint_are_not_saturated_at_one():
    atten1, add1 = _isolated_sheen(1.0, [1.0, 1.0, 1.0])
    atten2, add2 = _isolated_sheen(2.0, [1.0, 1.0, 1.0])

    # A linked weight of two doubles the lobe and applies twice the directional
    # albedo loss. Saturating it at the socket UI maximum would make these equal.
    assert torch.allclose(add2, 2.0 * add1, atol=1e-12, rtol=1e-12)
    assert torch.allclose(atten2, (2.0 * atten1 - 1.0).clamp(min=0.0),
                          atol=1e-12, rtol=1e-12)

    # Attenuation keys off max(tint), while the additive lobe is tinted per
    # channel: doubling weight and halving a neutral tint is algebraically the
    # same layer as unit weight with a white tint.
    atten_half, add_half = _isolated_sheen(2.0, [0.5, 0.5, 0.5])
    assert torch.allclose(atten_half, atten1, atol=1e-12, rtol=1e-12)
    assert torch.allclose(add_half, add1, atol=1e-12, rtol=1e-12)

    # Extreme linked values may fully occlude lower layers, never invert them.
    atten_hdr, _ = _isolated_sheen(10.0, [4.0, 2.0, 1.0])
    assert torch.equal(atten_hdr, torch.zeros_like(atten_hdr))
    atten_neg, add_neg = _isolated_sheen(-1.0, [1.0, 1.0, 1.0])
    assert torch.equal(atten_neg, torch.ones_like(atten_neg))
    assert torch.equal(add_neg, torch.zeros_like(add_neg))


def test_linked_coat_weight_above_one_scales_lobe_without_negative_base():
    ctx = make_plane_context(res=4)
    base = _coat_render(ctx, base=0.8, tint=[1.0, 1.0, 1.0], coat_weight=0.0)
    at_one = _coat_render(ctx, base=0.8, tint=[1.0, 1.0, 1.0], coat_weight=1.0)
    at_two = _coat_render(ctx, base=0.8, tint=[1.0, 1.0, 1.0], coat_weight=2.0)

    rough = torch.full((1,), _COAT_ROUGH)
    ca, cb = _env_ab(rough, torch.ones(1))
    reflectance = 0.04 * ca + cb
    atten1 = (1.0 - reflectance).clamp(min=0.0)
    atten2 = (1.0 - 2.0 * reflectance).clamp(min=0.0)
    coat_lobe = at_one - base * atten1
    assert torch.allclose(at_two, base * atten2 + 2.0 * coat_lobe, atol=2e-6, rtol=1e-6)
    assert not torch.equal(at_two, at_one)

    # With weight > 1 a black tint extrapolates the absorption mix below zero;
    # the running lower-layer weight is still clamped to zero, not inverted.
    black_base = _coat_render(ctx, base=0.8, tint=[0.0, 0.0, 0.0], coat_weight=2.0)
    black_zero = _coat_render(ctx, base=0.0, tint=[0.0, 0.0, 0.0], coat_weight=2.0)
    assert torch.allclose(black_base, black_zero, atol=1e-6, rtol=1e-6)
