"""Pure-torch tests for the full-shading closure path (Principled / Mix Shader).

These verify the path is structurally correct and differentiable.
"""

import torch

from diff_bpy.engine import execute
from diff_bpy.ir import GraphIR, InputBinding, NodeInstance
from diff_bpy.nodes._context import make_plane_context
from diff_bpy.params import Parameter, ParamAddress, ParamStore, ParamTransform
from diff_bpy.render import LightParams, render_full_shading


def _principled_ir(color_binding):
    nodes = {
        "bsdf": NodeInstance("bsdf", "ShaderNodeBsdfPrincipled", {
            "Base Color": color_binding,
            "Metallic": InputBinding.from_const(0.0),
            "Roughness": InputBinding.from_const(0.5),
        }),
        "out": NodeInstance("out", "ShaderNodeOutputMaterial", {
            "Surface": InputBinding.from_link(("bsdf", "BSDF")),
        }),
    }
    return GraphIR(nodes=nodes, output=("bsdf", "BSDF"))


def test_full_shading_principled_is_lit_and_finite():
    ctx = make_plane_context(res=8)
    ir = _principled_ir(InputBinding.from_const([0.8, 0.2, 0.2, 1.0]))
    img = render_full_shading(execute(ir, ParamStore(), ctx), ctx)
    assert img.shape == (8, 8, 3)
    assert torch.isfinite(img).all()
    assert (img >= 0).all()
    assert float(img.sum()) > 0.0  # the surface is lit by the point light


def test_full_shading_grad_flows_to_base_color():
    ctx = make_plane_context(res=4)
    store = ParamStore()
    store.add("bc", Parameter.from_blender_value(
        [0.5, 0.5, 0.5], ParamAddress("bsdf", "socket", "Base Color"),
        ParamTransform(0.0, 1.0), "rgba"))
    ir = _principled_ir(InputBinding.from_param("bc"))
    render_full_shading(execute(ir, store, ctx), ctx).mean().backward()
    g = store["bc"].raw.grad
    assert g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0.0


def test_mix_shader_folds_two_emissions():
    ctx = make_plane_context(res=4)
    nodes = {
        "e1": NodeInstance("e1", "ShaderNodeEmission", {
            "Color": InputBinding.from_const([1.0, 0.0, 0.0, 1.0]),
            "Strength": InputBinding.from_const(1.0)}),
        "e2": NodeInstance("e2", "ShaderNodeEmission", {
            "Color": InputBinding.from_const([0.0, 0.0, 1.0, 1.0]),
            "Strength": InputBinding.from_const(1.0)}),
        "mix": NodeInstance("mix", "ShaderNodeMixShader", {
            "Fac": InputBinding.from_const(0.5),
            "Shader": InputBinding.from_link(("e1", "Emission")),
            "Shader_001": InputBinding.from_link(("e2", "Emission"))}),
    }
    ir = GraphIR(nodes=nodes, output=("mix", "Shader"))
    img = render_full_shading(execute(ir, ParamStore(), ctx), ctx)
    assert torch.allclose(img[0, 0], torch.tensor([0.5, 0.0, 0.5]), atol=1e-6)


def test_mix_shader_unconnected_branch_is_black():
    # An unconnected Mix Shader input folds as black (EEVEE semantics), so a
    # half-mix of a red emission against an empty socket is half-red -- and must
    # not crash.
    ctx = make_plane_context(res=4)
    nodes = {
        "e1": NodeInstance("e1", "ShaderNodeEmission", {
            "Color": InputBinding.from_const([1.0, 0.0, 0.0, 1.0]),
            "Strength": InputBinding.from_const(1.0)}),
        "mix": NodeInstance("mix", "ShaderNodeMixShader", {
            "Fac": InputBinding.from_const(0.5),
            "Shader": InputBinding.from_link(("e1", "Emission"))}),  # Shader_001 unconnected
    }
    ir = GraphIR(nodes=nodes, output=("mix", "Shader"))
    img = render_full_shading(execute(ir, ParamStore(), ctx), ctx)
    assert torch.isfinite(img).all()
    assert torch.allclose(img[0, 0], torch.tensor([0.5, 0.0, 0.0]), atol=1e-6)


def test_light_intensity_is_external_input_and_brightens():
    ctx = make_plane_context(res=4)
    closure = execute(_principled_ir(InputBinding.from_const([0.8, 0.8, 0.8, 1.0])),
                      ParamStore(), ctx)
    dim = render_full_shading(closure, ctx, light=LightParams(intensity=10.0))
    bright = render_full_shading(closure, ctx, light=LightParams(intensity=40.0))
    assert float(bright.sum()) > float(dim.sum())


def test_light_intensity_is_optimizable():
    ctx = make_plane_context(res=4)
    light = LightParams(intensity=20.0, optimize_intensity=True)
    assert len(list(light.parameters())) == 1  # intensity is exposed for the optimizer

    ir = _principled_ir(InputBinding.from_const([0.8, 0.2, 0.2, 1.0]))
    img = render_full_shading(execute(ir, ParamStore(), ctx), ctx, light=light)
    img.mean().backward()
    g = light.intensity.grad
    assert g is not None and torch.isfinite(g).all() and float(g.abs()) > 0.0


def test_ambient_is_optimizable():
    """The world ambient term is exposed as an optimizable light parameter."""
    light = LightParams(optimize_ambient=True)
    assert any(p is light.ambient for p in light.parameters())
    ctx = make_plane_context(res=4)
    ir = _principled_ir(InputBinding.from_const([0.8, 0.2, 0.2, 1.0]))
    render_full_shading(execute(ir, ParamStore(), ctx), ctx, light=light).mean().backward()
    assert light.ambient.grad is not None and float(light.ambient.grad.abs()) > 0.0


# ---------------------------------------------------------------------------
# Quantitative EEVEE alignment (bpy). The shading model is derived from EEVEE's
# math (point-light radiance P/(4*pi^2*d^2), per-closure BRDFs, multiscatter GGX
# + F82), not calibrated, so these assert real closeness rather than xfail.
# ---------------------------------------------------------------------------

import numpy as np  # noqa: E402
import pytest  # noqa: E402


def _render_pair(build, res=32):
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=res)
    ours = render_full_shading(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=res))
    return ours[2:-2, 2:-2], ref[2:-2, 2:-2]


@pytest.mark.bpy
def test_principled_sheen_attenuates_emission_differential_against_oracle():
    """The emission delta carries sheen's lower-layer attenuation in EEVEE."""
    emission = np.asarray([0.8, 0.4, 0.2], dtype=np.float32)

    def material(strength):
        def build(nt):
            n = nt.nodes.new("ShaderNodeBsdfPrincipled")
            n.inputs["Base Color"].default_value = (0.25, 0.25, 0.25, 1.0)
            n.inputs["Roughness"].default_value = 0.45
            n.inputs["Sheen Weight"].default_value = 1.0
            n.inputs["Sheen Roughness"].default_value = 1.0
            n.inputs["Sheen Tint"].default_value = (1.0, 1.0, 1.0, 1.0)
            n.inputs["Emission Color"].default_value = (*emission, 1.0)
            n.inputs["Emission Strength"].default_value = strength
            out = nt.nodes.new("ShaderNodeOutputMaterial")
            nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])

        return build

    ours_on, ref_on = _render_pair(material(1.0))
    ours_off, ref_off = _render_pair(material(0.0))
    ours_delta = ours_on - ours_off
    ref_delta = ref_on - ref_off
    abs_err = np.abs(ours_delta - ref_delta)

    # At roughness 1 the sheen LUT removes substantial energy. The historical
    # bug added the raw emission after the sheen fold, producing exactly the
    # unattenuated input colour instead of this differential.
    assert float(ours_delta[..., 0].mean()) < float(emission[0]) * 0.9
    assert float(abs_err.mean()) < 0.01, f"mean abs {abs_err.mean():.4f}"
    assert float(abs_err.max()) < 0.02, f"max abs {abs_err.max():.4f}"


@pytest.mark.bpy
def test_principled_linked_overrange_layer_weights_against_oracle():
    """Linked coat/sheen weights retain values above their socket UI maximum."""
    emission = np.asarray([0.8, 0.4, 0.2], dtype=np.float32)

    def material(strength):
        def build(nt):
            weight = nt.nodes.new("ShaderNodeValue")
            weight.outputs["Value"].default_value = 2.0
            n = nt.nodes.new("ShaderNodeBsdfPrincipled")
            n.inputs["Base Color"].default_value = (0.25, 0.25, 0.25, 1.0)
            n.inputs["Roughness"].default_value = 0.45
            nt.links.new(weight.outputs["Value"], n.inputs["Coat Weight"])
            n.inputs["Coat Roughness"].default_value = 0.2
            n.inputs["Coat IOR"].default_value = 1.5
            n.inputs["Coat Tint"].default_value = (1.0, 1.0, 1.0, 1.0)
            nt.links.new(weight.outputs["Value"], n.inputs["Sheen Weight"])
            n.inputs["Sheen Roughness"].default_value = 1.0
            # At weight 2 this neutral half-tint has the same sheen coverage as
            # a white tint at weight 1. Clamping the linked weight breaks that.
            n.inputs["Sheen Tint"].default_value = (0.5, 0.5, 0.5, 1.0)
            n.inputs["Emission Color"].default_value = (*emission, 1.0)
            n.inputs["Emission Strength"].default_value = strength
            out = nt.nodes.new("ShaderNodeOutputMaterial")
            nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])

        return build

    ours_on, ref_on = _render_pair(material(1.0))
    ours_off, ref_off = _render_pair(material(0.0))
    ours_delta = ours_on - ours_off
    ref_delta = ref_on - ref_off
    abs_err = np.abs(ours_delta - ref_delta)
    assert float(ours_delta[..., 0].mean()) < float(emission[0]) * 0.8
    assert float(abs_err.mean()) < 0.012, f"mean abs {abs_err.mean():.4f}"
    assert float(abs_err.max()) < 0.025, f"max abs {abs_err.max():.4f}"


@pytest.mark.bpy
def test_diffuse_alignment_against_oracle():
    """Pure Lambert diffuse is reproduced near-exactly (derived light units)."""
    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfDiffuse")
        n.inputs["Color"].default_value = (0.8, 0.3, 0.2, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])

    ours, ref = _render_pair(build)
    abs_err = np.abs(ours - ref)
    assert float(abs_err.max()) < 0.02, f"max abs {abs_err.max():.4f}"
    assert float(abs_err.mean()) < 0.005, f"mean abs {abs_err.mean():.4f}"


@pytest.mark.bpy
def test_principled_alignment_against_oracle():
    """Principled (diffuse + dielectric specular) aligns to the oracle."""
    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfPrincipled")
        n.inputs["Base Color"].default_value = (0.8, 0.2, 0.2, 1.0)
        n.inputs["Metallic"].default_value = 0.0
        n.inputs["Roughness"].default_value = 0.5
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])

    ours, ref = _render_pair(build)
    abs_err = np.abs(ours - ref)
    rel_err = abs_err / (np.abs(ref) + 1e-2)
    assert float(abs_err.mean()) < 0.05, f"mean abs {abs_err.mean():.4f}"
    assert float(rel_err.mean()) < 0.06, f"mean rel {rel_err.mean():.4f}"


@pytest.mark.bpy
def test_principled_alpha_alignment_against_oracle():
    """Principled Alpha composites the full closure against the black film."""
    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfPrincipled")
        n.inputs["Base Color"].default_value = (0.05, 0.05, 0.05, 1.0)
        n.inputs["Alpha"].default_value = 0.35
        n.inputs["Emission Color"].default_value = (0.0, 1.0, 0.0, 1.0)
        n.inputs["Emission Strength"].default_value = 4.0
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])

    ours, ref = _render_pair(build)
    abs_err = np.abs(ours - ref)
    assert float(abs_err.mean()) < 0.03, f"mean abs {abs_err.mean():.4f}"
    assert float(abs_err.max()) < 0.20, f"max abs {abs_err.max():.4f}"


@pytest.mark.bpy
def test_principled_transmission_alignment_against_oracle():
    """Transmission Weight removes the base lobe while keeping dielectric spec."""
    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfPrincipled")
        n.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)
        n.inputs["Roughness"].default_value = 0.5
        n.inputs["Transmission Weight"].default_value = 1.0
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])

    ours, ref = _render_pair(build)
    abs_err = np.abs(ours - ref)
    assert float(abs_err.mean()) < 0.02, f"mean abs {abs_err.mean():.4f}"
    assert float(abs_err.max()) < 0.08, f"max abs {abs_err.max():.4f}"


@pytest.mark.bpy
def test_principled_ior_specular_alignment_against_oracle():
    """Non-default IOR drives the dielectric F0 (EEVEE: F0_from_ior(ior)*2*level).

    Audit finding #8: the old forward hardcoded F0 = 0.08*level and rendered
    IOR=1.5 and IOR=2.0 identically; at IOR=2.0 the true F0 is 1/9 vs 0.04 and
    the measured error was mean-abs 0.36 / mean-rel 0.33. After the fix the same
    material measures mean-abs ~0.044 / mean-rel ~0.052 (the residual is the
    known dielectric multiscatter/diffuse-layering approximation).
    """
    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfPrincipled")
        n.inputs["Base Color"].default_value = (0.8, 0.2, 0.2, 1.0)
        n.inputs["Roughness"].default_value = 0.3
        n.inputs["IOR"].default_value = 2.0
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])

    ours, ref = _render_pair(build)
    abs_err = np.abs(ours - ref)
    rel_err = abs_err / (np.abs(ref) + 1e-2)
    assert float(abs_err.mean()) < 0.06, f"mean abs {abs_err.mean():.4f}"
    assert float(rel_err.mean()) < 0.07, f"mean rel {rel_err.mean():.4f}"


@pytest.mark.bpy
def test_principled_metallic_transmission_alignment_against_oracle():
    """A full metal keeps its full conductor lobe at Transmission Weight 1.

    Audit finding #10: EEVEE splits the metallic lobe before the transmission
    split (oracle-verified: Transmission 0 and 1 render identically at
    Metallic=1), but the old forward scaled the metal lobe by (1-transmission)
    and rendered ~black (mean-rel 0.99). HDR highlight -> assert relative error.
    """
    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfPrincipled")
        n.inputs["Base Color"].default_value = (0.9, 0.7, 0.3, 1.0)
        n.inputs["Metallic"].default_value = 1.0
        n.inputs["Roughness"].default_value = 0.3
        n.inputs["Transmission Weight"].default_value = 1.0
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])

    ours, ref = _render_pair(build)
    rel_err = np.abs(ours - ref) / (np.abs(ref) + 1e-2)
    assert float(ours.mean()) > 1.0, f"metal lobe missing (mean {ours.mean():.4f})"
    assert float(rel_err.mean()) < 0.03, f"mean rel {rel_err.mean():.4f}"


@pytest.mark.bpy
def test_principled_coat_tint_alignment_against_oracle():
    """A red Coat Tint darkens the base to red under a WHITE coat highlight.

    Audit finding #9: EEVEE renders the coat lobe white and applies Coat Tint
    as volume absorption to the layers beneath (pow(tint, 1/NT), mixed by
    coat_weight) plus a (1 - w*reflectance) attenuation; the old forward tinted
    the coat's own F0 instead (layer colors inverted, mean-abs 0.60 on this
    material). After the restructure it measures mean-abs ~0.010.
    """
    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfPrincipled")
        n.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)
        n.inputs["Roughness"].default_value = 0.4
        n.inputs["Coat Weight"].default_value = 1.0
        n.inputs["Coat Tint"].default_value = (1.0, 0.0, 0.0, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])

    ours, ref = _render_pair(build)
    abs_err = np.abs(ours - ref)
    rel_err = abs_err / (np.abs(ref) + 1e-2)
    assert float(abs_err.mean()) < 0.015, f"mean abs {abs_err.mean():.4f}"
    assert float(rel_err.mean()) < 0.025, f"mean rel {rel_err.mean():.4f}"


@pytest.mark.bpy
def test_principled_metallic_specular_tint_alignment_against_oracle():
    """A coloured Specular Tint on a flat metal must not disturb alignment.

    Audit finding #13: the Principled conductor F82 edge tint is Specular Tint
    (EEVEE: brdf_f82_tint_lut(F0=base, F82=specular_tint)). On the canonical
    flat plane EEVEE renders red and white tints byte-identically (measured
    mean|d| == 0.0 on the oracle) -- the F82 edge term vanishes at normal
    incidence -- so this asserts the wiring keeps the metallic-class alignment.
    """
    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfPrincipled")
        n.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)
        n.inputs["Metallic"].default_value = 1.0
        n.inputs["Roughness"].default_value = 0.4
        n.inputs["Specular Tint"].default_value = (1.0, 0.0, 0.0, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])

    ours, ref = _render_pair(build)
    rel_err = np.abs(ours - ref) / (np.abs(ref) + 1e-2)
    assert float(rel_err.mean()) < 0.02, f"mean rel {rel_err.mean():.4f}"


@pytest.mark.bpy
def test_principled_coat_alignment_against_oracle():
    """Principled Coat adds the sharp clearcoat highlight."""
    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfPrincipled")
        n.inputs["Base Color"].default_value = (0.04, 0.015, 0.005, 1.0)
        n.inputs["Specular IOR Level"].default_value = 0.073
        n.inputs["Coat Weight"].default_value = 0.073
        n.inputs["Coat Roughness"].default_value = 0.209
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])

    ours, ref = _render_pair(build, res=64)
    abs_err = np.abs(ours - ref)
    assert float(abs_err.mean()) < 0.02, f"mean abs {abs_err.mean():.4f}"
    assert float(abs_err.max()) < 0.16, f"max abs {abs_err.max():.4f}"


@pytest.mark.bpy
def test_principled_coat_over_bumped_base_keeps_central_highlight():
    """Coat over a normal-mapped base keeps its bright central highlight.

    EEVEE reflects the clearcoat off the GEOMETRIC normal when Coat Normal is
    unconnected, so a fine bump/normal-map material keeps the single sharp central
    coat highlight while the base GGX lobe is scattered by the bump. The old code
    used the bumped base normal for the coat too, scattering the highlight away --
    a failure ``clamp_mean`` hides (the highlight is a tiny HDR region). This locks
    the behavior by checking the highlight is actually present at the oracle's peak.
    """
    def build(nt):
        p = nt.nodes.new("ShaderNodeBsdfPrincipled")
        p.inputs["Metallic"].default_value = 1.0
        p.inputs["Roughness"].default_value = 0.1
        p.inputs["Coat Weight"].default_value = 1.0
        tex = nt.nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = 50.0
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = 0.5
        nt.links.new(tex.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], p.inputs["Normal"])
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(p.outputs["BSDF"], out.inputs["Surface"])

    ours, ref = _render_pair(build, res=64)
    oc, rc = np.clip(ours, 0, 1), np.clip(ref, 0, 1)
    # Locate the oracle's brightest pixel (the central clearcoat highlight).
    iy, ix = np.unravel_index(int(rc.sum(-1).argmax()), rc.shape[:2])
    assert float(rc[iy, ix].max()) > 0.5, f"oracle coat highlight absent ({rc[iy, ix]})"
    # Ours must be bright there too -- with the bug the coat highlight scattered
    # away and this pixel was ~0.
    assert float(oc[iy, ix].max()) > 0.4, (
        f"central coat highlight missing in ours at ({iy},{ix}): {oc[iy, ix]} "
        f"-- the coat must reflect off the geometric normal, not the bumped one")


def test_ms_tilt_falloff_identity_at_facing_and_decays():
    """Multiscatter tilt-falloff invariants (pure-torch).

    Must be EXACTLY 1.0 at ``n_dot_v == 1`` so the canonical flat plane -- and the
    aligned flat metals (iron/gold/...) -- stay byte-identical, and must decay as
    the shading normal tilts, matching EEVEE's view-dependent multiscatter.
    """
    from diff_bpy.render.eevee_forward import _ms_tilt_falloff
    for rough in (0.1, 0.3, 0.5, 0.8, 1.0):
        r = torch.tensor([[rough]])
        # Identity at facing incidence -> flat metals unchanged (byte-for-byte).
        assert float(_ms_tilt_falloff(torch.ones(1, 1, 1), r)) == 1.0, rough
        # Tilted away from the view -> attenuated below 1, and monotonic in tilt.
        f_mid = float(_ms_tilt_falloff(torch.full((1, 1, 1), 0.7), r))
        f_low = float(_ms_tilt_falloff(torch.full((1, 1, 1), 0.3), r))
        assert f_low <= f_mid <= 1.0, rough
        assert f_low < 1.0, rough
