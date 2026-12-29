"""Tests for ShaderNodeBsdfAnisotropic (Anisotropic/Glossy BSDF).

Closure/param mapping (pure torch), gradient-flows-through-render, and
@pytest.mark.bpy full-shading alignment against the EEVEE oracle (multiscatter
GGX glossy).

Anisotropy semantics (verified empirically on Blender 5.2 EEVEE,
``test_eevee_ignores_anisotropy``): EEVEE does not shade the Anisotropy /
Rotation / Tangent inputs *at all* — renders are bit-identical for any values,
even under an oblique light where an anisotropic lobe would visibly stretch,
and likewise for Principled's Anisotropic inputs. In the default EEVEE mode the
forward's isotropic lobe is therefore exact alignment, not a simplification;
the inputs are carried on ``SurfaceParams`` but deliberately inert.

**Cycles is the ground truth for anisotropy**:
``render_full_shading(engine="CYCLES")`` shades those inputs with the exact
anisotropic GGX of ``render/cycles_ggx.py``, aligned against
``oracle.render_material(..., engine="CYCLES")`` (see the ``test_cycles_*``
tests: isotropic sweep ~0.01-0.2% mean relative, anisotropic cases ~0.1-0.8%,
Principled dielectric ~4% — a Cycles layering residual, not the aniso lobe).

Off-normal alignment boundary (``test_oblique_*``): under an oblique light the
whole image is far-from-peak GGX tail. EEVEE's punctual-light specular there is
dimmer than true GGX at mid roughness (~2x at roughness 0.4 — consistent with
EEVEE evaluating specular through its LTC area-light pipeline, whose transformed
clamped-cosine tail dies faster than the GGX power-law tail), while roughness
0.8 stays within ~2% and diffuse within ~0.1%. The mid-roughness case is an
honest xfail; the aligned regimes are asserted.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from diff_bpy.closure import BsdfClosure
from diff_bpy.engine import execute
from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.registry import get
from diff_bpy.render import render_full_shading

BL = "ShaderNodeBsdfAnisotropic"

# Oblique light placements over the [-1,1]^2 plane. GRAZING (elevation ~18deg at
# the plane centre) maximises how visible an anisotropic stretch would be and is
# used for the EEVEE-vs-EEVEE invariance renders; OBLIQUE (~34deg) is where the
# forward-vs-oracle tolerances below were measured.
GRAZING_LIGHT = (1.8, 0.0, 0.6)
OBLIQUE_LIGHT = (1.5, 0.0, 1.0)


def _fwd():
    fn = get(BL)
    assert fn is not None, f"{BL} not registered"
    return fn


def test_returns_bsdf_closure():
    out = _fwd()({"Color": torch.tensor([0.3, 0.5, 0.7])}, {}, None)
    assert set(out) == {"BSDF"}
    c = out["BSDF"]
    assert isinstance(c, BsdfClosure) and c.kind == "glossy"
    assert torch.allclose(c.params.base_color, torch.tensor([0.3, 0.5, 0.7]))


def test_default_color():
    c = _fwd()({}, {}, None)["BSDF"]
    assert c.params.base_color.shape == (3,)


def test_normal_passthrough():
    c = _fwd()({"Color": torch.tensor([0.5, 0.5, 0.5]),
                 "Normal": torch.tensor([0.0, 1.0, 0.0])}, {}, None)["BSDF"]
    assert c.params.normal is not None


def test_gradient_flows_through_render():
    # render_full_shading runs in float32, so a float64 finite-difference
    # gradcheck through the GGX specular lobe is numerically unreliable; assert
    # the gradient genuinely reaches the input and is finite.
    ctx = make_plane_context(res=3)
    color = torch.tensor([0.55, 0.42, 0.30], requires_grad=True)
    bsdf = _fwd()({"Color": color}, {}, ctx)["BSDF"]
    render_full_shading(bsdf, ctx).mean().backward()
    assert color.grad is not None and torch.isfinite(color.grad).all()
    assert float(color.grad.abs().sum()) > 0.0


@pytest.mark.bpy
def test_alignment_against_oracle():
    """EEVEE-derived glossy (multiscatter GGX) aligns to the oracle.

    HDR highlight, so alignment is asserted on relative error with the outer 2px
    cropped (plane-edge AA).
    """
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    def build(nt):
        n = nt.nodes.new(BL)
        if "Color" in n.inputs:
            n.inputs["Color"].default_value = (0.6, 0.7, 0.9, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=32)
    ours = render_full_shading(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=32))
    o, r = ours[2:-2, 2:-2], ref[2:-2, 2:-2]
    abs_err = np.abs(o - r)
    rel_err = abs_err / (np.abs(r) + 1e-2)
    assert float(abs_err.mean()) < 0.15, f"mean abs {abs_err.mean():.4f}"
    assert float(rel_err.mean()) < 0.05, f"mean rel {rel_err.mean():.4f}"
    assert float(np.percentile(rel_err, 95)) < 0.12, f"p95 rel {np.percentile(rel_err, 95):.4f}"


# ---------------------------------------------------------------------------
# Anisotropy inputs: inert by design, matching EEVEE (verified below).
# ---------------------------------------------------------------------------


def test_anisotropy_inputs_inert_in_forward():
    """Anisotropy / Rotation / Tangent (incl. a per-pixel spatially-varying
    tangent field) must not change the forward — matching EEVEE, which renders
    them bit-identically (see ``test_eevee_ignores_anisotropy``)."""
    ctx = make_plane_context(res=8)
    common = {"Color": torch.tensor([0.6, 0.7, 0.9]),
              "Roughness": torch.tensor([0.4])}
    base = render_full_shading(_fwd()(dict(common), {}, ctx)["BSDF"], ctx)

    tang = torch.stack([ctx.uv[..., 1] - 0.5, 0.5 - ctx.uv[..., 0],
                        torch.zeros_like(ctx.uv[..., 0])], dim=-1)  # radial swirl
    tang = tang / tang.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    varied = _fwd()({**common,
                     "Anisotropy": torch.tensor([0.9]),
                     "Rotation": torch.tensor([0.3]),
                     "Tangent": tang}, {}, ctx)["BSDF"]
    assert varied.params.anisotropy is not None          # carried on the closure...
    assert varied.params.tangent.shape == (8, 8, 3)      # ...incl. per-pixel tangent
    assert torch.equal(render_full_shading(varied, ctx), base)  # ...but inert


def _glossy_build(aniso=0.0, rot=0.0, rough=0.4, radial_tangent=False):
    def build(nt):
        n = nt.nodes.new(BL)
        n.inputs["Color"].default_value = (0.6, 0.7, 0.9, 1.0)
        n.inputs["Roughness"].default_value = rough
        n.inputs["Anisotropy"].default_value = aniso
        n.inputs["Rotation"].default_value = rot
        if radial_tangent:
            t = nt.nodes.new("ShaderNodeTangent")
            t.direction_type = "RADIAL"
            t.axis = "Z"
            nt.links.new(t.outputs["Tangent"], n.inputs["Tangent"])
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])
    return build


@pytest.mark.bpy
def test_eevee_ignores_anisotropy():
    """EEVEE 5.2 does not shade anisotropy: bit-identical renders regardless of
    Anisotropy / Rotation / a connected spatially-varying RADIAL tangent, under
    a grazing light where an anisotropic lobe would visibly stretch. Also holds
    for Principled's Anisotropic / Anisotropic Rotation. If a future Blender
    starts shading these inputs, this test fails and the forward needs a real
    anisotropic-GGX lobe."""
    import dataclasses

    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.scene import DEFAULT

    cfg = dataclasses.replace(DEFAULT, resolution=32, light_location=GRAZING_LIGHT)

    base = render_material(make_material(_glossy_build()), cfg)
    varied = render_material(
        make_material(_glossy_build(aniso=0.9, rot=0.25, radial_tangent=True)), cfg)
    assert float(np.abs(varied - base).max()) < 1e-6

    def principled(aniso, rot):
        def build(nt):
            n = nt.nodes.new("ShaderNodeBsdfPrincipled")
            n.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)
            n.inputs["Metallic"].default_value = 1.0
            n.inputs["Roughness"].default_value = 0.4
            n.inputs["Anisotropic"].default_value = aniso
            n.inputs["Anisotropic Rotation"].default_value = rot
            out = nt.nodes.new("ShaderNodeOutputMaterial")
            nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])
        return build

    pbase = render_material(make_material(principled(0.0, 0.0)), cfg)
    pvaried = render_material(make_material(principled(0.9, 0.25)), cfg)
    assert float(np.abs(pvaried - pbase).max()) < 1e-6


def _oblique_errors(rough):
    """Forward-vs-oracle errors under the oblique light for a glossy material
    with anisotropy params set and a spatially-varying RADIAL tangent linked
    (both inert; they must also not disturb tracing/execution)."""
    import dataclasses

    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render.lighting import LightParams
    from diff_bpy.scene import DEFAULT
    from diff_bpy.trace import trace_material

    mat = make_material(_glossy_build(aniso=0.9, rot=0.3, rough=rough,
                                      radial_tangent=True))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=32)
    light = LightParams(location=OBLIQUE_LIGHT)
    ours = render_full_shading(execute(ir, store, ctx), ctx, light=light)
    ours = ours.detach().cpu().numpy()
    cfg = dataclasses.replace(DEFAULT, resolution=32, light_location=OBLIQUE_LIGHT)
    ref = render_material(mat, cfg)
    o, r = ours[2:-2, 2:-2], ref[2:-2, 2:-2]
    abs_err = np.abs(o - r)
    rel_err = abs_err / (np.abs(r) + 1e-2)
    return abs_err, rel_err


@pytest.mark.bpy
def test_oblique_alignment_high_roughness():
    """Off-normal incidence, roughness 0.8: the glossy forward stays aligned
    (measured ~1.6% mean relative) with anisotropy params + a linked RADIAL
    tangent along for the ride."""
    abs_err, rel_err = _oblique_errors(rough=0.8)
    assert float(rel_err.mean()) < 0.05, f"mean rel {rel_err.mean():.4f}"
    assert float(np.percentile(rel_err, 95)) < 0.12, f"p95 rel {np.percentile(rel_err, 95):.4f}"


# ---------------------------------------------------------------------------
# Cycles mode: the anisotropic ground truth (engine="CYCLES").
# ---------------------------------------------------------------------------


def _cycles_closure(aniso=0.5, rot=0.3, rough=0.4, tangent=None):
    inputs = {"Color": torch.tensor([0.8, 0.8, 0.8]),
              "Roughness": torch.tensor([rough]),
              "Anisotropy": torch.tensor([aniso]),
              "Rotation": torch.tensor([rot])}
    if tangent is not None:
        inputs["Tangent"] = tangent
    return _fwd()(inputs, {}, None)["BSDF"]


def test_cycles_alpha_mappings():
    from diff_bpy.render.cycles_ggx import disney_alphas, glossy_alphas

    r = torch.tensor([0.4])
    ax, ay = glossy_alphas(r, torch.tensor([0.5]))
    assert float(ax) == pytest.approx(0.16 * 0.5)          # alpha*(1-a)
    assert float(ay) == pytest.approx(0.16 / 0.5)          # alpha/(1-a)
    ax, ay = glossy_alphas(r, torch.tensor([-0.5]))        # negative swaps roles
    assert float(ax) == pytest.approx(0.16 / 0.5)
    assert float(ay) == pytest.approx(0.16 * 0.5)
    ax, ay = glossy_alphas(r, torch.tensor([0.9]))
    assert float(ay) == 1.0                                # saturated (0.16/0.1 = 1.6)
    ax, ay = disney_alphas(r, torch.tensor([0.9]))
    aspect = (1.0 - 0.9 * 0.9) ** 0.5
    assert float(ax) == pytest.approx(0.16 / aspect, rel=1e-5)
    assert float(ay) == pytest.approx(0.16 * aspect, rel=1e-5)


def test_cycles_engine_shades_anisotropy():
    """engine='CYCLES' actually responds to the (EEVEE-inert) inputs."""
    ctx = make_plane_context(res=8)
    base = render_full_shading(_cycles_closure(aniso=0.0), ctx, engine="CYCLES")
    varied = render_full_shading(_cycles_closure(aniso=0.7), ctx, engine="CYCLES")
    rotated = render_full_shading(_cycles_closure(aniso=0.7, rot=0.1), ctx,
                                  engine="CYCLES")
    assert float((varied - base).abs().max()) > 1e-3
    assert float((rotated - varied).abs().max()) > 1e-3
    # EEVEE mode stays inert for the same closures.
    e0 = render_full_shading(_cycles_closure(aniso=0.0), ctx)
    e7 = render_full_shading(_cycles_closure(aniso=0.7), ctx)
    assert torch.equal(e0, e7)


def test_cycles_rotation_half_turn_is_identity():
    """Rotation 0.5 maps T -> -T; the lobe is quadratic in the tangent frame,
    so it must render identically to rotation 0 (Cycles agrees: verified
    bit-identical on the oracle in test_cycles_alignment_screenshot_config)."""
    ctx = make_plane_context(res=8)
    a = render_full_shading(_cycles_closure(aniso=0.7, rot=0.5), ctx, engine="CYCLES")
    b = render_full_shading(_cycles_closure(aniso=0.7, rot=0.0), ctx, engine="CYCLES")
    assert float((a - b).abs().max()) < 1e-5


def test_cycles_rotation_quarter_equals_aniso_flip():
    """Rotation 0.25 swaps the tangent frame axes == flipping the aniso sign
    (Cycles renders these bit-identically; the forward must agree)."""
    ctx = make_plane_context(res=8)
    a = render_full_shading(_cycles_closure(aniso=0.7, rot=0.25), ctx, engine="CYCLES")
    b = render_full_shading(_cycles_closure(aniso=-0.7, rot=0.0), ctx, engine="CYCLES")
    assert float((a - b).abs().max()) < 1e-5


def test_cycles_gradients_reach_aniso_inputs():
    """Anisotropy / Rotation / a per-pixel Tangent field are optimizable in
    Cycles mode: finite, nonzero gradients through the render."""
    ctx = make_plane_context(res=6)
    aniso = torch.tensor([0.5], requires_grad=True)
    rot = torch.tensor([0.3], requires_grad=True)
    tang = torch.stack([ctx.uv[..., 1] - 0.5, 0.5 - ctx.uv[..., 0],
                        torch.zeros_like(ctx.uv[..., 0])], dim=-1)
    tang = (tang / tang.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clone()
    tang.requires_grad_(True)
    bsdf = _fwd()({"Color": torch.tensor([0.8, 0.8, 0.8]),
                   "Roughness": torch.tensor([0.4]),
                   "Anisotropy": aniso, "Rotation": rot, "Tangent": tang}, {}, ctx)["BSDF"]
    render_full_shading(bsdf, ctx, engine="CYCLES").mean().backward()
    for leaf in (aniso, rot, tang):
        assert leaf.grad is not None and torch.isfinite(leaf.grad).all()
        assert float(leaf.grad.abs().sum()) > 0.0


def test_cycles_anisotropy_self_recovery():
    """The point of the exercise: Anisotropy is recoverable by gradient descent
    against a target render (self-supervised, pure torch)."""
    ctx = make_plane_context(res=16)

    target = render_full_shading(_cycles_closure(aniso=0.6), ctx,
                                 engine="CYCLES").detach()
    aniso = torch.tensor([0.1], requires_grad=True)
    opt = torch.optim.Adam([aniso], lr=0.05)
    for _ in range(60):
        opt.zero_grad()
        bsdf = _fwd()({"Color": torch.tensor([0.8, 0.8, 0.8]),
                       "Roughness": torch.tensor([0.4]),
                       "Anisotropy": aniso,
                       "Rotation": torch.tensor([0.3])}, {}, ctx)["BSDF"]
        loss = (render_full_shading(bsdf, ctx, engine="CYCLES") - target).pow(2).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            aniso.clamp_(-1.0, 1.0)
    got = float(aniso.detach())
    assert abs(got - 0.6) < 0.05, f"recovered {got:.3f}, want 0.6"


def _cycles_forward_vs_oracle(build, res=64):
    import dataclasses

    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.scene import DEFAULT
    from diff_bpy.trace import trace_material

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=res)
    ours = render_full_shading(execute(ir, store, ctx), ctx, engine="CYCLES")
    ours = ours.detach().cpu().numpy()
    cfg = dataclasses.replace(DEFAULT, resolution=res)
    ref = render_material(mat, cfg, engine="CYCLES")
    o, r = ours[2:-2, 2:-2], ref[2:-2, 2:-2]
    rel = np.abs(o - r) / (np.abs(r) + 1e-2)
    return float(rel.mean()), float(np.percentile(rel, 95))


def _glossy_cycles_build(aniso=0.0, rot=0.0, rough=0.4, dist="MULTI_GGX", tangent=None):
    def build(nt):
        n = nt.nodes.new(BL)
        n.distribution = dist
        n.inputs["Color"].default_value = (0.6, 0.7, 0.9, 1.0)
        n.inputs["Roughness"].default_value = rough
        n.inputs["Anisotropy"].default_value = aniso
        n.inputs["Rotation"].default_value = rot
        if tangent is not None:
            t = nt.nodes.new("ShaderNodeTangent")
            t.direction_type = tangent
            t.axis = "Z"
            nt.links.new(t.outputs["Tangent"], n.inputs["Tangent"])
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])
    return build


@pytest.mark.bpy
def test_cycles_alignment_glossy():
    """Cycles-mode forward vs the Cycles oracle across the anisotropic regimes:
    isotropic, brushed disk (default radial tangent), UV-tangent streak,
    rotation, negative anisotropy, and MULTI_GGX energy compensation."""
    cases = {
        "iso ggx": _glossy_cycles_build(dist="GGX"),
        "a09 radial": _glossy_cycles_build(aniso=0.9, dist="GGX"),
        "a09 uv": _glossy_cycles_build(aniso=0.9, dist="GGX", tangent="UV_MAP"),
        "a09 uv rot125": _glossy_cycles_build(aniso=0.9, rot=0.125, dist="GGX",
                                              tangent="UV_MAP"),
        "a-09 multiggx": _glossy_cycles_build(aniso=-0.9),
        "a09 multiggx": _glossy_cycles_build(aniso=0.9),
        "iso multiggx r08": _glossy_cycles_build(rough=0.8),
    }
    for name, build in cases.items():
        mean, p95 = _cycles_forward_vs_oracle(build)
        assert mean < 0.015, f"{name}: mean rel {mean:.4f}"
        assert p95 < 0.05, f"{name}: p95 rel {p95:.4f}"


@pytest.mark.bpy
def test_cycles_alignment_principled_metallic():
    """Disney-aspect mapping (opposite axis convention from the Glossy node) on
    Principled and the Metallic BSDF, including rotation."""
    def principled(aniso, rot=0.0, metallic=1.0):
        def build(nt):
            n = nt.nodes.new("ShaderNodeBsdfPrincipled")
            n.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)
            n.inputs["Metallic"].default_value = metallic
            n.inputs["Roughness"].default_value = 0.4
            n.inputs["Anisotropic"].default_value = aniso
            n.inputs["Anisotropic Rotation"].default_value = rot
            out = nt.nodes.new("ShaderNodeOutputMaterial")
            nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])
        return build

    def metallic(aniso, rot=0.0):
        def build(nt):
            n = nt.nodes.new("ShaderNodeBsdfMetallic")
            n.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)
            n.inputs["Roughness"].default_value = 0.4
            n.inputs["Anisotropy"].default_value = aniso
            n.inputs["Rotation"].default_value = rot
            out = nt.nodes.new("ShaderNodeOutputMaterial")
            nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])
        return build

    for name, build in {
        "principled a09": principled(0.9),
        "principled a09 rot25": principled(0.9, rot=0.25),
        "metallic a09": metallic(0.9),
    }.items():
        mean, p95 = _cycles_forward_vs_oracle(build)
        assert mean < 0.015, f"{name}: mean rel {mean:.4f}"
        assert p95 < 0.05, f"{name}: p95 rel {p95:.4f}"

    # Dielectric (metallic=0): the aniso lobe is right but Cycles layers the
    # diffuse under the specular differently -- a known ~4% residual that is a
    # Principled-stack property, not an anisotropy error. Honest bound, not an
    # xfail: it must not silently grow.
    mean, _ = _cycles_forward_vs_oracle(principled(0.9, metallic=0.0))
    assert mean < 0.05, f"principled dielectric aniso: mean rel {mean:.4f}"


def _principled_metal_build(aniso, rot=0.0, rough=0.3):
    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfPrincipled")
        n.inputs["Base Color"].default_value = (0.9, 0.9, 0.9, 1.0)
        n.inputs["Metallic"].default_value = 1.0
        n.inputs["Roughness"].default_value = rough
        n.inputs["Anisotropic"].default_value = aniso
        n.inputs["Anisotropic Rotation"].default_value = rot
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])
    return build


@pytest.mark.bpy
def test_cycles_alignment_screenshot_config():
    """The Blender-UI reference config: Principled, Metallic 1, Roughness 0.3,
    Anisotropic 1.0 (range boundary), Anisotropic Rotation 0.5, default tangent,
    Multiscatter GGX. Also pins the half-turn identity ON THE ORACLE: rotation
    0.5 flips T -> -T and Cycles renders it identically to rotation 0."""
    import dataclasses

    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.scene import DEFAULT

    mean, p95 = _cycles_forward_vs_oracle(_principled_metal_build(1.0, rot=0.5))
    assert mean < 0.01, f"mean rel {mean:.4f}"
    assert p95 < 0.03, f"p95 rel {p95:.4f}"

    cfg = dataclasses.replace(DEFAULT, resolution=32)
    r05 = render_material(make_material(_principled_metal_build(1.0, rot=0.5)), cfg,
                          engine="CYCLES")
    r00 = render_material(make_material(_principled_metal_build(1.0, rot=0.0)), cfg,
                          engine="CYCLES")
    assert float(np.abs(r05 - r00).max()) < 1e-4


def _combed_build(node, aniso, rough=0.3):
    """Complex-graph tangent: a UV-driven sin/cos comb, T(u) = (cos(pi*u),
    sin(pi*u), 0), wired through TexCoord -> SeparateXYZ -> Math -> CombineXYZ.
    The spatially-varying brush direction bends the highlight into a curved arc
    (the flat-plane analog of the brushed arc on a cube face)."""
    import math

    def build(nt):
        b = nt.nodes.new(node)
        if node == BL:
            b.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1.0)
            b.inputs["Anisotropy"].default_value = aniso
        else:
            b.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)
            b.inputs["Metallic"].default_value = 1.0
            b.inputs["Anisotropic"].default_value = aniso
        b.inputs["Roughness"].default_value = rough
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = math.pi
        s = nt.nodes.new("ShaderNodeMath")
        s.operation = "SINE"
        c = nt.nodes.new("ShaderNodeMath")
        c.operation = "COSINE"
        comb = nt.nodes.new("ShaderNodeCombineXYZ")
        comb.inputs["Z"].default_value = 0.0
        nt.links.new(tc.outputs["UV"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], mul.inputs[0])
        nt.links.new(mul.outputs["Value"], s.inputs[0])
        nt.links.new(mul.outputs["Value"], c.inputs[0])
        nt.links.new(c.outputs["Value"], comb.inputs["X"])
        nt.links.new(s.outputs["Value"], comb.inputs["Y"])
        nt.links.new(comb.outputs["Vector"], b.inputs["Tangent"])
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(b.outputs["BSDF"], out.inputs["Surface"])
    return build


@pytest.mark.bpy
def test_cycles_alignment_combed_tangent_graph():
    """Strong, visually-unmistakable anisotropy from a complex graph: a
    procedural per-pixel tangent field (UV-driven sin/cos comb) traced through
    TexCoord/Math/CombineXYZ into the Tangent socket. The highlight bends into
    a curved arc; the forward must track it per pixel."""
    # res=96: the arc's edges are sharp; at 64 the per-pixel p95 doubles from
    # coarse sampling of the ridge (mean is stable at either res).
    mean, p95 = _cycles_forward_vs_oracle(_combed_build(BL, 0.9), res=96)
    assert mean < 0.02, f"glossy combed: mean rel {mean:.4f}"
    assert p95 < 0.08, f"glossy combed: p95 rel {p95:.4f}"
    mean, p95 = _cycles_forward_vs_oracle(
        _combed_build("ShaderNodeBsdfPrincipled", 1.0), res=96)
    assert mean < 0.01, f"principled combed: mean rel {mean:.4f}"
    assert p95 < 0.03, f"principled combed: p95 rel {p95:.4f}"


@pytest.mark.bpy
def test_cycles_alignment_glossy_extreme_boundary():
    """The Glossy node at the anisotropy range boundary (clamped to +/-0.99).

    With the default radial tangent the response stays smooth and aligned. With
    a *straight* (UV) tangent the streak narrows toward a singular line
    (alpha_x = 0.09*(1-a): 9e-3 at a=0.9 -> 9e-4 at a=0.99); at a >= ~0.98 the
    ridge is sub-pixel and the point-sampled forward catches ~8% of Cycles'
    streak energy (Cycles handles near-zero alpha as a singular reflection) --
    the same sampling-not-model class as the White Noise xfail. Asserted tight
    where the feature is resolvable, loosely bounded at the boundary. The
    Disney mapping (Metallic/Principled) never reaches this regime
    (aspect >= sqrt(0.1))."""
    mean, _ = _cycles_forward_vs_oracle(_glossy_cycles_build(aniso=1.0, rough=0.3))
    assert mean < 0.01, f"a=1.0 radial: mean rel {mean:.4f}"      # measured 0.0007
    mean, p95 = _cycles_forward_vs_oracle(
        _glossy_cycles_build(aniso=0.9, rough=0.3, dist="GGX", tangent="UV_MAP"))
    assert mean < 0.02, f"a=0.9 uv: mean rel {mean:.4f}"          # measured 0.0093
    assert p95 < 0.08, f"a=0.9 uv: p95 rel {p95:.4f}"
    mean, _ = _cycles_forward_vs_oracle(
        _glossy_cycles_build(aniso=1.0, rough=0.3, dist="GGX", tangent="UV_MAP"))
    assert mean < 0.08, f"a=1.0 uv (sub-pixel streak): mean rel {mean:.4f}"  # ~0.04


@pytest.mark.bpy
@pytest.mark.xfail(
    reason="EEVEE punctual-light specular is dimmer than true GGX in the far "
    "tail at mid roughness. Under this oblique light the mirror direction is "
    "never on the plane (ortho view straight down), so the whole image is "
    "far-from-peak GGX tail; EEVEE renders it ~1.5-2.4x dimmer than the "
    "analytic GGX forward at roughness 0.4 (~80% mean relative), consistent "
    "with EEVEE-Next evaluating punctual specular through its LTC area-light "
    "pipeline whose transformed clamped-cosine tail dies faster than the GGX "
    "power-law tail (not verified in source). Confirmed model-side against "
    "Cycles: the same oblique configs align to ~0.1-0.2% mean relative vs the "
    "Cycles oracle (engine='CYCLES', roughness 0.2-0.8, oblique and grazing "
    "lights), so the analytic GGX forward is what a ground-truth path tracer "
    "evaluates and the gap is EEVEE's approximation. Not an anisotropy issue "
    "(EEVEE ignores those inputs bit-exactly) and invisible on the canonical "
    "near-normal scene, where alignment is ~0.4-1%; roughness 0.8 aligns to "
    "~1.6% even here and diffuse to ~0.1%. Reproducing it faithfully would "
    "mean reproducing EEVEE's LTC tables/eval in torch.",
    strict=False,
)
def test_oblique_alignment_mid_roughness_ltc_tail():
    """Documents the residual: same setup at roughness 0.4 misaligns badly."""
    abs_err, rel_err = _oblique_errors(rough=0.4)
    assert float(rel_err.mean()) < 0.05, f"mean rel {rel_err.mean():.4f}"
