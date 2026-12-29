"""Tests for ShaderNodeLayerWeight: pure-torch values, gradcheck, EEVEE alignment.

The Layer Weight node turns the view/normal geometry and a ``Blend`` control
into two scalar masks:

* ``Fresnel`` -- dielectric Fresnel reflectance with ``IOR = 1 / (1 - Blend)``.
* ``Facing`` -- ``1 - |dot(I, N)|`` after a blend-controlled gamma.

It is fully analytic and aligns with EEVEE to render precision (verified both at
the facing case on the canonical plane and for tilted normals fed into the
``Normal`` input). The tests below pin the known values, the shapes, the
unconnected-``Normal`` fallback, a float64 gradcheck, and a tight value-preview
alignment against EEVEE for both outputs.
"""

import math

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import ShadingContext, make_plane_context
from diff_bpy.nodes.layer_weight import layer_weight
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


# --------------------------------------------------------------------------- #
# Reference helpers (scalar python mirror of the GLSL, for known-value asserts)
# --------------------------------------------------------------------------- #
def _normalize(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def _fresnel_dielectric(incoming, normal, eta):
    c = abs(sum(a * b for a, b in zip(incoming, normal)))
    g = eta * eta - 1.0 + c * c
    if g > 0.0:
        g = math.sqrt(g)
        a = (g - c) / (g + c)
        b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0)
        return 0.5 * a * a * (1.0 + b * b)
    return 1.0


def _ref_layer_weight(blend, N=(0.0, 0.0, 1.0), I=(0.0, 0.0, -1.0)):
    N = _normalize(N)
    eta = max(1.0 - blend, 1e-5)
    fresnel = _fresnel_dielectric(I, N, 1.0 / eta)
    facing = abs(sum(a * b for a, b in zip(I, N)))
    if blend != 0.5:
        b = min(max(blend, 0.0), 0.99999)
        b = 2.0 * b if b < 0.5 else 0.5 / (1.0 - b)
        facing = facing ** b
    facing = 1.0 - facing
    return fresnel, facing


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape asserts
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("blend", [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99])
def test_flat_plane_known_values(blend):
    ctx = make_plane_context(res=8)
    out = layer_weight({"Blend": torch.full((8, 8, 1), blend)}, {}, ctx)
    fres_ref, facing_ref = _ref_layer_weight(blend)
    assert torch.allclose(out["Fresnel"], torch.full((8, 8, 1), fres_ref), atol=1e-6)
    assert torch.allclose(out["Facing"], torch.full((8, 8, 1), facing_ref), atol=1e-6)


def test_facing_is_zero_on_flat_plane():
    # The plane exactly faces the (ortho) camera: |dot(I, N)| == 1 -> Facing == 0.
    ctx = make_plane_context(res=8)
    for blend in (0.0, 0.25, 0.5, 0.75, 1.0):
        out = layer_weight({"Blend": torch.full((8, 8, 1), blend)}, {}, ctx)
        assert torch.allclose(out["Facing"], torch.zeros(8, 8, 1), atol=1e-6)


def test_fresnel_blend_zero_is_zero():
    # IOR = 1/(1-0) = 1 -> no index contrast -> Fresnel == 0.
    ctx = make_plane_context(res=4)
    out = layer_weight({"Blend": torch.zeros(4, 4, 1)}, {}, ctx)
    assert torch.allclose(out["Fresnel"], torch.zeros(4, 4, 1), atol=1e-6)


def test_fresnel_increases_with_blend():
    ctx = make_plane_context(res=4)
    prev = -1.0
    for blend in (0.0, 0.2, 0.4, 0.6, 0.8, 0.95):
        f = layer_weight({"Blend": torch.full((4, 4, 1), blend)}, {}, ctx)["Fresnel"][0, 0, 0].item()
        assert f >= prev
        prev = f


def test_outputs_present_and_scalar():
    ctx = make_plane_context(res=4)
    out = layer_weight({"Blend": torch.full((4, 4, 1), 0.5)}, {}, ctx)
    assert set(out.keys()) == {"Fresnel", "Facing"}
    assert out["Fresnel"].shape == (4, 4, 1)
    assert out["Facing"].shape == (4, 4, 1)


def test_default_blend_is_half():
    # Missing Blend -> schema default 0.5; on the flat plane Fresnel == 1/9.
    ctx = make_plane_context(res=4)
    out = layer_weight({}, {}, ctx)
    assert torch.allclose(out["Fresnel"], torch.full((4, 4, 1), 1.0 / 9.0), atol=1e-6)
    assert torch.allclose(out["Facing"], torch.zeros(4, 4, 1), atol=1e-6)


def test_tilted_normal_matches_reference():
    # Feed a constant tilted Normal field; compare to the scalar GLSL mirror.
    ctx = make_plane_context(res=4)
    raw = (0.5, -0.2, 1.0)
    normal = torch.tensor(raw).expand(4, 4, 3).clone()
    blend = 0.6
    out = layer_weight({"Blend": torch.full((4, 4, 1), blend), "Normal": normal}, {}, ctx)
    fres_ref, facing_ref = _ref_layer_weight(blend, N=raw, I=(0.0, 0.0, -1.0))
    assert torch.allclose(out["Fresnel"], torch.full((4, 4, 1), fres_ref), atol=1e-5)
    assert torch.allclose(out["Facing"], torch.full((4, 4, 1), facing_ref), atol=1e-5)


def test_zero_normal_falls_back_to_geometric():
    # The unconnected-socket sentinel (0,0,0) must reuse ctx.normal (+Z here),
    # giving the same result as an explicit +Z normal.
    ctx = make_plane_context(res=4)
    blend = torch.full((4, 4, 1), 0.7)
    zero = layer_weight({"Blend": blend, "Normal": torch.zeros(3)}, {}, ctx)
    plusz = layer_weight({"Blend": blend}, {}, ctx)
    assert torch.allclose(zero["Fresnel"], plusz["Fresnel"], atol=1e-6)
    assert torch.allclose(zero["Facing"], plusz["Facing"], atol=1e-6)


def test_linked_uniform_zero_normal_rebinds_to_geometric():
    # A linked uniform-zero Normal field (e.g. a Light Path ray flag wired into the
    # Normal socket) is bound by EEVEE to the shading normal, NOT left as a zero
    # vector -- verified against the oracle (see the bpy alignment test below),
    # EEVEE returns Facing=0 there. A field that is zero everywhere therefore
    # reuses ctx.normal, exactly like the bare (0,0,0) sentinel.
    ctx = make_plane_context(res=4)
    blend = torch.full((4, 4, 1), 0.2)
    zero_field = layer_weight({"Blend": blend, "Normal": torch.zeros(4, 4, 3)}, {}, ctx)
    geom = layer_weight({"Blend": blend}, {}, ctx)
    assert torch.allclose(zero_field["Facing"], geom["Facing"], atol=1e-6)
    assert torch.allclose(zero_field["Facing"], torch.zeros(4, 4, 1), atol=1e-6)


def test_normal_is_normalized_internally():
    # Scaling the Normal input must not change the result (the node normalizes N).
    ctx = make_plane_context(res=4)
    blend = torch.full((4, 4, 1), 0.4)
    base = torch.tensor([0.3, 0.4, 1.0]).expand(4, 4, 3).clone()
    a = layer_weight({"Blend": blend, "Normal": base}, {}, ctx)
    b = layer_weight({"Blend": blend, "Normal": base * 5.0}, {}, ctx)
    assert torch.allclose(a["Fresnel"], b["Fresnel"], atol=1e-6)
    assert torch.allclose(a["Facing"], b["Facing"], atol=1e-6)


def test_no_ctx_uses_geometric_defaults():
    # ctx=None -> N=+Z, I=-Z fallbacks; same as the flat-plane facing case.
    out = layer_weight({"Blend": torch.full((2, 1), 0.5)}, {}, None)
    fres_ref, facing_ref = _ref_layer_weight(0.5)
    assert torch.allclose(out["Fresnel"], torch.full((2, 1), fres_ref), atol=1e-6)
    assert torch.allclose(out["Facing"], torch.full((2, 1), facing_ref), atol=1e-6)


# --------------------------------------------------------------------------- #
# (b) gradcheck on the differentiable outputs (float64, CPU)
# --------------------------------------------------------------------------- #
def _tilted_ctx(res, dtype):
    """A context whose normal is tilted (and view tilted) so |dot(I,N)| is well
    inside (0, 1) -- this keeps the ``pow`` away from its base-0 cusp and the
    Fresnel away from grazing, so gradcheck samples a smooth region."""
    n = res
    coords = (torch.arange(n, dtype=dtype) + 0.5) / n
    v, u = torch.meshgrid(coords, coords, indexing="ij")
    normal = torch.stack([0.3 + 0.1 * u, -0.2 + 0.1 * v, torch.ones_like(u)], dim=-1)
    normal = normal / torch.linalg.vector_norm(normal, dim=-1, keepdim=True)
    view = torch.zeros_like(normal)
    view[..., 2] = 1.0
    zero = torch.zeros_like(normal)
    return ShadingContext(uv=zero[..., :2], generated=zero, object=zero,
                          position=zero, normal=normal, view=view, resolution=(n, n))


def test_gradcheck_blend():
    ctx = _tilted_ctx(3, torch.float64)
    blend = (0.3 + 0.4 * torch.rand(3, 3, 1, dtype=torch.float64)).requires_grad_(True)

    def f(b):
        out = layer_weight({"Blend": b}, {}, ctx)
        return torch.cat([out["Fresnel"], out["Facing"]], dim=-1)

    assert torch.autograd.gradcheck(f, (blend,), eps=1e-6, atol=1e-6)


def test_gradcheck_normal():
    ctx = _tilted_ctx(3, torch.float64)
    blend = torch.full((3, 3, 1), 0.6, dtype=torch.float64)
    # A non-degenerate, tilted Normal field (away from zero and from facing/grazing).
    base = torch.tensor([0.25, -0.15, 1.0], dtype=torch.float64)
    normal = (base + 0.05 * torch.rand(3, 3, 3, dtype=torch.float64)).requires_grad_(True)

    def f(nrm):
        out = layer_weight({"Blend": blend, "Normal": nrm}, {}, ctx)
        return torch.cat([out["Fresnel"], out["Facing"]], dim=-1)

    assert torch.autograd.gradcheck(f, (normal,), eps=1e-6, atol=1e-6)


def test_blend_gradient_nonzero():
    ctx = make_plane_context(res=3)
    ctx = ShadingContext(ctx.uv, ctx.generated, ctx.object, ctx.position,
                         ctx.normal.double(), ctx.view.double(), ctx.resolution)
    blend = torch.full((3, 3, 1), 0.7, dtype=torch.float64, requires_grad=True)
    layer_weight({"Blend": blend}, {}, ctx)["Fresnel"].sum().backward()
    # Fresnel rises with Blend (IOR contrast grows), so dFresnel/dBlend > 0.
    assert (blend.grad > 0).all()


# --------------------------------------------------------------------------- #
# (c) EEVEE value-preview alignment (bpy). The node is analytic and matches the
# GPU shader; on the canonical plane both outputs align to render precision
# (measured max abs diff ~2e-4 << 5e-3), so we assert the tight bound.
# --------------------------------------------------------------------------- #
def _layer_weight_material(blend, output):
    """LayerWeight <output> -> Emission.Color, on the canonical plane."""

    def build(nt):
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        lw.inputs["Blend"].default_value = blend
        nt.links.new(lw.outputs[output], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
@pytest.mark.parametrize("output", ["Fresnel", "Facing"])
@pytest.mark.parametrize("blend", [0.1, 0.3, 0.5, 0.7, 0.9])
def test_layer_weight_alignment(output, blend):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_layer_weight_material(blend, output))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border (plane fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 5e-3, (
        f"output={output} blend={blend}: interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )


@pytest.mark.bpy
@pytest.mark.parametrize("blend", [0.2, 0.5])
def test_layer_weight_zero_field_normal_alignment(blend):
    # Regression lock: a Light Path ray flag (a uniform-zero field) wired into the
    # Normal socket. EEVEE binds it to the shading normal (Facing=0); our forward
    # must match. This is the case
    # the pure-torch assumption above used to get wrong (asserting Facing=1).
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    def build(nt):
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lp = nt.nodes.new("ShaderNodeLightPath")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        lw.inputs["Blend"].default_value = blend
        nt.links.new(lp.outputs[5], lw.inputs["Normal"])  # Is Reflection Ray == 0
        nt.links.new(lw.outputs["Facing"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)
    m = 2
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    assert float(np.abs(o - r).max()) < 5e-3, (
        f"blend={blend}: a uniform-zero Normal field must align with EEVEE "
        f"(Facing=0); ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )
