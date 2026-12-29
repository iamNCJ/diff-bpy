"""Tests for ShaderNodeBevel.

Bevel returns a rounded shading normal. On the canonical flat plane the rounded
normal collapses to the geometric normal (+Z) for interior points, because no
edge falls within the sampling radius. The forward therefore returns
``ctx.normal`` (or a connected ``Normal`` input, passed through).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.bevel import bevel

BL_IDNAME = "ShaderNodeBevel"


def test_registered():
    """The forward is registered under its bl_idname."""
    import diff_bpy.nodes  # noqa: F401  (triggers auto-registration)
    from diff_bpy.nodes import registry as reg

    assert reg.get(BL_IDNAME) is bevel


def test_schema_io():
    """Confirm output identifier / inputs / props against the schema."""
    from diff_bpy.schema import load_specs

    spec = load_specs()[BL_IDNAME]
    assert [s.identifier for s in spec.outputs] == ["Normal"]
    assert {s.identifier for s in spec.inputs} == {"Radius", "Normal"}
    # spec.props is a tuple of PropSpec objects.
    assert "samples" in {p.name for p in spec.props}


def test_flat_plane_returns_geometric_normal():
    """With no connected Normal, Bevel == ctx.normal (+Z) everywhere."""
    ctx = make_plane_context(res=8)
    out = bevel({"Radius": torch.tensor([0.05])}, {"samples": 4}, ctx)
    assert set(out.keys()) == {"Normal"}
    n = out["Normal"]
    assert n.shape == (8, 8, 3)
    assert torch.equal(n, ctx.normal)
    # +Z unit normal.
    assert torch.allclose(n[4, 4], torch.tensor([0.0, 0.0, 1.0]))


def test_radius_and_samples_have_no_effect_on_flat_plane():
    """Radius / samples only scale the (empty) neighbourhood search."""
    ctx = make_plane_context(res=6)
    a = bevel({"Radius": torch.tensor([0.01])}, {"samples": 2}, ctx)["Normal"]
    b = bevel({"Radius": torch.tensor([2.0])}, {"samples": 16}, ctx)["Normal"]
    assert torch.equal(a, b)
    assert torch.equal(a, ctx.normal)


def test_no_inputs_uses_context_normal():
    """Bevel ignores absent inputs and reads ctx.normal."""
    ctx = make_plane_context(res=4)
    out = bevel({}, {"samples": 4}, ctx)
    assert torch.equal(out["Normal"], ctx.normal)


def test_connected_normal_is_passed_through():
    """A connected Normal overrides the geometric normal (flat-plane limit)."""
    ctx = make_plane_context(res=5)
    custom = torch.zeros(5, 5, 3)
    custom[..., 0] = 1.0  # point +X
    out = bevel({"Radius": torch.tensor([0.1]), "Normal": custom},
                {"samples": 4}, ctx)
    assert torch.equal(out["Normal"], custom)
    assert torch.allclose(out["Normal"][2, 2], torch.tensor([1.0, 0.0, 0.0]))


def test_scalar_normal_input_is_broadcast_to_vec3():
    """A scalar fed into the Normal socket is broadcast to 3 channels."""
    ctx = make_plane_context(res=3)
    scalar = torch.full((3, 3, 1), 0.5)
    out = bevel({"Normal": scalar}, {"samples": 4}, ctx)
    assert out["Normal"].shape == (3, 3, 3)
    assert torch.allclose(out["Normal"], torch.full((3, 3, 3), 0.5))


def test_gradcheck_normal_passthrough():
    """The connected-Normal path is differentiable (identity passthrough)."""
    ctx = make_plane_context(res=3, dtype=torch.float64)

    def f(normal):
        return bevel({"Radius": torch.tensor([0.05], dtype=torch.float64),
                      "Normal": normal}, {"samples": 4}, ctx)["Normal"]

    inp = torch.randn(3, 3, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(f, (inp,), eps=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# Real-EEVEE alignment (requires bpy). Models tests/test_alignment.py.
# ---------------------------------------------------------------------------
RES = 32


@pytest.mark.bpy
def test_bevel_eevee_alignment():
    """Compare our flat-plane Bevel normal to EEVEE.

    Bevel is a screen-space rounded-normal effect; on the flat plane there is no
    curvature within the radius, so the result is exactly the input normal. We
    route Bevel.Normal -> Emission.Color -> Output, which writes the normal out
    as a (linear) emission color.

    Bevel's ``Normal`` socket is ``hide_value()`` in
    ``node_shader_bevel.cc``: when unconnected EEVEE substitutes the world-space
    shading normal via ``world_normals_get`` (`if (!in[1].link) GPU_link(...,
    "world_normals_get", ...)`). On the +Z canonical plane that is (0, 0, 1),
    which EEVEE emits verbatim as the linear color (0, 0, 1) -- there is no
    [-1,1]->[0,1] display remap on this emission path. Our tracer bakes the
    unconnected socket as its hidden default (0, 0, 0), which the forward maps
    back to ctx.normal = (0, 0, 1). The two therefore agree exactly.
    """
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    def build(nt):
        bev = nt.nodes.new(BL_IDNAME)
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bev.outputs["Normal"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    cfg = CanonicalScene(resolution=RES)
    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, cfg)

    assert ref.shape == ours.shape == (RES, RES, 3)
    # Crop a 2px border to ignore plane-edge AA, then require a tight match.
    m = 2
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    # The unconnected-Normal flat-plane limit is exact (both emit world-space
    # (0,0,1)); allow a small margin for renderer float rounding.
    assert max_diff <= 1e-3, f"Bevel flat-plane normal gap too large: {max_diff}"
