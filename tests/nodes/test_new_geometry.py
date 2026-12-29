"""Tests for the Geometry node (``ShaderNodeNewGeometry``).

Pure-torch known-value/shape tests plus float64 gradchecks for the
differentiable passthrough outputs, and a bpy value-preview alignment test
(skipped automatically when bpy is unavailable; run centrally).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from diff_bpy.schema import load_specs
from diff_bpy.nodes._context import make_plane_context

# Importing the module registers the forward implementation; the decorator
# returns the original function, so we can also call it directly.
from diff_bpy.nodes.new_geometry import new_geometry as FORWARD

BL_IDNAME = "ShaderNodeNewGeometry"

VECTOR_OUTPUTS = {
    "Position",
    "Normal",
    "Tangent",
    "True Normal",
    "Incoming",
    "Parametric",
}
SCALAR_OUTPUTS = {"Backfacing", "Pointiness", "Random Per Island"}


def _forward(ctx):
    return FORWARD({}, {}, ctx)


# ---------------------------------------------------------------------------
# Schema agreement
# ---------------------------------------------------------------------------
def test_outputs_match_schema():
    spec = load_specs()[BL_IDNAME]
    schema_ids = {s.identifier for s in spec.outputs}
    out = _forward(make_plane_context(res=8))
    assert set(out.keys()) == schema_ids
    assert schema_ids == VECTOR_OUTPUTS | SCALAR_OUTPUTS


def test_registered():
    # Importing the package runs all @register decorators; confirm ours is
    # present in whatever container the registry module exposes.
    from diff_bpy.nodes import registry as reg

    found = False
    for attr in vars(reg).values():
        if isinstance(attr, dict) and BL_IDNAME in attr:
            found = True
            break
    assert found, f"{BL_IDNAME} not found in registry containers"


# ---------------------------------------------------------------------------
# Shape conventions: vectors (..., 3), scalars (..., 1)
# ---------------------------------------------------------------------------
def test_output_shapes():
    n = 8
    out = _forward(make_plane_context(res=n))
    for name in VECTOR_OUTPUTS:
        assert out[name].shape == (n, n, 3), name
    for name in SCALAR_OUTPUTS:
        assert out[name].shape == (n, n, 1), name


# ---------------------------------------------------------------------------
# Known values on the flat plane
# ---------------------------------------------------------------------------
def test_known_values():
    ctx = make_plane_context(res=8)
    out = _forward(ctx)

    # Position passes through the context field exactly.
    assert torch.equal(out["Position"], ctx.position)

    # Normal and True Normal are the +Z geometric normal.
    assert torch.equal(out["Normal"], ctx.normal)
    assert torch.equal(out["True Normal"], ctx.normal)
    plus_z = torch.tensor([0.0, 0.0, 1.0])
    assert torch.allclose(out["Normal"], plus_z.expand_as(out["Normal"]))

    # Incoming points toward the orthographic camera (+Z).
    assert torch.equal(out["Incoming"], ctx.view)
    assert torch.allclose(out["Incoming"], plus_z.expand_as(out["Incoming"]))

    # Tangent is the radial-Z swirl about the Generated-space centre (EEVEE's
    # tangent_orco_z + node_tangent; identical to ShaderNodeTangent RADIAL/Z),
    # verified against an EEVEE oracle render (mean abs 9.6e-5, see the bpy
    # alignment test below). Independently recompute it here.
    g = ctx.generated
    raw = torch.stack(
        [-(g[..., 1] - 0.5), g[..., 0] - 0.5, torch.zeros_like(g[..., 0])], dim=-1
    )
    expected = raw / torch.linalg.vector_norm(raw, dim=-1, keepdim=True)
    assert torch.allclose(out["Tangent"], expected, atol=1e-6)

    # Unit length and in-plane (z == 0) everywhere on the flat plane.
    norms = torch.linalg.vector_norm(out["Tangent"], dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)
    assert torch.allclose(out["Tangent"][..., 2], torch.zeros_like(norms))

    # Concrete corner pixel (res=8): u = v = 0.0625 -> basis (0.4375, -0.4375, 0)
    # -> normalized (+sqrt(2)/2, -sqrt(2)/2, 0).
    s2 = 0.5 ** 0.5
    assert torch.allclose(
        out["Tangent"][0, 0], torch.tensor([s2, -s2, 0.0]), atol=1e-6
    )

    # Parametric is UV with a zero W channel.
    assert torch.allclose(out["Parametric"][..., :2], ctx.uv)
    assert torch.allclose(out["Parametric"][..., 2], torch.zeros_like(ctx.uv[..., 0]))

    # Scalar constants.
    assert torch.allclose(out["Backfacing"], torch.zeros_like(out["Backfacing"]))
    assert torch.allclose(out["Pointiness"], torch.full_like(out["Pointiness"], 0.5))
    assert torch.allclose(
        out["Random Per Island"], torch.zeros_like(out["Random Per Island"])
    )


def test_tangent_degenerate_center_is_zero():
    """Odd resolutions sample the exact Generated centre (0.5, 0.5): the radial
    basis vanishes there and Blender's safe_normalize returns the zero vector
    (never NaN)."""
    ctx = make_plane_context(res=3)
    out = _forward(ctx)
    assert torch.all(torch.isfinite(out["Tangent"]))
    assert torch.equal(out["Tangent"][1, 1], torch.zeros(3))
    # Off-centre pixels are still unit length.
    assert torch.allclose(
        torch.linalg.vector_norm(out["Tangent"][0, 0], dim=-1), torch.tensor(1.0)
    )


def test_ignores_inputs_and_props():
    ctx = make_plane_context(res=4)
    base = _forward(ctx)
    other = FORWARD(
        {"Unused": torch.randn(4, 4, 3)},
        {"some_prop": "value"},
        ctx,
    )
    for k in base:
        assert torch.equal(base[k], other[k]), k


def test_dtype_and_device_preserved():
    ctx = make_plane_context(res=4, dtype=torch.float64)
    out = _forward(ctx)
    for name, val in out.items():
        assert val.dtype == torch.float64, name
        assert val.device == ctx.position.device, name


# ---------------------------------------------------------------------------
# Differentiability: Position, Parametric and Tangent are the outputs that
# depend on grad-carrying context fields; the rest are geometric constants.
# ---------------------------------------------------------------------------
def test_position_gradcheck():
    base = make_plane_context(res=3, dtype=torch.float64)
    pos = base.position.clone().detach().requires_grad_(True)

    def func(p):
        ctx = type(base)(
            uv=base.uv,
            generated=base.generated,
            object=base.object,
            position=p,
            normal=base.normal,
            view=base.view,
            resolution=base.resolution,
        )
        return FORWARD({}, {}, ctx)["Position"]

    assert torch.autograd.gradcheck(func, (pos,), eps=1e-6, atol=1e-6)


def test_parametric_gradcheck():
    base = make_plane_context(res=3, dtype=torch.float64)
    uv = base.uv.clone().detach().requires_grad_(True)

    def func(u):
        ctx = type(base)(
            uv=u,
            generated=base.generated,
            object=base.object,
            position=base.position,
            normal=base.normal,
            view=base.view,
            resolution=base.resolution,
        )
        return FORWARD({}, {}, ctx)["Parametric"]

    assert torch.autograd.gradcheck(func, (uv,), eps=1e-6, atol=1e-6)


def test_tangent_gradcheck():
    """Tangent is a smooth function of the Generated coordinate away from the
    degenerate centre; res=2 pixel centres (0.25 / 0.75) avoid it."""
    base = make_plane_context(res=2, dtype=torch.float64)
    gen = base.generated.clone().detach().requires_grad_(True)

    def func(g):
        ctx = type(base)(
            uv=base.uv,
            generated=g,
            object=base.object,
            position=base.position,
            normal=base.normal,
            view=base.view,
            resolution=base.resolution,
        )
        return FORWARD({}, {}, ctx)["Tangent"]

    assert torch.autograd.gradcheck(func, (gen,), eps=1e-6, atol=1e-6)


def test_no_grad_break():
    """Passthrough outputs keep the autograd graph alive."""
    base = make_plane_context(res=2, dtype=torch.float64)
    pos = base.position.clone().detach().requires_grad_(True)
    ctx = type(base)(
        uv=base.uv,
        generated=base.generated,
        object=base.object,
        position=pos,
        normal=base.normal,
        view=base.view,
        resolution=base.resolution,
    )
    out = _forward(ctx)
    assert out["Position"].requires_grad
    out["Position"].sum().backward()
    assert pos.grad is not None


# ---------------------------------------------------------------------------
# bpy value-preview alignment (modelled on tests/test_alignment.py).
# Renders Geometry.Normal (and Geometry.Tangent, remapped to [0,1]) through
# Emission and compares to EEVEE.
# Skipped automatically when bpy is unavailable (see conftest); run centrally.
# ---------------------------------------------------------------------------
RES = 32


def _geometry_normal_material():
    def build(nt):
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(geo.outputs["Normal"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


def _geometry_tangent_material():
    """Geometry.Tangent -> Vector Math MULTIPLY_ADD (*0.5 + 0.5) -> Emission.

    The affine map lifts the signed swirl into [0, 1] so the whole field (not
    just the positive octant) survives EEVEE's emission clamp and is compared.
    """

    def build(nt):
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        vm = nt.nodes.new("ShaderNodeVectorMath")
        vm.operation = "MULTIPLY_ADD"
        vm.inputs[1].default_value = (0.5, 0.5, 0.5)
        vm.inputs[2].default_value = (0.5, 0.5, 0.5)
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(geo.outputs["Tangent"], vm.inputs[0])
        nt.links.new(vm.outputs["Vector"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
def test_new_geometry_normal_alignment():
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    cfg = CanonicalScene(resolution=RES)
    mat = make_material(_geometry_normal_material())
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, cfg)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border; the plane fills the frame
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, f"interior max diff {max_diff}"


@pytest.mark.bpy
def test_new_geometry_tangent_alignment():
    """Geometry.Tangent must match EEVEE's radial-Z swirl (audit finding #47:
    the old constant +X sat at mean-abs 0.275 vs the oracle; the swirl at
    ~1e-4)."""
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    cfg = CanonicalScene(resolution=RES)
    mat = make_material(_geometry_tangent_material())
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, cfg)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border; the plane fills the frame
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    mean_diff = float(np.abs(o - r).mean())
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, f"interior max diff {max_diff} (mean {mean_diff})"
