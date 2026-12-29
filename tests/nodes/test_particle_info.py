"""Tests for the Particle Info node (``ShaderNodeParticleInfo``).

On the canonical flat-plane preview scene there is no particle system, so every
output is its Blender default (all zeros). All outputs are pixel-constant, so
there is nothing differentiable to gradcheck against an input -- the node has no
inputs. We still assert shapes, exact values, the registry wiring, and (under
``-m bpy``) end-to-end EEVEE alignment.
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.particle_info import particle_info
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)

SCALAR_OUTPUTS = ("Index", "Random", "Age", "Lifetime", "Size")
VECTOR_OUTPUTS = ("Location", "Velocity", "Angular Velocity")
ALL_OUTPUTS = (
    "Index",
    "Random",
    "Age",
    "Lifetime",
    "Location",
    "Size",
    "Velocity",
    "Angular Velocity",
)


def _ctx(res=8):
    return make_plane_context(res=res)


def test_outputs_present():
    out = particle_info({}, {}, _ctx())
    assert set(out.keys()) == set(ALL_OUTPUTS)


def test_shapes():
    res = 8
    out = particle_info({}, {}, _ctx(res))
    for name in SCALAR_OUTPUTS:
        assert out[name].shape == (res, res, 1), name
    for name in VECTOR_OUTPUTS:
        assert out[name].shape == (res, res, 3), name


def test_all_zero_no_particle_system():
    """No particle system -> every output is the Blender default (0)."""
    out = particle_info({}, {}, _ctx())
    for name in ALL_OUTPUTS:
        assert torch.all(out[name] == 0.0), name


def test_dtype_and_device_track_context():
    ctx = _ctx()
    out = particle_info({}, {}, ctx)
    for name in ALL_OUTPUTS:
        assert out[name].dtype == ctx.normal.dtype, name
        assert out[name].device == ctx.normal.device, name


def test_ignores_inputs():
    """The node has no inputs; passing junk inputs must not change outputs."""
    ctx = _ctx()
    base = particle_info({}, {}, ctx)
    junk = particle_info(
        {"whatever": torch.ones((8, 8, 3))}, {"prop": 7}, ctx
    )
    for name in ALL_OUTPUTS:
        assert torch.equal(base[name], junk[name]), name


def test_registry_wiring():
    """The forward is registered under the correct bl_idname."""
    from diff_bpy.nodes import registry

    fn = None
    # Be tolerant of the registry's accessor API.
    for attr in ("get", "lookup", "resolve"):
        if hasattr(registry, attr):
            try:
                fn = getattr(registry, attr)("ShaderNodeParticleInfo")
                break
            except Exception:
                fn = None
    if fn is None:
        for attr in ("REGISTRY", "FORWARDS", "_REGISTRY", "registry"):
            table = getattr(registry, attr, None)
            if isinstance(table, dict) and "ShaderNodeParticleInfo" in table:
                fn = table["ShaderNodeParticleInfo"]
                break
    assert fn is not None, "ShaderNodeParticleInfo not found in registry"
    out = fn({}, {}, _ctx())
    assert set(out.keys()) == set(ALL_OUTPUTS)


# ---------------------------------------------------------------------------
# Differentiability note: every output is a constant zero and the node has no
# inputs, so there is no nontrivial Jacobian to gradcheck. We instead verify the
# outputs are plain tensors that do not poison an autograd graph if reused.
# ---------------------------------------------------------------------------
def test_outputs_are_leaf_constants():
    out = particle_info({}, {}, _ctx())
    for name in ALL_OUTPUTS:
        assert not out[name].requires_grad, name


# ---------------------------------------------------------------------------
# EEVEE alignment (requires bpy). Route the main output (Index, the node's
# default output -> a scalar 0) through Emission.Color and compare to an EEVEE
# render of the equivalent material. With no particle system, Index = 0, so the
# emitted color is black; the oracle should agree to tight tolerance.
# ---------------------------------------------------------------------------
@pytest.mark.bpy
def test_alignment_index_emission():
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    def build(nt):
        pinfo = nt.nodes.new("ShaderNodeParticleInfo")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        # Index (scalar) -> Emission Color (auto float->color broadcast).
        nt.links.new(pinfo.outputs["Index"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, (
        f"interior max diff {max_diff}; ours[c]={ours[RES // 2, RES // 2]} "
        f"ref[c]={ref[RES // 2, RES // 2]}"
    )
