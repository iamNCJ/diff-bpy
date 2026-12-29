"""Tests for ShaderNodeObjectInfo: pure-torch constants + EEVEE alignment.

The Object Info node emits per-object metadata. On the canonical plane scene
every output reduces to a Blender default (constants), so this node has no
differentiable output and therefore no gradcheck. We assert the exact constant
values / shapes, and add ``@pytest.mark.bpy`` value-preview alignment tests:
the constant outputs align to render precision, while ``Random`` is an honest
``xfail`` that records the object-hash gap (see ``diff_bpy/nodes/object_info.py``).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.object_info import object_info
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape asserts
# --------------------------------------------------------------------------- #
def test_output_keys_match_schema():
    out = object_info({}, {}, None)
    assert set(out.keys()) == {
        "Location",
        "Color",
        "Alpha",
        "Object Index",
        "Material Index",
        "Random",
    }


def test_known_constant_values():
    out = object_info({}, {}, None)
    assert torch.allclose(out["Location"], torch.tensor([0.0, 0.0, 0.0]))
    assert torch.allclose(out["Color"], torch.tensor([1.0, 1.0, 1.0]))
    assert torch.allclose(out["Alpha"], torch.tensor([1.0]))
    assert torch.allclose(out["Object Index"], torch.tensor([0.0]))
    assert torch.allclose(out["Material Index"], torch.tensor([0.0]))
    assert torch.allclose(out["Random"], torch.tensor([0.0]))


def test_channel_shapes():
    out = object_info({}, {}, None)
    # vector/color -> (...,3); scalar -> (...,1)
    assert out["Location"].shape == (3,)
    assert out["Color"].shape == (3,)
    assert out["Alpha"].shape == (1,)
    assert out["Object Index"].shape == (1,)
    assert out["Material Index"].shape == (1,)
    assert out["Random"].shape == (1,)


def test_random_in_unit_interval():
    # The contract requires Random to be a constant in [0, 1].
    r = float(object_info({}, {}, None)["Random"])
    assert 0.0 <= r <= 1.0


def test_ignores_inputs_and_props():
    # The node has no sockets/props; junk inputs must not change the output.
    out = object_info(
        {"Bogus": torch.rand(4, 5, 3)}, {"__junk__": 7}, None
    )
    assert torch.allclose(out["Color"], torch.tensor([1.0, 1.0, 1.0]))
    assert torch.allclose(out["Location"], torch.tensor([0.0, 0.0, 0.0]))


def test_inherits_ctx_dtype_and_device():
    # Constants should adopt the context's dtype so they compose with fields.
    ctx = make_plane_context(res=4, dtype=torch.float64)
    out = object_info({}, {}, ctx)
    for key in out:
        assert out[key].dtype == torch.float64


def test_default_dtype_without_ctx():
    out = object_info({}, {}, None)
    for key in out:
        assert out[key].dtype == torch.float32


def test_outputs_are_constants_no_grad():
    # Baked constants carry no grad_fn and never break a downstream graph.
    out = object_info({}, {}, None)
    for key, val in out.items():
        assert val.requires_grad is False
        assert val.grad_fn is None


# --------------------------------------------------------------------------- #
# (b) EEVEE alignment (bpy). Central run handles bpy-marked tests.
#     No differentiable output -> no gradcheck.
# --------------------------------------------------------------------------- #
def _object_info_material(output_name):
    """Object Info.<output> -> Emission.Color -> Output."""

    def build(nt):
        oi = nt.nodes.new("ShaderNodeObjectInfo")
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em.inputs["Strength"].default_value = 1.0
        nt.links.new(oi.outputs[output_name], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    return build


def _render_pair(output_name):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_object_info_material(output_name))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)
    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border (plane fills the frame)
    return ours[m:-m, m:-m], ref[m:-m, m:-m]


@pytest.mark.bpy
@pytest.mark.parametrize(
    "output_name",
    ["Location", "Color", "Alpha", "Object Index", "Material Index"],
)
def test_constant_outputs_alignment(output_name):
    """The constant outputs match EEVEE on the canonical plane to render precision."""
    o, r = _render_pair(output_name)
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, (
        f"{output_name}: interior max diff {max_diff}; "
        f"ours[c]={o[o.shape[0] // 2, o.shape[1] // 2]} "
        f"ref[c]={r[r.shape[0] // 2, r.shape[1] // 2]}"
    )


@pytest.mark.bpy
def test_random_output_alignment():
    """Random aligns with EEVEE: the per-object-name hash.

    ``make_plane_context`` computes ``ShadingContext.object_random`` for the
    canonical plane "diffbpy_plane" via the bpy-free Blender 5.0 hash
    (``BLI_hash_int_2d(BLI_hash_string(name), 0) / 0xFFFFFFFF`` = 0.22006); EEVEE
    renders 0.21997, so the forward matches to ~9e-5 (no fitted constant, no bpy
    in the core -- the object name is supplied by the context, not read from bpy).
    """
    o, r = _render_pair("Random")
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, f"Random interior max diff {max_diff} (expected ~0.22006)"
