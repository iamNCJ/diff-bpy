"""Tests for ShaderNodeSeparateXYZ and ShaderNodeCombineXYZ.

Covers pure-torch known-value behavior, autograd via ``gradcheck``, and a
Blender-oracle alignment test (marked ``bpy``).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from diff_bpy.nodes.separate_combine_xyz import separate_xyz, combine_xyz
from diff_bpy.nodes._context import make_plane_context
from diff_bpy.scene import CanonicalScene


RES = 32
CFG = CanonicalScene(resolution=RES)
CTX = make_plane_context(res=4)


# ---------------------------------------------------------------------------
# Pure-torch known-value tests
# ---------------------------------------------------------------------------
def test_separate_xyz_known_values():
    """SeparateXYZ slices each channel into a scalar (..., 1)."""
    vec = torch.tensor([0.25, 0.5, 0.75])
    out = separate_xyz({"Vector": vec}, {}, CTX)
    assert set(out.keys()) == {"X", "Y", "Z"}
    assert out["X"].shape == (1,)
    assert out["Y"].shape == (1,)
    assert out["Z"].shape == (1,)
    assert torch.allclose(out["X"], torch.tensor([0.25]))
    assert torch.allclose(out["Y"], torch.tensor([0.5]))
    assert torch.allclose(out["Z"], torch.tensor([0.75]))


def test_separate_xyz_spatial_preserves_shape():
    """SeparateXYZ keeps leading spatial dims and a trailing channel of 1."""
    vec = torch.rand(4, 5, 3)
    out = separate_xyz({"Vector": vec}, {}, CTX)
    for key, ch in (("X", 0), ("Y", 1), ("Z", 2)):
        assert out[key].shape == (4, 5, 1)
        assert torch.allclose(out[key], vec[..., ch : ch + 1])


def test_separate_xyz_missing_input_defaults_zero():
    """A missing Vector input falls back to the zero vector."""
    out = separate_xyz({}, {}, CTX)
    assert torch.allclose(out["X"], torch.zeros(1))
    assert torch.allclose(out["Y"], torch.zeros(1))
    assert torch.allclose(out["Z"], torch.zeros(1))


def test_combine_xyz_known_values():
    """CombineXYZ concatenates three scalars into a vector (..., 3)."""
    out = combine_xyz(
        {
            "X": torch.tensor([0.1]),
            "Y": torch.tensor([0.2]),
            "Z": torch.tensor([0.3]),
        },
        {},
        CTX,
    )
    assert set(out.keys()) == {"Vector"}
    assert out["Vector"].shape == (3,)
    assert torch.allclose(out["Vector"], torch.tensor([0.1, 0.2, 0.3]))


def test_combine_xyz_broadcasts_spatial():
    """CombineXYZ broadcasts mixed constant/spatial components."""
    x = torch.rand(2, 3, 1)
    y = torch.tensor([0.5])  # constant scalar
    z = torch.rand(2, 3, 1)
    out = combine_xyz({"X": x, "Y": y, "Z": z}, {}, CTX)
    assert out["Vector"].shape == (2, 3, 3)
    assert torch.allclose(out["Vector"][..., 0:1], x)
    assert torch.allclose(out["Vector"][..., 1:2], y.expand(2, 3, 1))
    assert torch.allclose(out["Vector"][..., 2:3], z)


def test_combine_xyz_missing_inputs_default_zero():
    """Missing components default to zero."""
    out = combine_xyz({"Y": torch.tensor([0.7])}, {}, CTX)
    assert torch.allclose(out["Vector"], torch.tensor([0.0, 0.7, 0.0]))


def test_separate_combine_roundtrip():
    """Combine(Separate(v)) reproduces the original vector."""
    vec = torch.rand(3, 4, 3)
    parts = separate_xyz({"Vector": vec}, {}, CTX)
    out = combine_xyz(
        {"X": parts["X"], "Y": parts["Y"], "Z": parts["Z"]}, {}, CTX
    )
    assert torch.allclose(out["Vector"], vec)


# ---------------------------------------------------------------------------
# Autograd / gradcheck
# ---------------------------------------------------------------------------
def test_separate_xyz_gradcheck():
    """SeparateXYZ slicing is differentiable (gradcheck, float64 CPU)."""

    def fn(vec):
        out = separate_xyz({"Vector": vec}, {}, CTX)
        # Stack the three scalar outputs so gradcheck sees a single tensor.
        return torch.cat([out["X"], out["Y"], out["Z"]], dim=-1)

    vec = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(fn, (vec,))


def test_combine_xyz_gradcheck():
    """CombineXYZ concatenation is differentiable (gradcheck, float64 CPU)."""

    def fn(x, y, z):
        return combine_xyz({"X": x, "Y": y, "Z": z}, {}, CTX)["Vector"]

    x = torch.randn(4, 1, dtype=torch.float64, requires_grad=True)
    y = torch.randn(4, 1, dtype=torch.float64, requires_grad=True)
    z = torch.randn(4, 1, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(fn, (x, y, z))


# ---------------------------------------------------------------------------
# Blender-oracle alignment (bpy)
# ---------------------------------------------------------------------------
def _build_separate_combine(nt):
    """Build TexCoord.Generated -> SeparateXYZ -> (swapped) CombineXYZ -> Emission.

    The channel swap (X->Y, Y->Z, Z->X) makes the mapping non-trivial so the
    test exercises the exact component routing of both nodes.
    """
    tex = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    emit = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")

    nt.links.new(tex.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["X"], comb.inputs["Y"])
    nt.links.new(sep.outputs["Y"], comb.inputs["Z"])
    nt.links.new(sep.outputs["Z"], comb.inputs["X"])
    nt.links.new(comb.outputs["Vector"], emit.inputs["Color"])
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])


@pytest.mark.bpy
def test_separate_combine_xyz_alignment():
    """SeparateXYZ + CombineXYZ chain aligns with the Blender oracle."""
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_build_separate_combine)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff < 3e-3, f"interior max diff {max_diff}"
