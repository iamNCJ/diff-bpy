"""Tests for the Point Info node (``ShaderNodePointInfo``).

The node has no inputs and no properties. With no point-cloud data present it
returns the Blender defaults (Position = 0, Radius = 0, Random = 0). Because all
outputs are constants there is no differentiable quantity, so no float64
gradcheck is meaningful; we instead assert the constants and grid-broadcast
shapes (plus the absence of an autograd path), and add a @pytest.mark.bpy
value-preview alignment test modelled on tests/test_alignment.py.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

# Importing the module registers the forward and exposes it directly.
from diff_bpy.nodes.point_info import point_info
from diff_bpy.nodes._context import make_plane_context

BL_IDNAME = "ShaderNodePointInfo"


def _forward(ctx):
    return point_info({}, {}, ctx)


def test_schema_outputs_match():
    """The registered forward must emit exactly the schema's output ids."""
    from diff_bpy.schema import load_specs

    spec = load_specs()[BL_IDNAME]
    expected = {s.identifier for s in spec.outputs}
    out = _forward(make_plane_context(res=4))
    assert set(out) == expected == {"Position", "Radius", "Random"}


def test_output_shapes():
    """Vector output has 3 channels, scalars have 1, broadcast to the grid."""
    ctx = make_plane_context(res=8)
    out = _forward(ctx)
    h, w = ctx.resolution
    assert tuple(out["Position"].shape) == (h, w, 3)
    assert tuple(out["Radius"].shape) == (h, w, 1)
    assert tuple(out["Random"].shape) == (h, w, 1)


def test_default_values():
    """No point cloud -> all Blender defaults are zero."""
    out = _forward(make_plane_context(res=8))
    assert torch.allclose(out["Position"], torch.zeros_like(out["Position"]))
    assert torch.allclose(out["Radius"], torch.zeros_like(out["Radius"]))
    assert torch.allclose(out["Random"], torch.zeros_like(out["Random"]))


def test_dtype_device_follows_ctx():
    """Outputs inherit dtype/device from the shading context."""
    ctx = make_plane_context(res=4, dtype=torch.float64)
    out = _forward(ctx)
    for key in ("Position", "Radius", "Random"):
        assert out[key].dtype == torch.float64
        assert out[key].device == ctx.position.device


def test_ignores_inputs_and_props():
    """Stray inputs/props do not affect the constant outputs."""
    ctx = make_plane_context(res=8)
    bogus_inputs = {"Whatever": torch.ones(8, 8, 3)}
    out = point_info(bogus_inputs, {"some_prop": "x"}, ctx)
    assert torch.count_nonzero(out["Position"]) == 0
    assert torch.count_nonzero(out["Radius"]) == 0
    assert torch.count_nonzero(out["Random"]) == 0


def test_no_gradient_path():
    """All outputs are constants: no differentiable output exists.

    A float64 gradcheck is therefore not applicable -- there is no input the
    outputs depend on. We instead confirm the outputs carry no autograd history.
    """
    out = _forward(make_plane_context(res=4))
    for key in ("Position", "Radius", "Random"):
        assert out[key].requires_grad is False
        assert out[key].grad_fn is None


@pytest.mark.bpy
def test_alignment_position_to_emission():
    """Value-preview vs Blender oracle on the flat plane.

    Routes Point Info's Position output into Emission.Color -> Output and
    compares the diff-bpy value preview against Blender's EEVEE render on the
    canonical flat-plane scene (2px crop). With no point cloud the expected
    image is solid black (Position = 0), so alignment should be exact.
    """
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material
    from diff_bpy.scene import CanonicalScene

    res = 32
    cfg = CanonicalScene(resolution=res)

    def build(nt):
        pi = nt.nodes.new("ShaderNodePointInfo")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(pi.outputs["Position"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=res)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, cfg)

    assert ref.shape == ours.shape == (res, res, 3)
    m = 2
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, f"Point Info alignment gap too large: {max_diff}"
