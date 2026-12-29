"""Tests for ShaderNodeAmbientOcclusion (flat-plane limit).

The node reduces to its unoccluded limit on the canonical plane: AO == 1 and
Color == input Color. Pure-torch tests call the forward directly; the bpy test
checks value-preview alignment against the EEVEE oracle.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.ambient_occlusion import ambient_occlusion

BL_IDNAME = "ShaderNodeAmbientOcclusion"


def _inputs(h, w, color=None, distance=1.0, normal=None):
    if color is None:
        color = torch.tensor([1.0, 1.0, 1.0])
    if normal is None:
        normal = torch.tensor([0.0, 0.0, 0.0])
    return {
        "Color": color.expand(h, w, 3).clone(),
        "Distance": torch.full((h, w, 1), float(distance)),
        "Normal": normal.expand(h, w, 3).clone(),
    }


def test_registered():
    """The forward is registered under its bl_idname.

    The registry's public accessor name varies, so probe the common ones and
    fall back to scanning the module's registry mapping.
    """
    import diff_bpy.nodes  # noqa: F401  (triggers auto-registration)
    from diff_bpy.nodes import registry as reg

    found = None
    for attr in ("get", "lookup", "resolve", "get_forward"):
        fn = getattr(reg, attr, None)
        if callable(fn):
            try:
                found = fn(BL_IDNAME)
            except Exception:
                found = None
            if found is not None:
                break
    if found is None:
        for name in dir(reg):
            obj = getattr(reg, name)
            if isinstance(obj, dict) and BL_IDNAME in obj:
                found = obj[BL_IDNAME]
                break
    assert found is ambient_occlusion


def test_outputs_and_shapes():
    ctx = make_plane_context(res=8)
    out = ambient_occlusion(_inputs(8, 8), {}, ctx)
    assert set(out.keys()) == {"Color", "AO"}
    assert out["Color"].shape == (8, 8, 3)
    assert out["AO"].shape == (8, 8, 1)


def test_ao_is_eevee_flat_plane_value():
    ctx = make_plane_context(res=4)
    out = ambient_occlusion(_inputs(4, 4), {}, ctx)
    expected = torch.full((4, 4, 1), 0.9970703125)
    assert torch.allclose(out["AO"], expected)


def test_color_passthrough():
    ctx = make_plane_context(res=4)
    c = torch.tensor([0.1, 0.5, 0.9])
    out = ambient_occlusion(_inputs(4, 4, color=c), {}, ctx)
    assert torch.allclose(out["Color"], c.expand(4, 4, 3) * 0.9970703125)


def test_props_do_not_change_limit():
    """samples / inside / only_local must not affect the flat-plane result."""
    ctx = make_plane_context(res=4)
    base = ambient_occlusion(_inputs(4, 4), {}, ctx)
    varied = ambient_occlusion(
        _inputs(4, 4), {"samples": 64, "inside": True, "only_local": True}, ctx
    )
    assert torch.allclose(base["AO"], varied["AO"])
    assert torch.allclose(base["Color"], varied["Color"])


def test_distance_and_normal_ignored():
    ctx = make_plane_context(res=4)
    a = ambient_occlusion(_inputs(4, 4, distance=0.1), {}, ctx)
    b = ambient_occlusion(_inputs(4, 4, distance=99.0,
                                  normal=torch.tensor([1.0, 0.0, 0.0])), {}, ctx)
    assert torch.allclose(a["AO"], b["AO"])
    assert torch.allclose(a["Color"], b["Color"])


def test_missing_color_uses_default():
    ctx = make_plane_context(res=2)
    out = ambient_occlusion({"Distance": torch.ones(2, 2, 1)}, {}, ctx)
    # Color output default socket is white.
    assert torch.allclose(out["Color"], torch.full((2, 2, 3), 0.9970703125))
    assert torch.allclose(out["AO"], torch.full((2, 2, 1), 0.9970703125))


def test_gradcheck_color():
    """Color output is differentiable w.r.t. the input Color."""
    ctx = make_plane_context(res=2)
    color = torch.rand(2, 2, 3, dtype=torch.float64, requires_grad=True)

    def f(c):
        out = ambient_occlusion(
            {"Color": c, "Distance": torch.ones(2, 2, 1, dtype=torch.float64)},
            {},
            ctx,
        )
        return out["Color"]

    assert torch.autograd.gradcheck(f, (color,), eps=1e-6, atol=1e-6)


# --- Alignment against the EEVEE oracle ----------------------------------

RES = 32


@pytest.mark.bpy
def test_ao_color_alignment():
    """AmbientOcclusion.Color -> Emission -> Output aligns with EEVEE.

    On a flat unoccluded plane AO == 1, so the Color output equals the input
    Color tint; the emission should match the oracle render.
    """
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    tint = (0.2, 0.6, 0.9, 1.0)

    def build(nt):
        ao = nt.nodes.new(BL_IDNAME)
        ao.inputs["Color"].default_value = tint
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(ao.outputs["Color"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    cfg = CanonicalScene(resolution=RES)
    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)

    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, cfg)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border (plane fills the frame; edge pixels are AA-blended)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    gap = float(np.abs(o - r).max())
    assert gap <= 5e-3, f"AO Color alignment gap too large: {gap}"
