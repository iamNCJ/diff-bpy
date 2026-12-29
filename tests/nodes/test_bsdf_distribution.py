"""BSDF microfacet ``distribution`` (single- vs multi-scatter GGX) coverage.

Before this was threaded through, every distribution mapped to the same
multiscatter closure: a ``distribution='GGX'`` (single-scatter) material was
*silently* rendered as multiscatter GGX -- a ~0.44 error at high roughness with
no signal. EEVEE renders BECKMANN/ASHIKHMIN_SHIRLEY identically to single-scatter
GGX and only MULTI_GGX (the default) with multiscatter energy (verified: oracle
pairwise diffs 0.000 / 0.44). These tests lock that in:

* the resolver/forwards record the flag and *reject* unknown enums (no silent
  fallback to a default microfacet model), and
* the EEVEE oracle confirms single-scatter GGX now aligns to EEVEE's GGX and is
  genuinely distinct from the multiscatter render.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from diff_bpy.closure import resolve_fresnel_type, resolve_multiscatter
from diff_bpy.engine import execute
from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.registry import get
from diff_bpy.render import render_full_shading


# --------------------------------------------------------------------------- #
# Resolvers: exhaustive-or-raise, no silent fallback.
# --------------------------------------------------------------------------- #
def test_resolve_multiscatter():
    assert resolve_multiscatter("MULTI_GGX") is True
    assert resolve_multiscatter(None) is True  # Blender default for GGX BSDFs
    for single in ("GGX", "BECKMANN", "ASHIKHMIN_SHIRLEY"):
        assert resolve_multiscatter(single) is False, single


def test_resolve_multiscatter_rejects_unknown():
    with pytest.raises(NotImplementedError):
        resolve_multiscatter("SHARP")  # not a known microfacet model


def test_resolve_fresnel_type():
    assert resolve_fresnel_type(None) == "F82"
    assert resolve_fresnel_type("F82") == "F82"
    assert resolve_fresnel_type("PHYSICAL_CONDUCTOR") == "PHYSICAL_CONDUCTOR"
    with pytest.raises(NotImplementedError):
        resolve_fresnel_type("SCHLICK")


# --------------------------------------------------------------------------- #
# Forwards record the flag (and refuse unknown values).
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bl", ["ShaderNodeBsdfAnisotropic", "ShaderNodeBsdfPrincipled",
                                "ShaderNodeBsdfMetallic"])
def test_forward_records_multiscatter(bl):
    fn = get(bl)
    assert fn(({}), {"distribution": "GGX"}, None)["BSDF"].params.multiscatter is False
    assert fn(({}), {"distribution": "MULTI_GGX"}, None)["BSDF"].params.multiscatter is True
    assert fn(({}), {}, None)["BSDF"].params.multiscatter is True  # default


@pytest.mark.parametrize("bl", ["ShaderNodeBsdfAnisotropic", "ShaderNodeBsdfPrincipled",
                                "ShaderNodeBsdfMetallic"])
def test_forward_rejects_unknown_distribution(bl):
    with pytest.raises(NotImplementedError):
        get(bl)({}, {"distribution": "NONSENSE"}, None)


def test_metallic_records_fresnel_type():
    fn = get("ShaderNodeBsdfMetallic")
    assert fn({}, {"fresnel_type": "PHYSICAL_CONDUCTOR"}, None)["BSDF"].params.fresnel_type \
        == "PHYSICAL_CONDUCTOR"
    assert fn({}, {}, None)["BSDF"].params.fresnel_type == "F82"


# --------------------------------------------------------------------------- #
# EEVEE alignment: single-scatter matches EEVEE GGX and is distinct from multi.
# --------------------------------------------------------------------------- #
def _glossy(dist, rough):
    def build(nt):
        g = nt.nodes.new("ShaderNodeBsdfAnisotropic")
        g.distribution = dist
        g.inputs["Roughness"].default_value = rough
        g.inputs["Color"].default_value = (0.8, 0.6, 0.4, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(g.outputs["BSDF"], out.inputs["Surface"])
    return build


def _render_pair(dist, rough, res=32):
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import trace_material

    mat = make_material(_glossy(dist, rough))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=res)
    ours = render_full_shading(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CanonicalScene(resolution=res))
    return ours[2:-2, 2:-2], ref[2:-2, 2:-2]


@pytest.mark.bpy
@pytest.mark.parametrize("dist", ["GGX", "MULTI_GGX"])
def test_distribution_aligns_to_eevee(dist):
    """Each distribution aligns to its *own* EEVEE render (rough=0.8)."""
    ours, ref = _render_pair(dist, rough=0.8)
    rel = np.abs(ours - ref) / (np.abs(ref) + 1e-2)
    assert float(rel.mean()) < 0.05, f"{dist} mean rel {rel.mean():.4f}"


@pytest.mark.bpy
def test_single_and_multi_scatter_are_distinct():
    """The forward must no longer silently render GGX as multiscatter."""
    g_ours, g_ref = _render_pair("GGX", rough=0.8)
    m_ours, m_ref = _render_pair("MULTI_GGX", rough=0.8)
    # EEVEE itself separates them; so must we (was bit-identical before the fix).
    assert np.abs(g_ref - m_ref).max() > 0.1, "oracle premise: EEVEE separates them"
    assert np.abs(g_ours - m_ours).max() > 0.1, "forward collapses single onto multi"
    # And single-scatter must be closer to EEVEE GGX than the multiscatter render is.
    assert np.abs(g_ours - g_ref).mean() < np.abs(m_ours - g_ref).mean()
