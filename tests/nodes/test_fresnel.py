"""Tests for ShaderNodeFresnel: pure-torch values, gradcheck, EEVEE alignment.

The Fresnel node returns the dielectric Fresnel reflectance ``Fac`` evaluated at
``cosi = dot(Normal, view)``. On the canonical flat plane the normal and the
(ortho) view direction are both ``+Z``, so ``cosi = 1`` and the factor reduces to
the analytic normal-incidence value ``((ior - 1) / (ior + 1))^2``. The node is
analytic and aligns tightly with EEVEE, so the alignment test asserts a tight
bound rather than xfailing.
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.fresnel import fresnel, fresnel_dielectric_cos
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


def _schlick(ior: float) -> float:
    """Normal-incidence dielectric reflectance ((ior-1)/(ior+1))^2."""
    return ((ior - 1.0) / (ior + 1.0)) ** 2


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape asserts
# --------------------------------------------------------------------------- #
def test_output_key_and_shape():
    ctx = make_plane_context(res=8)
    out = fresnel({"IOR": torch.tensor([1.5])}, {}, ctx)
    assert set(out.keys()) == {"Fac"}
    assert out["Fac"].shape == (8, 8, 1)


@pytest.mark.parametrize("ior", [1.0, 1.33, 1.45, 1.5, 2.0, 0.5])
def test_normal_incidence_matches_schlick(ior):
    # On the flat plane (N.V == 1) Fac collapses to ((ior-1)/(ior+1))^2.
    ctx = make_plane_context(res=4)
    out = fresnel({"IOR": torch.tensor([ior])}, {}, ctx)
    assert torch.allclose(
        out["Fac"], torch.full((4, 4, 1), _schlick(ior)), atol=1e-6
    )


def test_default_ior_is_1_5():
    # Missing IOR -> schema default 1.5 -> Fac == 0.04.
    ctx = make_plane_context(res=4)
    out = fresnel({}, {}, ctx)
    assert torch.allclose(out["Fac"], torch.full((4, 4, 1), 0.04), atol=1e-6)


def test_zero_normal_is_geometric_sentinel():
    # An all-zero Normal field is Blender's "use geometric normal" sentinel and
    # must give the same result as omitting the Normal input entirely.
    ctx = make_plane_context(res=4)
    a = fresnel({"IOR": torch.tensor([1.5]), "Normal": torch.zeros(4, 4, 3)}, {}, ctx)
    b = fresnel({"IOR": torch.tensor([1.5])}, {}, ctx)
    assert torch.allclose(a["Fac"], b["Fac"])


def test_ior_one_gives_zero():
    # IOR == 1 (no index contrast) -> zero reflectance at any angle.
    ctx = make_plane_context(res=4)
    out = fresnel({"IOR": torch.tensor([1.0])}, {}, ctx)
    assert torch.allclose(out["Fac"], torch.zeros(4, 4, 1), atol=1e-6)


def test_tilted_normal_raises_fac():
    # Tilting the normal away from the view lowers cosi -> raises reflectance
    # toward the grazing-angle limit of 1.
    ctx = make_plane_context(res=4)
    base = fresnel({"IOR": torch.tensor([1.5])}, {}, ctx)["Fac"]
    tilt = torch.zeros(4, 4, 3)
    tilt[..., 0] = 1.0
    tilt[..., 2] = 1.0  # 45 degrees from +Z view
    tilted = fresnel({"IOR": torch.tensor([1.5]), "Normal": tilt}, {}, ctx)["Fac"]
    assert (tilted > base).all()
    assert (tilted <= 1.0).all()


def test_grazing_approaches_one():
    # A nearly perpendicular normal (cosi -> 0) drives Fac toward 1.
    ctx = make_plane_context(res=4)
    grazing = torch.zeros(4, 4, 3)
    grazing[..., 0] = 1.0
    grazing[..., 2] = 1e-3  # almost orthogonal to +Z view
    out = fresnel({"IOR": torch.tensor([1.5]), "Normal": grazing}, {}, ctx)["Fac"]
    assert (out > 0.95).all()


def test_total_internal_reflection_returns_one():
    # eta < 1 with a grazing normal hits the g<=0 branch -> exactly 1.
    cosi = torch.tensor([[0.05]])
    eta = torch.tensor([[0.5]])
    fac = fresnel_dielectric_cos(cosi, eta)
    assert torch.allclose(fac, torch.ones_like(fac))


def test_fac_in_unit_range_over_random_inputs():
    torch.manual_seed(0)
    ctx = make_plane_context(res=8)
    for ior in (0.5, 1.0, 1.5, 2.4, 4.0):
        n = torch.randn(8, 8, 3)
        out = fresnel({"IOR": torch.tensor([ior]), "Normal": n}, {}, ctx)["Fac"]
        assert (out >= 0.0).all() and (out <= 1.0).all()


def test_dielectric_cos_matches_reference_formula():
    # Cross-check the torch port against a plain-python reference for several
    # (cosi, eta) pairs in the dielectric regime.
    def ref(cosi, eta):
        c = abs(cosi)
        g = eta * eta - 1.0 + c * c
        if g > 0.0:
            g = g ** 0.5
            a = (g - c) / (g + c)
            b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0)
            return 0.5 * a * a * (1.0 + b * b)
        return 1.0

    for cosi in (1.0, 0.7, 0.3, 0.05):
        for eta in (1.1, 1.5, 2.0, 0.7):
            got = fresnel_dielectric_cos(
                torch.tensor([cosi]), torch.tensor([eta])
            ).item()
            assert abs(got - ref(cosi, eta)) < 1e-6, (cosi, eta, got)


# --------------------------------------------------------------------------- #
# (b) gradcheck on the differentiable outputs (float64, CPU)
# --------------------------------------------------------------------------- #
def test_gradcheck_ior():
    # Stay in the dielectric regime (eta > 1, cosi near 1) -> away from the TIR
    # boundary and the abs() cusp, so the map is smooth.
    ctx = make_plane_context(res=3, dtype=torch.float64)
    ior = (torch.rand(1, dtype=torch.float64) + 1.2).requires_grad_(True)

    def f(x):
        return fresnel({"IOR": x}, {}, ctx)["Fac"]

    assert torch.autograd.gradcheck(f, (ior,), eps=1e-6, atol=1e-6)


def test_gradcheck_normal():
    ctx = make_plane_context(res=3, dtype=torch.float64)
    # Normals clustered around +Z (cosi well above 0) keep us off the abs cusp.
    n = torch.tensor([0.2, 0.3, 1.0], dtype=torch.float64)
    normal = (n.reshape(1, 1, 3).expand(3, 3, 3).clone()).requires_grad_(True)
    ior = torch.tensor([1.5], dtype=torch.float64)

    def f(nrm):
        return fresnel({"IOR": ior, "Normal": nrm}, {}, ctx)["Fac"]

    assert torch.autograd.gradcheck(f, (normal,), eps=1e-6, atol=1e-6)


def test_ior_gradient_sign_positive():
    # d(Fac)/d(IOR) > 0 for IOR > 1 at normal incidence (reflectance grows with
    # index contrast).
    ctx = make_plane_context(res=2, dtype=torch.float64)
    ior = torch.tensor([1.5], dtype=torch.float64, requires_grad=True)
    fresnel({"IOR": ior}, {}, ctx)["Fac"].sum().backward()
    assert ior.grad.item() > 0.0


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy). The Fresnel node is analytic; on the canonical
# plane cosi == 1 so Fac == ((ior-1)/(ior+1))^2 and EEVEE renders that flat color
# when Fac feeds Emission.Color. The match is tight (atol <= 5e-3).
# --------------------------------------------------------------------------- #
def _fresnel_material(ior):
    """Fresnel Fac -> Emission.Color (constant-color surface preview)."""

    def build(nt):
        fr = nt.nodes.new("ShaderNodeFresnel")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        fr.inputs["IOR"].default_value = ior
        nt.links.new(fr.outputs["Fac"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
@pytest.mark.parametrize("ior", [1.1, 1.45, 1.5, 2.0])
def test_fresnel_alignment(ior):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_fresnel_material(ior))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border (plane fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, (
        f"ior={ior}: interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )
