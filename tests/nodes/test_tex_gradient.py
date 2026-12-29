"""Tests for ShaderNodeTexGradient: pure-torch values, gradcheck, EEVEE alignment.

The gradient texture is fully analytic, so the EEVEE alignment target is tight
(atol <= 5e-3). The pure-torch checks validate each ``gradient_type`` against an
independent numpy reference — including Blender's output saturate to ``[0, 1]``
and the ``0.999999`` spherical bias — and exercise the channel convention and
the ``ctx.generated`` fallback for an unconnected ``Vector`` input. A dedicated
bpy test drives the coordinate outside ``[0, 1]`` through a Mapping node to pin
the saturate against the EEVEE oracle.
"""

import math

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.tex_gradient import tex_gradient
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)

GRADIENT_TYPES = (
    "LINEAR",
    "QUADRATIC",
    "EASING",
    "DIAGONAL",
    "RADIAL",
    "SPHERICAL",
    "QUADRATIC_SPHERE",
)


def _ref_fac(p, gradient_type):
    """Independent numpy reference for the gradient factor (matches Blender).

    Mirrors ``calc_gradient`` + the output saturate of ``node_tex_gradient``
    (EEVEE GLSL) / ``svm_node_tex_gradient`` (Cycles), including the
    ``0.999999`` spherical bias.
    """
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    if gradient_type == "LINEAR":
        f = x
    elif gradient_type == "QUADRATIC":
        r = max(x, 0.0)
        f = r * r
    elif gradient_type == "EASING":
        r = min(max(x, 0.0), 1.0)
        t = r * r
        f = 3.0 * t - 2.0 * t * r
    elif gradient_type == "DIAGONAL":
        f = (x + y) * 0.5
    elif gradient_type == "RADIAL":
        f = math.atan2(y, x) / (2.0 * math.pi) + 0.5
    else:
        length = math.sqrt(x * x + y * y + z * z)
        r = max(0.999999 - length, 0.0)
        f = r * r if gradient_type == "QUADRATIC_SPHERE" else r
    return min(max(f, 0.0), 1.0)


def _call(p, gradient_type, dtype=torch.float64):
    return tex_gradient(
        {"Vector": torch.tensor(p, dtype=dtype)},
        {"gradient_type": gradient_type},
        None,
    )


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape asserts
# --------------------------------------------------------------------------- #
def test_outputs_shape_and_color_equals_fac():
    out = _call([0.3, 0.7, 0.5], "LINEAR")
    assert set(out) == {"Color", "Fac"}
    assert out["Fac"].shape == (1,)
    assert out["Color"].shape == (3,)
    # Color is the greyscale triple (fac, fac, fac).
    assert torch.allclose(out["Color"], out["Fac"].expand(3))


def test_linear_is_x_component():
    out = _call([0.42, 0.99, 0.1], "LINEAR")
    assert out["Fac"].item() == pytest.approx(0.42, abs=1e-12)


def test_diagonal_is_mean_of_xy():
    out = _call([0.2, 0.8, 0.5], "DIAGONAL")
    assert out["Fac"].item() == pytest.approx(0.5, abs=1e-12)


def test_quadratic_clamps_negative_x_to_zero():
    # max(x, 0)**2: negative x -> 0.
    assert _call([-0.5, 0.0, 0.0], "QUADRATIC")["Fac"].item() == pytest.approx(0.0, abs=1e-12)
    assert _call([0.5, 0.0, 0.0], "QUADRATIC")["Fac"].item() == pytest.approx(0.25, abs=1e-12)


def test_easing_endpoints_and_midpoint():
    assert _call([0.0, 0.0, 0.0], "EASING")["Fac"].item() == pytest.approx(0.0, abs=1e-12)
    assert _call([1.0, 0.0, 0.0], "EASING")["Fac"].item() == pytest.approx(1.0, abs=1e-12)
    assert _call([0.5, 0.0, 0.0], "EASING")["Fac"].item() == pytest.approx(0.5, abs=1e-12)


def test_radial_quadrant_angles():
    # atan2(y, x) / (2 pi) + 0.5.
    assert _call([1.0, 0.0, 0.0], "RADIAL")["Fac"].item() == pytest.approx(0.5, abs=1e-12)
    assert _call([1.0, 1.0, 0.0], "RADIAL")["Fac"].item() == pytest.approx(0.625, abs=1e-12)
    assert _call([0.0, 1.0, 0.0], "RADIAL")["Fac"].item() == pytest.approx(0.75, abs=1e-12)


def test_spherical_origin_and_unit_sphere():
    # max(0.999999 - |p|, 0): 0.999999 at the origin (Blender's 1e-6 bias, per
    # the EEVEE GLSL / Cycles SVM sources), 0 on/outside the unit sphere.
    assert _call([0.0, 0.0, 0.0], "SPHERICAL")["Fac"].item() == pytest.approx(0.999999, abs=1e-12)
    assert _call([1.0, 0.0, 0.0], "SPHERICAL")["Fac"].item() == pytest.approx(0.0, abs=1e-12)
    assert _call([2.0, 0.0, 0.0], "SPHERICAL")["Fac"].item() == pytest.approx(0.0, abs=1e-12)


def test_spherical_unit_length_bias_zeroes_near_unit_vectors():
    # The 1e-6 bias exists so coordinates within float noise of unit length
    # yield exactly zero (Blender: max(0.999999 - |p|, 0)).
    assert _call([0.9999995, 0.0, 0.0], "SPHERICAL")["Fac"].item() == 0.0
    assert _call([0.9999995, 0.0, 0.0], "QUADRATIC_SPHERE")["Fac"].item() == 0.0
    # And the origin value of QUADRATIC_SPHERE is the biased radius squared.
    assert _call([0.0, 0.0, 0.0], "QUADRATIC_SPHERE")["Fac"].item() == pytest.approx(
        0.999999**2, abs=1e-12
    )


def test_output_saturates_to_unit_interval():
    # Blender clamps Fac/Color to [0, 1] at the node output (EEVEE GLSL
    # clamp(f, 0, 1); Cycles saturatef). Exercise both ends on the types whose
    # raw factor can leave [0, 1].
    assert _call([-0.5, 0.0, 0.0], "LINEAR")["Fac"].item() == 0.0
    assert _call([1.5, 0.0, 0.0], "LINEAR")["Fac"].item() == 1.0
    assert _call([2.0, 1.5, 0.0], "DIAGONAL")["Fac"].item() == 1.0
    assert _call([-2.0, 0.5, 0.0], "DIAGONAL")["Fac"].item() == 0.0
    assert _call([2.0, 0.0, 0.0], "QUADRATIC")["Fac"].item() == 1.0
    # Color saturates identically (it is the same factor broadcast to 3).
    color = _call([1.5, 0.0, 0.0], "LINEAR")["Color"]
    assert torch.equal(color, torch.ones(3, dtype=torch.float64))


def test_quadratic_sphere_is_spherical_squared():
    p = [0.3, -0.2, 0.4]
    sph = _call(p, "SPHERICAL")["Fac"].item()
    qsph = _call(p, "QUADRATIC_SPHERE")["Fac"].item()
    assert qsph == pytest.approx(sph * sph, abs=1e-12)


def test_all_types_match_numpy_reference():
    rng = np.random.default_rng(11)
    for _ in range(64):
        p = rng.uniform(-1.5, 1.5, 3)
        for gradient_type in GRADIENT_TYPES:
            fac = _call(p.tolist(), gradient_type)["Fac"].item()
            assert fac == pytest.approx(_ref_fac(p, gradient_type), abs=1e-10), (gradient_type, p)


def test_spatial_field_shape_preserved():
    # (H, W, 3) coordinate field -> (H, W, 1) Fac, (H, W, 3) Color.
    p = torch.rand(4, 5, 3)
    out = tex_gradient({"Vector": p}, {"gradient_type": "SPHERICAL"}, None)
    assert out["Fac"].shape == (4, 5, 1)
    assert out["Color"].shape == (4, 5, 3)


def test_missing_vector_falls_back_to_generated():
    # No Vector input -> use ctx.generated; result must equal feeding generated
    # in explicitly.
    ctx = make_plane_context(res=8)
    out = tex_gradient({}, {"gradient_type": "LINEAR"}, ctx)
    assert out["Fac"].shape == (8, 8, 1)
    # LINEAR fac is the x (u) component of the Generated coordinate.
    assert torch.allclose(out["Fac"], ctx.generated[..., 0:1])


def test_unknown_type_raises():
    with pytest.raises(NotImplementedError):
        tex_gradient({"Vector": torch.zeros(3)}, {"gradient_type": "NOPE"}, None)


# --------------------------------------------------------------------------- #
# (b) gradcheck on the differentiable outputs (float64, CPU)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("gradient_type", ["LINEAR", "DIAGONAL", "RADIAL", "QUADRATIC_SPHERE"])
def test_gradcheck_smooth_regions(gradient_type):
    # Keep coordinates strictly positive and inside the unit sphere so every
    # branch is in its smooth region (away from clamp kinks / the atan2 origin).
    p = (torch.rand(6, 3, dtype=torch.float64) * 0.4 + 0.2).requires_grad_(True)

    def f(vec):
        return tex_gradient({"Vector": vec}, {"gradient_type": gradient_type}, None)["Fac"]

    assert torch.autograd.gradcheck(f, (p,), eps=1e-6, atol=1e-4)


def test_gradient_flows_through_color():
    # Gradient must reach an upstream coordinate via the Color output too.
    p = torch.tensor([0.3, 0.4, 0.2], dtype=torch.float64, requires_grad=True)
    out = tex_gradient({"Vector": p}, {"gradient_type": "DIAGONAL"}, None)
    out["Color"].sum().backward()
    # d/dp of 3 * (x + y)/2 = (1.5, 1.5, 0).
    assert torch.allclose(p.grad, torch.tensor([1.5, 1.5, 0.0], dtype=torch.float64), atol=1e-9)


def test_saturate_subgradient():
    # The output saturate keeps the graph connected inside (0, 1) and is
    # genuinely flat (zero gradient) outside — matching Blender's clamp, no
    # surrogate.
    for x, expected in ((0.5, 1.0), (1.5, 0.0), (-0.5, 0.0)):
        p = torch.tensor([x, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
        out = tex_gradient({"Vector": p}, {"gradient_type": "LINEAR"}, None)
        out["Fac"].sum().backward()
        assert p.grad[0].item() == expected, (x, p.grad)


def test_gradcheck_saturated_region():
    # Points fully inside the saturated (flat) regions: analytic and numeric
    # gradients must both be exactly zero.
    p = torch.tensor(
        [[1.5, 0.3, 0.0], [-0.7, 0.2, 0.1]], dtype=torch.float64, requires_grad=True
    )

    def f(vec):
        return tex_gradient({"Vector": vec}, {"gradient_type": "LINEAR"}, None)["Fac"]

    assert torch.autograd.gradcheck(f, (p,), eps=1e-6, atol=1e-4)


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy). Analytic node -> tight tolerance (atol <= 5e-3).
#     Not run in the fast suite; the central run handles bpy-marked tests.
# --------------------------------------------------------------------------- #
def _gradient_material(gradient_type):
    """TexCoord.Generated -> Gradient.Vector; Gradient.Color -> Emission -> Output."""

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        g = nt.nodes.new("ShaderNodeTexGradient")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        g.gradient_type = gradient_type
        nt.links.new(tc.outputs["Generated"], g.inputs["Vector"])
        nt.links.new(g.outputs["Color"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
@pytest.mark.parametrize("gradient_type", list(GRADIENT_TYPES))
def test_gradient_alignment(gradient_type):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_gradient_material(gradient_type))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border (plane fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, (
        f"{gradient_type}: interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )


def _out_of_range_gradient_material(gradient_type):
    """Generated -> Mapping (x -> 3x - 1, spanning [-1, 2]) -> Gradient -> Emission.

    Drives the gradient coordinate outside [0, 1] so the node's output saturate
    (EEVEE: clamp(f, 0, 1)) is actually exercised against the oracle.
    """

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        g = nt.nodes.new("ShaderNodeTexGradient")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        g.gradient_type = gradient_type
        mp.inputs["Location"].default_value = (-1.0, 0.0, 0.0)
        mp.inputs["Scale"].default_value = (3.0, 1.0, 1.0)
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], g.inputs["Vector"])
        nt.links.new(g.outputs["Color"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
@pytest.mark.parametrize("gradient_type", ["LINEAR", "DIAGONAL", "QUADRATIC"])
def test_gradient_alignment_out_of_range_saturates(gradient_type):
    # The raw factor of these types leaves [0, 1] on x in [-1, 2]; Blender
    # saturates the node output, so the forward must too.
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_out_of_range_gradient_material(gradient_type))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border (plane fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    # The oracle itself must show the saturate we claim to reproduce.
    assert float(r.max()) <= 1.0 + 1e-6 and float(r.min()) >= -1e-6
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, (
        f"{gradient_type}: interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )
