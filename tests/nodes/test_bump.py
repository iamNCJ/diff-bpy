"""Tests for ShaderNodeBump: pure-torch values, gradcheck, EEVEE alignment.

The Blender 5.0 EEVEE forward (``gpu_shader_material_bump.glsl``) is::

    N = normalize(N)
    dist *= invert                                   # FrontFacing == true here
    dPdx, dPdy = dFdx(P), dFdy(P)
    Rx, Ry = cross(dPdy, N), cross(N, dPdx)
    det = dot(dPdx, Rx)
    dHd = filter_width * (dFdx(H), dFdy(H))          # smooth height re-eval offset
    surfgrad = dHd.x * Rx + dHd.y * Ry
    strength = max(strength, 0)
    result = normalize(filter_width * abs(det) * N - dist * sign(det) * surfgrad)
    result = normalize(mix(N, result, strength))

We replace the screen-space derivatives ``dFdx``/``dFdy`` with forward
differences across the canonical pixel grid (see the module docstring). The
``filter_width`` factor on smooth ``dHd`` and ``derivative_scale == 1`` at full
resolution are both taken from the Blender 5.0 sources, so on the linear height
field used here the EEVEE alignment test passes (interior max diff ~2e-4). For
large-amplitude unresolved hard/noisy height jumps, the forward fades toward
preserving more of the sampled jump to approximate EEVEE's offset re-evaluation
crossing that discontinuity; the numpy reference below mirrors the forward
exactly to pin the implementation.
"""

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.bump import bump
from diff_bpy.scene import CanonicalScene

RES = 64
CFG = CanonicalScene(resolution=RES)
EDGE_DERIVATIVE_THRESHOLD_PX = 2.0
EDGE_PRESERVE_MIN_EFFECTIVE_DISTANCE = 0.08
EDGE_PRESERVE_FADE_DISTANCE = 0.08


# --------------------------------------------------------------------------- #
# numpy reference (independent re-implementation of the derivative math)
# --------------------------------------------------------------------------- #
def _qdiff_x(field):
    """Forward difference along axis=1 (W)."""
    d = np.zeros_like(field)
    if field.shape[1] < 2:
        return d
    d[:, :-1] = field[:, 1:] - field[:, :-1]
    d[:, -1] = d[:, -2]
    return d


def _qdiff_y(field):
    """Forward difference along axis=0 (H)."""
    d = np.zeros_like(field)
    if field.shape[0] < 2:
        return d
    d[:-1] = field[1:] - field[:-1]
    d[-1] = d[-2]
    return d


def _norm(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n == 0, 0.0, v / np.where(n == 0, 1.0, n))


def _height_delta(raw, filter_width, edge_factor):
    threshold = EDGE_DERIVATIVE_THRESHOLD_PX / float(max(1, min(raw.shape[0], raw.shape[1])))
    edge_scale = filter_width + edge_factor * (1.0 - filter_width)
    scale = np.where(np.abs(raw) > threshold, edge_scale, filter_width)
    return raw * scale


def _ref(height, position, N, strength, dist, filter_width, invert):
    """World normal field for the canonical plane (numpy double)."""
    N = _norm(np.broadcast_to(N, position.shape).astype(float))
    dist = dist * (-1.0 if invert else 1.0)
    dPdx = _qdiff_x(position)
    dPdy = _qdiff_y(position)
    dHdx = _qdiff_x(height)
    dHdy = _qdiff_y(height)
    Rx = np.cross(dPdy, N)
    Ry = np.cross(N, dPdx)
    det = (dPdx * Rx).sum(-1, keepdims=True)
    effective_distance = abs(dist) * max(strength, 0.0)
    edge_factor = np.clip(
        (effective_distance - EDGE_PRESERVE_MIN_EFFECTIVE_DISTANCE) /
        EDGE_PRESERVE_FADE_DISTANCE,
        0.0,
        1.0,
    )
    # EEVEE: smooth fields use dHd = filter_width * dFd(H); large-amplitude
    # unresolved hard jumps preserve more of the sampled jump (see
    # diff_bpy/nodes/bump.py).
    surfgrad = (
        _height_delta(dHdx, filter_width, edge_factor) * Rx +
        _height_delta(dHdy, filter_width, edge_factor) * Ry
    )
    s = max(strength, 0.0)
    pert = filter_width * np.abs(det) * N - dist * np.sign(det) * surfgrad
    result = _norm(pert)
    mixed = N + (result - N) * s
    return _norm(mixed)


def _plane_position(res):
    cfg = CanonicalScene(resolution=res)
    half = cfg.plane_size / 2.0
    coords = (np.arange(res) + 0.5) / res
    v, u = np.meshgrid(coords, coords, indexing="ij")
    z = np.zeros_like(u)
    return np.stack([u * cfg.plane_size - half, v * cfg.plane_size - half, z], -1)


# --------------------------------------------------------------------------- #
# (a) pure-torch known-value / shape tests
# --------------------------------------------------------------------------- #
def test_constant_height_returns_geometric_normal():
    # A flat (constant) height field has zero gradient -> base normal unchanged.
    ctx = make_plane_context(res=8)
    out = bump({"Height": torch.full((8, 8, 1), 0.7), "Strength": torch.ones(1),
                "Distance": torch.full((1,), 0.1)}, {"invert": False}, ctx)["Normal"]
    assert out.shape == (8, 8, 3)
    expected = torch.zeros(8, 8, 3)
    expected[..., 2] = 1.0
    assert torch.allclose(out, expected, atol=1e-6)


def test_scalar_height_returns_geometric_normal_field():
    # A non-spatial (scalar) height has no derivative -> base normal everywhere.
    ctx = make_plane_context(res=5)
    out = bump({"Height": torch.tensor([1.0]), "Strength": torch.ones(1)},
               {"invert": False}, ctx)["Normal"]
    assert out.shape == (5, 5, 3)
    expected = torch.zeros(5, 5, 3)
    expected[..., 2] = 1.0
    assert torch.allclose(out, expected, atol=1e-6)


def test_strength_zero_returns_base_normal():
    # mix(N, result, 0) == N regardless of the height gradient.
    ctx = make_plane_context(res=12)
    height = ctx.generated[..., 0:1].clone()  # ramp in X
    out = bump({"Height": height, "Strength": torch.zeros(1),
                "Distance": torch.full((1,), 0.2)}, {"invert": False}, ctx)["Normal"]
    expected = torch.zeros(12, 12, 3)
    expected[..., 2] = 1.0
    assert torch.allclose(out, expected, atol=1e-6)


def test_output_is_unit_length_interior():
    ctx = make_plane_context(res=16)
    height = (torch.rand(16, 16, 1) * 0.5).clone()
    out = bump({"Height": height, "Strength": torch.ones(1),
                "Distance": torch.full((1,), 0.1)}, {"invert": False}, ctx)["Normal"]
    lens = torch.linalg.vector_norm(out, dim=-1)
    assert torch.allclose(lens[1:-1, 1:-1], torch.ones(14, 14), atol=1e-5)


def test_tilts_against_height_gradient():
    # Height rises toward +X -> the perturbed normal tilts toward -X (downhill).
    ctx = make_plane_context(res=16)
    height = ctx.generated[..., 0:1].clone()
    out = bump({"Height": height, "Strength": torch.ones(1),
                "Distance": torch.full((1,), 0.05)}, {"invert": False}, ctx)["Normal"]
    assert out[8, 8, 0] < 0.0   # tilted toward -X
    assert abs(float(out[8, 8, 1])) < 1e-6  # no Y tilt for an X-only ramp


def test_invert_flips_the_tilt():
    ctx = make_plane_context(res=16)
    height = ctx.generated[..., 0:1].clone()
    a = bump({"Height": height, "Strength": torch.ones(1),
              "Distance": torch.full((1,), 0.05)}, {"invert": False}, ctx)["Normal"]
    b = bump({"Height": height, "Strength": torch.ones(1),
              "Distance": torch.full((1,), 0.05)}, {"invert": True}, ctx)["Normal"]
    assert torch.allclose(a[8, 8, 0], -b[8, 8, 0], atol=1e-6)
    assert float(a[8, 8, 0]) < 0 < float(b[8, 8, 0])


def test_explicit_normal_input_overrides_ctx():
    # A non-zero Normal input is used instead of ctx.normal. Use a tilted normal
    # with an out-of-plane (+Z) component so the surface tangent frame is
    # non-degenerate (a normal lying in the X-Y position plane collapses det).
    ctx = make_plane_context(res=8)
    n = torch.zeros(8, 8, 3)
    n[..., 0] = 0.3
    n[..., 2] = 1.0
    n = n / torch.linalg.vector_norm(n, dim=-1, keepdim=True)
    out = bump({"Height": torch.full((8, 8, 1), 0.5), "Normal": n,
                "Strength": torch.ones(1)}, {"invert": False}, ctx)["Normal"]
    # Flat height -> mix(N, normalize(fw*|det|*N), s) == N (up to normalisation).
    assert torch.allclose(out, n, atol=1e-6)


def test_matches_numpy_reference_random():
    rng = np.random.default_rng(3)
    res = 16
    pos = _plane_position(res)
    N = np.array([0.0, 0.0, 1.0])
    for _ in range(20):
        height = rng.uniform(0.0, 1.0, (res, res, 1))
        strength = float(rng.uniform(0.0, 1.5))
        dist = float(rng.uniform(0.01, 0.3))
        fw = float(rng.uniform(0.05, 0.3))
        invert = bool(rng.integers(0, 2))
        ref = _ref(height, pos, N, strength, dist, fw, invert)
        ctx = make_plane_context(res=res)
        out = bump(
            {"Height": torch.tensor(height, dtype=torch.float32),
             "Strength": torch.tensor([strength]),
             "Distance": torch.tensor([dist]),
             "Filter Width": torch.tensor([fw])},
            {"invert": invert}, ctx,
        )["Normal"].numpy()
        assert np.allclose(out, ref, atol=1e-5), (strength, dist, fw, invert,
                                                  np.abs(out - ref).max())


def test_missing_inputs_use_defaults():
    # Nothing connected -> default height (1.0 scalar) -> base normal field.
    ctx = make_plane_context(res=4)
    out = bump({}, {"invert": False}, ctx)["Normal"]
    assert out.shape == (4, 4, 3)
    expected = torch.zeros(4, 4, 3)
    expected[..., 2] = 1.0
    assert torch.allclose(out, expected, atol=1e-6)


def test_no_ctx_scalar_returns_base_normal():
    # Without a context and a scalar height, fall back to the base normal vector.
    out = bump({"Height": torch.tensor([0.5]), "Strength": torch.ones(1)},
               {"invert": False}, None)["Normal"]
    assert torch.allclose(out, torch.tensor([0.0, 0.0, 1.0]), atol=1e-6)


# --------------------------------------------------------------------------- #
# (b) gradcheck on a differentiable output (float64, CPU)
# --------------------------------------------------------------------------- #
def test_gradcheck_height_strength_distance():
    ctx = make_plane_context(res=6, dtype=torch.float64)
    height = (torch.rand(6, 6, 1, dtype=torch.float64) * 0.5 + 0.25).requires_grad_(True)
    strength = torch.tensor([0.8], dtype=torch.float64, requires_grad=True)
    # Keep strength * distance away from the edge-preservation gate threshold;
    # gradcheck should sample a smooth region of this piecewise forward.
    dist = torch.tensor([0.05], dtype=torch.float64, requires_grad=True)

    def f(h, s, d):
        return bump(
            {"Height": h, "Strength": s, "Distance": d,
             "Filter Width": torch.tensor([0.1], dtype=torch.float64)},
            {"invert": False}, ctx,
        )["Normal"]

    assert torch.autograd.gradcheck(f, (height, strength, dist), eps=1e-6, atol=1e-4)


def test_gradcheck_input_normal():
    ctx = make_plane_context(res=5, dtype=torch.float64)
    height = (torch.rand(5, 5, 1, dtype=torch.float64) * 0.4 + 0.3)
    # Keep the normal away from zero length so safe_normalize is smooth.
    n = torch.zeros(5, 5, 3, dtype=torch.float64)
    n[..., 2] = 1.0
    n = (n + torch.rand(5, 5, 3, dtype=torch.float64) * 0.1).requires_grad_(True)

    def f(normal):
        return bump(
            {"Height": height, "Normal": normal, "Strength": torch.tensor([1.0], dtype=torch.float64),
             "Distance": torch.tensor([0.1], dtype=torch.float64)},
            {"invert": False}, ctx,
        )["Normal"]

    assert torch.autograd.gradcheck(f, (n,), eps=1e-6, atol=1e-4)


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy).
#
# Bump is a screen-space operation, but its tilt MAGNITUDE is derivable from the
# Blender 5.0 sources rather than fitted:
#   * derivative_scale_get() == 1 / film.scaling_factor == 1 at full render
#     resolution (eevee_nodetree_lib.glsl), so dPdx/dPdy are the raw screen-space
#     position derivatives.
#   * EEVEE builds dHd by re-evaluating the height sub-function at a texco offset
#     of filter_width pixels (dF_branch in gpu_shader_codegen_lib.glsl): to first
#     order dHd = filter_width * dFd(H). That filter_width factor on the height
#     term -- the same factor that scales abs(det) * N -- is what sets the
#     magnitude; with it the forward-difference forward matches EEVEE on the
#     linear TexGradient height field used here (interior max diff ~2e-4).
# --------------------------------------------------------------------------- #
def _bump_material(strength, distance, invert):
    """TexCoord.Generated -> Gradient.Fac -> Bump.Height; Bump.Normal -> Emission.

    The linear gradient gives a spatially varying height, so the rendered image
    is the perturbed world normal (clamped to >= 0 by the Emission node).
    """

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        grad = nt.nodes.new("ShaderNodeTexGradient")
        bp = nt.nodes.new("ShaderNodeBump")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        grad.gradient_type = "LINEAR"
        bp.invert = invert
        bp.inputs["Strength"].default_value = strength
        bp.inputs["Distance"].default_value = distance
        nt.links.new(tc.outputs["Generated"], grad.inputs["Vector"])
        nt.links.new(grad.outputs["Fac"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


def _noise_bump_material(strength, *, scale=1.0, detail=16.0, roughness=0.78, distance=0.1):
    """TexCoord.Generated -> Noise -> Bump.Height; Bump.Normal -> Principled.

    A high-detail noise height field. EEVEE re-evaluates the noise sub-function at
    a sub-pixel ``filter_width * dFdx`` texco offset; a 1px forward difference of
    the already-sampled noise aliases away that sub-pixel slope, so the perturbed
    normal under-tilts and the surface under-darkens.
    """

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = scale
        noise.inputs["Detail"].default_value = detail
        noise.inputs["Roughness"].default_value = roughness
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = strength
        bp.inputs["Distance"].default_value = distance
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (0.5, 0.5, 0.5, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.5
        bsdf.inputs["Metallic"].default_value = 0.0
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], noise.inputs["Vector"])
        nt.links.new(noise.outputs["Fac"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
def test_bump_noise_darkening_matches_eevee():
    """High-detail noise bump must darken like EEVEE.

    The bump tilt is a sub-pixel procedural-slope effect: EEVEE re-evaluates the
    height sub-function at a 0.1px texco offset, while a 1px forward difference of
    the sampled noise captures only ~12% of the darkening at 128px. The forward's
    precise-derivative branch (re-eval the Height subgraph at the offset, like the
    Material Output Displacement path) must recover EEVEE's darkening magnitude.

    Compared as a darkening *statistic* (mean linear-brightness drop from
    strength=0), which is robust to per-pixel noise phase; a per-pixel normal
    compare would instead test noise-node alignment.
    """
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import LightParams, render_full_shading
    from diff_bpy.trace import trace_material

    res = 128
    crop = 2

    def torch_mean(strength):
        mat = make_material(_noise_bump_material(strength))
        ir, store = trace_material(mat)
        ctx = make_plane_context(res=res)
        linear = render_full_shading(
            execute(ir, store, ctx), ctx, light=LightParams.from_scene()
        ).clamp(0.0, 1.0)
        return float(linear[crop:-crop, crop:-crop].mean())

    def eevee_mean(strength):
        mat = make_material(_noise_bump_material(strength))
        linear = render_material(mat, CanonicalScene(resolution=res))
        return float(np.asarray(linear)[crop:-crop, crop:-crop].mean())

    torch_dark = torch_mean(0.0) - torch_mean(0.4)
    eevee_dark = eevee_mean(0.0) - eevee_mean(0.4)
    ratio = torch_dark / eevee_dark
    assert 0.7 <= ratio <= 1.4, (
        f"bump darkening ratio torch/eevee={ratio:.3f} "
        f"(torch={torch_dark:.5f} eevee={eevee_dark:.5f}); "
        f"1px forward-difference aliases the sub-pixel procedural slope"
    )


@pytest.mark.bpy
@pytest.mark.parametrize(
    "strength,distance,invert",
    [
        (1.0, 0.1, False),
        (0.5, 0.2, False),
        (1.0, 0.05, True),
    ],
)
def test_bump_alignment(strength, distance, invert):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_bump_material(strength, distance, invert))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop AA border (plane fills the frame)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    # Achieved interior max diff is ~2e-4 (filter_width-scaled surface gradient,
    # derivative_scale == 1 at full res). 1e-3 keeps a ~4-5x margin over noise/AA.
    assert max_diff <= 1e-3, (
        f"s={strength} d={distance} invert={invert}: interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )
