"""Tests for the opt-in derivative-footprint knobs on ShadingContext.

``make_plane_context(displacement_filter_width=..., bump_filter_width_override=...)``
lets Cycles-matching consumers widen the bump/displacement derivative footprint:
the default 0.1 px is EEVEE's fixed filter width (the calibrated fit), while
1.0 px approximates Cycles' one-pixel ray-differential footprint. The knobs are
strictly opt-in -- passing them at their defaults must be bit-for-bit identical
to not passing them -- and deliberately non-differentiable (plain floats, like
EEVEE's compile-time constant).

Pure torch: graphs are hand-built IR (the ``test_engine.py`` pattern) around a
high-frequency analytic sine height, chosen so the executor's *precise*
derivative branches fire (the sub-pixel subgraph re-evaluation, where the
filter width is observable). The expected normals are an independent float64
numpy re-derivation of EEVEE's bump formula on the canonical plane:

    dHdx = h(gx + fw * dgx) - h(gx)         # subgraph re-eval at the offset
    n    = normalize((-d * dHdx, 0, fw * s))  # s = plane_size / res = |dPdx|

For the Bump node's *cheap* forward-difference branch the width scales the
whole perturbation uniformly on smooth fields (it cancels under normalize, as
in EEVEE); it becomes observable at unresolved step edges where the
edge-preservation gate mixes per-pixel scales, which is what the forward-level
tests use.
"""

import math

import numpy as np
import torch

from diff_bpy.engine import execute
from diff_bpy.ir import GraphIR, InputBinding, NodeInstance
from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.bump import bump
from diff_bpy.params import Parameter, ParamAddress, ParamStore, ParamTransform

RES = 24
# 5 cycles across the plane. The per-pixel phase step (2*pi*5/24) is
# incommensurate with special sine points, so the 1px and 2px sampled slopes
# disagree and the executor's aliasing gates route both graphs through the
# precise sub-pixel re-evaluation branch (where the filter width matters).
FREQ = 10.0 * math.pi


# --------------------------------------------------------------------------- #
# hand-built IR helpers
# --------------------------------------------------------------------------- #
def _sine_chain(nodes, freq_binding=None):
    """tc.Generated -> sep.X -> * FREQ -> sin: an analytic sine height field."""
    if freq_binding is None:
        freq_binding = InputBinding.from_const(FREQ)
    nodes["tc"] = NodeInstance("tc", "ShaderNodeTexCoord", {})
    nodes["sep"] = NodeInstance("sep", "ShaderNodeSeparateXYZ", {
        "Vector": InputBinding.from_link(("tc", "Generated")),
    })
    nodes["freq"] = NodeInstance("freq", "ShaderNodeMath", {
        "Value": InputBinding.from_link(("sep", "X")),
        "Value_001": freq_binding,
    }, {"operation": "MULTIPLY"})
    nodes["sine"] = NodeInstance("sine", "ShaderNodeMath", {
        "Value": InputBinding.from_link(("freq", "Value")),
    }, {"operation": "SINE"})


def _bump_ir(distance=0.05, distance_binding=None):
    """Sine height into an explicit Bump node; output is the perturbed normal."""
    nodes = {}
    _sine_chain(nodes)
    nodes["bump"] = NodeInstance("bump", "ShaderNodeBump", {
        "Height": InputBinding.from_link(("sine", "Value")),
        "Strength": InputBinding.from_const(1.0),
        "Distance": distance_binding or InputBinding.from_const(distance),
        "Filter Width": InputBinding.from_const(0.1),
    }, {"invert": False})
    return GraphIR(nodes=nodes, output=("bump", "Normal"))


def _displacement_ir(freq_binding=None):
    """Sine height into Material Output.Displacement over a Diffuse surface.

    The tracer points ``ir.output`` at the Material Output node when
    Displacement is linked; ``execute`` then returns the BsdfClosure whose
    ``params.normal`` carries the bump-only displaced normal.
    """
    nodes = {}
    _sine_chain(nodes, freq_binding)
    nodes["bsdf"] = NodeInstance("bsdf", "ShaderNodeBsdfDiffuse", {
        "Color": InputBinding.from_const([0.8, 0.8, 0.8, 1.0]),
    })
    nodes["out"] = NodeInstance("out", "ShaderNodeOutputMaterial", {
        "Surface": InputBinding.from_link(("bsdf", "BSDF")),
        "Displacement": InputBinding.from_link(("sine", "Value")),
    })
    return GraphIR(nodes=nodes, output=("out", "Surface"))


def _smooth_displacement_ir():
    """Linear-ramp height into Material Output.Displacement over Diffuse.

    A ramp's 1px and 2px sampled slopes agree, so the executor skips the
    precise displacement re-evaluation and ``_output_bump_normal`` takes the
    *cheap* forward-difference branch -- the one place where a leaking
    ``bump_filter_width_override`` could replace the synthetic bump's
    ``displacement_filter_width``-driven Filter Width socket.
    """
    nodes = {}
    nodes["tc"] = NodeInstance("tc", "ShaderNodeTexCoord", {})
    nodes["sep"] = NodeInstance("sep", "ShaderNodeSeparateXYZ", {
        "Vector": InputBinding.from_link(("tc", "Generated")),
    })
    nodes["bsdf"] = NodeInstance("bsdf", "ShaderNodeBsdfDiffuse", {
        "Color": InputBinding.from_const([0.8, 0.8, 0.8, 1.0]),
    })
    nodes["out"] = NodeInstance("out", "ShaderNodeOutputMaterial", {
        "Surface": InputBinding.from_link(("bsdf", "BSDF")),
        "Displacement": InputBinding.from_link(("sep", "X")),
    })
    return GraphIR(nodes=nodes, output=("out", "Surface"))


def _expected_normal(fw, distance=1.0):
    """Independent float64 reference for the precise-branch displaced normal.

    On the canonical plane ``dPdx = (s, 0, 0)``, ``dPdy = (0, s, 0)`` with
    ``s = plane_size / res``, so ``Rx = (s, 0, 0)``, ``Ry = (0, s, 0)`` and
    ``det = s^2 > 0``. The height depends only on ``gx``, hence ``dHdy = 0``
    and the perturbed normal reduces to ``normalize((-d*dHdx, 0, fw*s))``
    where ``dHdx`` is the sub-function re-evaluated at the ``fw``-pixel offset
    minus the center value (Material Output displacement has d = 1).
    """
    coords = (np.arange(RES) + 0.5) / RES
    gx = np.broadcast_to(coords[None, :], (RES, RES)).astype(np.float64)
    dgx = 1.0 / RES  # forward difference of gx (uniform; last column repeats)
    dhdx = np.sin(FREQ * (gx + fw * dgx)) - np.sin(FREQ * gx)
    s = 2.0 / RES  # CanonicalScene.plane_size / res
    vec = np.stack(
        [-distance * dhdx, np.zeros_like(gx), np.full_like(gx, fw * s)], axis=-1)
    return vec / np.linalg.norm(vec, axis=-1, keepdims=True)


# --------------------------------------------------------------------------- #
# (a) defaults are strictly opt-in: bit-identical with/without the kwargs
# --------------------------------------------------------------------------- #
def test_bump_default_kwargs_bit_identical():
    ir = _bump_ir()
    plain = execute(ir, ParamStore(), make_plane_context(res=RES))
    explicit = execute(ir, ParamStore(), make_plane_context(
        res=RES, displacement_filter_width=0.1, bump_filter_width_override=None))
    assert torch.equal(plain, explicit)


def test_displacement_default_kwargs_bit_identical():
    ir = _displacement_ir()
    plain = execute(ir, ParamStore(), make_plane_context(res=RES))
    explicit = execute(ir, ParamStore(), make_plane_context(
        res=RES, displacement_filter_width=0.1, bump_filter_width_override=None))
    assert torch.equal(plain.params.normal, explicit.params.normal)


def test_context_fields_survive_positional_construction():
    # New fields are appended with defaults, so existing positional
    # construction (and dataclasses.replace in _offset_context) is unaffected.
    ctx = make_plane_context(res=4)
    assert ctx.displacement_filter_width == 0.1
    assert ctx.bump_filter_width_override is None


# --------------------------------------------------------------------------- #
# (b) opt-in: the knobs change the displaced normal and match the analytic
#     expectation on the sine height (precise sub-pixel re-eval branch)
# --------------------------------------------------------------------------- #
def test_displacement_filter_width_matches_expectation():
    ir = _displacement_ir()
    ours_01 = execute(ir, ParamStore(), make_plane_context(res=RES))
    ours_10 = execute(
        ir, ParamStore(), make_plane_context(res=RES, displacement_filter_width=1.0))
    n01 = ours_01.params.normal.detach().numpy()
    n10 = ours_10.params.normal.detach().numpy()

    # Both widths match the independent float64 reference (measured ~1e-5).
    assert np.abs(n01 - _expected_normal(0.1)).max() <= 1e-4
    assert np.abs(n10 - _expected_normal(1.0)).max() <= 1e-4
    # And the knob genuinely changes the result: the signal dwarfs the tolerance.
    assert np.abs(n01 - n10).max() > 0.1


def test_bump_filter_width_override_matches_expectation():
    d = 0.05
    ir = _bump_ir(distance=d)
    ours_sock = execute(ir, ParamStore(), make_plane_context(res=RES))
    ours_ovr = execute(
        ir, ParamStore(), make_plane_context(res=RES, bump_filter_width_override=1.0))
    n_sock = ours_sock.detach().numpy()
    n_ovr = ours_ovr.detach().numpy()

    # Socket width 0.1 vs the 1.0 override, each against the reference
    # (measured ~2e-6): the override drives both the re-eval offset (C6) and
    # the abs(det)*N term consistently.
    assert np.abs(n_sock - _expected_normal(0.1, distance=d)).max() <= 1e-4
    assert np.abs(n_ovr - _expected_normal(1.0, distance=d)).max() <= 1e-4
    assert np.abs(n_sock - n_ovr).max() > 0.1


def test_bump_override_does_not_touch_displacement_path():
    # The synthetic bump inside Material Output displacement is driven by
    # displacement_filter_width; a bump override must not perturb it (here on
    # the precise sub-pixel re-evaluation branch, which never reads it).
    ir = _displacement_ir()
    base = execute(
        ir, ParamStore(), make_plane_context(res=RES, displacement_filter_width=1.0))
    for override in (0.5, 1.0):
        both = execute(ir, ParamStore(), make_plane_context(
            res=RES, displacement_filter_width=1.0,
            bump_filter_width_override=override))
        assert torch.equal(base.params.normal, both.params.normal)


def test_bump_override_does_not_touch_cheap_displacement_path():
    """The override must not leak into the *cheap* displacement branch either.

    Regression: ``_output_bump_normal`` used to forward its ctx unchanged, so
    ``bump()`` replaced the deliberate ``Filter Width =
    displacement_filter_width`` socket with the override. A positive override
    only drifted the normal by rounding (uniform width cancels under
    normalize), but override=0.0 zeroed the perturbation and _safe_normalize
    collapsed the displaced normal to the zero vector (black shading).
    """
    ir = _smooth_displacement_ir()
    base = execute(ir, ParamStore(), make_plane_context(res=RES))
    for override in (0.0, 1.0):
        both = execute(ir, ParamStore(), make_plane_context(
            res=RES, bump_filter_width_override=override))
        assert torch.equal(base.params.normal, both.params.normal)
    # And the shared result is a genuine displaced normal, not a degenerate
    # zero vector or the untouched geometric +Z.
    assert torch.all(base.params.normal.norm(dim=-1) > 0.99)
    assert float(base.params.normal[..., 0].abs().max()) > 0.1


def test_bump_forward_override_beats_socket_and_fallback():
    """Forward-level override semantics on the cheap (1px-difference) branch.

    On a smooth field the width cancels under normalize, so use a hard step:
    the edge-preservation gate mixes per-pixel derivative scales and the width
    becomes observable. The ctx override must reproduce an explicit socket
    value of the same width bit-for-bit, both over a present socket value and
    over the missing-socket 0.1 schema fallback.
    """
    res = 16
    ctx_plain = make_plane_context(res=res)
    ctx_ovr = make_plane_context(res=res, bump_filter_width_override=1.0)
    height = torch.zeros(res, res, 1)
    height[:, res // 2:, :] = 1.0  # unresolved jump > the 2px edge threshold
    common = {"Height": height, "Strength": torch.ones(1),
              "Distance": torch.full((1,), 0.2)}  # edge gate fully faded in
    props = {"invert": False}

    sock01 = bump({**common, "Filter Width": torch.full((1,), 0.1)}, props, ctx_plain)["Normal"]
    sock10 = bump({**common, "Filter Width": torch.full((1,), 1.0)}, props, ctx_plain)["Normal"]
    ovr_sock01 = bump({**common, "Filter Width": torch.full((1,), 0.1)}, props, ctx_ovr)["Normal"]
    ovr_fallback = bump(dict(common), props, ctx_ovr)["Normal"]
    plain_fallback = bump(dict(common), props, ctx_plain)["Normal"]

    assert torch.equal(ovr_sock01, sock10)      # override beats the socket value
    assert torch.equal(ovr_fallback, sock10)    # override beats the 0.1 fallback
    assert torch.equal(plain_fallback, sock01)  # no override -> fallback is 0.1
    assert (sock10 - sock01).abs().max() > 0.1  # the width is observable here


# --------------------------------------------------------------------------- #
# (c) autograd still flows with the knobs set (the widths themselves are plain
#     floats, so no gradient exists through them by construction)
# --------------------------------------------------------------------------- #
def test_grad_flows_through_bump_with_knobs_set():
    store = ParamStore()
    store.add("d", Parameter.from_blender_value(
        0.3, ParamAddress("bump", "socket", "Distance"), ParamTransform(0.0, 1.0)))
    ir = _bump_ir(distance_binding=InputBinding.from_param("d"))
    ctx = make_plane_context(
        res=RES, displacement_filter_width=1.0, bump_filter_width_override=1.0)
    out = execute(ir, store, ctx)
    out.sum().backward()
    g = store["d"].raw.grad
    assert g is not None and torch.isfinite(g).all() and float(g) != 0.0


def test_grad_flows_through_displacement_precise_branch_with_knob_set():
    # The frequency param feeds both the center height and its sub-pixel
    # re-evaluation, so this exercises autograd through the precise branch.
    store = ParamStore()
    store.add("f", Parameter.from_blender_value(
        FREQ, ParamAddress("freq", "socket", "Value_001"), ParamTransform(0.0, 64.0)))
    ir = _displacement_ir(freq_binding=InputBinding.from_param("f"))
    ctx = make_plane_context(res=RES, displacement_filter_width=1.0)
    closure = execute(ir, store, ctx)
    closure.params.normal.sum().backward()
    g = store["f"].raw.grad
    assert g is not None and torch.isfinite(g).all() and float(g) != 0.0
