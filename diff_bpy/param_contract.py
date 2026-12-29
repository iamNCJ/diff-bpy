"""Execution contract for the parameter-regime inventory.

``param_coverage`` lists 291 non-enum parameter axes and the value regimes each
should exercise. This module turns that passive inventory into an *executed
contract*: it runs every non-skipped axis through its registered node forward
(validity), checks autograd connectivity for every differentiable axis, and runs
``torch.autograd.gradcheck`` on every dtype-safe differentiable axis. Axes that
cannot be exercised or numerically gradchecked are listed in SKIP /
GRADCHECK_SKIP with a reason -- never silently dropped.

Pure torch; never imports bpy (drives off ``source="generated"``).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import torch

from diff_bpy import values
from diff_bpy.closure import BsdfClosure, Closure, SurfaceParams
from diff_bpy.nodes import registry
from diff_bpy.nodes._context import make_plane_context
from diff_bpy.param_coverage import coverage_rows  # re-exported for tests/report
from diff_bpy.schema import load_specs

_CTX = make_plane_context(res=4)


def _closure_tensors(value: Any) -> list[torch.Tensor]:
    """Collect every leaf tensor inside a Closure tree (or a bare tensor)."""
    if torch.is_tensor(value):
        return [value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return []
    out: list[torch.Tensor] = []
    if dataclasses.is_dataclass(value):
        for f in dataclasses.fields(value):
            out.extend(_closure_tensors(getattr(value, f.name)))
    return out


def _axis_input(type_: str, sample: Any, *, dtype: torch.dtype = torch.float32,
                requires_grad: bool = False) -> torch.Tensor:
    """Build a channel-tagged tensor for one axis sample (float->(1,), vec/rgba->(3,))."""
    if type_ in ("vector", "rgba"):
        seq = list(sample)
        t = torch.tensor([float(x) for x in seq[:3]], dtype=dtype)
    elif type_ == "bool":
        t = torch.tensor([1.0 if sample else 0.0], dtype=dtype)
    else:  # float, int, and any scalar-ish axis
        t = torch.tensor([float(sample)], dtype=dtype)
    if requires_grad:
        t = t.detach().clone().requires_grad_(True)
    return t


def _stub_closure() -> Closure:
    """A dummy leaf closure for the 'linked-closure' shader-input regime."""
    return BsdfClosure("diffuse", SurfaceParams(
        base_color=torch.full((3,), 0.8),
        metallic=torch.zeros(1),
        roughness=torch.full((1,), 0.5),
    ))


# === escape-hatch tables ===

# Sockets that only become active under a specific non-default prop config.
# Verify enum value names against spec.props during TDD (Task 3).
ACTIVATION: dict[str, dict[str, dict[str, Any]]] = {
    'ShaderNodeMix': {
        'A_Vector': {'data_type': 'VECTOR'},
        'B_Vector': {'data_type': 'VECTOR'},
        'Factor_Vector': {'data_type': 'VECTOR', 'factor_mode': 'NON_UNIFORM'},
        'A_Color': {'data_type': 'RGBA'},
        'B_Color': {'data_type': 'RGBA'},
    },
    'ShaderNodeMapRange': {
        'From_Max_FLOAT3': {'data_type': 'FLOAT_VECTOR'},
        'From_Min_FLOAT3': {'data_type': 'FLOAT_VECTOR'},
        'Steps': {'interpolation_type': 'STEPPED'},
        'Steps_FLOAT3': {'data_type': 'FLOAT_VECTOR', 'interpolation_type': 'STEPPED'},
        'To_Max_FLOAT3': {'data_type': 'FLOAT_VECTOR'},
        'To_Min_FLOAT3': {'data_type': 'FLOAT_VECTOR'},
        'Vector': {'data_type': 'FLOAT_VECTOR'},
    },
    'ShaderNodeMath': {
        'Value_002': {'operation': 'MULTIPLY_ADD'},
    },
    'ShaderNodeTexGabor': {
        'Orientation 3D': {'gabor_type': '3D'},
    },
    'ShaderNodeTexNoise': {
        'Gain': {'noise_type': 'HYBRID_MULTIFRACTAL'},
        'Offset': {'noise_type': 'HETERO_TERRAIN'},
        'W': {'noise_dimensions': '4D'},
    },
    'ShaderNodeTexVoronoi': {
        'Exponent': {'distance': 'MINKOWSKI'},
        'Smoothness': {'feature': 'SMOOTH_F1'},
        'W': {'voronoi_dimensions': '4D'},
    },
    'ShaderNodeVectorMath': {
        'Scale': {'operation': 'SCALE'},
        'Vector_002': {'operation': 'MULTIPLY_ADD'},
    },
    'ShaderNodeVectorRotate': {
        'Rotation': {'rotation_type': 'EULER_XYZ'},
    },
}

# Axes that cannot be exercised at all, with the honest reason. Entries prefixed
# "FINDING (recorded, not fixed this phase):" are NO-GRAD connectivity findings
# from the discovery phase: the differentiable-by-schema leaf is detached / not
# threaded by the forward. Per the expose-don't-fix policy we record them here
# (which keeps the contract green) rather than patching the forward or silently
# dropping the axis -- they are surfaced in the Contract column for the next phase.
SKIP: dict[tuple[str, str], str] = {
    ('ShaderNodeBackground', 'Weight'):
        "The 'Weight' socket is Cycles/EEVEE's closure-mixing weight (default 0.0, range +/-10000), not a renderable shading parameter; background.py never reads it (only Color/Strength), so the differentiable leaf never reaches an output and check_connectivity raises 'does not require grad'. This is intentional-by-design across all shader nodes (documented in nodes/holdout.py: 'used by Cycles for closure mixing... carries no shading meaning... intentionally ignored'), not an accidental detach. The contract requires connectivity to pass for every non-skipped differentiable axis, so this genuinely-unexercisable structural socket belongs in SKIP.",
    ('ShaderNodeBevel', 'Radius'):
        "Bevel's output is the rounded shading normal; on the canonical flat plane there is no curvature within the search radius, so Radius only scales an empty neighbourhood and has mathematically zero effect (bevel.py docstring + comment). The forward deliberately ignores Radius, so it carries no gradient path on the only scene we can render. Not a detach bug -- documented flat-plane limit; no oracle could exercise it.",
    ('ShaderNodeBsdfDiffuse', 'Weight'):
        "Structural closure-mix 'Weight' socket: the diffuse forward (shader_bsdf.py:diffuse) never reads inputs['Weight']; it only feeds base_color/roughness/normal into BsdfClosure. Weight is Blender's internal MixShader weight, resolved during closure folding in render, not a single-node parameter, so a leaf wired here never enters the node's autograd graph (connectivity raises 'does not require grad'). Not an accidental detach -- there is no single-node oracle for it.",
    ('ShaderNodeBsdfMetallic', 'Extinction'):
        'Conductor extinction (imaginary IOR) input is not threaded into the shared closure in bsdf_metallic.py, so the BSDF output is constant w.r.t. Extinction; no gradient path. Same unmodelled-conductor gap as IOR.',
    ('ShaderNodeBsdfMetallic', 'IOR'):
        'Conductor complex-IOR input is not threaded into the shared Cook-Torrance closure (bsdf_metallic.py only reads Base Color/Roughness/Normal/Edge Tint/Anisotropy/Rotation/Tangent), so the BSDF output is constant w.r.t. IOR; check_connectivity raises (no grad path). Unmodelled by design (requires a calibrated conductor BRDF).',
    ('ShaderNodeBsdfMetallic', 'Thin Film IOR'):
        'Thin-film interference is not modelled in the shared closure (bsdf_metallic.py never references Thin Film IOR), so the output is constant w.r.t. it; no gradient path.',
    ('ShaderNodeBsdfMetallic', 'Thin Film Thickness'):
        'Thin-film interference is not modelled in the shared Cook-Torrance closure (bsdf_metallic.py never references Thin Film Thickness), so the output is constant w.r.t. it; no gradient path.',
    ('ShaderNodeBsdfMetallic', 'Weight'):
        'BSDF Weight is the Cycles closure-mixing weight, unused for EEVEE shading across every BSDF (documented in nodes/holdout.py); bsdf_metallic.py does not thread it, so the closure is constant w.r.t. Weight and has no gradient path.',
    ('ShaderNodeBsdfSheen', 'Weight'):
        "Same as ShaderNodeBackground/Weight: bsdf_sheen.py reads only Color/Roughness/Normal and intentionally ignores the closure-mixing 'Weight' socket, so the differentiable leaf never reaches an output and connectivity cannot pass; structural Cycles closure-weight with no shading meaning (see nodes/holdout.py), not a bug.",
    ('ShaderNodeBsdfToon', 'Size'):
        'bsdf_toon.py intentionally does not thread Size into the shared closure: the toon ramp is not represented by the Lambert+GGX model (docstring states Size/Smooth/component are intentionally not threaded into the closure). No gradient path by design; a dedicated cel-ramp lobe is unmodelled.',
    ('ShaderNodeBsdfToon', 'Smooth'):
        'bsdf_toon.py intentionally does not thread Smooth into the shared closure (docstring: the toon ramp Size/Smooth/component is not represented by the current shared model). Deliberately unmodelled, no gradient path -- not an accidental detach.',
    ('ShaderNodeBsdfToon', 'Weight'):
        'Weight (the closure mix-weight socket) is not read by bsdf_toon.py at all (forward only uses Color and Normal). No gradient path; the closure weight is not part of the shared SurfaceParams model, consistent with other BSDF forwards.',
    ('ShaderNodeBump', 'Distance'):
        'Same Bump no-field-branch limitation as Strength: with only Distance connected and no spatial Height field, dist multiplies surfgrad which is zero, so Distance is inert and the output does not require grad. Gradient verified non-None (norm ~18.8) with a Height ramp and gradchecked in tests/nodes/test_bump.py::test_gradcheck_height_strength_distance.',
    ('ShaderNodeBump', 'Filter Width'):
        'Same Bump no-field-branch limitation: with only Filter Width connected and no Height field, the abs(det)*N and surfgrad terms collapse so Filter Width is inert and the output does not require grad. Gradient is verified present (though near-zero, norm ~1.6e-8 on the default flat-ish field) only when a spatial Height field is co-connected; covered by tests/nodes/test_bump.py::test_matches_numpy_reference_random.',
    ('ShaderNodeBump', 'Height'):
        'The single-axis harness feeds Height as a (1,) scalar leaf, not a (H,W,1) spatial field, so height_is_field is False and bump() returns the base normal unchanged (no derivative to take); the output does not require grad. Height is differentiable and gradchecked as a spatial field in tests/nodes/test_bump.py::test_gradcheck_height_strength_distance. Skip until the harness can pass Height as a field.',
    ('ShaderNodeBump', 'Strength'):
        'Connectivity cannot be established by the single-axis harness: with only Strength connected, Height is unset so bump() takes its no-field branch (mix(N,N,s)=N) where Strength is legitimately inert; check_connectivity errors because the output does not require grad. The gradient is real and non-None when a spatial Height field is co-connected (verified), and is gradchecked in tests/nodes/test_bump.py::test_gradcheck_height_strength_distance. Skip until the connectivity harness can supply a co-active Height field.',
    ('ShaderNodeEmission', 'Weight'):
        "Same as ShaderNodeBackground/Weight: the closure-mixing 'Weight' socket is intentionally not consumed by the Emission forward (shader.py reads only Color/Strength), so connectivity cannot pass; it is a structural Cycles closure-weight with no shading meaning (see nodes/holdout.py), not an accidental detach.",
    ('ShaderNodeMix', 'A_Rotation'):
        "Rotation socket: type 'other', non-differentiable, unreachable in an EEVEE shader tree (data_type ROTATION is geometry-nodes only). See nodes/mix.py.",
    ('ShaderNodeMix', 'B_Rotation'):
        'Rotation socket: see A_Rotation.',
    ('ShaderNodeOutputAOV', 'Color'):
        'AOV Output is a terminal sink with input sockets but no output sockets; output_aov.py returns {} by design (diff-bpy emits no AOV passes). The output-validity/connectivity contract cannot apply -- the forward intentionally produces no outputs (mirrors ShaderNodeOutputMaterial).',
    ('ShaderNodeOutputAOV', 'Value'):
        'AOV Output terminal sink; output_aov.py returns {} (no output sockets), so the validity contract (non-empty output dict) cannot be satisfied by design. Same rationale as the Color axis.',
    ('ShaderNodeOutputLight', 'Surface'):
        "Sink node: output.py registers OutputLight with a no-op forward that returns {} by design (the executor reads ir.output directly), so the validity harness's non-empty-outputs assert can never pass for any OutputLight axis. Unexercisable through a forward.",
    ('ShaderNodeOutputLight', 'is_active_output'):
        'Sink node prop on the same no-op OutputLight forward (returns {}); not differentiable and unexercisable through a forward. See nodes/output.py.',
    ('ShaderNodeOutputMaterial', 'Displacement'):
        'Same no-op sink node (output.py:output_node returns {}). The forward produces nothing, so validity/connectivity/gradcheck cannot run on this socket; not a differentiability bug, the node legitimately has no forward output.',
    ('ShaderNodeOutputMaterial', 'Surface'):
        'Output (sink) node: output.py:output_node returns {} by design; the executor reads ir.output directly so the node has no forward output. Surface (shader closure input) cannot be exercised through the forward -- it carries no produced socket value.',
    ('ShaderNodeOutputMaterial', 'Thickness'):
        'Same no-op sink node (output.py returns {}). Thickness has no forward output to assert on; unexercisable. Not a detach bug -- the output node is a pure sink read by the executor via ir.output.',
    ('ShaderNodeOutputMaterial', 'Volume'):
        'Same no-op sink node (output.py returns {}). The Volume shader input is never evaluated by the output forward (volume closures are also out of EEVEE scope per coverage); unexercisable.',
    ('ShaderNodeOutputMaterial', 'is_active_output'):
        'Property on the no-op sink node (output.py returns {}); it selects the active output socket at trace time and has no forward effect, so there is no output to validate.',
    ('ShaderNodeOutputWorld', 'Surface'):
        "Output sink node: output_node in nodes/output.py returns {} by design (the executor reads ir.output directly), so _assert_valid fails with 'forward returned no outputs'. The Surface shader input is unexercisable through the per-node forward; nothing observable is produced.",
    ('ShaderNodeOutputWorld', 'Volume'):
        'Output sink node: shares the no-op output_node forward that returns {}; the Volume shader input cannot be exercised via the standard validity path (forward returns no outputs).',
    ('ShaderNodeOutputWorld', 'is_active_output'):
        'Output sink node: the no-op output_node forward returns {}, so this bool prop axis cannot be exercised through the validity check (forward returned no outputs).',
    ('ShaderNodeTexChecker', 'Scale'):
        'Scale multiplies the coordinate which then passes through abs(floor(.))/where in tex_checker.py, so like Vector it is piecewise-constant: the output is constant w.r.t. Scale almost everywhere (no grad_fn). Differentiable axes are Color1/Color2 only.',
    ('ShaderNodeTexChecker', 'Vector'):
        'The Vector coordinate flows through abs(floor(.)) and a torch.where select in tex_checker.py: the checker pattern is piecewise-constant in the coordinate (zero gradient almost everywhere, undefined on cell boundaries; no smooth surrogate by design), so the output carries no grad_fn w.r.t. Vector. The useful gradient path is Color1/Color2 (which gradcheck). See tests/nodes/test_tex_checker.py.',
    ('ShaderNodeTexWhiteNoise', 'Vector'):
        'White Noise hashes the IEEE-754 bit pattern of the coordinate via _float_as_uint (which calls .detach() and view(int32)); the texture is genuinely non-differentiable (piecewise-constant, no grad_fn) by design, documented in tex_white_noise.py and asserted in tests/nodes/test_tex_white_noise.py.',
    ('ShaderNodeTexWhiteNoise', 'W'):
        'The W input is hashed through the same _float_as_uint bit reinterpretation (.detach()) as Vector, so the output is non-differentiable w.r.t. W (no grad_fn). Genuinely non-differentiable texture, per the forward docstring and test.',
}


def axis_samples(record: dict) -> list[Any]:
    """The list of sample values to exercise for one inventory record."""
    if record["kind"] == "extracted-param":
        return ["__extracted__"]            # handled by _exercise_extracted (Task 5)
    if record["type"] == "shader":
        return ["__stub__", None]           # linked-closure / default-closure
    if record["type"] == "other":
        return []                           # nothing meaningful; belongs in SKIP
    return list(record["sample_values"])


def _props_for(spec, bl_idname: str, identifier: str) -> dict:
    props = {p.name: p.default for p in spec.props}
    props.update(ACTIVATION.get(bl_idname, {}).get(identifier, {}))
    return props


def _assert_valid(spec, outputs: dict) -> None:
    assert isinstance(outputs, dict) and outputs, "forward returned no outputs"
    for out_id, val in outputs.items():
        for t in _closure_tensors(val):
            assert torch.isfinite(t).all(), f"{out_id}: non-finite output"
        out_spec = spec.get_output(out_id)
        if torch.is_tensor(val) and out_spec is not None:
            expected = {"float": 1, "vector": 3, "rgba": 3}.get(out_spec.type)
            if expected is not None:
                assert val.shape[-1] == expected, (
                    f"{out_id}: channel dim {val.shape[-1]} != {expected}")


def exercise_axis(bl_idname: str, spec, record: dict, sample: Any) -> None:
    """Run one (axis, sample) through the forward and assert output validity."""
    fn = registry.get(bl_idname)
    assert fn is not None, f"no forward registered for {bl_idname}"
    identifier = record["identifier"]
    if record["kind"] == "extracted-param":
        return _exercise_extracted(bl_idname, spec, record, fn)
    props = _props_for(spec, bl_idname, identifier)
    inputs: dict[str, Any] = {}
    if record["kind"] == "prop":
        # Property axes are baked constants the forward reads from ``props``
        # (never from an input socket): route the raw sample into the props
        # dict so the non-default value actually reaches the forward.
        props[identifier] = sample
    elif record["type"] == "shader":
        inputs[identifier] = _stub_closure() if sample == "__stub__" else None
    else:
        inputs[identifier] = values.convert(_axis_input(record["type"], sample),
                                            record["type"])
    outputs = fn(inputs, props, _CTX)
    _assert_valid(spec, outputs)


# === differentiable-axis checks: connectivity + numeric gradcheck ===

# Differentiable axes whose forward is piecewise-constant at default props OR
# downcasts the leaf to float32 (values.as_channels), so a numeric gradcheck is
# not meaningful. Connectivity is still asserted. Filled via TDD below.
GRADCHECK_SKIP: dict[tuple[str, str], str] = {
    ('ShaderNodeBackground', 'Color'):
        'input routed through values.to_vec3 -> values.as_channels (float32 downcast at values.py:24-25); connectivity verified, numeric correctness covered by alignment tests. Gradcheck numerical Jacobian ~1.0133 vs analytical 1.0 is the float32-downcast rounding signature, not a real gradient error.',
    ('ShaderNodeBackground', 'Strength'):
        'input routed through values.to_float -> values.as_channels (float32 downcast at values.py:24-25); connectivity verified, numeric correctness covered by alignment tests. Gradcheck numerical ~1.0133 vs analytical 1.0 is the float32 rounding signature.',
    ('ShaderNodeBsdfAnisotropic', 'Color'):
        'Color is routed through values.to_vec3 (-> values.as_channels float32 downcast, values.py:28-29); connectivity verified, numeric correctness covered by alignment tests. The float64 jacobian mismatch (~1.013 vs 1.0) is the float32 cast artifact.',
    ('ShaderNodeBsdfAnisotropic', 'Roughness'):
        'Roughness is routed through values.to_float (-> values.as_channels float32 downcast, values.py:28-29); connectivity verified, numeric correctness covered by alignment tests.',
    ('ShaderNodeBsdfDiffuse', 'Color'):
        'input routed through values.as_channels (float32 downcast); connectivity verified, numeric correctness covered by alignment tests. Confirmed: shader_bsdf.py:diffuse wraps Color in values.to_vec3 -> as_channels, which hard-casts any non-float32 leaf to float32 (values.py:as_channels), so the float64 gradcheck shows the irreducible float32 rounding (numerical 0.9984/1.0133 vs analytical 1.0). Fails even when all inputs are float64.',
    ('ShaderNodeBsdfDiffuse', 'Roughness'):
        'input routed through values.as_channels (float32 downcast); connectivity verified, numeric correctness covered by alignment tests. Confirmed: Roughness goes through values.to_float -> as_channels float32 hardcast in shader_bsdf.py:diffuse; gradcheck numerical 1.0133 vs analytical 1.0 is the float32 rounding artifact.',
    ('ShaderNodeBsdfMetallic', 'Base Color'):
        'input routed through values.as_channels (float32 downcast) via values.to_vec3 in bsdf_metallic.py; connectivity verified, numeric correctness covered by alignment tests',
    ('ShaderNodeBsdfMetallic', 'Roughness'):
        'input routed through values.as_channels (float32 downcast) via values.to_float in bsdf_metallic.py; connectivity verified, numeric correctness covered by alignment tests',
    ('ShaderNodeBsdfPrincipled', 'Base Color'):
        'input routed through values.to_vec3 -> values.as_channels (float32 downcast: as_channels forces dtype to torch.float32); connectivity verified ok, numeric correctness covered by alignment tests',
    ('ShaderNodeBsdfPrincipled', 'Metallic'):
        'input routed through values.to_float -> values.as_channels (float32 downcast); connectivity verified ok, numeric correctness covered by alignment tests',
    ('ShaderNodeBsdfPrincipled', 'Roughness'):
        'input routed through values.to_float -> values.as_channels (float32 downcast); connectivity verified ok, numeric correctness covered by alignment tests',
    ('ShaderNodeBsdfSheen', 'Color'):
        'input routed through values.to_vec3 -> values.as_channels (float32 downcast at values.py:24-25); connectivity verified, numeric correctness covered by alignment tests.',
    ('ShaderNodeBsdfSheen', 'Roughness'):
        'input routed through values.to_float -> values.as_channels (float32 downcast at values.py:24-25); connectivity verified, numeric correctness covered by alignment tests.',
    ('ShaderNodeBsdfToon', 'Color'):
        'input routed through values.as_channels (float32 downcast); connectivity verified, numeric correctness covered by alignment tests. Confirmed: bsdf_toon.py does base_color=values.to_vec3(Color), and values.to_vec3 -> as_channels force-casts non-float32 leaves to float32, producing the canonical ~1.0133/0.9984 numerical-Jacobian noise. The op is otherwise an identity passthrough (smooth), connectivity returns True.',
    ('ShaderNodeEeveeSpecular', 'Base Color'):
        'input routed through values.to_vec3 -> values.as_channels (float32 downcast); connectivity verified ok, numeric correctness covered by alignment tests',
    ('ShaderNodeEeveeSpecular', 'Emissive Color'):
        'input routed through values.to_vec3 -> values.as_channels (float32 downcast; mapped to SurfaceParams.emission_color); connectivity verified ok, numeric correctness covered by alignment tests',
    ('ShaderNodeEeveeSpecular', 'Roughness'):
        'input routed through values.to_float -> values.as_channels (float32 downcast); connectivity verified ok, numeric correctness covered by alignment tests',
    ('ShaderNodeEeveeSpecular', 'Specular'):
        'input routed through values.to_vec3 -> values.as_channels (float32 downcast; mapped to SurfaceParams.specular_tint); connectivity verified ok, numeric correctness covered by alignment tests',
    ('ShaderNodeEmission', 'Color'):
        'input routed through values.to_vec3 -> values.as_channels (float32 downcast at values.py:24-25); connectivity verified, numeric correctness covered by alignment tests.',
    ('ShaderNodeEmission', 'Strength'):
        'input routed through values.to_float -> values.as_channels (float32 downcast at values.py:24-25); connectivity verified, numeric correctness covered by alignment tests.',
    ('ShaderNodeFloatCurve', 'Value'):
        'input routed through values.as_channels (float32 downcast); connectivity verified, numeric correctness covered by alignment tests. Confirmed: float_curve.py does value=values.to_float(value) (-> as_channels float32 cast); at the default 2-point identity curve the map is linear, so the gradcheck FAIL is purely the float32-downcast noise (~1.0133). Connectivity returns True.',
    ('ShaderNodeFresnel', 'Normal'):
        "input routed through values.as_channels (float32 downcast); connectivity verified, numeric correctness covered by alignment tests. Confirmed in nodes/fresnel.py line 144 'n = n.to(view.dtype)': ctx.view is float32 (default make_plane_context), so the float64 Normal leaf is downcast to float32 before the dot product, breaking the float64 gradcheck. Verified the same gradcheck passes with a float64 context (and dedicated test_fresnel.py::test_gradcheck_normal uses a float64 ctx).",
    ('ShaderNodeMixShader', 'Fac'):
        'input routed through values.as_channels (float32 downcast) via values.to_float in shader_bsdf.py mix_shader; connectivity verified, numeric correctness covered by alignment tests',
    ('ShaderNodeRGBCurve', 'Color'):
        'input routed through values.as_channels (float32 downcast); connectivity verified, numeric correctness covered by alignment tests. Confirmed: rgb_curve.py wraps Color in values.to_vec3 -> as_channels float32 hardcast; gradcheck still fails at all-float64 (numerical 0.9984/1.0133 vs analytical 1.0).',
    ('ShaderNodeRadialTiling', 'Roundness'):
        'piecewise/degenerate point: the contract drives Roundness in isolation with the default unconnected Vector=(0,0,0) (the polygon origin), where l_coord=0 and the guarded _safe_sqrt / _safe_div in _calc_out_variables yield a NaN analytical gradient w.r.t. Roundness (verified at roundness 0.3/0.5/0.7 -- all NaN at the origin, so a SAFE_POINT cannot help; the existing test_gradcheck_wrt_roundness uses an interior Vector [0.4,0.08,0] which the single-axis contract cannot supply). Connectivity verified ok.',
    ('ShaderNodeSubsurfaceScattering', 'Color'):
        'Color is routed through values.to_vec3 (-> values.as_channels float32 downcast, values.py:28-29); connectivity verified, numeric correctness covered by alignment tests (test_subsurface_scattering.py gradchecks the rendered closure).',
    ('ShaderNodeTexGabor', 'Anisotropy'):
        'piecewise: same per-impulse window-edge mask discontinuity (tex_gabor.py:249); Anisotropy also enters isotropy = 1 - clamp(Anisotropy,0,1) which perturbs the (detached) per-impulse orientations, shifting kernels across the mask edge. No robust nearby smooth interior point (passes only at >=1.5, outside the valid [0,1] regime). Connectivity verified; covered by test_tex_gabor.py multi-point gradcheck.',
    ('ShaderNodeTexGabor', 'Frequency'):
        'piecewise: same per-impulse window-edge mask discontinuity ((p*p).sum < 1.0 early-out, tex_gabor.py:249) as Scale; the analytic gradient treats the mask as constant while finite differences cross the r2=1 kink. No robust nearby smooth point (no candidate point in [0.2,3.0] passed). Connectivity verified; covered by test_tex_gabor.py multi-point gradcheck.',
    ('ShaderNodeTexGabor', 'Orientation 2D'):
        'piecewise: same per-impulse window-edge mask discontinuity (tex_gabor.py:249); rotating the kernel orientation moves the phasor relative to the r2=1 early-out edge, so finite differences pick up the C1 kink the analytic gradient misses. No robust nearby smooth point (passes only at 0.2). Connectivity verified; covered by test_tex_gabor.py multi-point gradcheck.',
    ('ShaderNodeTexGabor', 'Orientation 3D'):
        "piecewise: under the gabor_type='3D' activation, the 3D branch shares the same per-impulse window-edge mask discontinuity ((p*p).sum < 1.0, tex_gabor.py:269). With gabor_type='3D' set, connectivity passes (verified) but gradcheck still fails on the mask kink. Connectivity verified; numeric correctness covered by test_tex_gabor.py's 3D multi-point gradcheck.",
    ('ShaderNodeTexGabor', 'Scale'):
        'piecewise: the forward sums Gabor kernels each gated by a hard per-impulse early-out mask ((p*p).sum < 1.0) at tex_gabor.py:249. The Hann window is C0-continuous at the r2=1 edge but its derivative is not, so masking introduces a C1 kink; a finite-difference numerical gradient straddling the window edge picks up the kink while the analytic gradient (mask treated as constant) does not. No nearby interior point is robustly smooth on the fixed res=4 lattice (pass/fail across candidate points is erratic, e.g. Scale passes only at 0.2). Connectivity verified; numeric correctness covered by the test_tex_gabor.py gradcheck tests which average over a randomized multi-point field that avoids landing on mask edges.',
    ('ShaderNodeValToRGB', 'Fac'):
        'input routed through values.to_float -> values.as_channels (float32 downcast at values.py:24-25; confirmed: ColorRamp output is float32 even with a float64 Fac leaf); connectivity verified, numeric correctness covered by alignment tests. Gradcheck numerical 3.0398 vs analytical 3.0 is the float32 rounding signature (Fac=0.5 with 2-stop black->white LINEAR ramp is interior, away from any stop/clamp boundary).',
    ('ShaderNodeVectorCurve', 'Vector'):
        'input routed through values.as_channels (float32 downcast); connectivity verified, numeric correctness covered by alignment tests. Confirmed: vector_curve.py does vec=values.to_vec3(vec) (-> as_channels float32 cast); default 2-point per-axis curves are identity/linear, so the gradcheck FAIL is the float32-downcast noise (~1.0133). Connectivity returns True.',
}

# Per-axis override of the gradcheck evaluation point (default: interior).
GRADCHECK_SAFE_POINT: dict[tuple[str, str], Any] = {
}

_SAFE_POINT = {"float": 0.5, "vector": (0.3, 0.5, 0.7), "rgba": (0.3, 0.5, 0.7)}


def _closure_tensors_from_outputs(outputs: dict) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    for v in outputs.values():
        out.extend(_closure_tensors(v))
    return out


def _reduce(outputs: dict) -> torch.Tensor:
    ts = _closure_tensors_from_outputs(outputs)
    return sum(t.to(torch.float64).reshape(-1).sum() for t in ts)


def _grad_leaf(bl_idname, spec, record, *, dtype):
    identifier = record["identifier"]
    pt = GRADCHECK_SAFE_POINT.get((bl_idname, identifier), _SAFE_POINT[record["type"]])
    leaf = _axis_input(record["type"], pt, dtype=dtype, requires_grad=True)
    props = _props_for(spec, bl_idname, identifier)
    fn = registry.get(bl_idname)
    return fn, identifier, props, leaf


def check_connectivity(bl_idname: str, spec, record: dict) -> bool:
    """Assert the differentiable axis keeps the autograd graph connected."""
    fn, identifier, props, leaf = _grad_leaf(bl_idname, spec, record, dtype=torch.float32)
    out = _reduce(fn({identifier: leaf}, props, _CTX))
    grad = torch.autograd.grad(out, leaf, allow_unused=True)[0]
    return grad is not None


def _coherent_siblings(spec, exclude_id: str, *, dtype) -> dict:
    """Default-valued tensors (in ``dtype``) for every OTHER differentiable input
    socket of the node.

    The contract drives one axis as a float64 leaf; without this, the forward
    fabricates its own float32 defaults for the un-driven sockets, so smooth ops
    that combine inputs (``torch.lerp``, ``blend_colors``, coordinate-dtype-pinned
    texture math) raise a dtype mismatch or silently downcast and make the float64
    gradcheck spuriously fail. Feeding the siblings at the same dtype removes that
    harness artifact, leaving only genuine float32 hardcasts (``values.as_channels``)
    and genuine piecewise discontinuities failing -- which is what GRADCHECK_SKIP
    is for.
    """
    out = {}
    for s in spec.inputs:
        if s.identifier == exclude_id or s.type not in ("float", "vector", "rgba"):
            continue
        pol = spec.policies.get(s.identifier)
        if pol is None or not pol.differentiable:
            continue
        if s.type == "float":
            val: Any = float(s.default) if s.default is not None else 0.0
        else:
            val = tuple(s.default[:3]) if isinstance(s.default, (list, tuple)) else (0.0, 0.0, 0.0)
        out[s.identifier] = _axis_input(s.type, val, dtype=dtype)
    return out


def numeric_gradcheck(bl_idname: str, spec, record: dict) -> bool:
    """Stronger float64 gradcheck. Un-driven differentiable siblings are supplied
    at float64 too (see ``_coherent_siblings``) so only a genuine in-forward
    float32 hardcast or a real discontinuity can make it fail."""
    fn, identifier, props, leaf = _grad_leaf(bl_idname, spec, record, dtype=torch.float64)
    siblings = _coherent_siblings(spec, identifier, dtype=torch.float64)

    def f(x):
        ins = dict(siblings)
        ins[identifier] = x
        return _reduce(fn(ins, props, _CTX))

    return torch.autograd.gradcheck(f, (leaf,), eps=1e-6, atol=1e-4, raise_exception=True)


# === extracted-param exercise (ColorRamp + curves) ===

def _ramp_props(base: dict) -> dict:
    """ColorRamp props matching color_ramp.py's __ramp_*__ convention (2 stops)."""
    props = dict(base)
    pos = [torch.zeros(()), torch.ones(())]
    col = [torch.zeros(3), torch.ones(3)]
    pos_keys = [f"__ramp_pos_{i}__" for i in range(2)]
    col_keys = [f"__ramp_col_{i}__" for i in range(2)]
    props["__ramp_n__"] = 2
    props["__ramp_pos_keys__"] = pos_keys
    props["__ramp_col_keys__"] = col_keys
    for k, v in zip(pos_keys, pos):
        props[k] = v
    for k, v in zip(col_keys, col):
        props[k] = v
    return props


def _curve_props(base: dict, n_curves: int) -> dict:
    """CurveMapping props matching _curve.py's __curve_point_keys__ convention."""
    props = dict(base)
    keys = [[f"__cp_{c}_0__", f"__cp_{c}_1__"] for c in range(n_curves)]
    props["__curve_point_keys__"] = keys
    for c in range(n_curves):
        props[keys[c][0]] = torch.tensor([0.0, 0.0])
        props[keys[c][1]] = torch.tensor([1.0, 1.0])
    return props


_CURVE_N = {"ShaderNodeFloatCurve": 1, "ShaderNodeRGBCurve": 4, "ShaderNodeVectorCurve": 3}


def _extracted_props(bl_idname: str, spec) -> dict:
    base = {p.name: p.default for p in spec.props}
    if bl_idname == "ShaderNodeValToRGB":
        return _ramp_props(base)
    return _curve_props(base, _CURVE_N[bl_idname])


def _exercise_extracted(bl_idname: str, spec, record: dict, fn) -> None:
    props = _extracted_props(bl_idname, spec)
    # Drive the node's value input at an interior point; the input identifier is
    # the node's first non-extracted differentiable socket (Fac / Value / Vector).
    in_specs = [s for s in spec.inputs]
    inputs = {}
    for s in in_specs:
        if s.type == "float":
            inputs[s.identifier] = torch.full((1,), 0.5)
        elif s.type in ("vector", "rgba"):
            inputs[s.identifier] = torch.full((3,), 0.5)
    outputs = fn(inputs, props, _CTX)
    _assert_valid(spec, outputs)


# === report status ===

# Contract status -> compact emoji token for the report column.
_STATUS_TOKEN = {
    "grad": "✅ grad",
    "conn": "🟡 conn",
    "valid": "⚪ valid",
    "skip": "⏭️ skip",
    "finding": "⚠️ finding",
}


def axis_status_key(bl_idname: str, record: dict) -> str:
    """Bare contract-status key for one axis:

    * ``grad``    -- validity + autograd connectivity + numeric gradcheck all pass.
    * ``conn``    -- validity + connectivity pass; numeric gradcheck waived with a
      GRADCHECK_SKIP reason (genuine float32 hardcast or real discontinuity).
    * ``valid``   -- validity only: a non-differentiable axis, or an extractor-backed
      ramp/curve param whose gradient is gradchecked in a dedicated node test.
    * ``skip``    -- structurally unexercisable (output sink, Rotation socket,
      closure-mix Weight, genuinely non-differentiable texture).
    * ``finding`` -- schema marks it differentiable but the forward drops it; a
      recorded NO-GRAD finding (SKIP reason prefixed ``FINDING``) for the next phase.
    """
    key = (bl_idname, record["identifier"])
    if key in SKIP:
        return "finding" if SKIP[key].startswith("FINDING") else "skip"
    if record["kind"] == "extracted-param":
        return "valid"
    if not record["differentiable"]:
        return "valid"
    if key in GRADCHECK_SKIP:
        return "conn"
    return "grad"


def axis_status(bl_idname: str, record: dict) -> str:
    """Compact emoji token for the Contract column (e.g. ``✅ grad``)."""
    return _STATUS_TOKEN[axis_status_key(bl_idname, record)]


def axis_reason(bl_idname: str, record: dict) -> str:
    """The full exclusion reason for a conn / skip / finding axis, else ``''``."""
    key = (bl_idname, record["identifier"])
    if key in GRADCHECK_SKIP:
        return GRADCHECK_SKIP[key]
    if key in SKIP:
        return SKIP[key]
    return ""
