# ShaderNodeMix

The new unified **Mix** node (Blender 3.4+), which supersedes the legacy
`ShaderNodeMixRGB` for color data and adds float / vector mixing.

## Status

Implemented for `data_type` in `{FLOAT, VECTOR, RGBA}`.
`ROTATION` raises `NotImplementedError`.

The RGBA path reuses the exact same blend functions as `ShaderNodeMixRGB`
(`diff_bpy/nodes/color.py::_BLEND`), so it currently supports the same subset of
`blend_type` values as MixRGB; the remaining Blender blend modes raise
`NotImplementedError` (see below).

Module: `diff_bpy/nodes/mix.py` · Tests: `tests/nodes/test_mix.py`

## Forward formulas

Let `fac` be the factor (clamped to `[0, 1]` first when `clamp_factor` is set,
which is the Blender default). `lerp(x, y, t) = x + t * (y - x)`.

* **FLOAT** (`Result_Float`):
  `out = lerp(A_Float, B_Float, fac)`, with a scalar `fac = Factor_Float`.

* **VECTOR** (`Result_Vector`), per component:
  `out = lerp(A_Vector, B_Vector, fac)`.
  * `factor_mode == 'UNIFORM'` (default): `fac = Factor_Float`, a single scalar
    broadcast across all three components.
  * `factor_mode == 'NON_UNIFORM'`: `fac = Factor_Vector`, one factor per
    component.

* **RGBA** (`Result_Color`):
  `out = lerp(A_Color, blend(A_Color, B_Color, blend_type), fac)`,
  with a scalar `fac = Factor_Float`. This matches MixRGB exactly: the result
  interpolates from `A` toward the blended color. RGBA always uses the scalar
  factor (there is no per-channel factor for color in Blender).

If `clamp_result` is set, the output is clamped to `[0, 1]` after the mix.

Only the output socket for the active `data_type` is returned.

## Inputs and parameters

| Socket / prop  | Type    | Differentiable | Notes |
|----------------|---------|----------------|-------|
| `Factor_Float` | float   | yes            | Used by FLOAT, RGBA, and VECTOR/UNIFORM. Default 1.0. |
| `Factor_Vector`| vector  | yes            | Used by VECTOR/NON_UNIFORM only. |
| `A_Float`, `B_Float`   | float  | yes    | FLOAT inputs. |
| `A_Vector`, `B_Vector` | vector | yes    | VECTOR inputs. |
| `A_Color`, `B_Color`   | rgba   | yes    | RGBA inputs (alpha dropped to RGB by the value model). |
| `A_Rotation`, `B_Rotation` | (rotation) | n/a | Not supported. |
| `data_type`    | enum    | baked          | `FLOAT` / `VECTOR` / `RGBA` / `ROTATION`. |
| `factor_mode`  | enum    | baked          | `UNIFORM` / `NON_UNIFORM` (VECTOR only). |
| `blend_type`   | enum    | baked          | RGBA only; see supported modes. |
| `clamp_factor` | bool    | baked          | Default **True**. Clamps factor to `[0, 1]` before mixing. |
| `clamp_result` | bool    | baked          | Default **False**. Clamps output to `[0, 1]` after mixing. |

### Differentiability

All math is plain torch, so gradients flow through `A`, `B`, and the factor on
the differentiable path. The clamps (`clamp_factor`, `clamp_result`) are
piecewise-constant: zero gradient outside `[0, 1]`, identity inside, autograd
graph intact. Color blend modes inherit the differentiability of the MixRGB
`_BLEND` functions (e.g. `DIVIDE` uses a safe-divide with zero gradient where the
denominator is zero; `DARKEN` / `LIGHTEN` use min / max with subgradients).

## Supported enum modes

`data_type`: `FLOAT`, `VECTOR`, `RGBA`. `ROTATION` -> `NotImplementedError`.

`factor_mode`: `UNIFORM`, `NON_UNIFORM`.

`blend_type` (RGBA), reusing the MixRGB mapping:
`MIX`, `ADD`, `MULTIPLY`, `SUBTRACT`, `SCREEN`, `DIFFERENCE`, `DARKEN`,
`LIGHTEN`, `DIVIDE`.

Not yet implemented (raise `NotImplementedError`):
`BURN`, `DODGE`, `OVERLAY`, `SOFT_LIGHT`, `LINEAR_LIGHT`, `EXCLUSION`, `HUE`,
`SATURATION`, `COLOR`, `VALUE`. These are inherited gaps from `ShaderNodeMixRGB`
and will be filled by extending the shared `_BLEND` mapping.

## Known divergences from Blender

The first two items are genuine forward-side limitations of this node. The last
two are *infrastructure* limitations encountered while validating it (not
forward bugs); they are documented because they shape the alignment test.

* **Blend-mode coverage.** Only the MixRGB subset of `blend_type` is supported
  (see above). The advanced photometric modes are not yet ported.

* **RGBA factor clamping.** In Blender the RGBA mix has historically clamped the
  factor to `[0, 1]` regardless of the `clamp_factor` toggle (the toggle gates
  only the *result*). This implementation instead honors `clamp_factor` for the
  factor and `clamp_result` for the output uniformly across all data types. With
  the default `clamp_factor = True` the behavior is identical; the two differ
  only if a user disables `clamp_factor` and drives the RGBA factor outside
  `[0, 1]`.

* **Tracer cannot bake the disabled ROTATION sockets.** A freshly created
  `ShaderNodeMix` always carries disabled `A_Rotation` / `B_Rotation` sockets
  whose `default_value` is an `Euler`. The canonical tracer
  (`diff_bpy/trace/from_node_tree.py`, `_trace_node` / `_socket_default`)
  iterates *every* socket and, since the schema types these as `other` with a
  present `default_value`, calls `float(Euler(...))`, raising
  `ValueError: could not convert string to float: Euler(...)`. So tracing *any*
  `ShaderNodeMix` currently fails. The sockets cannot be removed from the live
  node either (`node.inputs.remove(...)` raises
  `RuntimeError: Unable to remove socket from built-in node`). The fix belongs in
  the tracer (skip `not socket.enabled` sockets and/or unknown `other` types),
  not in this node. As a local workaround the alignment test passes a `specs`
  override to both `trace_material` and `execute` in which the `ShaderNodeMix`
  spec has its two `other`-typed rotation input sockets dropped, so the tracer
  treats them as unknown and skips them; with that override the standard
  `trace_material -> execute -> render` path runs and matches EEVEE.

* **Generated-coordinate V-axis flip.** `make_plane_context` builds the
  `Generated` grid with V increasing upward and a zero blue/Z channel, whereas
  EEVEE's `Generated` output on the canonical plane has V increasing downward and
  a non-zero blue/Z channel. Feeding `Generated` straight into a node therefore
  disagrees with EEVEE *independently of any node*: a bare
  `TexCoord.Generated -> Emission` material already shows `max |diff| ~= 0.84`,
  and a row flip alone does not fully recover it (the blue channel also differs).
  This is a shared context / `TexCoord` convention issue, not a Mix bug. To keep
  the Mix alignment test meaningful *and* direct, it varies the input via the
  `X` (column / U) channel of `Generated` only, which is unaffected by the flip.

## Alignment

Verified against Blender 5.0 EEVEE (Standard view transform) on the canonical
plane (32x32), via the real `trace_material -> execute -> render_value_preview`
path, 2px border cropped, interior `max |diff|`.

Numbers below are from the exact path the bpy-marked test runs: the real
`trace_material` (with the rotation-socket `specs` override above, so unlinked
differentiable inputs become bounded `Parameter`s) and `execute`, with the
spatial input driven by `Generated.X` (V-flip-safe), direct comparison:

| Config | max diff |
|--------|----------|
| RGBA `MIX` (fac = 0.5) | 2.0e-04 |
| RGBA `MULTIPLY` (fac = 1) | 3.9e-04 |
| RGBA `ADD` (fac = 0.6) | 8.6e-04 |
| FLOAT lerp (fac = 0.5) | 0.0 |
| VECTOR uniform (fac = 0.5) | 4.9e-04 |
| VECTOR non-uniform | 8.8e-04 |

All are well under the `3e-3` tolerance. The residuals (order `1e-4`) come from
the bounded `Parameter` round-trip applied by the tracer to the unlinked `B`
inputs (a sigmoid-space encode/decode on a `[-10000, 10000]` or `[0, 1]` range),
not from the Mix math: feeding raw constants instead (no tracer) the same cases
match EEVEE at `~2e-7`, and a fully constant-input Mix (`A` also constant) is
bit-exact (`0.0`). The Mix forward is therefore numerically exact against EEVEE;
the only material disagreement observed during validation was the shared
`Generated` coordinate convention (the V-flip above), which the test sidesteps.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| rgba mix | ![](images/ShaderNodeMix/rgba_mix_bpy.png) | ![](images/ShaderNodeMix/rgba_mix_torch.png) | ![](images/ShaderNodeMix/rgba_mix_diff.png) | 0.0002 | 71.4 | 0.0005 |
| rgba multiply | ![](images/ShaderNodeMix/rgba_multiply_bpy.png) | ![](images/ShaderNodeMix/rgba_multiply_torch.png) | ![](images/ShaderNodeMix/rgba_multiply_diff.png) | 0.0001 | 74.9 | 0.0005 |
| rgba screen | ![](images/ShaderNodeMix/rgba_screen_bpy.png) | ![](images/ShaderNodeMix/rgba_screen_torch.png) | ![](images/ShaderNodeMix/rgba_screen_diff.png) | 0.0002 | 72.8 | 0.0005 |
| rgba overlay | ![](images/ShaderNodeMix/rgba_overlay_bpy.png) | ![](images/ShaderNodeMix/rgba_overlay_torch.png) | ![](images/ShaderNodeMix/rgba_overlay_diff.png) | 0.0002 | 71.4 | 0.0005 |
| rgba difference | ![](images/ShaderNodeMix/rgba_difference_bpy.png) | ![](images/ShaderNodeMix/rgba_difference_torch.png) | ![](images/ShaderNodeMix/rgba_difference_diff.png) | 0.0001 | 75.8 | 0.0005 |
| rgba dodge | ![](images/ShaderNodeMix/rgba_dodge_bpy.png) | ![](images/ShaderNodeMix/rgba_dodge_torch.png) | ![](images/ShaderNodeMix/rgba_dodge_diff.png) | 0.0001 | 77.4 | 0.0005 |
| rgba burn | ![](images/ShaderNodeMix/rgba_burn_bpy.png) | ![](images/ShaderNodeMix/rgba_burn_torch.png) | ![](images/ShaderNodeMix/rgba_burn_diff.png) | 0.0001 | 76.7 | 0.0005 |
| rgba hue | ![](images/ShaderNodeMix/rgba_hue_bpy.png) | ![](images/ShaderNodeMix/rgba_hue_torch.png) | ![](images/ShaderNodeMix/rgba_hue_diff.png) | 0.0002 | 72.7 | 0.0005 |
| rgba value | ![](images/ShaderNodeMix/rgba_value_bpy.png) | ![](images/ShaderNodeMix/rgba_value_torch.png) | ![](images/ShaderNodeMix/rgba_value_diff.png) | 0.0002 | 71.9 | 0.0005 |
| float | ![](images/ShaderNodeMix/float_bpy.png) | ![](images/ShaderNodeMix/float_torch.png) | ![](images/ShaderNodeMix/float_diff.png) | 0.0003 | 69.1 | 0.0005 |
| vector | ![](images/ShaderNodeMix/vector_bpy.png) | ![](images/ShaderNodeMix/vector_torch.png) | ![](images/ShaderNodeMix/vector_diff.png) | 0.0001 | 74.5 | 0.0005 |
