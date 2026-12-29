# ShaderNodeHueSaturation

**Status:** Implemented (full, differentiable).

Module: `diff_bpy/nodes/hue_saturation.py`
Tests: `tests/nodes/test_hue_saturation.py`

The legacy Hue Saturation Value node. It converts the input color to HSV,
shifts the hue, scales the saturation and value, converts back to RGB, clamps
negative channels, and blends the result toward the original color by `Fac`.

## Forward formula

Matching Blender's `node_hue_sat` /
`gpu_shader_material_hue_sat_val.glsl`:

```
hsv     = rgb_to_hsv(Color)
hsv.h   = fract(hsv.h + (Hue - 0.5))
hsv.s   = clamp(hsv.s * Saturation, 0, 1)
hsv.v   = hsv.v * Value
result  = max(hsv_to_rgb(hsv), 0)
out     = lerp(Color, result, Fac)
```

`Hue = 0.5`, `Saturation = 1`, `Value = 1`, `Fac = 1` is the identity (for
in-gamut colors). The scalar controls `(..., 1)` broadcast over the color
`(..., 3)`.

Note on the hue term: Blender's GLSL writes `fract(hsv.h + Hue + 0.5)`. Because
`fract` has period 1, `Hue + 0.5` and `Hue - 0.5` are interchangeable inside
`fract`; this module uses `fract(hsv.h + (Hue - 0.5))`, which is identical and
makes the `Hue = 0.5` identity explicit.

`fract` here means `x - floor(x)` (always in `[0, 1)`), **not** `torch.frac`
(which is `x - trunc(x)` and is negative for negative inputs). This matters
because `Hue - 0.5` can be negative.

### HSV helpers

`rgb_to_hsv` and `hsv_to_rgb` are implemented in the module with branch-free
torch ops (sectors selected via `torch.where`):

- `rgb_to_hsv`: standard max/min/delta decomposition. `value = max(r,g,b)`;
  `saturation = delta / max` (0 when `max == 0`); hue from the dominant
  channel's per-channel offsets, wrapped into `[0, 1)`. Achromatic pixels
  (`delta == 0`) are forced to `hue = saturation = 0`.
- `hsv_to_rgb`: the usual six-sector reconstruction from `(p, q, t, v)`;
  `saturation == 0` returns gray `(v, v, v)`.

## Inputs / parameters

| Socket       | Type  | Channels   | Differentiable | Notes |
|--------------|-------|------------|----------------|-------|
| `Hue`        | float | `(..., 1)` | yes            | Default `0.5` (identity). A full turn is `1.0`; the hue offset is `Hue - 0.5`. |
| `Saturation` | float | `(..., 1)` | yes            | Default `1`. Multiplies HSV saturation, then clamped to `[0, 1]`. |
| `Value`      | float | `(..., 1)` | yes            | Default `1`. Multiplies HSV value (brightness). |
| `Fac`        | float | `(..., 1)` | yes            | Default `1`. Linear blend `lerp(Color, result, Fac)`; `0` returns the input unchanged. |
| `Color`      | rgba  | `(..., 3)` | yes            | Default `(0.8, 0.8, 0.8, 1)` -> `(0.8, 0.8, 0.8)`; alpha dropped by the value model. |

Output: `Color` (rgba), `(..., 3)`.

No node properties (enums/bools/ints).

## Differentiability

Plain torch ops, no smooth surrogates. The forward is differentiable in all
five inputs across the interior of each HSV sector. The autograd graph stays
intact on the differentiable path (no detach/item/numpy); divisions inside
`rgb_to_hsv` use surrogate denominators (`delta`/`max` replaced by `1` where
they are zero) so gradients on the masked achromatic branch are finite.

Non-smooth points (piecewise-constant or kinked, with the graph still intact):

- The `floor`-based HSV sector index in `hsv_to_rgb` (kinks at hue sector
  boundaries `h = k/6`).
- `max`/`min` in `rgb_to_hsv` (kinks where two channels are equal).
- The `clamp(Saturation, 0, 1)` saturation clamp and the final
  `max(result, 0)` clamp.
- `fract` (kinks where `hsv.h + (Hue - 0.5)` crosses an integer).

`gradcheck` (float64, CPU) passes on the full forward for an interior region
with distinct color channels and controls kept away from these boundaries.

## Supported enum modes

None (this node has no enum/mode properties).

## Known divergences from Blender

- **Color space:** the `Color` socket value is used directly as a linear RGB
  value (this is what the executor feeds, and what EEVEE does for this node's
  socket). No sRGB decode/encode is applied. Verified against EEVEE: the
  identity case reproduces the input exactly.
- **HSV sector / channel-tie selection:** at exact hue sector boundaries
  (`h = k/6`) or where two RGB channels are exactly equal, `torch.where`
  resolves the tie deterministically (e.g. `r >= cmax` is taken before
  `g >= cmax`). The returned color matches Blender (the branches agree at the
  boundary); only the sub-gradient picks one side. This is a measure-zero set.
- **Out-of-gamut / HDR inputs:** for `Color` channels `> 1` the HSV `value`
  exceeds 1 and the round trip still holds; behavior matches Blender's
  unclamped HSV math, with only the final `max(., 0)` clamp applied (Blender
  does not clamp the upper end here either).
- The alignment test crops a 2px border to ignore antialiased edge pixels of
  the canonical plane (a render artifact, not a node-correctness issue);
  interior tolerance is `atol = 3e-3` vs EEVEE.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| identity | ![](images/ShaderNodeHueSaturation/identity_bpy.png) | ![](images/ShaderNodeHueSaturation/identity_torch.png) | ![](images/ShaderNodeHueSaturation/identity_diff.png) | 0.0002 | 73.1 | 0.0005 |
| hue=0.75 | ![](images/ShaderNodeHueSaturation/hue_0_75_bpy.png) | ![](images/ShaderNodeHueSaturation/hue_0_75_torch.png) | ![](images/ShaderNodeHueSaturation/hue_0_75_diff.png) | 0.0002 | 72.8 | 0.0005 |
| saturation=0.3 | ![](images/ShaderNodeHueSaturation/saturation_0_3_bpy.png) | ![](images/ShaderNodeHueSaturation/saturation_0_3_torch.png) | ![](images/ShaderNodeHueSaturation/saturation_0_3_diff.png) | 0.0002 | 71.4 | 0.0005 |
| value=0.6 | ![](images/ShaderNodeHueSaturation/value_0_6_bpy.png) | ![](images/ShaderNodeHueSaturation/value_0_6_torch.png) | ![](images/ShaderNodeHueSaturation/value_0_6_diff.png) | 0.0001 | 75.5 | 0.0005 |
| fac=0.5 hue=0.8 | ![](images/ShaderNodeHueSaturation/fac_0_5_hue_0_8_bpy.png) | ![](images/ShaderNodeHueSaturation/fac_0_5_hue_0_8_torch.png) | ![](images/ShaderNodeHueSaturation/fac_0_5_hue_0_8_diff.png) | 0.0002 | 73.3 | 0.0005 |
