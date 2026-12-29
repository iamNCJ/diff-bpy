# ShaderNodeBlackbody

## Status

Implemented and differentiable. The forward reproduces Blender's blackbody node
(`svm_math_blackbody_color_rec709` / EEVEE's
`gpu_shader_material_blackbody.glsl`) in pure torch. There are no node
parameters and no smooth surrogates. The output was calibrated against dense
ground-truth EEVEE renders (Blender 5.0.1) of the Blackbody node, and the
forward matches that ground truth to a measured **max absolute error of ~6e-4**
over 100 K - 20000 K (and to <= ~4e-4 in a per-temperature render comparison).

## Forward

Input `Temperature` (Kelvin, scalar field `(..., 1)`) maps to output `Color`
(linear Rec.709, color field `(..., 3)`).

1. The temperature is clamped to `[800 K, 12000 K]`. Outside this range EEVEE
   returns a flat saturated color (deep red below 800 K, cool white-blue above
   12000 K); clamping `T` reproduces those flat tails.
2. For the clamped temperature, each Rec.709 primary is evaluated as a per-bucket
   rational fit and clamped to be non-negative:

   ```
   channel = max(0, a + b / T + c * T)
   ```

   where `(a, b, c)` are selected per channel from a temperature-bucketed
   coefficient table (18 buckets with ascending lower bounds from 800 K to
   8500 K). The chosen bucket is the highest one whose lower bound `T` meets,
   implemented as a vectorized `torch.where` ladder so the whole node is one
   fused per-pixel expression.

This is Blender's functional form; the coefficients were re-fitted by
least-squares to the EEVEE ground truth using that form, which is why the match
is essentially exact.

The result is **not** upper-clamped: for warm temperatures the red channel far
exceeds `1.0` (a warm radiator emits a super-bright red), exactly as EEVEE
returns it (e.g. ~5.41 below 800 K). The `max(0, .)` floor reproduces the hard
zeros of the green channel below ~950 K and the blue channel below ~1900 K.

## Inputs / parameters and differentiability

| Name          | Type          | Differentiable | Notes                                   |
| ------------- | ------------- | -------------- | --------------------------------------- |
| `Temperature` | float `(.,1)` | yes            | Kelvin. Smooth on the interior of `[800, 12000]`. |

Output:

| Name    | Type          | Notes                                          |
| ------- | ------------- | ---------------------------------------------- |
| `Color` | color `(.,3)` | Linear Rec.709, non-negative, not upper-clamped. |

No properties / enums. Nothing is read from node properties, so there is **no**
"constant baked in a property" limitation here — the only input (`Temperature`)
is a real socket and is fully traceable/optimizable.

Gradient notes:

* On the interior of `[800, 12000]` the analytic derivative is
  `d(channel)/dT = -b / T^2 + c` (per bucket), which torch autograd reproduces
  exactly; `test_gradcheck_interior` confirms this with float64 gradcheck.
* In the saturated tails (`T <= 800` or `T >= 12000`) the temperature clamp makes
  the output constant, so the gradient is `0` there (`test_gradient_zero_in_clamped_tail`).
* The `max(0, .)` floor gives zero gradient on inactive channels (green below
  ~950 K, blue below ~1900 K), matching the clamped behaviour.
* Because `T` is clamped to `>= 800` before the `1/T` term, `T <= 0` is safe (no
  NaNs / divide-by-zero).

## Divergences

* **Fit vs. ground-truth Planckian locus.** Blender itself does not evaluate the
  CIE blackbody integral on the GPU; it uses a fitted approximation. We reproduce
  Blender's *rendered output*, so our color matches the EEVEE node, not the
  physically exact CIE color. This is intentional (faithful to EEVEE).
* **Bucket-boundary kinks.** The fit is only C0 across the internal bucket
  boundaries (small slope discontinuities). This is inherent to the piecewise
  form and is not smoothed.
* **Saturated tails.** Below 800 K / above 12000 K the color is flat (the clamp),
  matching EEVEE; the gradient there is zero.
* **Alignment / sampling.** A *constant-temperature* render matches EEVEE to
  <= ~4e-4, and the tight alignment test (`test_blackbody_alignment`, temperature
  swept `6000 -> 12000 K`) passes at `atol <= 5e-3` (measured max diff ~3.4e-3).
  A *spatially swept warm* render (`1500 -> 6000 K`, `test_blackbody_alignment_warm_sweep`)
  is marked `xfail`: there the red channel is large (~2-3) and its slope vs. T is
  steep, so a sub-pixel mismatch between EEVEE's rasterization of the `Generated.x`
  coordinate and our exact pixel-center grid is amplified into a ~3e-2 absolute
  diff at the cold edge. This is a sampling/scene artifact, not a node-correctness
  issue — the node forward itself is correct (per the constant-T match). The
  gallery's warm/full-sweep rows show the same amplified diff at 192 px.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| warm 1500K | ![](images/ShaderNodeBlackbody/warm_1500k_bpy.png) | ![](images/ShaderNodeBlackbody/warm_1500k_torch.png) | ![](images/ShaderNodeBlackbody/warm_1500k_diff.png) | 0.0041 | 43.0 | 0.0123 |
| incandescent 3200K | ![](images/ShaderNodeBlackbody/incandescent_3200k_bpy.png) | ![](images/ShaderNodeBlackbody/incandescent_3200k_torch.png) | ![](images/ShaderNodeBlackbody/incandescent_3200k_diff.png) | 0.0025 | 49.4 | 0.0056 |
| daylight 6500K | ![](images/ShaderNodeBlackbody/daylight_6500k_bpy.png) | ![](images/ShaderNodeBlackbody/daylight_6500k_torch.png) | ![](images/ShaderNodeBlackbody/daylight_6500k_diff.png) | 0.0000 | 135.3 | 0.0000 |
| cool 10000K | ![](images/ShaderNodeBlackbody/cool_10000k_bpy.png) | ![](images/ShaderNodeBlackbody/cool_10000k_torch.png) | ![](images/ShaderNodeBlackbody/cool_10000k_diff.png) | 0.0004 | 65.3 | 0.0008 |
| ramp 1000-12000K | ![](images/ShaderNodeBlackbody/ramp_1000_12000k_bpy.png) | ![](images/ShaderNodeBlackbody/ramp_1000_12000k_torch.png) | ![](images/ShaderNodeBlackbody/ramp_1000_12000k_diff.png) | 0.0001 | 78.2 | 0.0005 |
