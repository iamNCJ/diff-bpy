# ShaderNodeClamp

**Status:** implemented, both modes (`MINMAX`, `RANGE`).

Clamps a scalar `Value` into an interval defined by `Min` and `Max`.

## Forward formulas

Let `v = Value`, `mn = Min`, `mx = Max`. All are scalar fields `(..., 1)` and the
operation is elementwise (constants broadcast against spatial fields).

- **MINMAX** (default):

  ```
  out = min(max(v, mn), mx)
  ```

  Bounds are used literally. If `mn > mx` the inner `max` dominates and the result
  collapses to `mx` for every input -- this matches Blender's implementation,
  which does not reorder the bounds in this mode.

- **RANGE**:

  ```
  lo  = min(mn, mx)
  hi  = max(mn, mx)
  out = min(max(v, lo), hi)
  ```

  The bounds are sorted first, so the interval is always well-ordered regardless
  of which input is larger.

## Inputs / parameters

| Name  | Socket type | Default | Differentiable | Notes |
|-------|-------------|---------|----------------|-------|
| `Value` | float | 0.0 | yes | the quantity being clamped; soft range `[0, 1]` |
| `Min`   | float | 0.0 | yes | lower bound (MINMAX) / one endpoint (RANGE) |
| `Max`   | float | 1.0 | yes | upper bound (MINMAX) / one endpoint (RANGE) |

| Property | Type | Default | Options |
|----------|------|---------|---------|
| `clamp_type` | enum | `MINMAX` | `MINMAX`, `RANGE` |

Output: `Result` (float, `(..., 1)`).

## Differentiability

Implemented with plain `torch.minimum` / `torch.maximum` (`min(max(v, lo), hi)`),
no smooth surrogate. The clamp is piecewise-linear:

- gradient w.r.t. `Value` is `1` strictly inside the active interval and `0` on the
  saturated regions;
- gradients flow to `Min`/`Max` on the segments where the corresponding bound is
  the binding constraint;
- in `RANGE` mode the `min`/`max` sort of the bounds keeps the autograd graph
  intact, routing each bound's gradient to whichever role (`lo` or `hi`) it took.

The op is non-differentiable exactly at the kink points (`Value == Min`,
`Value == Max`, and `Min == Max`), which is the standard clamp behavior; gradcheck
is run strictly away from those points.

## Supported enum modes

- `MINMAX` -- literal bounds.
- `RANGE` -- sorted bounds.

## Known divergences from Blender

None known. The MINMAX inverted-bound collapse-to-`Max` behavior is intentional and
matches Blender 5.0 EEVEE. Both modes are validated against EEVEE in the
bpy-marked alignment tests (`atol 3e-3`, 2px border cropped).

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| minmax 0..1 | ![](images/ShaderNodeClamp/minmax_0_1_bpy.png) | ![](images/ShaderNodeClamp/minmax_0_1_torch.png) | ![](images/ShaderNodeClamp/minmax_0_1_diff.png) | 0.0002 | 71.5 | 0.0005 |
| minmax 0.25..0.75 | ![](images/ShaderNodeClamp/minmax_0_25_0_75_bpy.png) | ![](images/ShaderNodeClamp/minmax_0_25_0_75_torch.png) | ![](images/ShaderNodeClamp/minmax_0_25_0_75_diff.png) | 0.0001 | 74.1 | 0.0005 |
| minmax inverted 0.75..0.25 | ![](images/ShaderNodeClamp/minmax_inverted_0_75_0_25_bpy.png) | ![](images/ShaderNodeClamp/minmax_inverted_0_75_0_25_torch.png) | ![](images/ShaderNodeClamp/minmax_inverted_0_75_0_25_diff.png) | 0.0000 | 99.0 | 0.0000 |
| range inverted 0.75..0.25 | ![](images/ShaderNodeClamp/range_inverted_0_75_0_25_bpy.png) | ![](images/ShaderNodeClamp/range_inverted_0_75_0_25_torch.png) | ![](images/ShaderNodeClamp/range_inverted_0_75_0_25_diff.png) | 0.0001 | 74.1 | 0.0005 |
