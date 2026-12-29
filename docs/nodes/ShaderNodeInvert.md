# ShaderNodeInvert

**Status:** Implemented (full, differentiable).

Module: `diff_bpy/nodes/invert.py`
Tests: `tests/nodes/test_invert.py`

## Forward formula

Invert a color and blend the result back toward the original by a factor
(Blender's `node_invert` / `invert`):

```
inv = 1 - Color
out = lerp(Color, inv, Fac) = Color + Fac * ((1 - Color) - Color)
```

Equivalently `out = (1 - Fac) * Color + Fac * (1 - Color)`. `Fac` is a scalar
field applied uniformly to every color channel (the `(..., 1)` scalar broadcasts
over the `(..., 3)` color). With `Fac = 1` (the default) the color is fully
inverted; with `Fac = 0` the node is the identity.

## Inputs / parameters

| Socket  | Type  | Channels   | Differentiable | Notes |
|---------|-------|------------|----------------|-------|
| `Fac`   | float | `(..., 1)` | yes            | Default `1.0` (full invert when unconnected). Broadcasts over the color channels. Not clamped (Blender does not clamp it). |
| `Color` | rgba  | `(..., 3)` | yes            | Default `(0,0,0,1)` -> `(0,0,0)`; alpha dropped by the value model. Not clamped. |

Output: `Color` (rgba), `(..., 3)`.

No node properties (enums/bools).

## Differentiability

Plain torch ops (`torch.lerp`), no smooth surrogates. `out = lerp(Color, 1 -
Color, Fac)` is bilinear in `(Color, Fac)` and therefore smooth everywhere:

- w.r.t. `Color`: gradient is `(1 - 2 * Fac)` (per channel) -- constant in
  `Color`, no kinks or boundaries.
- w.r.t. `Fac`: gradient is `(1 - 2 * Color)` (summed over channels in a scalar
  loss) -- constant in `Fac`.

The autograd graph stays intact on the differentiable path (no
detach/item/numpy). `gradcheck` passes for both inputs.

## Supported enum modes

None (this node has no enum/mode properties).

## Known divergences from Blender

- The input `Color` is treated as a 3-channel RGB value; alpha is not part of
  this node's output (consistent with the project's value model, where rgba
  sockets carry `(..., 3)`). Blender's Invert node likewise inverts only the RGB
  channels and passes alpha through.
- No clamping is performed (matching Blender): for `Color` outside `[0, 1]` the
  result `1 - Color` may also fall outside `[0, 1]`, and `Fac` outside `[0, 1]`
  extrapolates the blend.
- The alignment test crops a 2px border to ignore antialiased edge pixels of the
  canonical plane (a render artifact, not a node-correctness issue); interior
  tolerance is `atol = 3e-3` vs EEVEE.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| fac=0.0 | ![](images/ShaderNodeInvert/fac_0_0_bpy.png) | ![](images/ShaderNodeInvert/fac_0_0_torch.png) | ![](images/ShaderNodeInvert/fac_0_0_diff.png) | 0.0001 | 73.3 | 0.0005 |
| fac=0.25 | ![](images/ShaderNodeInvert/fac_0_25_bpy.png) | ![](images/ShaderNodeInvert/fac_0_25_torch.png) | ![](images/ShaderNodeInvert/fac_0_25_diff.png) | 0.0001 | 77.4 | 0.0003 |
| fac=0.5 | ![](images/ShaderNodeInvert/fac_0_5_bpy.png) | ![](images/ShaderNodeInvert/fac_0_5_torch.png) | ![](images/ShaderNodeInvert/fac_0_5_diff.png) | 0.0000 | 99.0 | 0.0000 |
| fac=1.0 | ![](images/ShaderNodeInvert/fac_1_0_bpy.png) | ![](images/ShaderNodeInvert/fac_1_0_torch.png) | ![](images/ShaderNodeInvert/fac_1_0_diff.png) | 0.0001 | 77.7 | 0.0003 |
