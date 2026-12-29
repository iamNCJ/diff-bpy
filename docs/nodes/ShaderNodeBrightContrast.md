# ShaderNodeBrightContrast

**Status:** Implemented (full, differentiable).

Module: `diff_bpy/nodes/bright_contrast.py`
Tests: `tests/nodes/test_bright_contrast.py`

## Forward formula

A per-channel affine remap of the input color, clamped at zero (Blender's
`node_brightness`):

```
a   = 1 + Contrast
b   = Bright - Contrast * 0.5
out = max(a * Color + b, 0)
```

`Bright` and `Contrast` are scalar fields applied uniformly to every color
channel. With `Bright = 0` and `Contrast = 0` the node is the identity
(`a = 1`, `b = 0`).

## Inputs / parameters

| Socket    | Type          | Channels   | Differentiable | Notes |
|-----------|---------------|------------|----------------|-------|
| `Color`   | rgba          | `(..., 3)` | yes            | Default `(1,1,1,1)` -> `(1,1,1)`; alpha dropped by the value model. |
| `Bright`  | float         | `(..., 1)` | yes            | Default `0`. Broadcasts over the color channels. |
| `Contrast`| float         | `(..., 1)` | yes            | Default `0`. Broadcasts over the color channels. |

Output: `Color` (rgba), `(..., 3)`.

No node properties (enums/bools).

## Differentiability

Plain torch ops, no smooth surrogates. The affine part (`a * Color + b`) is
fully differentiable in all three inputs. The trailing `clamp(min=0)` is the
only piecewise op: gradient is `1` where the affine result is `> 0` and `0`
where it is clamped, with a subgradient at exactly `0`. The autograd graph
stays intact on the differentiable path (no detach/item/numpy). `gradcheck`
passes when inputs keep the affine result strictly positive (the clamp kink is
avoided, as is standard for testing clamped ops).

## Supported enum modes

None (this node has no enum/mode properties).

## Known divergences from Blender

- None known. The formula matches the Cycles/EEVEE `node_brightness`
  implementation exactly, including the `-Contrast*0.5` bias term and the
  clamp-to-zero on the output.
- The input `Color` is treated as a 3-channel RGB value; alpha is not part of
  this node's output (consistent with the project's value model, where rgba
  sockets carry `(..., 3)`).
- The alignment test crops a 2px border to ignore antialiased edge pixels of
  the canonical plane (a render artifact, not a node-correctness issue);
  interior tolerance is `atol = 3e-3` vs EEVEE.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| bright=0, contrast=0 | ![](images/ShaderNodeBrightContrast/bright_0_contrast_0_bpy.png) | ![](images/ShaderNodeBrightContrast/bright_0_contrast_0_torch.png) | ![](images/ShaderNodeBrightContrast/bright_0_contrast_0_diff.png) | 0.0001 | 73.3 | 0.0005 |
| bright=0.3, contrast=0 | ![](images/ShaderNodeBrightContrast/bright_0_3_contrast_0_bpy.png) | ![](images/ShaderNodeBrightContrast/bright_0_3_contrast_0_torch.png) | ![](images/ShaderNodeBrightContrast/bright_0_3_contrast_0_diff.png) | 0.0001 | 74.7 | 0.0004 |
| bright=0, contrast=0.6 | ![](images/ShaderNodeBrightContrast/bright_0_contrast_0_6_bpy.png) | ![](images/ShaderNodeBrightContrast/bright_0_contrast_0_6_torch.png) | ![](images/ShaderNodeBrightContrast/bright_0_contrast_0_6_diff.png) | 0.0001 | 76.8 | 0.0005 |
| bright=-0.2, contrast=0.4 | ![](images/ShaderNodeBrightContrast/bright_0_2_contrast_0_4_1_bpy.png) | ![](images/ShaderNodeBrightContrast/bright_0_2_contrast_0_4_1_torch.png) | ![](images/ShaderNodeBrightContrast/bright_0_2_contrast_0_4_1_diff.png) | 0.0002 | 74.2 | 0.0005 |
| bright=0.2, contrast=-0.4 | ![](images/ShaderNodeBrightContrast/bright_0_2_contrast_0_4_2_bpy.png) | ![](images/ShaderNodeBrightContrast/bright_0_2_contrast_0_4_2_torch.png) | ![](images/ShaderNodeBrightContrast/bright_0_2_contrast_0_4_2_diff.png) | 0.0003 | 70.5 | 0.0005 |
