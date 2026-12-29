# ShaderNodeRGBToBW

**Status:** Implemented (fully differentiable).

Module: `diff_bpy/nodes/rgb_to_bw.py`
Tests: `tests/nodes/test_rgb_to_bw.py`

## Summary

Converts an RGB color into a single grayscale (luminance) value using the
Rec.709 luma weights, matching Blender's "RGB to BW" converter node.

## Forward formula

```
Val = 0.2126 * R + 0.7152 * G + 0.0722 * B
```

The weights are the Rec.709 / sRGB-primaries luminance coefficients. They sum to
1.0, so a pure-white input (`1, 1, 1`) maps to `1.0` and pure black to `0.0`.
Blender derives the same value through its color-management luminance helper
(`IMB_colormanagement_get_luminance`) whose default coefficients are these
Rec.709 weights.

## Inputs

| Socket  | Identifier | Type | Channel convention | Differentiable | Notes |
| ------- | ---------- | ---- | ------------------ | -------------- | ----- |
| Color   | `Color`    | RGBA | `(..., 3)`         | Yes            | Alpha is ignored by Blender; the executor delivers the color in the 3-channel convention. Defaults to mid-grey `0.5` if the socket is absent. |

## Outputs

| Socket | Identifier | Type  | Channel convention |
| ------ | ---------- | ----- | ------------------ |
| Val    | `Val`      | VALUE | `(..., 1)`         |

## Parameters

None. The node has no enum or boolean properties.

## Supported enum modes

Not applicable (no enum properties).

## Differentiability

The forward is a fixed linear combination of the input channels, implemented
with plain `torch` ops (`mul` + `sum`). It is differentiable everywhere with a
constant Jacobian: `dVal/dR = 0.2126`, `dVal/dG = 0.7152`, `dVal/dB = 0.0722`.
No surrogates, clamping, or graph breaks are used.

## Known divergences from Blender

- Operates on the linear RGB values supplied by the executor. As with other
  diff-bpy color nodes, any sRGB/linear handling lives in the executor's socket
  conversion, not in this node.
- Alpha is dropped (consistent with Blender, which ignores the alpha channel).
- No clamping is applied; inputs outside `[0, 1]` produce a correspondingly
  out-of-range luminance (Blender behaves the same for HDR colors).

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| generated gradient | ![](images/ShaderNodeRGBToBW/generated_gradient_bpy.png) | ![](images/ShaderNodeRGBToBW/generated_gradient_torch.png) | ![](images/ShaderNodeRGBToBW/generated_gradient_diff.png) | 0.0002 | 73.2 | 0.0005 |
| pure red | ![](images/ShaderNodeRGBToBW/pure_red_bpy.png) | ![](images/ShaderNodeRGBToBW/pure_red_torch.png) | ![](images/ShaderNodeRGBToBW/pure_red_diff.png) | 0.0001 | 82.4 | 0.0001 |
| pure green | ![](images/ShaderNodeRGBToBW/pure_green_bpy.png) | ![](images/ShaderNodeRGBToBW/pure_green_torch.png) | ![](images/ShaderNodeRGBToBW/pure_green_diff.png) | 0.0004 | 69.0 | 0.0004 |
| pure blue | ![](images/ShaderNodeRGBToBW/pure_blue_bpy.png) | ![](images/ShaderNodeRGBToBW/pure_blue_torch.png) | ![](images/ShaderNodeRGBToBW/pure_blue_diff.png) | 0.0001 | 85.0 | 0.0001 |
