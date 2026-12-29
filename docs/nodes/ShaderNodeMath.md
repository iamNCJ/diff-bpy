# ShaderNodeMath

**Math** — apply one of 41 scalar operations to up to three `Value` inputs.
Status: implemented (all 41 operations); value-preview EEVEE-aligned for the
continuous ops.

## Inputs / props
- `Value`, `Value_001`, `Value_002` (scalars); `operation` (enum, 41 ops),
  `use_clamp` (clamp output to [0, 1]).

## Forward
Plain torch per op: ADD `a+b`, MULTIPLY `a*b`, POWER, LOG, SQRT, SINE/COSINE,
ARCSINE/ARCCOSINE/ARCTANGENT/ARCTAN2, SINH/COSH/TANH, RADIANS/DEGREES,
MIN/MAX/SMOOTH_MIN/SMOOTH_MAX, COMPARE, ROUND/FLOOR/CEIL/TRUNC/FRACT,
MODULO/FLOORED_MODULO/WRAP/SNAP/PINGPONG, SIGN, ABSOLUTE, … No smooth surrogates;
piecewise-constant ops carry zero gradient but keep the autograd graph intact.

## Differentiability
Differentiable w.r.t. the unconnected `Value` inputs for the smooth operations.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| multiply x0.5 | ![](images/ShaderNodeMath/multiply_x0_5_bpy.png) | ![](images/ShaderNodeMath/multiply_x0_5_torch.png) | ![](images/ShaderNodeMath/multiply_x0_5_diff.png) | 0.0001 | 77.5 | 0.0002 |
| power ^2 | ![](images/ShaderNodeMath/power_2_bpy.png) | ![](images/ShaderNodeMath/power_2_torch.png) | ![](images/ShaderNodeMath/power_2_diff.png) | 0.0001 | 79.3 | 0.0003 |
| sine | ![](images/ShaderNodeMath/sine_bpy.png) | ![](images/ShaderNodeMath/sine_torch.png) | ![](images/ShaderNodeMath/sine_diff.png) | 0.0002 | 73.2 | 0.0005 |
| greater_than 0.5 | ![](images/ShaderNodeMath/greater_than_0_5_bpy.png) | ![](images/ShaderNodeMath/greater_than_0_5_torch.png) | ![](images/ShaderNodeMath/greater_than_0_5_diff.png) | 0.0000 | 99.0 | 0.0000 |
| pingpong scale 0.25 | ![](images/ShaderNodeMath/pingpong_scale_0_25_bpy.png) | ![](images/ShaderNodeMath/pingpong_scale_0_25_torch.png) | ![](images/ShaderNodeMath/pingpong_scale_0_25_diff.png) | 0.0000 | 86.4 | 0.0001 |
