# ShaderNodeMixRGB

**Mix (legacy Color)** — blend two colors by a factor with a blend mode.
Status: implemented; value-preview EEVEE-aligned.

## Inputs / props
- `Fac` (scalar), `Color1`, `Color2` (colors); `blend_type` (enum), `use_clamp`.

## Forward
`out = lerp(Color1, blend(Color1, Color2), Fac)`, with blend modes MIX, ADD,
MULTIPLY, SUBTRACT, SCREEN, DIFFERENCE, DARKEN, LIGHTEN, DIVIDE (others raise
`NotImplementedError`). Optional clamp to [0, 1].

## Differentiability
Differentiable w.r.t. `Fac`, `Color1`, `Color2`.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| mix | ![](images/ShaderNodeMixRGB/mix_bpy.png) | ![](images/ShaderNodeMixRGB/mix_torch.png) | ![](images/ShaderNodeMixRGB/mix_diff.png) | 0.0002 | 71.4 | 0.0005 |
| multiply | ![](images/ShaderNodeMixRGB/multiply_bpy.png) | ![](images/ShaderNodeMixRGB/multiply_torch.png) | ![](images/ShaderNodeMixRGB/multiply_diff.png) | 0.0001 | 74.9 | 0.0005 |
| screen | ![](images/ShaderNodeMixRGB/screen_bpy.png) | ![](images/ShaderNodeMixRGB/screen_torch.png) | ![](images/ShaderNodeMixRGB/screen_diff.png) | 0.0002 | 72.8 | 0.0005 |
| overlay | ![](images/ShaderNodeMixRGB/overlay_bpy.png) | ![](images/ShaderNodeMixRGB/overlay_torch.png) | ![](images/ShaderNodeMixRGB/overlay_diff.png) | 0.0002 | 71.4 | 0.0005 |
| soft_light | ![](images/ShaderNodeMixRGB/soft_light_bpy.png) | ![](images/ShaderNodeMixRGB/soft_light_torch.png) | ![](images/ShaderNodeMixRGB/soft_light_diff.png) | 0.0002 | 70.6 | 0.0005 |
| difference | ![](images/ShaderNodeMixRGB/difference_bpy.png) | ![](images/ShaderNodeMixRGB/difference_torch.png) | ![](images/ShaderNodeMixRGB/difference_diff.png) | 0.0001 | 75.8 | 0.0005 |
| burn | ![](images/ShaderNodeMixRGB/burn_bpy.png) | ![](images/ShaderNodeMixRGB/burn_torch.png) | ![](images/ShaderNodeMixRGB/burn_diff.png) | 0.0001 | 76.7 | 0.0005 |
| dodge | ![](images/ShaderNodeMixRGB/dodge_bpy.png) | ![](images/ShaderNodeMixRGB/dodge_torch.png) | ![](images/ShaderNodeMixRGB/dodge_diff.png) | 0.0001 | 77.4 | 0.0005 |
| exclusion | ![](images/ShaderNodeMixRGB/exclusion_bpy.png) | ![](images/ShaderNodeMixRGB/exclusion_torch.png) | ![](images/ShaderNodeMixRGB/exclusion_diff.png) | 0.0002 | 73.2 | 0.0005 |
| hue | ![](images/ShaderNodeMixRGB/hue_bpy.png) | ![](images/ShaderNodeMixRGB/hue_torch.png) | ![](images/ShaderNodeMixRGB/hue_diff.png) | 0.0002 | 72.7 | 0.0005 |
| saturation | ![](images/ShaderNodeMixRGB/saturation_bpy.png) | ![](images/ShaderNodeMixRGB/saturation_torch.png) | ![](images/ShaderNodeMixRGB/saturation_diff.png) | 0.0002 | 73.1 | 0.0005 |
| color | ![](images/ShaderNodeMixRGB/color_bpy.png) | ![](images/ShaderNodeMixRGB/color_torch.png) | ![](images/ShaderNodeMixRGB/color_diff.png) | 0.0002 | 73.5 | 0.0005 |
| value | ![](images/ShaderNodeMixRGB/value_bpy.png) | ![](images/ShaderNodeMixRGB/value_torch.png) | ![](images/ShaderNodeMixRGB/value_diff.png) | 0.0002 | 71.9 | 0.0005 |
