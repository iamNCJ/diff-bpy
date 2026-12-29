# ShaderNodeEmission

**Emission** — emit `Color * Strength`. Status: implemented; this is also the
value-preview mechanism, so it is exactly EEVEE-aligned.

## Inputs
`Color`, `Strength`. Produces an `EmissionClosure`; value-preview / full-shading
both render it as unlit `Color * Strength` (radiance clamped >= 0, as in EEVEE).

## Differentiability
Differentiable w.r.t. `Color` and `Strength`.

## Visual comparison

bpy EEVEE vs our PyTorch forward (full-shading) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| gradient strength=1 | ![](images/ShaderNodeEmission/gradient_strength_1_bpy.png) | ![](images/ShaderNodeEmission/gradient_strength_1_torch.png) | ![](images/ShaderNodeEmission/gradient_strength_1_diff.png) | 0.0001 | 73.3 | 0.0005 |
| gradient strength=2 | ![](images/ShaderNodeEmission/gradient_strength_2_bpy.png) | ![](images/ShaderNodeEmission/gradient_strength_2_torch.png) | ![](images/ShaderNodeEmission/gradient_strength_2_diff.png) | 0.0001 | 76.3 | 0.0005 |
| warm strength=1 | ![](images/ShaderNodeEmission/warm_strength_1_bpy.png) | ![](images/ShaderNodeEmission/warm_strength_1_torch.png) | ![](images/ShaderNodeEmission/warm_strength_1_diff.png) | 0.0002 | 71.8 | 0.0004 |
| cool strength=3 | ![](images/ShaderNodeEmission/cool_strength_3_bpy.png) | ![](images/ShaderNodeEmission/cool_strength_3_torch.png) | ![](images/ShaderNodeEmission/cool_strength_3_diff.png) | 0.0000 | 85.0 | 0.0001 |
