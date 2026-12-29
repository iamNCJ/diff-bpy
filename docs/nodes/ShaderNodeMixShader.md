# ShaderNodeMixShader

**Mix Shader** — blend two shader closures by `Fac`. Status: implemented
(full-shading).

## Inputs
`Fac`, two `Shader` inputs. Produces a `MixClosure`; `render` folds it as
`lerp(shade(a), shade(b), Fac)`.

## Differentiability
Differentiable w.r.t. `Fac` and the sub-closures' parameters.

## Visual comparison

bpy EEVEE vs our PyTorch forward (full-shading) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| fac=0.0 (red diffuse) | ![](images/ShaderNodeMixShader/fac_0_0_red_diffuse_bpy.png) | ![](images/ShaderNodeMixShader/fac_0_0_red_diffuse_torch.png) | ![](images/ShaderNodeMixShader/fac_0_0_red_diffuse_diff.png) | 0.0005 | 62.2 | 0.0027 |
| fac=0.5 (blend) | ![](images/ShaderNodeMixShader/fac_0_5_blend_bpy.png) | ![](images/ShaderNodeMixShader/fac_0_5_blend_torch.png) | ![](images/ShaderNodeMixShader/fac_0_5_blend_diff.png) | 0.0105 | 36.3 | 0.0259 |
| fac=1.0 (grey metallic) | ![](images/ShaderNodeMixShader/fac_1_0_grey_metallic_bpy.png) | ![](images/ShaderNodeMixShader/fac_1_0_grey_metallic_torch.png) | ![](images/ShaderNodeMixShader/fac_1_0_grey_metallic_diff.png) | 0.0117 | 32.7 | 0.0495 |
