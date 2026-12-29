# ShaderNodeAddShader

**Add Shader** — sum two shader closures. Status: implemented (full-shading).

## Inputs
Two `Shader` inputs. Produces an `AddClosure`; `render` folds it as
`shade(a) + shade(b)`.

## Differentiability
Differentiable w.r.t. the sub-closures' parameters.

## Visual comparison

bpy EEVEE vs our PyTorch forward (full-shading) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| red+green diffuse | ![](images/ShaderNodeAddShader/red_green_diffuse_bpy.png) | ![](images/ShaderNodeAddShader/red_green_diffuse_torch.png) | ![](images/ShaderNodeAddShader/red_green_diffuse_diff.png) | 0.0089 | 38.2 | 0.0553 |
| grey diffuse + blue glossy | ![](images/ShaderNodeAddShader/grey_diffuse_blue_glossy_bpy.png) | ![](images/ShaderNodeAddShader/grey_diffuse_blue_glossy_torch.png) | ![](images/ShaderNodeAddShader/grey_diffuse_blue_glossy_diff.png) | 0.0016 | 42.0 | 0.0640 |
| red diffuse + warm emission | ![](images/ShaderNodeAddShader/red_diffuse_warm_emission_bpy.png) | ![](images/ShaderNodeAddShader/red_diffuse_warm_emission_torch.png) | ![](images/ShaderNodeAddShader/red_diffuse_warm_emission_diff.png) | 0.0003 | 67.4 | 0.0012 |
