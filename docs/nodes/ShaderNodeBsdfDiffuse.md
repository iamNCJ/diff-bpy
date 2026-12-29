# ShaderNodeBsdfDiffuse

**Diffuse BSDF** — Lambert diffuse surface. Status: implemented (full-shading);
reproduced near-exactly against EEVEE (mean abs error ~7e-4).

## Inputs
`Color`, `Roughness`, `Normal`. Produces a `BsdfClosure('diffuse', ...)`.

## Alignment
The shading model is **derived from EEVEE's math**, not a calibrated lobe: the
point light contributes radiance `P/(4*pi^2*d^2)` and the diffuse closure is pure
Lambert plus a uniform world-ambient term — `albedo * (irradiance * N·L / pi) +
albedo * ambient`. There is **no Fresnel** on the diffuse closure (EEVEE's diffuse
BSDF is plain `albedo/pi`). The world-ambient radiance is an optimizable light
parameter. Because no fitting is involved, the canonical-plane render matches the
EEVEE oracle near-exactly (mean abs ~7e-4, max abs ~0.004).

## Differentiability
Differentiable w.r.t. `Color`.

## Visual comparison

bpy EEVEE vs our PyTorch forward (full-shading) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| red | ![](images/ShaderNodeBsdfDiffuse/red_bpy.png) | ![](images/ShaderNodeBsdfDiffuse/red_torch.png) | ![](images/ShaderNodeBsdfDiffuse/red_diff.png) | 0.0005 | 62.2 | 0.0027 |
| green | ![](images/ShaderNodeBsdfDiffuse/green_bpy.png) | ![](images/ShaderNodeBsdfDiffuse/green_torch.png) | ![](images/ShaderNodeBsdfDiffuse/green_diff.png) | 0.0005 | 63.8 | 0.0022 |
| grey | ![](images/ShaderNodeBsdfDiffuse/grey_bpy.png) | ![](images/ShaderNodeBsdfDiffuse/grey_torch.png) | ![](images/ShaderNodeBsdfDiffuse/grey_diff.png) | 0.0010 | 59.6 | 0.0026 |
