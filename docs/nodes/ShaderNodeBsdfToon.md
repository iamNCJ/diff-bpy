# ShaderNodeBsdfToon

**Status:** Implemented (closure mapping + render gradient). Full-shading
alignment with EEVEE is a **real assert** (~0.0017) at default `Size`/`Smooth`,
where the DIFFUSE lobe folds to Lambert. The cel ramp is unmodelled at
non-default `Size`/`Smooth`.

## Overview

The Toon BSDF produces a hard, cel-shaded (ramped) response. `Size` controls the
angular width of the lit region and `Smooth` controls the softness of the ramp
edge; the `component` property picks a diffuse or glossy toon lobe. The cel ramp
is not reproduced by diff-bpy's forward shader, so the node carries a
diffuse-like placeholder closure that is correct in color and normal but does not
model the toon ramp itself.

## Input -> Closure mapping

| Blender input / prop   | Closure field            | Notes                                   |
|------------------------|--------------------------|-----------------------------------------|
| `Color`                | `SurfaceParams.base_color` | `to_vec3`, default `(0.8, 0.8, 0.8)`  |
| `Normal`               | `SurfaceParams.normal`   | passed through unchanged                |
| `Size`                 | (unused)                 | toon ramp width — not modeled           |
| `Smooth`               | (unused)                 | toon ramp softness — not modeled        |
| `component` (prop)     | (unused)                 | `DIFFUSE` / `GLOSSY` — not modeled      |
| —                      | `SurfaceParams.metallic` | pinned `0.0`                            |
| —                      | `SurfaceParams.roughness`| pinned `1.0` (diffuse-like)             |

Output: `{"BSDF": BsdfClosure(kind="toon", surface=...)}` under output id `BSDF`.

## Alignment

The forward renderer (`render_full_shading`) derives its BRDFs from EEVEE's math
(point-light radiance `P/(4*pi^2*d^2)`, Lambert diffuse + ambient, etc.) and has
no cel/ramp step. The Toon BSDF's defining feature — a stepped response gated by
`Size`/`Smooth` — is therefore absent. At their default values on the flat-plane
scene (a single point light at a nearly uniform incidence angle), the DIFFUSE
lobe lands in the smooth part of the cel ramp and coincides with EEVEE's plain
Lambert diffuse, so the `@pytest.mark.bpy` alignment test is a real assert:
measured max abs diff ~0.0017, bounded at `5e-3`. The cel ramp itself is only
exercised at non-default `Size`/`Smooth`/`component`, where the placeholder
diverges (still unmodelled). The closure mapping (color/normal pass-through,
`kind="toon"`) is exact and fully differentiable.

## Visual comparison

bpy EEVEE vs our PyTorch forward (full-shading) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| red | ![](images/ShaderNodeBsdfToon/red_bpy.png) | ![](images/ShaderNodeBsdfToon/red_torch.png) | ![](images/ShaderNodeBsdfToon/red_diff.png) | 0.0005 | 62.2 | 0.0027 |
| green | ![](images/ShaderNodeBsdfToon/green_bpy.png) | ![](images/ShaderNodeBsdfToon/green_torch.png) | ![](images/ShaderNodeBsdfToon/green_diff.png) | 0.0005 | 63.8 | 0.0022 |
