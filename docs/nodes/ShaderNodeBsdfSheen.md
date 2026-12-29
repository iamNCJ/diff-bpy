# ShaderNodeBsdfSheen

Status: implemented (closure mapping). Full-shading alignment: passes (~0.003 max abs on the gallery cases; a dedicated sheen lobe is unmodelled).

The Sheen BSDF is the soft retro-reflective microfiber lobe used for cloth /
fabric (velvet-like brightening at grazing angles). It is mapped to the shared
`BsdfClosure` as a dielectric surface.

## Input -> closure mapping

| Blender socket | Closure field | Notes |
|----------------|---------------|-------|
| Color     | `SurfaceParams.base_color` | default (0.8, 0.8, 0.8) |
| Roughness | `SurfaceParams.roughness`  | default 0.5 |
| Normal    | `SurfaceParams.normal`     | optional (default `None`) |
| (none)    | `SurfaceParams.metallic`   | forced to 0 (dielectric) |

## Property

| Blender prop | Effect on closure |
|--------------|-------------------|
| `distribution` (e.g. `ASHIKHMIN`, `MICROFIBER`) | none — selects Blender's sheen model but the closure mapping is unchanged |

## Closure

`BsdfClosure(kind="sheen", params=SurfaceParams(base_color, metallic=0, roughness, normal))`

## Alignment

The full-shading renderer is derived from EEVEE's math (point-light radiance
`P/(4*pi^2*d^2)`, per-closure BRDFs, an optimizable world-ambient term). The
`sheen` closure folds through the Lambert diffuse + ambient path: `Color` becomes
the diffuse albedo and `Roughness`/`Normal` are carried but not yet used for a
grazing-angle response.

The dedicated sheen lobe — a retro-reflective microfiber term that brightens at
grazing angles — is not modelled, but on the canonical flat-plane scene the view
is near-normal, so the unmodelled grazing contribution is small. The bpy
alignment test passes at ~0.003 max abs error across the gallery cases. The
pure-torch closure-mapping and gradient-through-render tests pass.

## Visual comparison

bpy EEVEE vs our PyTorch forward (full-shading) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| white | ![](images/ShaderNodeBsdfSheen/white_bpy.png) | ![](images/ShaderNodeBsdfSheen/white_torch.png) | ![](images/ShaderNodeBsdfSheen/white_diff.png) | 0.0013 | 56.9 | 0.0029 |
| red | ![](images/ShaderNodeBsdfSheen/red_bpy.png) | ![](images/ShaderNodeBsdfSheen/red_torch.png) | ![](images/ShaderNodeBsdfSheen/red_diff.png) | 0.0006 | 61.6 | 0.0027 |
