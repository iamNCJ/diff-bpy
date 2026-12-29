# ShaderNodeTexCoord

**Texture Coordinate** — per-pixel coordinate sources for the canonical plane.
Status: implemented.

## Outputs
`Generated` (bbox-normalized [0,1], z=0.5), `Normal` (+Z), `UV`, `Object`
(local), plus placeholder `Camera`/`Window`/`Reflection`. Read from the
`ShadingContext`.

## Differentiability
Constant per pixel (no optimizable params); feeds downstream nodes.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Generated | ![](images/ShaderNodeTexCoord/generated_bpy.png) | ![](images/ShaderNodeTexCoord/generated_torch.png) | ![](images/ShaderNodeTexCoord/generated_diff.png) | 0.0001 | 73.3 | 0.0005 |
| UV | ![](images/ShaderNodeTexCoord/uv_bpy.png) | ![](images/ShaderNodeTexCoord/uv_torch.png) | ![](images/ShaderNodeTexCoord/uv_diff.png) | 0.0001 | 73.3 | 0.0005 |
| Normal | ![](images/ShaderNodeTexCoord/normal_bpy.png) | ![](images/ShaderNodeTexCoord/normal_torch.png) | ![](images/ShaderNodeTexCoord/normal_diff.png) | 0.0000 | 99.0 | 0.0000 |
| Object | ![](images/ShaderNodeTexCoord/object_bpy.png) | ![](images/ShaderNodeTexCoord/object_torch.png) | ![](images/ShaderNodeTexCoord/object_diff.png) | 0.0001 | 76.3 | 0.0005 |
| Window | ![](images/ShaderNodeTexCoord/window_bpy.png) | ![](images/ShaderNodeTexCoord/window_torch.png) | ![](images/ShaderNodeTexCoord/window_diff.png) | 0.0001 | 73.5 | 0.0005 |
