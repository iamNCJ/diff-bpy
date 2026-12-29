# ShaderNodeRGB

**RGB** — a constant color. Status: implemented.

## Output
`Color` — the node's stored color (read from the output socket default into the
IR as `__color__`).

## Differentiability
Currently baked as a constant; promoting the output-socket color to an
optimizable parameter is a planned tracer extension.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| red | ![](images/ShaderNodeRGB/red_bpy.png) | ![](images/ShaderNodeRGB/red_torch.png) | ![](images/ShaderNodeRGB/red_diff.png) | 0.0001 | 78.8 | 0.0002 |
| green | ![](images/ShaderNodeRGB/green_bpy.png) | ![](images/ShaderNodeRGB/green_torch.png) | ![](images/ShaderNodeRGB/green_diff.png) | 0.0002 | 72.9 | 0.0004 |
| blue | ![](images/ShaderNodeRGB/blue_bpy.png) | ![](images/ShaderNodeRGB/blue_torch.png) | ![](images/ShaderNodeRGB/blue_diff.png) | 0.0001 | 78.6 | 0.0002 |
| grey | ![](images/ShaderNodeRGB/grey_bpy.png) | ![](images/ShaderNodeRGB/grey_torch.png) | ![](images/ShaderNodeRGB/grey_diff.png) | 0.0000 | 99.0 | 0.0000 |
| pastel | ![](images/ShaderNodeRGB/pastel_bpy.png) | ![](images/ShaderNodeRGB/pastel_torch.png) | ![](images/ShaderNodeRGB/pastel_diff.png) | 0.0002 | 71.5 | 0.0004 |
