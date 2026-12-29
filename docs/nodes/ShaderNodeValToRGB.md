# ShaderNodeValToRGB

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| linear | ![](images/ShaderNodeValToRGB/linear_bpy.png) | ![](images/ShaderNodeValToRGB/linear_torch.png) | ![](images/ShaderNodeValToRGB/linear_diff.png) | 0.0001 | 80.6 | 0.0003 |
| ease | ![](images/ShaderNodeValToRGB/ease_bpy.png) | ![](images/ShaderNodeValToRGB/ease_torch.png) | ![](images/ShaderNodeValToRGB/ease_diff.png) | 0.0001 | 79.7 | 0.0004 |
| b_spline | ![](images/ShaderNodeValToRGB/b_spline_bpy.png) | ![](images/ShaderNodeValToRGB/b_spline_torch.png) | ![](images/ShaderNodeValToRGB/b_spline_diff.png) | 0.0001 | 80.3 | 0.0004 |
| cardinal | ![](images/ShaderNodeValToRGB/cardinal_bpy.png) | ![](images/ShaderNodeValToRGB/cardinal_torch.png) | ![](images/ShaderNodeValToRGB/cardinal_diff.png) | 0.0001 | 81.4 | 0.0003 |
| constant | ![](images/ShaderNodeValToRGB/constant_bpy.png) | ![](images/ShaderNodeValToRGB/constant_torch.png) | ![](images/ShaderNodeValToRGB/constant_diff.png) | 0.0000 | 86.9 | 0.0001 |
