# ShaderNodeVectorMath

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| add | ![](images/ShaderNodeVectorMath/add_bpy.png) | ![](images/ShaderNodeVectorMath/add_torch.png) | ![](images/ShaderNodeVectorMath/add_diff.png) | 0.0001 | 77.0 | 0.0004 |
| multiply | ![](images/ShaderNodeVectorMath/multiply_bpy.png) | ![](images/ShaderNodeVectorMath/multiply_torch.png) | ![](images/ShaderNodeVectorMath/multiply_diff.png) | 0.0001 | 78.9 | 0.0005 |
| cross_product | ![](images/ShaderNodeVectorMath/cross_product_bpy.png) | ![](images/ShaderNodeVectorMath/cross_product_torch.png) | ![](images/ShaderNodeVectorMath/cross_product_diff.png) | 0.0001 | 79.6 | 0.0005 |
| normalize | ![](images/ShaderNodeVectorMath/normalize_bpy.png) | ![](images/ShaderNodeVectorMath/normalize_torch.png) | ![](images/ShaderNodeVectorMath/normalize_diff.png) | 0.0002 | 72.8 | 0.0005 |
| distance | ![](images/ShaderNodeVectorMath/distance_bpy.png) | ![](images/ShaderNodeVectorMath/distance_torch.png) | ![](images/ShaderNodeVectorMath/distance_diff.png) | 0.0002 | 72.9 | 0.0005 |
