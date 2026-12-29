# ShaderNodeCombineXYZ

**Status:** complete

## Forward

Combines three scalar components into a 3-component vector by concatenating on
the last dimension:

```
Vector = cat([X, Y, Z], dim=-1)
```

Three scalars `(..., 1)` yield a vector `(..., 3)`. The components are first
broadcast to a common shape so a constant scalar can be mixed with a
spatially-varying one.

## Inputs

| Socket | Type | Differentiable | Notes |
|--------|------|----------------|-------|
| `X` | VALUE | yes | Channel 0. Defaults to `0.0` when unlinked. |
| `Y` | VALUE | yes | Channel 1. Defaults to `0.0` when unlinked. |
| `Z` | VALUE | yes | Channel 2. Defaults to `0.0` when unlinked. |

## Outputs

| Socket | Type | Notes |
|--------|------|-------|
| `Vector` | VECTOR | Concatenated vector `(..., 3)`. |

## Parameters

None.

## Supported enum modes

None (the node has no enum properties).

## Differentiability

Broadcasting (`expand`) and concatenation preserve the autograd graph, so the
node is fully differentiable with respect to each input component.

## Known divergences

None. The operation is exact with respect to Blender.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| X=gradient | ![](images/ShaderNodeCombineXYZ/x_gradient_bpy.png) | ![](images/ShaderNodeCombineXYZ/x_gradient_torch.png) | ![](images/ShaderNodeCombineXYZ/x_gradient_diff.png) | 0.0001 | 76.0 | 0.0005 |
| Y=gradient | ![](images/ShaderNodeCombineXYZ/y_gradient_bpy.png) | ![](images/ShaderNodeCombineXYZ/y_gradient_torch.png) | ![](images/ShaderNodeCombineXYZ/y_gradient_diff.png) | 0.0001 | 76.0 | 0.0005 |
| Z=gradient | ![](images/ShaderNodeCombineXYZ/z_gradient_bpy.png) | ![](images/ShaderNodeCombineXYZ/z_gradient_torch.png) | ![](images/ShaderNodeCombineXYZ/z_gradient_diff.png) | 0.0000 | 88.0 | 0.0000 |
| XYZ=gradient | ![](images/ShaderNodeCombineXYZ/xyz_gradient_bpy.png) | ![](images/ShaderNodeCombineXYZ/xyz_gradient_torch.png) | ![](images/ShaderNodeCombineXYZ/xyz_gradient_diff.png) | 0.0001 | 73.3 | 0.0005 |
