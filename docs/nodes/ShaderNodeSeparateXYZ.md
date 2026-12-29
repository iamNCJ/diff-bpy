# ShaderNodeSeparateXYZ

**Status:** complete

## Forward

Splits a 3-component vector into its individual scalar components by slicing
each channel:

```
X = Vector[..., 0:1]
Y = Vector[..., 1:2]
Z = Vector[..., 2:3]
```

Each output keeps the trailing channel dimension, so a vector `(..., 3)` yields
three scalars `(..., 1)`.

## Inputs

| Socket | Type | Differentiable | Notes |
|--------|------|----------------|-------|
| `Vector` | VECTOR | yes | Source vector `(..., 3)`. Defaults to the zero vector when unlinked. |

## Outputs

| Socket | Type | Notes |
|--------|------|-------|
| `X` | VALUE | Channel 0. |
| `Y` | VALUE | Channel 1. |
| `Z` | VALUE | Channel 2. |

## Parameters

None.

## Supported enum modes

None (the node has no enum properties).

## Differentiability

Channel slicing is a plain torch view that preserves the autograd graph, so the
node is fully differentiable with respect to the input vector.

## Known divergences

None. The operation is exact with respect to Blender.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| X | ![](images/ShaderNodeSeparateXYZ/x_bpy.png) | ![](images/ShaderNodeSeparateXYZ/x_torch.png) | ![](images/ShaderNodeSeparateXYZ/x_diff.png) | 0.0002 | 71.5 | 0.0005 |
| Y | ![](images/ShaderNodeSeparateXYZ/y_bpy.png) | ![](images/ShaderNodeSeparateXYZ/y_torch.png) | ![](images/ShaderNodeSeparateXYZ/y_diff.png) | 0.0002 | 71.5 | 0.0005 |
| Z | ![](images/ShaderNodeSeparateXYZ/z_bpy.png) | ![](images/ShaderNodeSeparateXYZ/z_torch.png) | ![](images/ShaderNodeSeparateXYZ/z_diff.png) | 0.0000 | 99.0 | 0.0000 |
