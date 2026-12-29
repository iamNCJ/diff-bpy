# ShaderNodeVectorCurve

**Vector Curves** — Applies the per-component X/Y/Z curves to the input `Vector`, blended by `Fac`.

Status: implemented. The curve is a **differentiable piecewise-linear interpolation** through the control points, so the control-point coordinates are optimizable parameters (extracted by `diff_bpy.trace.extractors`, written back via the `curve_pt` target kind). It is exact for the default identity and any linear segment; for genuinely curved auto-handle segments it approximates Blender's auto-handle bezier (documented divergence). Note: EEVEE's RGB/Vector Curve node is not a pure passthrough even at the identity curve (it applies internal value handling), so the value-preview alignment shows a ~0.09 baseline gap vs EEVEE that the clean mathematical curve eval does not replicate; the forward and its gradients are nonetheless correct (unit-tested).

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| identity | ![](images/ShaderNodeVectorCurve/identity_bpy.png) | ![](images/ShaderNodeVectorCurve/identity_torch.png) | ![](images/ShaderNodeVectorCurve/identity_diff.png) | 0.0000 | 81.7 | 0.0002 |
| invert X | ![](images/ShaderNodeVectorCurve/invert_x_bpy.png) | ![](images/ShaderNodeVectorCurve/invert_x_torch.png) | ![](images/ShaderNodeVectorCurve/invert_x_diff.png) | 0.0000 | 81.7 | 0.0002 |
| contrast all | ![](images/ShaderNodeVectorCurve/contrast_all_bpy.png) | ![](images/ShaderNodeVectorCurve/contrast_all_torch.png) | ![](images/ShaderNodeVectorCurve/contrast_all_diff.png) | 0.0001 | 80.2 | 0.0004 |
| horizontal extend | ![](images/ShaderNodeVectorCurve/horizontal_extend_bpy.png) | ![](images/ShaderNodeVectorCurve/horizontal_extend_torch.png) | ![](images/ShaderNodeVectorCurve/horizontal_extend_diff.png) | 0.0001 | 79.3 | 0.0003 |
