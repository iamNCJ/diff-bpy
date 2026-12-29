# ShaderNodeRGBCurve

**RGB Curves** — Applies the combined C curve to all channels, then the per-channel R/G/B curves, and blends with the input `Color` by `Fac`.

Status: implemented. The curve is a **differentiable piecewise-linear interpolation** through the control points, so the control-point coordinates are optimizable parameters (extracted by `diff_bpy.trace.extractors`, written back via the `curve_pt` target kind). It is exact for the default identity and any linear segment; for genuinely curved auto-handle segments it approximates Blender's auto-handle bezier (documented divergence). Note: EEVEE's RGB/Vector Curve node is not a pure passthrough even at the identity curve (it applies internal value handling), so the value-preview alignment shows a ~0.09 baseline gap vs EEVEE that the clean mathematical curve eval does not replicate; the forward and its gradients are nonetheless correct (unit-tested).

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| identity | ![](images/ShaderNodeRGBCurve/identity_bpy.png) | ![](images/ShaderNodeRGBCurve/identity_torch.png) | ![](images/ShaderNodeRGBCurve/identity_diff.png) | 0.0000 | 81.7 | 0.0002 |
| combined s-curve | ![](images/ShaderNodeRGBCurve/combined_s_curve_bpy.png) | ![](images/ShaderNodeRGBCurve/combined_s_curve_torch.png) | ![](images/ShaderNodeRGBCurve/combined_s_curve_diff.png) | 0.0001 | 75.7 | 0.0004 |
| combined inverted | ![](images/ShaderNodeRGBCurve/combined_inverted_bpy.png) | ![](images/ShaderNodeRGBCurve/combined_inverted_torch.png) | ![](images/ShaderNodeRGBCurve/combined_inverted_diff.png) | 0.0000 | 81.7 | 0.0002 |
| red lifted | ![](images/ShaderNodeRGBCurve/red_lifted_bpy.png) | ![](images/ShaderNodeRGBCurve/red_lifted_torch.png) | ![](images/ShaderNodeRGBCurve/red_lifted_diff.png) | 0.0001 | 80.3 | 0.0003 |
| blue darkened | ![](images/ShaderNodeRGBCurve/blue_darkened_bpy.png) | ![](images/ShaderNodeRGBCurve/blue_darkened_torch.png) | ![](images/ShaderNodeRGBCurve/blue_darkened_diff.png) | 0.0001 | 81.2 | 0.0002 |
| combined horizontal extend | ![](images/ShaderNodeRGBCurve/combined_horizontal_extend_bpy.png) | ![](images/ShaderNodeRGBCurve/combined_horizontal_extend_torch.png) | ![](images/ShaderNodeRGBCurve/combined_horizontal_extend_diff.png) | 0.0001 | 79.2 | 0.0003 |
