# ShaderNodeFloatCurve

**Float Curve** — Maps `Value` through a single curve, then blends with the input by `Factor`: `out = lerp(Value, curve(Value), Factor)`.

Status: implemented and EEVEE-aligned. The forward **reimplements Blender's
auto-handle bezier evaluation** from `BKE_curvemapping` (`colortools.cc`):
`calchandle_curvemap` -> first/last handle correction -> `correct_bezpart` ->
forward-difference bezier sampling -> uniform-x resample table -> table lookup,
all in pure differentiable torch. The control-point coordinates are therefore
optimizable parameters (extracted by `diff_bpy.trace.extractors`, written back via
the `curve_pt` target kind), and the result matches EEVEE for genuinely curved
control points, not just the identity/linear cases. For 2-point curves the auto
handles are collinear with the segment, so this reduces exactly to the linear map.

Alignment is now ~2.4e-4 max abs on the canonical plane (the auto-handle bezier
reproduction, down from ~0.131 with the earlier piecewise-linear approximation),
so the curved-case alignment tests pass and are no longer `xfail`.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| identity | ![](images/ShaderNodeFloatCurve/identity_bpy.png) | ![](images/ShaderNodeFloatCurve/identity_torch.png) | ![](images/ShaderNodeFloatCurve/identity_diff.png) | 0.0001 | 80.0 | 0.0002 |
| steeper line | ![](images/ShaderNodeFloatCurve/steeper_line_bpy.png) | ![](images/ShaderNodeFloatCurve/steeper_line_torch.png) | ![](images/ShaderNodeFloatCurve/steeper_line_diff.png) | 0.0001 | 78.2 | 0.0003 |
| s-curve | ![](images/ShaderNodeFloatCurve/s_curve_bpy.png) | ![](images/ShaderNodeFloatCurve/s_curve_torch.png) | ![](images/ShaderNodeFloatCurve/s_curve_diff.png) | 0.0001 | 78.6 | 0.0004 |
| s-curve factor=0.5 | ![](images/ShaderNodeFloatCurve/s_curve_factor_0_5_bpy.png) | ![](images/ShaderNodeFloatCurve/s_curve_factor_0_5_torch.png) | ![](images/ShaderNodeFloatCurve/s_curve_factor_0_5_diff.png) | 0.0002 | 72.5 | 0.0006 |
| horizontal extend | ![](images/ShaderNodeFloatCurve/horizontal_extend_bpy.png) | ![](images/ShaderNodeFloatCurve/horizontal_extend_torch.png) | ![](images/ShaderNodeFloatCurve/horizontal_extend_diff.png) | 0.0001 | 77.4 | 0.0003 |
