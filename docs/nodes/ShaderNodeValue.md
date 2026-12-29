# ShaderNodeValue

**Value** — a constant scalar. Status: implemented.

## Output
`Value` — the node's stored scalar (read from the output socket default into the
IR as `__value__`).

## Differentiability
Currently baked as a constant; promoting it to an optimizable parameter is a
planned tracer extension.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| value=0.0 | ![](images/ShaderNodeValue/value_0_0_bpy.png) | ![](images/ShaderNodeValue/value_0_0_torch.png) | ![](images/ShaderNodeValue/value_0_0_diff.png) | 0.0000 | 99.0 | 0.0000 |
| value=0.25 | ![](images/ShaderNodeValue/value_0_25_bpy.png) | ![](images/ShaderNodeValue/value_0_25_torch.png) | ![](images/ShaderNodeValue/value_0_25_diff.png) | 0.0000 | 99.0 | 0.0000 |
| value=0.5 | ![](images/ShaderNodeValue/value_0_5_bpy.png) | ![](images/ShaderNodeValue/value_0_5_torch.png) | ![](images/ShaderNodeValue/value_0_5_diff.png) | 0.0000 | 99.0 | 0.0000 |
| value=0.8 | ![](images/ShaderNodeValue/value_0_8_bpy.png) | ![](images/ShaderNodeValue/value_0_8_torch.png) | ![](images/ShaderNodeValue/value_0_8_diff.png) | 0.0002 | 74.2 | 0.0002 |
