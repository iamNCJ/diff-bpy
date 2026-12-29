# ShaderNodeTexBrick

**Brick Texture** — analytic brick lattice with per-brick hash tint and an
anti-aliased mortar band. Status: implemented; value-preview EEVEE-aligned
(analytic, max diff ~5e-4).

## Inputs / props
- `Vector` (coord; falls back to Generated), `Color1`, `Color2`, `Mortar`,
  `Scale`, `Mortar Size`, `Mortar Smooth`, `Bias`, `Brick Width`, `Row Height`;
  props `offset`, `offset_frequency`, `squash`, `squash_frequency`.
- Outputs `Color` and `Fac` (mortar coverage).

## Forward
Faithful port of `gpu_shader_material_tex_brick.glsl`: brick/row indices via
`floor`, per-brick `integer_noise` tint (32-bit hash emulated in int64),
`smoothstep` mortar coverage, then `lerp(mix(Color1, Color2, tint), Mortar, Fac)`.

## Differentiability
Differentiable w.r.t. the two brick colors, mortar color, `Bias`, the size
params and `Scale`; piecewise-constant in the coordinate (like EEVEE).

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| default | ![](images/ShaderNodeTexBrick/default_bpy.png) | ![](images/ShaderNodeTexBrick/default_torch.png) | ![](images/ShaderNodeTexBrick/default_diff.png) | 0.0001 | 75.4 | 0.0005 |
| scale=10 | ![](images/ShaderNodeTexBrick/scale_10_bpy.png) | ![](images/ShaderNodeTexBrick/scale_10_torch.png) | ![](images/ShaderNodeTexBrick/scale_10_diff.png) | 0.0001 | 75.5 | 0.0005 |
| thick mortar | ![](images/ShaderNodeTexBrick/thick_mortar_bpy.png) | ![](images/ShaderNodeTexBrick/thick_mortar_torch.png) | ![](images/ShaderNodeTexBrick/thick_mortar_diff.png) | 0.0001 | 80.0 | 0.0005 |
| stacked bond | ![](images/ShaderNodeTexBrick/stacked_bond_bpy.png) | ![](images/ShaderNodeTexBrick/stacked_bond_torch.png) | ![](images/ShaderNodeTexBrick/stacked_bond_diff.png) | 0.0001 | 75.4 | 0.0005 |
| squashed rows | ![](images/ShaderNodeTexBrick/squashed_rows_bpy.png) | ![](images/ShaderNodeTexBrick/squashed_rows_torch.png) | ![](images/ShaderNodeTexBrick/squashed_rows_diff.png) | 0.0001 | 75.6 | 0.0005 |
