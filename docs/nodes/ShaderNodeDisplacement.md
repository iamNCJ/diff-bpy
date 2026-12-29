# ShaderNodeDisplacement

**Status:** implemented, analytic, tight EEVEE alignment (value-preview).

The Displacement node converts a scalar height field into a displacement vector
that points along the surface normal. In a real render the result drives geometry
displacement; in diff-bpy's value-preview path it is evaluated as an ordinary
vector value (and, when fed to an Emission color, rendered as a color field).

## Forward

```
N    = Normal if connected else geometric normal (ctx.normal)
Displacement = (Height - Midlevel) * Scale * normalize(N)
```

The normal is normalized with `safe_normalize` (a zero-length normal maps to the
zero vector). On the canonical preview plane the geometric normal is world `+Z`.

Source: `diff_bpy/nodes/displacement.py` (`@register("ShaderNodeDisplacement")`).

## Inputs / parameters and differentiability

| Name | Socket type | Channel shape | Differentiable | Notes |
| --- | --- | --- | --- | --- |
| `Height` | float | `(...,1)` | yes | the height value to displace by |
| `Midlevel` | float | `(...,1)` | yes | height treated as "no displacement" (default 0.5) |
| `Scale` | float | `(...,1)` | yes | scales the displacement magnitude |
| `Normal` | vector | `(...,3)` | yes | direction; `(0,0,0)` sentinel -> geometric normal |
| `space` | enum prop | -- | no (baked) | `OBJECT` / `WORLD` |

Output `Displacement` is a vector `(...,3)`.

All four value inputs are fully differentiable. The only non-smooth point is the
`normalize` cusp at a zero-length normal, which `safe_normalize` maps to the zero
vector (and a zero/sentinel normal additionally triggers the geometric-normal
substitution). The `space` enum is baked at trace time and is not optimizable.

### Normal sentinel

Blender stores the Normal socket default as `(0,0,0)`, which the GPU material
interprets as "use the geometric normal". The tracer bakes that default as a
constant, so the forward detects an all-zero `Normal` (or a missing binding) and
substitutes `ctx.normal`. Connecting a real vector to `Normal` overrides this.

## Divergences from Blender 5.0 EEVEE

- **Object vs world space.** Blender transforms the normal by the object matrix
  for `OBJECT` space (`N -> obmat^-1 N`, displace, `-> obmat N`). The canonical
  preview scene does not expose scene/object matrices to the tracer; the plane
  has an identity object matrix and a `+Z` geometric normal, so `OBJECT` and
  `WORLD` produce identical results and we compute the formula directly in the
  shared frame. A general (rotated/scaled) object matrix is a known limitation.
- **Geometry displacement.** The value-preview path does not displace geometry;
  it evaluates the displacement vector as a value. This matches EEVEE when the
  output is read as a color, which is exactly the alignment test setup.

## Alignment

The bpy alignment test (`tests/nodes/test_displacement.py::test_displacement_alignment`)
feeds `TexCoord.Generated -> Displacement.Height` and renders
`Displacement -> Emission.Color -> Output`, cropping a 2px AA border. Measured
interior max diff is ~3e-4 across the OBJECT/WORLD and connected/constant-height
cases; the test asserts `atol <= 5e-3` (tight).

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| midlevel=0.5, scale=1 | ![](images/ShaderNodeDisplacement/midlevel_0_5_scale_1_bpy.png) | ![](images/ShaderNodeDisplacement/midlevel_0_5_scale_1_torch.png) | ![](images/ShaderNodeDisplacement/midlevel_0_5_scale_1_diff.png) | 0.0000 | 85.3 | 0.0002 |
| midlevel=0.0, scale=1 | ![](images/ShaderNodeDisplacement/midlevel_0_0_scale_1_bpy.png) | ![](images/ShaderNodeDisplacement/midlevel_0_0_scale_1_torch.png) | ![](images/ShaderNodeDisplacement/midlevel_0_0_scale_1_diff.png) | 0.0001 | 76.3 | 0.0005 |
| midlevel=0.5, scale=2 | ![](images/ShaderNodeDisplacement/midlevel_0_5_scale_2_bpy.png) | ![](images/ShaderNodeDisplacement/midlevel_0_5_scale_2_torch.png) | ![](images/ShaderNodeDisplacement/midlevel_0_5_scale_2_diff.png) | 0.0000 | 79.3 | 0.0005 |
| midlevel=0.2, scale=0.5 | ![](images/ShaderNodeDisplacement/midlevel_0_2_scale_0_5_bpy.png) | ![](images/ShaderNodeDisplacement/midlevel_0_2_scale_0_5_torch.png) | ![](images/ShaderNodeDisplacement/midlevel_0_2_scale_0_5_diff.png) | 0.0000 | 87.4 | 0.0002 |
