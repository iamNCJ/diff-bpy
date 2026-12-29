# ShaderNodeTexGradient

Gradient texture (`diff_bpy/nodes/tex_gradient.py`).

## Status

Implemented and aligned. This is an **analytic** procedural texture, so the
PyTorch forward matches Blender 5.0 EEVEE tightly. Measured interior max abs
difference (value-preview vs EEVEE, 32x32, 2px crop) across all seven gradient
types: **<= 4.9e-3** is the asserted bound; the actual worst case is **4.9e-4**
(`LINEAR` and `DIAGONAL` are bit-exact at 0.0). Both the `Color` and `Fac`
outputs are differentiable.

## Forward

The node computes a single scalar factor `fac` from the input coordinate
`p = (x, y, z)`; `Color = (fac, fac, fac)` and `Fac = fac`. No clamping to
`[0, 1]` is applied inside the node (Blender leaves the factor unclamped; the
downstream Emission shader / value-preview clips negatives), which keeps the
autograd graph intact.

| `gradient_type` | `fac` |
| --- | --- |
| `LINEAR` | `x` |
| `QUADRATIC` | `max(x, 0) ** 2` |
| `EASING` | `3 t**2 - 2 t**3` with `t = clamp(x, 0, 1)` |
| `DIAGONAL` | `(x + y) / 2` |
| `RADIAL` | `atan2(y, x) / (2*pi) + 0.5` |
| `SPHERICAL` | `max(1 - |p|, 0)` |
| `QUADRATIC_SPHERE` | `max(1 - |p|, 0) ** 2` |

These match `gpu_shader_material_tex_gradient.glsl` / `svm_gradient`.

### Coordinate source

The texture coordinate arrives on `inputs["Vector"]` as a `(..., 3)` field when
the socket is connected. If the `Vector` input is **absent**, the node falls
back to the object Generated coordinate `ctx.generated`, matching Blender's
behaviour of substituting the Generated attribute for an unconnected
texture-vector input.

Note: in a traced material the `Vector` socket of this node is differentiable
(per the schema policy), so when left unconnected the tracer bakes its socket
default `(0, 0, 0)` as a constant binding rather than dropping it. The
`ctx.generated` fallback therefore applies when the forward is called with no
`Vector` entry at all (e.g. directly, or by a front-end that omits unconnected
texture-vector sockets); the alignment test and gallery always wire
`TexCoord.Generated -> Vector` explicitly, exercising the connected path.

## Inputs / params + differentiability

| Socket / prop | Type | Role | Differentiable |
| --- | --- | --- | --- |
| `Vector` (input) | vector `(..., 3)` | texture coordinate; falls back to `ctx.generated` | yes (gradient flows to the coordinate / upstream nodes) |
| `gradient_type` (prop) | enum | selects the formula above | no (baked) |
| `Color` (output) | color `(..., 3)` | `(fac, fac, fac)` | yes |
| `Fac` (output) | float `(..., 1)` | `fac` | yes |

The forward uses only plain torch ops; no smooth surrogates are introduced. The
non-smooth branches (`QUADRATIC`, `EASING`, `SPHERICAL`, `QUADRATIC_SPHERE`)
reproduce Blender's clamps exactly, and their sub-gradient at the kink is
whatever autograd yields. `RADIAL` is differentiable everywhere except the
coordinate-space origin, where `atan2` is genuinely undefined (as in Blender).

## Divergences

* No appreciable numeric divergence: the texture is analytic. Residuals
  (~5e-4) are render-side 8-bit sRGB quantisation in the gallery / the EEVEE
  framebuffer, not forward error.
* Negative `fac` values (possible for `LINEAR`/`DIAGONAL`/`RADIAL` when the
  coordinate goes negative) are preserved by the node; they are only clipped at
  the Emission/value-preview stage, exactly as in EEVEE.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| linear | ![](images/ShaderNodeTexGradient/linear_bpy.png) | ![](images/ShaderNodeTexGradient/linear_torch.png) | ![](images/ShaderNodeTexGradient/linear_diff.png) | 0.0002 | 71.5 | 0.0005 |
| quadratic | ![](images/ShaderNodeTexGradient/quadratic_bpy.png) | ![](images/ShaderNodeTexGradient/quadratic_torch.png) | ![](images/ShaderNodeTexGradient/quadratic_diff.png) | 0.0001 | 79.2 | 0.0003 |
| easing | ![](images/ShaderNodeTexGradient/easing_bpy.png) | ![](images/ShaderNodeTexGradient/easing_torch.png) | ![](images/ShaderNodeTexGradient/easing_diff.png) | 0.0002 | 72.9 | 0.0005 |
| diagonal | ![](images/ShaderNodeTexGradient/diagonal_bpy.png) | ![](images/ShaderNodeTexGradient/diagonal_torch.png) | ![](images/ShaderNodeTexGradient/diagonal_diff.png) | 0.0002 | 71.3 | 0.0005 |
| radial | ![](images/ShaderNodeTexGradient/radial_bpy.png) | ![](images/ShaderNodeTexGradient/radial_torch.png) | ![](images/ShaderNodeTexGradient/radial_diff.png) | 0.0002 | 70.9 | 0.0005 |
| spherical | ![](images/ShaderNodeTexGradient/spherical_bpy.png) | ![](images/ShaderNodeTexGradient/spherical_torch.png) | ![](images/ShaderNodeTexGradient/spherical_diff.png) | 0.0000 | 82.3 | 0.0002 |
