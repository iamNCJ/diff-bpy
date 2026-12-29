# ShaderNodeTexMagic

Magic texture (analytic generator). Module: `diff_bpy/nodes/tex_magic.py`.

## Status

Implemented and **aligned tight** with Blender 5.0 EEVEE. The Magic texture is a
fixed `sin`/`cos` cascade of the (scaled) coordinate, so the only error against
EEVEE is the half-float framebuffer quantization. Across the alignment
parametrization and gallery variations the interior (2px-cropped) max abs diff is
`~5e-4` (rising to `~1.1e-3` at `Scale=8, Depth=10` as quantization accumulates
over more feedback steps) -- comfortably within the analytic `5e-3` budget.

* `Color` output: implemented.
* `Fac` output: implemented (`mean(Color)`).

## Forward

Pure torch port of `gpu_shader_material_tex_magic.glsl` / `node_tex_magic.osl`
(`depth = turbulence_depth`):

```
p = co * scale
x =  sin(( p.x + p.y + p.z) * 5)
y =  cos((-p.x + p.y - p.z) * 5)
z = -cos((-p.x - p.y + p.z) * 5)
if depth > 0:
    x,y,z *= distortion
    y = -cos(x - y + z) * distortion
    if depth > 1: x =  cos(x - y - z) * distortion
    if depth > 2: z =  sin(-x - y - z) * distortion
    if depth > 3: x = -cos(-x + y - z) * distortion
    if depth > 4: y = -sin(-x + y + z) * distortion
    if depth > 5: y = -cos(-x + y + z) * distortion
    if depth > 6: x =  cos( x + y + z) * distortion
    if depth > 7: z =  sin( x + y - z) * distortion
    if depth > 8: x = -cos(-x - y + z) * distortion
    if depth > 9: y = -sin( x - y + z) * distortion
if distortion != 0:
    x,y,z /= (distortion * 2)
Color = (0.5 - x, 0.5 - y, 0.5 - z)
Fac   = (Color.r + Color.g + Color.b) / 3
```

The feedback steps are sequential (each reads the previous `x`, `y`, `z`), so the
loop is unrolled with data dependencies rather than vectorized over iterations.
The `/(2*distortion)` step is guarded (`torch.where`) so `distortion == 0` is
finite: that case zeroes the cascade and yields flat `0.5` Color (matching
Blender, which skips the divide).

## Inputs / params and differentiability

| Socket / prop | Type | Role | Differentiable |
| --- | --- | --- | --- |
| `Vector` | vector `(...,3)` | texture coordinate | yes (autograd through the cascade) |
| `Scale` | scalar `(...,1)` | multiplies the coordinate | yes |
| `Distortion` | scalar `(...,1)` | feedback / normalization strength | yes |
| `turbulence_depth` | int prop (0..10) | number of feedback steps | no (baked int; selects how many `sin`/`cos` steps run) |

All math is `sin`/`cos`/`mul`/`div` with no clamps or smooth surrogates, so
`Color` and `Fac` are differentiable everywhere w.r.t. `Vector`, `Scale` and
`Distortion`. `gradcheck` passes (float64, CPU) for `depth=5` and the maximal
`depth=10`. `turbulence_depth` is a non-differentiable integer property; gradients
simply flow through whichever feedback steps the chosen depth executes.

### Coordinate fallback

When the `Vector` input is unconnected, Blender feeds the **Generated** texture
coordinate (verified: an unconnected-Vector render is bit-identical to one wired
from `TexCoord.Generated`). The tracer records an unconnected vector socket as the
constant `(0,0,0)`, so the forward treats a `None` `Vector` *or* the `(3,)`
all-zero sentinel as "use `ctx.generated`". A spatial `(H,W,3)` all-zero field is a
genuine coordinate and is **not** rerouted.

## Divergences

* **Half-float quantization only.** EEVEE renders to a 16-bit float framebuffer;
  our forward is float32/float64. This is the entire source of the residual
  `~5e-4`..`~1e-3` diff. There is no algorithmic divergence -- the cascade is
  transcribed exactly, including the `* 5.0` frequency and the sign pattern.
* No texture-mapping / interpolation differences apply (this is a procedural
  generator with no image lookup).

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| scale=5 distort=1 depth=2 | ![](images/ShaderNodeTexMagic/scale_5_distort_1_depth_2_bpy.png) | ![](images/ShaderNodeTexMagic/scale_5_distort_1_depth_2_torch.png) | ![](images/ShaderNodeTexMagic/scale_5_distort_1_depth_2_diff.png) | 0.0002 | 73.5 | 0.0005 |
| scale=8 distort=1 depth=2 | ![](images/ShaderNodeTexMagic/scale_8_distort_1_depth_2_bpy.png) | ![](images/ShaderNodeTexMagic/scale_8_distort_1_depth_2_torch.png) | ![](images/ShaderNodeTexMagic/scale_8_distort_1_depth_2_diff.png) | 0.0002 | 72.7 | 0.0005 |
| scale=5 distort=2.5 depth=2 | ![](images/ShaderNodeTexMagic/scale_5_distort_2_5_depth_2_bpy.png) | ![](images/ShaderNodeTexMagic/scale_5_distort_2_5_depth_2_torch.png) | ![](images/ShaderNodeTexMagic/scale_5_distort_2_5_depth_2_diff.png) | 0.0002 | 73.4 | 0.0005 |
| scale=5 distort=1 depth=5 | ![](images/ShaderNodeTexMagic/scale_5_distort_1_depth_5_bpy.png) | ![](images/ShaderNodeTexMagic/scale_5_distort_1_depth_5_torch.png) | ![](images/ShaderNodeTexMagic/scale_5_distort_1_depth_5_diff.png) | 0.0002 | 72.5 | 0.0005 |
| scale=5 distort=0 depth=0 | ![](images/ShaderNodeTexMagic/scale_5_distort_0_depth_0_bpy.png) | ![](images/ShaderNodeTexMagic/scale_5_distort_0_depth_0_torch.png) | ![](images/ShaderNodeTexMagic/scale_5_distort_0_depth_0_diff.png) | 0.0001 | 78.0 | 0.0005 |
