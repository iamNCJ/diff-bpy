# ShaderNodeTexGabor

## Status

Implemented (pure torch, differentiable). Blender 5.0 EEVEE/Cycles semantics for
both `gabor_type` modes (`2D`, `3D`) and all three outputs (`Value`, `Phase`,
`Intensity`).

Although Gabor is a *noise-based* texture, its random basis is Blender's
float-bit Jenkins hash, which is reproduced bit-for-bit here (including EEVEE's
GLSL float4 hash permutations). As a result the EEVEE alignment is **tight**, not
approximate: measured interior max diff is ~5e-4 on the canonical plane (the
half-float framebuffer quantization), the same order as the purely analytic
textures. The alignment test asserts `atol <= 5e-3`.

## Forward

Module: `diff_bpy/nodes/tex_gabor.py`. Reference: Blender
`source/blender/blenlib/intern/noise.cc` (`compute_2d/3d_gabor_*`, `gabor`) and
the EEVEE GLSL `gpu_shader_material_tex_gabor.glsl` / `gpu_shader_common_hash`.

The texture coordinate (`inputs["Vector"]` if linked, else `ctx.generated`) is
scaled by `Scale`. Gabor noise is a sum of randomly-placed, randomly-oriented,
Hann-windowed Gaussian phasors over a lattice:

1. Visit the 3x3 (2D) or 3x3x3 (3D) neighbourhood of integer cells around the
   query point. Each cell scatters `IMPULSES_COUNT = 8` kernels.
2. Per impulse `i`, three float-bit hashes (seeded by `(cell.x, cell.y[, cell.z],
   i*3 + k)`) give: a random orientation, a random kernel centre in `[0,1]^d`,
   and a Bernoulli sign weight (`-1` if `hash < 0.5` else `+1`).
3. Kernel: `r2 = |pos|^2`; `window = exp(-pi*r2) * (0.5 + 0.5*cos(pi*r2))`;
   `angle = 2*pi * dot(pos, frequency * orientation_dir)`; the kernel value is
   the complex phasor `window * (cos(angle), sin(angle))`. Impulses with
   `r2 >= 1` are skipped (the Hann window already makes the kernel zero there).
4. The complex sum over all impulses is the Gabor phasor. With
   `norm = 6 * standard_deviation`:
   * `Value     = (phasor.imag / norm) * 0.5 + 0.5`
   * `Phase     = (atan2(phasor.imag, phasor.real) + pi) / (2*pi)`
   * `Intensity = |phasor| / norm`

   The standard deviation is the closed-form `sqrt(IMPULSES_COUNT * 0.5 *
   integral)`, `integral = 0.25` (2D) or `1/(4*sqrt(2))` (3D), so `norm` is a
   constant independent of frequency.

Orientation. `isotropy = 1 - clamp(Anisotropy, 0, 1)`.
* 2D: per-impulse angle `Orientation 2D + (hash - 0.5)*pi * isotropy`.
* 3D: the normalised `Orientation 3D` vector is converted to
  `(inclination = acos(z), azimuth = sign(y)*acos(x/|xy|))`, each perturbed by
  `hash*pi*isotropy`, then mapped back to a unit direction. When `isotropy == 0`
  the base direction is used unchanged.

The `Value = Intensity * sin(Phase*2pi - pi) * 0.5 + 0.5` identity (the
magnitude/angle form of the phasor's imaginary part) holds exactly and is
checked in the tests.

## Inputs / parameters and differentiability

| Socket / prop | Type | Default | Differentiable |
| --- | --- | --- | --- |
| `Vector` | vector `(...,3)` | Generated | yes (coordinate) |
| `Scale` | float `(...,1)` | 5.0 | yes |
| `Frequency` | float `(...,1)` | 2.0 | yes (clamped to >= 0.001) |
| `Anisotropy` | float `(...,1)` | 1.0 | yes (clamped to `[0,1]` inside isotropy) |
| `Orientation 2D` | float `(...,1)` | pi/4 | yes (2D mode) |
| `Orientation 3D` | vector `(...,3)` | `(sqrt2, sqrt2, 0)` | yes (3D mode, normalised) |
| `gabor_type` | enum | `2D` | no (discrete: `2D` / `3D`) |

Outputs: `Value`, `Phase`, `Intensity`, each a scalar field `(...,1)`.

`Value`/`Phase`/`Intensity` are differentiable w.r.t. the Vector input and all
continuous scalar/vector parameters. Every continuous op (`floor`, the
windowed-Gaussian phasor, the per-impulse `r2 >= 1` mask) is piecewise-constant
in the integer lattice, so autograd yields the correct analytic derivative away
from cell edges; the Hann window makes each kernel vanish smoothly at `r2 = 1`,
so the early-out mask introduces no discontinuity. The float-bit hash (impulse
centres, signs, random orientation angles) is detached -- it is a discrete
lattice operation, not a continuous function of the inputs. gradcheck (float64,
CPU) passes for both 2D and 3D against all continuous inputs.

## Divergences

* **Hash basis is exact, but two hash conventions exist.** The CPU `noise.cc`
  and the EEVEE GLSL `gpu_shader_common_hash` agree on the float-bit Jenkins
  hash and on the float3 / float4->float2 permutations, but they *disagree* on
  the float4->float3 permutation used for the 3D kernel centre: CPU uses
  `(xyzw, wxyz, zwxy)` while GLSL uses `(xyzw, zxwy, wzyx)`. Since EEVEE is the
  render oracle, this implementation follows the **GLSL** permutation. (Using the
  CPU permutation makes 3D diverge by ~0.4; with the GLSL one 3D matches to
  ~5e-4.)
* **Float precision.** EEVEE evaluates the same algorithm in 32-bit float; the
  long impulse sum and the hash accumulate slightly different rounding than this
  float64-capable path. Combined with EEVEE's half-float framebuffer, the
  residual is ~5e-4 (interior, 2px crop), well under the 5e-3 tolerance.
* **`Orientation 2D` / `Orientation 3D` socket visibility.** Blender exposes only
  the orientation socket matching the active `gabor_type`; the other is hidden.
  The forward reads whichever socket is present and otherwise falls back to the
  schema default.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 2D default | ![](images/ShaderNodeTexGabor/2d_default_bpy.png) | ![](images/ShaderNodeTexGabor/2d_default_torch.png) | ![](images/ShaderNodeTexGabor/2d_default_diff.png) | 0.0002 | 73.0 | 0.0005 |
| 2D scale=10 | ![](images/ShaderNodeTexGabor/2d_scale_10_bpy.png) | ![](images/ShaderNodeTexGabor/2d_scale_10_torch.png) | ![](images/ShaderNodeTexGabor/2d_scale_10_diff.png) | 0.0002 | 73.1 | 0.0005 |
| 2D anisotropy=0 | ![](images/ShaderNodeTexGabor/2d_anisotropy_0_bpy.png) | ![](images/ShaderNodeTexGabor/2d_anisotropy_0_torch.png) | ![](images/ShaderNodeTexGabor/2d_anisotropy_0_diff.png) | 0.0002 | 73.0 | 0.0005 |
| 2D intensity | ![](images/ShaderNodeTexGabor/2d_intensity_bpy.png) | ![](images/ShaderNodeTexGabor/2d_intensity_torch.png) | ![](images/ShaderNodeTexGabor/2d_intensity_diff.png) | 0.0001 | 78.1 | 0.0005 |
| 3D default | ![](images/ShaderNodeTexGabor/3d_default_bpy.png) | ![](images/ShaderNodeTexGabor/3d_default_torch.png) | ![](images/ShaderNodeTexGabor/3d_default_diff.png) | 0.0002 | 73.0 | 0.0005 |
