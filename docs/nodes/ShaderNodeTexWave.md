# ShaderNodeTexWave

## Status

Implemented (pure torch, differentiable). Targets Blender 5.0 EEVEE/Cycles
semantics. The bands/rings profiles are **analytic** and match EEVEE tightly
(`atol <= 5e-3` in the alignment tests). The optional Perlin-fBm `Distortion`
term reproduces Blender's noise basis bit-for-bit (verified against an
independent numpy reference in the test suite), so the distorted result is also
expected to match closely.

Module: `diff_bpy/nodes/tex_wave.py`
Test: `tests/nodes/test_tex_wave.py`

## Forward

For texture coordinate `co` and `Scale`, let `p = co * Scale`, then nudge
`p = (p + 1e-6) * 0.999999` (Blender keeps `p` off the integer lattice). A single
scalar wave value is computed and written to both outputs:

1. **Phase `n`** from the pattern:
   - `BANDS`: `X/Y/Z -> p.{x,y,z} * 20`, `DIAGONAL -> (p.x+p.y+p.z) * 10`.
   - `RINGS`: project `p` (`X -> (0,y,z)`, `Y -> (x,0,z)`, `Z -> (x,y,0)`,
     `SPHERICAL -> (x,y,z)`), then `n = length(rp) * 20`.
2. **Phase offset**: `n += Phase Offset`.
3. **Distortion** (only when `Distortion != 0`):
   `n += Distortion * (noise_fbm(p * Detail Scale, Detail, Detail Roughness, lacunarity=2, normalize=True) * 2 - 1)`.
   `noise_fbm` is fractal Brownian motion over Cycles' 3D Perlin noise
   (`snoise_3d = 0.982 * perlin_3d`); `Detail` sets the integer octave count plus
   a fractional-octave linear blend, `Detail Roughness` is the per-octave
   amplitude falloff.
4. **Profile** maps `n` to `[0, 1]`:
   - `SIN`: `0.5 + 0.5*sin(n - pi/2)`
   - `SAW`: `frac(n / 2pi)`
   - `TRI`: `abs(t - floor(t + 0.5)) * 2`, `t = n / 2pi`

`Fac` is this scalar `(..., 1)`; `Color` is the same value broadcast to RGB
`(..., 3)` (the Wave texture is grayscale).

The Perlin/hash port mirrors `intern/cycles/kernel/svm/{wave,fractal_noise,noise}.h`
and `util/hash.h`: 32-bit Jenkins hash (`hash_uint3`), quintic `fade`, `grad3`
gradient selection, and trilinear interpolation with the faded weights. Hashing is
done with int64 tensors masked to 32 bits.

## Inputs / parameters

| Name | Type | Channel | Differentiable | Notes |
| --- | --- | --- | --- | --- |
| `Vector` | vector | `(...,3)` | yes (in `p`) | Texture coordinate. Falls back to `ctx.generated` when the socket is absent. |
| `Scale` | float | `(...,1)` | yes | Multiplies the coordinate. Default 5.0. |
| `Distortion` | float | `(...,1)` | yes | Strength of the fBm phase perturbation. Default 0.0 (noise path skipped). |
| `Detail` | float | `(...,1)` | gradient flows in `p` | Octave count for fBm. Treated as a baked scalar for the octave loop (`int(detail)+1` octaves plus fractional blend). |
| `Detail Scale` | float | `(...,1)` | yes | Scales the coordinate fed to the noise. Default 1.0. |
| `Detail Roughness` | float | `(...,1)` | gradient flows in `p` | Per-octave amplitude falloff. Default 0.5. |
| `Phase Offset` | float | `(...,1)` | yes | Added to `n` before the profile. Default 0.0. |

Outputs: `Color` `(...,3)` and `Fac` `(...,1)`.

Enum props (baked): `wave_type` (`BANDS`/`RINGS`), `bands_direction`
(`X`/`Y`/`Z`/`DIAGONAL`), `rings_direction` (`X`/`Y`/`Z`/`SPHERICAL`),
`wave_profile` (`SIN`/`SAW`/`TRI`).

### Differentiability notes

- The whole forward is plain torch with no smooth surrogates. Gradients flow to
  `Vector`, `Scale`, `Distortion`, `Detail Scale`, and `Phase Offset`.
- `Detail` / `Detail Roughness` parameterize the (data-independent) octave
  structure: they set the loop length and the python-float amplitude/frequency
  schedule, so the output is not differentiated *with respect to* them, but
  gradients still flow through the noise w.r.t. `p`.
- The `SAW`/`TRI` profiles and the Perlin lattice contain `floor`, so the value
  is piecewise-smooth with measure-zero kinks; the gradient is finite almost
  everywhere (verified) and zero exactly at the floor steps, matching the
  underlying analytic function.

## Divergences from EEVEE

- **Analytic profiles (Distortion = 0):** none expected beyond float32 render
  rounding; the alignment test holds `atol <= 5e-3`.
- **Distortion path:** the Perlin basis is reproduced bit-exact in float64. EEVEE
  evaluates the same algorithm in float32 GLSL, so tiny rounding differences are
  possible; the measured alignment is reported in the Visual comparison table and
  the dedicated `test_wave_distortion_alignment_measured` test.
- **Unconnected `Vector`:** Blender uses the implicit Generated coordinate. The
  tracer currently bakes an unconnected differentiable Vector socket as a `(0,0,0)`
  parameter, so the `ctx.generated` fallback only triggers when no `Vector` binding
  is present. In every alignment/gallery material `TexCoord.Generated` is linked
  explicitly, so this matches EEVEE; a truly unconnected Vector would need a
  tracer-level coordinate-default convention (shared concern across texture nodes).

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| bands sin X | ![](images/ShaderNodeTexWave/bands_sin_x_bpy.png) | ![](images/ShaderNodeTexWave/bands_sin_x_torch.png) | ![](images/ShaderNodeTexWave/bands_sin_x_diff.png) | 0.0002 | 73.5 | 0.0005 |
| bands saw X | ![](images/ShaderNodeTexWave/bands_saw_x_bpy.png) | ![](images/ShaderNodeTexWave/bands_saw_x_torch.png) | ![](images/ShaderNodeTexWave/bands_saw_x_diff.png) | 0.0002 | 73.4 | 0.0005 |
| bands tri diagonal | ![](images/ShaderNodeTexWave/bands_tri_diagonal_bpy.png) | ![](images/ShaderNodeTexWave/bands_tri_diagonal_torch.png) | ![](images/ShaderNodeTexWave/bands_tri_diagonal_diff.png) | 0.0002 | 73.4 | 0.0005 |
| rings sin spherical | ![](images/ShaderNodeTexWave/rings_sin_spherical_bpy.png) | ![](images/ShaderNodeTexWave/rings_sin_spherical_torch.png) | ![](images/ShaderNodeTexWave/rings_sin_spherical_diff.png) | 0.0002 | 73.5 | 0.0005 |
| bands sin distorted | ![](images/ShaderNodeTexWave/bands_sin_distorted_bpy.png) | ![](images/ShaderNodeTexWave/bands_sin_distorted_torch.png) | ![](images/ShaderNodeTexWave/bands_sin_distorted_diff.png) | 0.0002 | 73.5 | 0.0005 |
