# ShaderNodeTexNoise

Noise Texture -- Blender 5.0 procedural Perlin-noise generator (EEVEE / Cycles).

## Status

Implemented in pure torch and differentiable. Verified against EEVEE (Blender
5.0.1) on the canonical plane:

| Configuration | output | interior max diff |
| --- | --- | ---: |
| FBM, 1D / 2D / 3D / 4D | Fac, Color | ~5e-4 |
| FBM with Distortion | Fac, Color | ~5e-4 |
| Multifractal | Fac | ~1e-3 |
| Ridged Multifractal | Fac | ~1e-3 |
| Heterogeneous Terrain | Fac (unclamped) | ~2e-3 |
| Hybrid Multifractal, low Detail / Offset > 0 | Fac | ~5e-4 |
| Hybrid Multifractal, high Detail, Offset 0 | Fac (emission-clamped) | < 2e-3 |

All noise types are now aligned. The integer hash (Jenkins lookup3), gradient
lattice, quintic fade, fractal variants, the per-axis distortion warp and the
decorrelated color channels are reproduced bit-for-bit on the float64 CPU path;
the residual gap is just the float32 (EEVEE GPU) vs float64 rounding of the noise
basis.

The Hybrid Multifractal high-Detail / Offset-0 case is no longer an exception.
The forward now honours Blender's per-octave ``weight > 0.001`` early-exit guard
(see ``perlin_hybrid_multi_fractal`` in ``noise.cc``): with Offset 0 the first
``signal`` straddles zero, so ``weight = gain * signal`` goes negative after
octave 0 and Blender stops accumulating, returning just the first octave. Honoring
that guard per-pixel matches a faithful scalar reimplementation of the Blender
loop exactly (diff 0.0). Since ``normalize`` is a no-op for hybrid, the raw Fac is
signed (~49% of pixels negative here); EEVEE drives it through an Emission color
and clamps the negative part to 0 in the render path. Compared under that same
emission clamp the forward matches EEVEE to < 2e-3 -- the same tightness as FBM.

## Forward

`diff_bpy/nodes/tex_noise.py`, registered as `ShaderNodeTexNoise`.

Pipeline (mirrors Blender ``blenlib/intern/noise.cc`` and the EEVEE/OSL code):

1. **Coordinate.** The texture coordinate is `inputs["Vector"]` when the Vector
   socket is linked, else `ctx.generated`. It is multiplied by `Scale`.
   `noise_dimensions` selects the axes used: 1D uses `W` only; 2D uses (x, y);
   3D uses (x, y, z); 4D uses (x, y, z, W). `W` is also scaled by `Scale`.
2. **Distortion.** When `Distortion != 0`, each output axis `i` is displaced by
   `Distortion * snoise(p + random_floatN_offset(i))`, where
   `random_floatN_offset(seed) = 100 + hash_float2_to_float(seed, k) * 100` per
   component. Distortion consumes seeds `0..N-1`.
3. **Fractal.** A fractal of (signed) Perlin noise is evaluated per `noise_type`:
   FBM, Multifractal, Ridged Multifractal, Hybrid Multifractal, Heterogeneous
   Terrain. `Detail` is split into `int(Detail)+1` full octaves plus a
   fractional remainder octave blended by `Detail - floor(Detail)` (so the
   output is continuous in `Detail`). `Roughness` is the per-octave amplitude
   gain, `Lacunarity` the per-octave frequency gain; `Offset` / `Gain` feed the
   terrain/ridged/hybrid variants.
4. **Outputs.** `Fac` is the scalar fractal. `Color` is `(Fac, fractal(p+ofs_g),
   fractal(p+ofs_b))` with the two color offsets taken from the next two seeds
   after distortion; the R channel therefore equals `Fac`.

Perlin is rescaled per dimension (1D 0.25, 2D 0.6616, 3D 0.9820, 4D 0.8344) and,
for FBM, normalized (when `normalize` is on) by remapping the amplitude-weighted
sum to `[0, 1]`.

## Inputs / parameters and differentiability

| Socket | Type | Role | Differentiable |
| --- | --- | --- | --- |
| `Vector` | vector | texture coordinate (else `ctx.generated`) | yes |
| `W` | float | extra coordinate (1D / 4D) | yes |
| `Scale` | float | coordinate scale | yes |
| `Detail` | float | octave count (+ fractional remainder) | yes (continuous part) |
| `Roughness` | float | per-octave amplitude gain | yes |
| `Lacunarity` | float | per-octave frequency gain | yes |
| `Offset` | float | terrain/ridged/hybrid offset | yes |
| `Gain` | float | hybrid/ridged gain | yes |
| `Distortion` | float | coordinate warp amount | yes |

| Prop | Values | Role |
| --- | --- | --- |
| `noise_dimensions` | 1D / 2D / 3D / 4D | coordinate dimensionality (discrete) |
| `noise_type` | FBM / MULTIFRACTAL / RIDGED_MULTIFRACTAL / HYBRID_MULTIFRACTAL / HETERO_TERRAIN | fractal variant (discrete) |
| `normalize` | bool | remap FBM into `[0, 1]` (discrete) |

Outputs: `Fac` `(...,1)`, `Color` `(...,3)`.

Differentiability: gradients flow through the continuous coordinate (the
fractional offset, fade polynomial, gradient dot products, octave sums and the
distortion warp) and through the continuous scalar parameters. The discrete
lattice index (`floor`) and the integer hash that selects each corner's gradient
are held constant -- Perlin noise is piecewise-smooth, so this is the analytic
derivative everywhere except on the measure-zero cell boundaries. `gradcheck`
passes for `Fac` and `Color` w.r.t. `Vector`, and for `Fac` w.r.t. `Roughness`,
`Lacunarity` and `Distortion`.

## Divergences

- **float32 vs float64.** EEVEE evaluates the hash and fractal in 32-bit float;
  this implementation uses the input dtype (float32 in the executor, float64 in
  gradcheck). The divergence is ~5e-4 for the additive fractals and stays in that
  range for the multiplicative Hybrid Multifractal once the per-octave
  ``weight > 0.001`` early-exit guard is applied (compared under EEVEE's emission
  clamp; see Status).
- **Non-normalized / negative values.** With `normalize` off, or for
  Hetero/Hybrid terrain, `Fac` legitimately goes negative. The Emission shader
  used for the value preview clamps negatives to black, so the *rendered* image
  diverges from the (correct) negative `Fac` in those regions; this is a render
  convention, not a node-correctness issue. Alignment tests compare only the
  unclamped region for those types.
- **Per-pixel Detail.** Octave count is taken from the maximum of the `Detail`
  field (Blender evaluates it per fragment). Identical for the usual constant
  `Detail`; a spatially varying `Detail` would differ at the integer crossings.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| default fbm | ![](images/ShaderNodeTexNoise/default_fbm_bpy.png) | ![](images/ShaderNodeTexNoise/default_fbm_torch.png) | ![](images/ShaderNodeTexNoise/default_fbm_diff.png) | 0.0002 | 73.1 | 0.0005 |
| scale=12 | ![](images/ShaderNodeTexNoise/scale_12_bpy.png) | ![](images/ShaderNodeTexNoise/scale_12_torch.png) | ![](images/ShaderNodeTexNoise/scale_12_diff.png) | 0.0002 | 73.1 | 0.0005 |
| high detail | ![](images/ShaderNodeTexNoise/high_detail_bpy.png) | ![](images/ShaderNodeTexNoise/high_detail_torch.png) | ![](images/ShaderNodeTexNoise/high_detail_diff.png) | 0.0002 | 73.1 | 0.0005 |
| distorted | ![](images/ShaderNodeTexNoise/distorted_bpy.png) | ![](images/ShaderNodeTexNoise/distorted_torch.png) | ![](images/ShaderNodeTexNoise/distorted_diff.png) | 0.0002 | 72.9 | 0.0005 |
| hybrid multifractal | ![](images/ShaderNodeTexNoise/hybrid_multifractal_bpy.png) | ![](images/ShaderNodeTexNoise/hybrid_multifractal_torch.png) | ![](images/ShaderNodeTexNoise/hybrid_multifractal_diff.png) | 0.0000 | 81.9 | 0.0005 |
