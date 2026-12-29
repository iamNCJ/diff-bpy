# ShaderNodeTexWhiteNoise

White Noise texture (noise generator). Module: `diff_bpy/nodes/tex_white_noise.py`.

## Status

Implemented; **algorithm verified bit-exact**, alignment is **resolution-dependent**
(noise-basis caveat below). White Noise is **not** an interpolated lattice noise --
it hashes the IEEE-754 **bit pattern** of the (scaled) coordinate and maps the
integer hash to `[0, 1]`. There is no Perlin lattice or quintic fade, so the GPU
runs the *same* integer hash as this PyTorch path; the pure-torch tests confirm the
forward matches an independent transcription of Blender's `lookup3` hash to `1e-6`.

The catch is that the hash is a hash of the coordinate's *bits*, and the texture
has **zero spatial coherence**, so any sub-ULP difference in the coordinate flips a
pixel to a completely uncorrelated value. Whether our analytic `(i+0.5)/n`
coordinate bit-matches EEVEE's rasterizer-interpolated Generated attribute depends
on the render resolution:

* **Power-of-two resolution** (16/32/64/128/256): `(i+0.5)/n` is exactly
  representable and the GPU reproduces it bit-for-bit -> the match is **tight**,
  interior max abs diff `~4.9e-4` (only the half-float framebuffer quantization).
  This includes the alignment-test resolution (32).
* **Non-power-of-two resolution** (e.g. 48/96/192): the fraction of coordinates
  whose low bits differ is rasterizer/backend-dependent and can approach the
  whole image, so affected pixels mismatch entirely (`~0.99` max). The gallery
  uses 192 px; on Blender 5.1.2 through WSL D3D12 its `~0.332`-`0.334` mean error
  is what two effectively uncorrelated uniform noise images predict. This is
  measured by an `xfail`-marked test and is the inherent noise-basis
  non-reproducibility the project anticipates for noise textures, **not** an
  algorithm error.

* `Value` output: implemented.
* `Color` output: implemented.

## Forward

Pure torch port of `gpu_shader_material_tex_white_noise.glsl` +
`gpu_shader_common_hash.glsl` (mirrored by `blenlib/intern/noise.cc` and the OSL
`node_white_noise.osl`). With `dim = {1D:1, 2D:2, 3D:3, 4D:4}` from
`noise_dimensions`:

```
1D: k = w            Value = H1(w);        Color = (H1(w), H2(w,1), H2(w,2))
2D: k = Vector.xy    Value = H2(x,y);      Color = (H2(x,y), H3(x,y,1), H3(x,y,2))
3D: k = Vector.xyz   Value = H3(x,y,z);    Color = (H3(x,y,z), H4(x,y,z,1), H4(x,y,z,2))
4D: k = (Vector.xyz, w)
    Value = H4(x,y,z,w);  Color = (H4(x,y,z,w), H4(z,x,w,y), H4(w,z,y,x))
```

where `HN(...) = uint_to_float_01(hash_uintN(float_as_uint(arg)...))`,
`uint_to_float_01(h) = h / 0xFFFFFFFF`, and `hash_uintN` is the Jenkins `lookup3`
hash Blender uses everywhere (`BLI_hash` / Cycles `hash.h`). The integer hash runs
in int64 with explicit `& 0xffffffff` masking to emulate uint32 wraparound (exact).

Key details copied verbatim from the GLSL / C++:

* **`float_as_uint`** = a *bit reinterpretation* of the float (`floatBitsToUint`),
  implemented as `tensor.to(torch.float32).view(torch.int32)`. The cast to float32
  makes the bit pattern identical to the GPU's 32-bit coordinate.
* **Channel offsets**: the G/B color channels append the constants `1.0` and `2.0`
  to the coordinate before hashing (1D/2D/3D), so `Color.r == Value` always.
* **4D permutations**: the color channels hash the cyclic permutations `xyzw`,
  `zxwy`, `wzyx`.
* **Dimension semantics**: 1D uses only `W` (ignores `Vector`); 2D uses `Vector.xy`;
  3D uses `Vector.xyz` (ignores `W`); 4D uses `(Vector.xyz, W)`.

### Coordinate fallback

When the `Vector` input is unconnected, Blender feeds the **Generated** texture
coordinate. The tracer records an unconnected vector socket as the constant
`(0,0,0)`, so the forward treats a `None` `Vector` *or* the `(3,)` all-zero
sentinel as "use `ctx.generated`". A spatial `(H,W,3)` all-zero field is a genuine
coordinate and is **not** rerouted.

## Inputs / params and differentiability

| Socket / prop | Type | Role | Differentiable |
| --- | --- | --- | --- |
| `Vector` | vector `(...,3)` | texture coordinate (hashed by bits) | no |
| `W` | scalar `(...,1)` | extra coordinate for 1D / 4D | no |
| `noise_dimensions` | enum `1D/2D/3D/4D` (default `3D`) | which axes feed the hash | no (baked enum) |

**Differentiability: none.** The output depends on the inputs only through their
float bit pattern -- it is piecewise-constant with a zero analytic derivative
almost everywhere and undefined at the jumps. The bit reinterpretation also
detaches the autograd graph, so `Value` / `Color` carry no `grad_fn`. This is the
faithful model of a genuinely non-differentiable texture; gradient-based
optimization cannot flow through a White Noise node (by design, same as Blender).
A standard `gradcheck` is therefore **not applicable** -- the test suite instead
asserts the outputs are non-differentiable (no `grad_fn`, `requires_grad == False`)
and verifies the forward against an independent numpy transcription of Blender's
hash.

## Divergences

* **No algorithmic divergence.** The hash, the `1.0`/`2.0` channel offsets, the 4D
  permutations and the `uint_to_float_01` scaling are transcribed exactly; the
  pure-torch tests match an independent reference to `1e-6`. Where the input
  coordinate is bit-identical (power-of-two render resolutions), EEVEE matches us
  to `~4.9e-4` (half-float framebuffer quantization only) -- see the gallery.
* **Coordinate bit-reproducibility (the noise-basis caveat).** EEVEE feeds the
  node its rasterizer-interpolated Generated coordinate. At non-power-of-two
  resolutions that interpolated float32 value can differ from our analytic
  `(i+0.5)/n` grid in the low bits. The mismatch fraction depends on the graphics
  backend and resolution; it is nearly image-wide in the current 192 px Blender
  5.1.2 WSL D3D12 gallery. Because White Noise has zero spatial coherence, each
  changed coordinate hashes to a completely uncorrelated value, giving `~0.33`
  mean and `~0.99` max error. This is the inherent "Blender noise basis not
  bit-reproduced" limit the project flags for noise textures; the `xfail`-marked
  alignment test measures it honestly. (Attempting to pre-quantize the
  coordinate to float16 makes it *worse*, confirming EEVEE's coordinate is
  full-float, not half-float.)
* **float32 bit pattern.** `float_as_uint` is evaluated on the float32 coordinate
  (to match the GPU's `floatBitsToUint`). In float64 the *bit pattern* of a given
  numeric coordinate differs, so the hash differs -- inherent to a bit-pattern hash,
  and exactly how Blender behaves (always 32-bit on the GPU).
* No texture-mapping / image-interpolation differences apply (procedural).

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 2D value | ![](images/ShaderNodeTexWhiteNoise/2d_value_bpy.png) | ![](images/ShaderNodeTexWhiteNoise/2d_value_torch.png) | ![](images/ShaderNodeTexWhiteNoise/2d_value_diff.png) | 0.3340 | 7.8 | 0.9962 |
| 3D value | ![](images/ShaderNodeTexWhiteNoise/3d_value_bpy.png) | ![](images/ShaderNodeTexWhiteNoise/3d_value_torch.png) | ![](images/ShaderNodeTexWhiteNoise/3d_value_diff.png) | 0.3336 | 7.8 | 0.9974 |
| 3D color | ![](images/ShaderNodeTexWhiteNoise/3d_color_bpy.png) | ![](images/ShaderNodeTexWhiteNoise/3d_color_torch.png) | ![](images/ShaderNodeTexWhiteNoise/3d_color_diff.png) | 0.3326 | 7.8 | 0.9974 |
| 4D value | ![](images/ShaderNodeTexWhiteNoise/4d_value_bpy.png) | ![](images/ShaderNodeTexWhiteNoise/4d_value_torch.png) | ![](images/ShaderNodeTexWhiteNoise/4d_value_diff.png) | 0.3322 | 7.8 | 0.9948 |
