# ShaderNodeShaderToRGB

**Status:** implemented (special node -- bakes a closure to RGB, does not produce one).

`Shader to RGB` evaluates a shader `Closure` and exposes the result as a flat
`Color` plus a constant `Alpha`. It is the only node that invokes the generic
full-shading model directly, so `render_full_shading` is imported **lazily inside
`forward`** to avoid a module-level import cycle with the render package. The
executor passes the upstream `Shader` closure through to this forward.

## Input -> output mapping

| Input    | Type    | Notes                                                      |
|----------|---------|------------------------------------------------------------|
| `Shader` | Closure | Passed through by the executor; folded to radiance, not remapped to a new closure. |

| Output  | Type              | Value                                                                |
|---------|-------------------|---------------------------------------------------------------------|
| `Color` | color (`(...,3)`) | `render_full_shading(Shader, ctx)`; `zeros(3)` if `Shader` is `None`. |
| `Alpha` | scalar field      | `ones(H, W, 1)` with `(H, W) = ctx.resolution`.                      |

No `BsdfClosure`/`SurfaceParams` is produced here -- ShaderToRGB **terminates**
the closure chain by evaluating it to RGB(A), so its outputs are plain value
tensors that downstream non-shader nodes can consume.

## Alignment

ShaderToRGB aligns with Blender exactly where the underlying full-shading model
aligns. That model is one Lambert diffuse + GGX specular lobe under the canonical
single-light rig, so:

- **Diffuse-fed** ShaderToRGB tends to align. The `@pytest.mark.bpy` test builds
  `Diffuse BSDF -> Shader to RGB -> Emission -> Material Output` and compares the
  baked color against the EEVEE oracle, asserting `atol <= 1e-2` if it genuinely
  matches, otherwise `xfail`-ing with the measured max diff (honest, not forced).
- **Transmissive / specular / special** shaders (glass, refraction, ...) do not
  align yet and will `xfail`, inheriting the same limitation as the BSDF nodes
  that feed them.

The `Alpha` output is always `1.0`; per-shader transparency is not modeled.

## Gradients

`Color` is differentiable end to end. A `BsdfClosure` built from a Diffuse node
and fed to ShaderToRGB backpropagates to its `base_color`
(`test_gradient_through_render_to_base_color`): the Lambert term scales
`base_color` by `n_dot_l`, yielding a finite, nonzero gradient.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| diffuse red | ![](images/ShaderNodeShaderToRGB/diffuse_red_bpy.png) | ![](images/ShaderNodeShaderToRGB/diffuse_red_torch.png) | ![](images/ShaderNodeShaderToRGB/diffuse_red_diff.png) | 0.0006 | 62.1 | 0.0018 |
| diffuse green | ![](images/ShaderNodeShaderToRGB/diffuse_green_bpy.png) | ![](images/ShaderNodeShaderToRGB/diffuse_green_torch.png) | ![](images/ShaderNodeShaderToRGB/diffuse_green_diff.png) | 0.0005 | 64.0 | 0.0014 |
| diffuse grey | ![](images/ShaderNodeShaderToRGB/diffuse_grey_bpy.png) | ![](images/ShaderNodeShaderToRGB/diffuse_grey_torch.png) | ![](images/ShaderNodeShaderToRGB/diffuse_grey_diff.png) | 0.0010 | 59.7 | 0.0014 |
