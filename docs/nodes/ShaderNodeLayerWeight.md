# ShaderNodeLayerWeight (Layer Weight)

Analytic input node that produces two view-dependent weighting factors,
`Fresnel` and `Facing`, from a blend factor and a surface normal. It mirrors
Blender's `gpu_shader_material_layer_weight.glsl` (and the `fresnel_dielectric`
helper from `gpu_shader_material_fresnel.glsl`).

## Sockets

| Direction | Name    | Identifier | Type   | Default | Notes |
|-----------|---------|------------|--------|---------|-------|
| Input     | Blend   | `Blend`    | VALUE  | `0.5`   | Curve sharpness / IOR control |
| Input     | Normal  | `Normal`   | VECTOR | `(0,0,0)` | Sentinel for "use the shading normal"; falls back to `ctx.normal` |
| Output    | Fresnel | `Fresnel`  | VALUE  | -       | Dielectric Fresnel reflectance |
| Output    | Facing  | `Facing`   | VALUE  | -       | `1 - |dot(I, N)|` after a blend-controlled gamma |

No node properties (`props == ()`). `default_output` is `Fresnel`.

## Semantics

The incoming ray direction `I` is the constant `(0, 0, -1)` on the canonical
**orthographic** preview camera (the `ProjectionMatrix[3][3] == 0` GLSL branch).
`ctx.view` is the unit direction *toward* the camera (`+Z` on the flat plane),
so `I = -ctx.view`. Both outputs only use `|dot(I, N)|`, so the overall sign of
`I` is immaterial. The visible front face means `gl_FrontFacing` is true.

**Fresnel.** The blend controls the index-of-refraction ratio:

```
eta = max(1 - blend, 1e-5)
ior = 1 / eta            # front-facing branch
fresnel = fresnel_dielectric(I, N, ior)
```

where `fresnel_dielectric` is the analytic unpolarized dielectric Fresnel term:

```
c = |dot(I, N)|
g = eta^2 - 1 + c^2
if g <= 0:   return 1            # total internal reflection
g = sqrt(g)
A = (g - c) / (g + c)
B = (c*(g + c) - 1) / (c*(g - c) + 1)
return 0.5 * A^2 * (1 + B^2)
```

**Facing.** The dot product magnitude is remapped through the blend:

```
facing = |dot(I, N)|
if blend != 0.5:
    blend = clamp(blend, 0, 0.99999)
    blend = 2*blend            if blend < 0.5
            0.5 / (1 - blend)  otherwise
    facing = facing ^ blend
facing = 1 - facing
```

## Behaviour on the canonical flat plane

The canonical scene has `N = +Z`, `I = -Z`, so `|dot(I, N)| = 1` and the surface
is front-facing.

- With the default `Blend = 0.5`: `ior = 1 / (1 - 0.5) = 2`, `c = 1`, giving
  `Fresnel = ((2-1)/(2+1))^2 = 1/9 ≈ 0.1111`; `Facing = 1 - 1 = 0`.
- `Blend = 0` gives `ior = 1` (no index contrast), so `Fresnel = 0`.
- `Blend = 0.7` gives `ior = 3.333...`, so `Fresnel ≈ 0.2899`.
- `Facing` is identically `0` for every blend on the flat plane (the plane
  exactly faces the camera); it rises toward the silhouette when the `Normal`
  input is tilted.

## Differentiability

Both outputs are smooth and differentiable with respect to `Blend` and
`Normal`. The total-internal-reflection branch (`g <= 0`) is a constant `1` and
is implemented with a masked `where` plus a clamped `sqrt`, so gradients stay
finite in the active (`g > 0`) region. The `Normal` safe-normalize maps the zero
vector to itself (no NaNs). Float64 `gradcheck` passes for both outputs w.r.t.
`Blend` and w.r.t. `Normal` (sampled in a tilted region away from the
facing/grazing cusps).

## Alignment notes

On this flat front-facing plane the GLSL is reproduced exactly, so the value
preview is expected to match EEVEE to render precision. The `@pytest.mark.bpy`
test routes each output (`Fresnel` and `Facing`) into an Emission shader and
compares a 2px-cropped value preview against `oracle.render_material`, asserting
`max_diff < 5e-3`.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Fresnel blend=0.2 | ![](images/ShaderNodeLayerWeight/fresnel_blend_0_2_bpy.png) | ![](images/ShaderNodeLayerWeight/fresnel_blend_0_2_torch.png) | ![](images/ShaderNodeLayerWeight/fresnel_blend_0_2_diff.png) | 0.0000 | 117.6 | 0.0000 |
| Fresnel blend=0.5 | ![](images/ShaderNodeLayerWeight/fresnel_blend_0_5_bpy.png) | ![](images/ShaderNodeLayerWeight/fresnel_blend_0_5_torch.png) | ![](images/ShaderNodeLayerWeight/fresnel_blend_0_5_diff.png) | 0.0000 | 91.3 | 0.0000 |
| Fresnel blend=0.8 | ![](images/ShaderNodeLayerWeight/fresnel_blend_0_8_bpy.png) | ![](images/ShaderNodeLayerWeight/fresnel_blend_0_8_torch.png) | ![](images/ShaderNodeLayerWeight/fresnel_blend_0_8_diff.png) | 0.0001 | 79.3 | 0.0001 |
| Facing blend=0.3 | ![](images/ShaderNodeLayerWeight/facing_blend_0_3_bpy.png) | ![](images/ShaderNodeLayerWeight/facing_blend_0_3_torch.png) | ![](images/ShaderNodeLayerWeight/facing_blend_0_3_diff.png) | 0.0000 | 99.0 | 0.0000 |
| Facing blend=0.7 | ![](images/ShaderNodeLayerWeight/facing_blend_0_7_bpy.png) | ![](images/ShaderNodeLayerWeight/facing_blend_0_7_torch.png) | ![](images/ShaderNodeLayerWeight/facing_blend_0_7_diff.png) | 0.0000 | 99.0 | 0.0000 |
