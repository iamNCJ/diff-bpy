# ShaderNodeEeveeSpecular

Status: implemented (closure mapping). Full-shading alignment: passes against the oracle.

The Eevee Specular shader is mapped onto a generic `specular` `BsdfClosure`.

## Inputs -> closure mapping

| Node input            | Closure target                                  |
|-----------------------|-------------------------------------------------|
| Base Color            | `SurfaceParams.base_color`                       |
| Specular              | drives specular weight (kind = `specular`)       |
| Roughness             | `SurfaceParams.roughness`                         |
| Emissive Color        | not represented in the GGX surface params         |
| Transparency          | not represented in the GGX surface params         |
| Normal                | `SurfaceParams.normal`                            |
| Clear Coat            | not represented (no coat lobe in the model)       |
| Clear Coat Roughness  | not represented                                   |
| Clear Coat Normal     | not represented                                   |

Output: `BSDF` -> `BsdfClosure(kind="specular", SurfaceParams(base_color, metallic, roughness, normal=...))`.

## Alignment

`render_full_shading` is derived from EEVEE's math: a point-light radiance
term plus per-closure BRDFs. The `specular` closure renders as Lambert diffuse
(plus the optimizable world-ambient term) and a dielectric GGX specular lobe
whose F0 comes directly from the node's `Specular` colour (default ~0.03 grey).
This matches the oracle: the `@pytest.mark.bpy` alignment test asserts a
tolerance (measured 2x2-crop max diff ~0.002 in linear space, full-image
~0.006). The pure-torch closure-mapping asserts and the gradient-through-render
check also pass.

## Visual comparison

bpy EEVEE vs our PyTorch forward (full-shading) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| red | ![](images/ShaderNodeEeveeSpecular/red_bpy.png) | ![](images/ShaderNodeEeveeSpecular/red_torch.png) | ![](images/ShaderNodeEeveeSpecular/red_diff.png) | 0.0006 | 61.2 | 0.0042 |
| grey | ![](images/ShaderNodeEeveeSpecular/grey_bpy.png) | ![](images/ShaderNodeEeveeSpecular/grey_torch.png) | ![](images/ShaderNodeEeveeSpecular/grey_diff.png) | 0.0010 | 59.1 | 0.0030 |
