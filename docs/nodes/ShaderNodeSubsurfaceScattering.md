# ShaderNodeSubsurfaceScattering

Status: implemented; full-shading alignment is a real assert (max abs ~0.02).

## Mapping

`ShaderNodeSubsurfaceScattering` models a BSSRDF (light enters the surface,
scatters, and re-emerges nearby). In Blender 5.0 EEVEE the subsurface closure
(`CLOSURE_BSSRDF_BURLEY_ID`) evaluates *direct* lighting with the exact same
Lambertian diffuse BRDF as `CLOSURE_BSDF_DIFFUSE_ID` (both fall through to
`bxdf_diffuse_eval` / `bxdf_diffuse_light` in `eevee_closure_lib.glsl`); the
diffusion profile is applied only as a separate screen-space convolution that
blurs the diffuse irradiance by the radius. So we fold the closure to a fully
diffuse dielectric:

| Blender input | Closure field | Notes |
|---|---|---|
| Color | `SurfaceParams.base_color` | surface albedo |
| (forced) | `SurfaceParams.metallic = 0.0` | dielectric |
| (forced) | `SurfaceParams.roughness = 1.0` | Lambertian (matches EEVEE's direct-light BRDF) |
| Normal | `SurfaceParams.normal` | shading normal (optional) |
| Scale, Radius, IOR, Roughness, Anisotropy | — | parameterize only EEVEE's screen-space diffusion blur, a near-no-op on a uniform-albedo surface |

## Output

Socket `BSSRDF` (note: not `BSDF`) -> `BsdfClosure(kind="sss", ...)`.

## Alignment

The full-shading model is derived from EEVEE's own math (point-light radiance
plus per-closure BRDFs), so SSS reuses the exact Lambert diffuse lobe EEVEE
applies to the subsurface closure's direct lighting. The only thing we omit is
the screen-space diffusion convolution, which merely blurs an already-uniform
irradiance on the canonical flat plane and is therefore negligible -- so SSS
folds to plain diffuse here, *not* an unmodeled term. The `@pytest.mark.bpy`
alignment test is a real assert against the EEVEE oracle (Blender 5.0.1, MPS):
max abs ~0.020, mean abs ~0.006, p95 rel ~0.019 over the inner crop (outer 2px
cropped to avoid plane-edge AA). Gradients flow through `Color` -> `base_color`
via `render_full_shading`, confirmed by the pure-torch gradient checks.

## Visual comparison

bpy EEVEE vs our PyTorch forward (full-shading) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| skin | ![](images/ShaderNodeSubsurfaceScattering/skin_bpy.png) | ![](images/ShaderNodeSubsurfaceScattering/skin_torch.png) | ![](images/ShaderNodeSubsurfaceScattering/skin_diff.png) | 0.0036 | 47.9 | 0.0086 |
| red | ![](images/ShaderNodeSubsurfaceScattering/red_bpy.png) | ![](images/ShaderNodeSubsurfaceScattering/red_torch.png) | ![](images/ShaderNodeSubsurfaceScattering/red_diff.png) | 0.0015 | 53.3 | 0.0067 |
