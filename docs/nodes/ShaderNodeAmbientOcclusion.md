# ShaderNodeAmbientOcclusion

Ambient Occlusion node. In full EEVEE this performs screen-space hemisphere
ray-marching to estimate how much of the upper hemisphere around the shading
point is occluded by nearby geometry, returning an occlusion factor and a
tinted color.

## Inputs

| Identifier | Type   | Default         | Meaning                                   |
|------------|--------|-----------------|-------------------------------------------|
| Color      | RGBA   | (0.8, 0.8, 0.8) | Tint multiplied by the occlusion factor.  |
| Distance   | VALUE  | 1.0             | Maximum trace ray length.                 |
| Normal     | VECTOR | (0, 0, 0)       | Hemisphere axis; 0 means geometric normal.|

## Properties

| Identifier  | Type    | Default | Meaning                                  |
|-------------|---------|---------|------------------------------------------|
| samples     | INT     | 16      | Number of hemisphere trace samples.      |
| inside      | BOOLEAN | False   | Trace inside the surface instead of out. |
| only_local  | BOOLEAN | False   | Only consider the local object.          |

## Outputs

| Identifier | Type  | Meaning                                       |
|------------|-------|-----------------------------------------------|
| Color      | RGBA  | Input Color multiplied by the AO factor.      |
| AO         | VALUE | Scalar occlusion factor in [0, 1].            |

## Flat-plane limit

On the canonical preview scene (a single flat plane, normal +Z, no other
geometry) every shading point is fully unoccluded. EEVEE still applies a small
screen-space AO bias on this setup; the measured flat-plane factor is:

- `AO` = `0.9970703125` everywhere.
- `Color` = input `Color * 0.9970703125`.

This is differentiable: the `Color` output is a constant scale of the input
`Color`, so its gradient w.r.t. the input Color is that AO factor. The `AO`
output is a constant and carries no gradient.

The properties `samples`, `inside` and `only_local` only change *how* the
screen-space ray-marching is carried out. With nothing to occlude the plane
(in either the outside or inside hemisphere) they do not change the result,
so the implementation ignores them.

## Divergence from EEVEE

The screen-space behaviour cannot be reproduced from a single shading point in
general; it depends on the depth buffer / neighbouring geometry of the whole
frame. This implementation only models the unoccluded flat-plane limit:

- In any real scene with curvature, contact, or nearby objects, EEVEE returns
  a view-dependent AO factor in creases and near contacts, while this node
  always returns the canonical flat-plane factor.
- The `inside` option, sample count and `Distance` matter once occluders are
  present; here they are no-ops.

For the flat preview plane the result matches EEVEE; for arbitrary geometry
treat this as the "no occlusion" baseline rather than a faithful AO estimate.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Color (gradient passthrough) | ![](images/ShaderNodeAmbientOcclusion/color_gradient_passthrough_bpy.png) | ![](images/ShaderNodeAmbientOcclusion/color_gradient_passthrough_torch.png) | ![](images/ShaderNodeAmbientOcclusion/color_gradient_passthrough_diff.png) | 0.0013 | 56.7 | 0.0027 |
| Color (red tint) | ![](images/ShaderNodeAmbientOcclusion/color_red_tint_bpy.png) | ![](images/ShaderNodeAmbientOcclusion/color_red_tint_torch.png) | ![](images/ShaderNodeAmbientOcclusion/color_red_tint_diff.png) | 0.0009 | 58.0 | 0.0021 |
| AO factor (flat plane) | ![](images/ShaderNodeAmbientOcclusion/ao_factor_flat_plane_bpy.png) | ![](images/ShaderNodeAmbientOcclusion/ao_factor_flat_plane_torch.png) | ![](images/ShaderNodeAmbientOcclusion/ao_factor_flat_plane_diff.png) | 0.0029 | 50.7 | 0.0029 |
