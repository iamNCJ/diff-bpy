# ShaderNodeNewGeometry (Geometry)

The **Geometry** node exposes the per-fragment geometric quantities of the
surface being shaded. It has no inputs and no properties; it reads only the
`ShadingContext`.

## Outputs

| Identifier          | Type   | Flat-plane value                                       |
|---------------------|--------|-------------------------------------------------------|
| `Position`          | Vector | `ctx.position` -- world-space surface position.        |
| `Normal`            | Vector | `ctx.normal` -- shading normal, `(0, 0, 1)`.           |
| `Tangent`           | Vector | `(1, 0, 0)` -- surface tangent along `+X`.             |
| `True Normal`       | Vector | `ctx.normal` -- geometric normal, `(0, 0, 1)`.         |
| `Incoming`          | Vector | `ctx.view` -- vector toward the camera, `(0, 0, 1)`.   |
| `Parametric`        | Vector | `ctx.uv` extended to 3 channels with a zero `W`.       |
| `Backfacing`        | Value  | `0` -- the plane faces the camera (front-facing).      |
| `Pointiness`        | Value  | `0.5` -- neutral value for a perfectly flat face.      |
| `Random Per Island` | Value  | `0` -- no mesh-island data available.                  |

Value layout follows the diff-bpy convention: vectors/colors carry a trailing
dimension of 3, scalars a trailing dimension of 1, with the leading shape
matching the shading context (e.g. `(H, W)`).

## Flat-plane semantics

The canonical diff-bpy scene is a flat plane at `z = 0`, viewed by an
orthographic camera at `(0, 0, 3)` looking down `-Z`.

- **Position** passes through `ctx.position` and stays differentiable w.r.t. it.
- **Normal / True Normal** coincide because the plane has no displacement,
  bump, or normal map; both are the constant `+Z` geometric normal.
- **Incoming** equals the view vector. Under the orthographic camera every
  surface point sees the camera along `+Z`.
- **Tangent** is the conventional `+X` tangent of the axis-aligned plane.
- **Parametric** mirrors the UV field; on the flat plane it is the same `[0, 1]^2`
  grid as the UV coordinates, with a zero third (`W`) channel, and is
  differentiable w.r.t. `ctx.uv`.
- **Backfacing** is `0`: the plane's normal faces the camera, so no fragment is
  a back face.
- **Pointiness** is the curvature-based value Cycles/EEVEE remap into `[0, 1]`,
  centered at `0.5` for zero curvature; a flat plane is exactly `0.5`.
- **Random Per Island** is `0` since the single-plane mesh has no separable
  island data.

## Differentiability

Only `Position` and `Parametric` depend on grad-carrying context fields and are
verified with `torch.autograd.gradcheck` (float64). The remaining outputs are
geometric constants on this scene and therefore have no gradient.

## Alignment notes

`Normal`, `True Normal`, `Incoming`, `Position`, and `Backfacing` match EEVEE
exactly on the flat plane. `Pointiness` (`0.5`) and `Random Per Island` (`0`)
are the Cycles/EEVEE defaults for a flat, single-island surface and coincide
with EEVEE there. `Tangent` matches the default UV/axis-aligned tangent up to
sign conventions of the active map. The value-preview alignment test renders
`Normal -> Emission.Color -> Output` and compares the interior crop against the
EEVEE oracle.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Position | ![](images/ShaderNodeNewGeometry/position_bpy.png) | ![](images/ShaderNodeNewGeometry/position_torch.png) | ![](images/ShaderNodeNewGeometry/position_diff.png) | 0.0001 | 76.3 | 0.0005 |
| Normal | ![](images/ShaderNodeNewGeometry/normal_bpy.png) | ![](images/ShaderNodeNewGeometry/normal_torch.png) | ![](images/ShaderNodeNewGeometry/normal_diff.png) | 0.0000 | 99.0 | 0.0000 |
| Incoming | ![](images/ShaderNodeNewGeometry/incoming_bpy.png) | ![](images/ShaderNodeNewGeometry/incoming_torch.png) | ![](images/ShaderNodeNewGeometry/incoming_diff.png) | 0.0000 | 99.0 | 0.0000 |
| Parametric (approx ctx.uv) | ![](images/ShaderNodeNewGeometry/parametric_approx_ctx_uv_bpy.png) | ![](images/ShaderNodeNewGeometry/parametric_approx_ctx_uv_torch.png) | ![](images/ShaderNodeNewGeometry/parametric_approx_ctx_uv_diff.png) | 0.2504 | 8.6 | 0.9974 |
