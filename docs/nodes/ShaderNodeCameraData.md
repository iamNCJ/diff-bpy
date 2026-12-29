# ShaderNodeCameraData

The **Camera Data** node reports how the shading point relates to the active
camera. It has no inputs and no node-level properties; every output is derived
from the shading point and the camera placement.

On the canonical preview scene the camera is an **orthographic** camera at
`(0, 0, 3)` looking down `-Z`, and the shaded surface is the flat plane at
`z = 0` (see `diff_bpy/scene.py`). This forward produces exactly the values
EEVEE yields for that geometry.

## Outputs

Let `P` be the world-space shading point (`ctx.position`) and `C = (0, 0, 3)` the
camera location.

| Output | Type | Value | On the canonical plane |
| --- | --- | --- | --- |
| `View Vector` | Vector | `normalize(P.x - C.x, P.y - C.y, C.z - P.z)` | `normalize(x, y, 3)` -- ~`(0, 0, 1)` at the centre, tilting outward at the edges |
| `View Z Depth` | Float | `C.z - P.z` (camera-space depth) | constant `3` |
| `View Distance` | Float | `|C - P|` (Euclidean distance) | `3` at the centre, ~`3.30` at the corners |

### Sign convention (View Vector)

Blender returns the view vector in **camera (view) space**, where the camera's
forward axis is `+Z`. The world view direction (camera looks down world `-Z`) is
therefore flipped in `z`: a point in front of the camera has a **positive** `z`
component. Concretely the vector points from the camera toward the shading point
with its depth axis made positive:

```
View Vector = normalize( P.x - C.x,  P.y - C.y,  C.z - P.z )
```

This was confirmed with an EEVEE probe: the View Vector was fed through a Vector
Math `MULTIPLY_ADD` (`V*0.5 + 0.5`) so the signed components survive the Emission
color clamp, then decoded as `(rgb - 0.5) / 0.5`. The decoded image matches the
formula above to ~1e-3 (float16 EXR storage and the decode account for the
residual).

## Differentiability

All three outputs are smooth, differentiable functions of `ctx.position`:

* `View Z Depth` has gradient `-1` in `P.z` (and `0` in `x`, `y`).
* `View Distance` and `View Vector` are differentiable everywhere the point is
  not coincident with the camera (the canonical plane is always 3 units away).

The autograd graph is never broken; the `View Vector` normalization uses a small
`clamp_min` only to keep the zero-length case finite.

## Alignment with EEVEE

Each output is wired into `Emission.Color` and compared against an EEVEE render of
the same material on the canonical plane (2 px AA border cropped). All three
outputs align with `max abs diff <= 5e-3`:

* `View Vector` (signed, decoded): ~1e-3
* `View Z Depth`: exact (`3` everywhere)
* `View Distance`: ~2e-3

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| View Vector (raw) | ![](images/ShaderNodeCameraData/view_vector_raw_bpy.png) | ![](images/ShaderNodeCameraData/view_vector_raw_torch.png) | ![](images/ShaderNodeCameraData/view_vector_raw_diff.png) | 0.0001 | 75.4 | 0.0005 |
| View Vector (V*0.5+0.5 decoded) | ![](images/ShaderNodeCameraData/view_vector_v_0_5_0_5_decoded_bpy.png) | ![](images/ShaderNodeCameraData/view_vector_v_0_5_0_5_decoded_torch.png) | ![](images/ShaderNodeCameraData/view_vector_v_0_5_0_5_decoded_diff.png) | 0.0002 | 72.2 | 0.0005 |
| View Z Depth | ![](images/ShaderNodeCameraData/view_z_depth_bpy.png) | ![](images/ShaderNodeCameraData/view_z_depth_torch.png) | ![](images/ShaderNodeCameraData/view_z_depth_diff.png) | 0.0000 | 99.0 | 0.0000 |
| View Distance | ![](images/ShaderNodeCameraData/view_distance_bpy.png) | ![](images/ShaderNodeCameraData/view_distance_torch.png) | ![](images/ShaderNodeCameraData/view_distance_diff.png) | 0.0000 | 99.0 | 0.0000 |
