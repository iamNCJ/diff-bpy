# ShaderNodeVectorRotate

**Status:** implemented, tight EEVEE alignment (interior max diff ~9.7e-4, well
under the 5e-3 tolerance).

Module: `diff_bpy/nodes/vector_rotate.py` -- forward `vector_rotate`.

## Forward

The node rotates the offset `Vector - Center` and adds `Center` back, so the
pivot is a fixed point of the transform:

```
out = R(offset) + Center,   offset = Vector - Center
```

The rotation `R` is selected by the `rotation_type` property:

* `AXIS_ANGLE` -- Rodrigues' formula about the normalized `Axis` input by
  `Angle` (radians):
  `R(p) = p*cos(a) + (axis x p)*sin(a) + axis*(axis . p)*(1 - cos(a))`.
  A zero-length `Axis` falls back to the unrotated offset (Blender
  `safe_normalize` guard).
* `X_AXIS` / `Y_AXIS` / `Z_AXIS` -- the same Rodrigues rotation, but the axis is
  the fixed unit basis vector. The `Axis` input socket is ignored.
* `EULER_XYZ` -- `R = Rz @ Ry @ Rx` built from the `Rotation` input interpreted
  as Euler-XYZ angles (radians); identical convention to `ShaderNodeMapping`
  (`eul_to_mat3`).

The `invert` boolean reverses the rotation: for the axis modes it negates the
angle (equivalently transposes the Rodrigues matrix); for `EULER_XYZ` it applies
the transpose `R^T` (the inverse of the orthonormal Euler matrix).

Matches Blender 5.0 EEVEE/Cycles `gpu_shader_material_vector_rotate.glsl` /
`node_vector_rotate.osl`.

## Inputs / parameters and differentiability

| Socket | Type | Channels | Differentiable |
| --- | --- | --- | --- |
| `Vector` | vector | `(...,3)` | yes |
| `Center` | vector | `(...,3)` | yes |
| `Axis` | vector | `(...,3)` | yes (AXIS_ANGLE only; degenerate-axis path is piecewise) |
| `Angle` | float | `(...,1)` | yes (axis modes) |
| `Rotation` | vector | `(...,3)` | yes (EULER_XYZ only) |

Output: `Vector` (vector, `(...,3)`).

| Property | Type | Values |
| --- | --- | --- |
| `rotation_type` | enum | `AXIS_ANGLE`, `X_AXIS`, `Y_AXIS`, `Z_AXIS`, `EULER_XYZ` |
| `invert` | bool | reverse the rotation |

All operands may be spatial fields (`(H, W, 3)` / `(H, W, 1)` for angle); the
matrix is built per pixel from `sin`/`cos` and applied component-wise, so it
broadcasts whether operands are constants or fields. The forward is plain torch
and fully differentiable on the non-degenerate path. The only non-smooth point
is the `length(Axis) == 0` guard in `AXIS_ANGLE`, which mirrors Blender exactly.

## Divergences

* None of numerical significance. The interior of the value-preview render
  matches EEVEE to ~9.7e-4 across `AXIS_ANGLE`, `Z_AXIS` (forward and
  inverted), and `EULER_XYZ`; the residual is the usual sRGB-encode / EXR
  round-trip noise, not a semantic gap. The alignment test asserts
  `atol <= 5e-3`.
* The 2px frame border is cropped in the alignment test because the plane fills
  the camera frame and boundary pixels are antialiased against the black
  background -- a render artifact unrelated to node correctness.
* The fixed-axis modes (`X_AXIS` / `Y_AXIS` / `Z_AXIS`) ignore the `Axis` input
  socket, matching Blender.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| z_axis 90deg | ![](images/ShaderNodeVectorRotate/z_axis_90deg_bpy.png) | ![](images/ShaderNodeVectorRotate/z_axis_90deg_torch.png) | ![](images/ShaderNodeVectorRotate/z_axis_90deg_diff.png) | 0.0001 | 75.0 | 0.0005 |
| axis_angle (1,1,1) 60deg | ![](images/ShaderNodeVectorRotate/axis_angle_1_1_1_60deg_bpy.png) | ![](images/ShaderNodeVectorRotate/axis_angle_1_1_1_60deg_torch.png) | ![](images/ShaderNodeVectorRotate/axis_angle_1_1_1_60deg_diff.png) | 0.0001 | 74.0 | 0.0005 |
| axis_angle (1,1,1) 60deg invert | ![](images/ShaderNodeVectorRotate/axis_angle_1_1_1_60deg_invert_bpy.png) | ![](images/ShaderNodeVectorRotate/axis_angle_1_1_1_60deg_invert_torch.png) | ![](images/ShaderNodeVectorRotate/axis_angle_1_1_1_60deg_invert_diff.png) | 0.0001 | 74.0 | 0.0005 |
| euler_xyz (0,0,45deg) | ![](images/ShaderNodeVectorRotate/euler_xyz_0_0_45deg_bpy.png) | ![](images/ShaderNodeVectorRotate/euler_xyz_0_0_45deg_torch.png) | ![](images/ShaderNodeVectorRotate/euler_xyz_0_0_45deg_diff.png) | 0.0001 | 75.5 | 0.0005 |
