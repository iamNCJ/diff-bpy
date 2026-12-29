# ShaderNodeVectorTransform

## Status

Implemented and aligned with Blender 5.0 EEVEE on the canonical flat-plane
scene. The value-preview alignment is **exact** (max abs diff 0.000000 over the
2px-cropped interior for every tested space conversion).

Module: `diff_bpy/nodes/vector_transform.py`
Tests:  `tests/nodes/test_vector_transform.py`

## Forward

Converts a vector between the WORLD / OBJECT / CAMERA coordinate spaces. The
transform is composed as

```
out = (world <- to)^-1  @  (world <- from)  @  v
```

i.e. the input (expressed in `from` space) is first lifted to world space using
the `from` matrix, then projected into the `to` space using the inverse of the
`to` matrix. How the matrix acts depends on `vector_type`:

| vector_type | translation? | linear map | post-process |
| --- | --- | --- | --- |
| `POINT`  | yes | `L_to^-1 @ L_from` | -- |
| `VECTOR` | no  | `L_to^-1 @ L_from` | -- |
| `NORMAL` | no  | `L_to^-1T @ L_fromT` (inverse-transpose) | re-normalize (safe) |

### Assumed scene matrices (canonical flat plane)

The node needs the object and camera matrices, which the traced material does
not carry; they are baked from `diff_bpy.scene.CanonicalScene`:

```
M_obj_world  = I                              # object -> world  (plane at origin, identity)
M_world_obj  = I                              # world  -> object
M_cam_world  = diag(1,1,-1), t = (0,0,+cam_z) # camera -> world
M_world_cam  = diag(1,1,-1), t = (0,0,-cam_z) # world  -> camera (view matrix)
```

with `cam_z = 3.0`. The object (plane) is created with `bpy.data.objects.new`
and never transformed, so its world matrix is the identity: **OBJECT == WORLD**
in this scene.

The CAMERA matrix was recovered empirically against EEVEE. A world point
`(x, y, z)` transforms to camera space as `(x, y, cam_z - z)`, and a world
*vector* `(x, y, z)` to `(x, y, -z)`. That is the view matrix
`diag(1,1,-1) @ T(0,0,-cam_z)`: the linear part flips Z (camera space is
right-handed with the camera looking down +Z, so a point in front has positive
z equal to its distance from the lens), and the translation places the camera at
the origin. This was verified pixel-exactly in the alignment test.

## Inputs / params and differentiability

| name | kind | identifier | differentiable | notes |
| --- | --- | --- | --- | --- |
| Vector | input socket (vector) | `Vector` | yes | the value to transform; defaults to (0,0,0) if unlinked |
| vector_type | enum prop | `vector_type` | n/a (baked) | `POINT` / `VECTOR` / `NORMAL` |
| convert_from | enum prop | `convert_from` | n/a (baked) | `WORLD` / `OBJECT` / `CAMERA` |
| convert_to | enum prop | `convert_to` | n/a (baked) | `WORLD` / `OBJECT` / `CAMERA` |

Output: `Vector` (vector).

The forward is plain torch and fully differentiable in the `Vector` input
(linear maps plus translation). The only non-smooth point is the `NORMAL`
re-normalization at the zero vector, which is guarded to return the zero vector
(`safe_normalize`, matching Blender) and so has a well-defined gradient
everywhere except exactly at the cusp. The three enum properties are constants
baked at trace time and are not optimizable (a known limitation shared by all
property-valued node settings).

## Divergences

- **Scene matrices are baked, not traced.** The object and camera matrices come
  from `CanonicalScene` rather than from the traced material. For a scene with a
  rotated/scaled object or a non-axis-aligned camera the formulas are identical
  but would need the corresponding non-identity matrices, which the current
  tracer does not expose. On the canonical scene this is exact.
- **OBJECT collapses to WORLD** because the canonical plane has the identity
  world matrix. Conversions between OBJECT and WORLD are therefore the identity.
- No screen-space, CIE-color, or light-distance data is involved, so there is no
  fundamental obstacle to an exact match -- and none was observed.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| VECTOR world->world | ![](images/ShaderNodeVectorTransform/vector_world_world_bpy.png) | ![](images/ShaderNodeVectorTransform/vector_world_world_torch.png) | ![](images/ShaderNodeVectorTransform/vector_world_world_diff.png) | 0.0001 | 73.3 | 0.0005 |
| VECTOR world->camera (decoded) | ![](images/ShaderNodeVectorTransform/vector_world_camera_decoded_bpy.png) | ![](images/ShaderNodeVectorTransform/vector_world_camera_decoded_torch.png) | ![](images/ShaderNodeVectorTransform/vector_world_camera_decoded_diff.png) | 0.0001 | 75.3 | 0.0003 |
| POINT world->camera (decoded) | ![](images/ShaderNodeVectorTransform/point_world_camera_decoded_bpy.png) | ![](images/ShaderNodeVectorTransform/point_world_camera_decoded_torch.png) | ![](images/ShaderNodeVectorTransform/point_world_camera_decoded_diff.png) | 0.0001 | 75.3 | 0.0003 |
| NORMAL world->camera (decoded) | ![](images/ShaderNodeVectorTransform/normal_world_camera_decoded_bpy.png) | ![](images/ShaderNodeVectorTransform/normal_world_camera_decoded_torch.png) | ![](images/ShaderNodeVectorTransform/normal_world_camera_decoded_diff.png) | 0.0002 | 72.5 | 0.0005 |
