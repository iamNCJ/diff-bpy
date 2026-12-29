# ShaderNodeMapping (Vector Mapping)

**Status:** Implemented. All four `vector_type` modes; verified against an
independent numpy reference (and Blender `mathutils.Euler('XYZ')`) to machine
precision and gradchecked. EEVEE alignment test written (bpy-marked).

Module: `diff_bpy/nodes/mapping.py` Tests: `tests/nodes/test_mapping.py`

## Summary

Applies an affine transform (location / Euler-XYZ rotation / scale) to a vector
field. Mirrors Blender's EEVEE/Cycles Mapping node
(`gpu_shader_material_mapping.glsl`, `node_mapping.osl`).

## Sockets

| Socket | Identifier | Type | Channels | Default | Differentiable |
| --- | --- | --- | --- | --- | --- |
| Vector (in) | `Vector` | vector | `(...,3)` | `(0,0,0)` | yes |
| Location (in) | `Location` | vector | `(...,3)` | `(0,0,0)` | yes |
| Rotation (in) | `Rotation` | vector | `(...,3)` | `(0,0,0)` | yes |
| Scale (in) | `Scale` | vector | `(...,3)` | `(1,1,1)` | yes |
| Vector (out) | `Vector` | vector | `(...,3)` | -- | -- |

`Rotation` is interpreted as Euler XYZ angles in radians. All inputs are vector
sockets and are differentiable by default (per the schema rule). Every input may
itself be a spatial `(H,W,3)` field (driven by another node), including the
rotation; the rotation matrix is built per pixel from `sin`/`cos`, so the result
broadcasts whether operands are `(3,)` constants or `(H,W,3)` fields.

## Properties

| Property | Type | Options | Default |
| --- | --- | --- | --- |
| `vector_type` | enum | `POINT`, `TEXTURE`, `VECTOR`, `NORMAL` | `POINT` |

Baked as a constant (chooses the formula). All four options are supported.

## Forward formulas

The Euler-XYZ rotation matrix applies X, then Y, then Z:

```
R = Rz(rz) @ Ry(ry) @ Rx(rx)
```

with `*` element-wise on vec3, `safe_div(a,b)` returning 0 where `b == 0`:

| Mode | Output |
| --- | --- |
| `POINT` | `R @ (Vector * Scale) + Location` |
| `VECTOR` | `R @ (Vector * Scale)` (no translation) |
| `TEXTURE` | `safe_div(R^T @ (Vector - Location), Scale)` (inverse transform) |
| `NORMAL` | `normalize(R @ safe_div(Vector, Scale))` |

`NORMAL` normalization is itself a `safe_div` by the vector length, so a
zero-length result stays zero (matching Blender's `safe_normalize`).

## Differentiability

Plain torch ops throughout; the autograd graph is intact for all four
differentiable inputs.

* `sin`/`cos` of the rotation, the matrix products, the element-wise
  scale/translate, and the `NORMAL` `vector_norm` are all smooth.
* `safe_div` is implemented with `torch.where` guarding the divide-by-zero. On
  the active branch (`b != 0`) the gradient is the ordinary quotient gradient;
  where `b == 0` the output is a constant `0` (zero gradient), graph intact.
* `gradcheck` passes for `POINT`, `TEXTURE`, and `NORMAL` (float64 CPU) with
  inputs kept away from the `scale == 0` / zero-length cusps.

## Known divergences from Blender

* **Divide-by-zero.** `TEXTURE` and `NORMAL` divide by `Scale` (and `NORMAL`
  additionally by the result length). Following Blender's `safe_divide`, a zero
  denominator yields `0` for that component rather than NaN/Inf. At exactly
  `scale == 0` the gradient is `0`, which differs from the true (undefined)
  derivative; this only affects the measure-zero set where a scale component is
  precisely zero.
* **`NORMAL` direction only.** As in Blender, `NORMAL` ignores `Location` and
  outputs a unit vector (length information is discarded).
* No other intended divergences: the math matches the Euler-XYZ definition and
  Blender's per-mode formulas to machine precision in tests.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| point identity | ![](images/ShaderNodeMapping/point_identity_bpy.png) | ![](images/ShaderNodeMapping/point_identity_torch.png) | ![](images/ShaderNodeMapping/point_identity_diff.png) | 0.0001 | 73.3 | 0.0005 |
| point rot-z 45deg | ![](images/ShaderNodeMapping/point_rot_z_45deg_bpy.png) | ![](images/ShaderNodeMapping/point_rot_z_45deg_torch.png) | ![](images/ShaderNodeMapping/point_rot_z_45deg_diff.png) | 0.0001 | 77.1 | 0.0005 |
| point scale 2x | ![](images/ShaderNodeMapping/point_scale_2x_bpy.png) | ![](images/ShaderNodeMapping/point_scale_2x_torch.png) | ![](images/ShaderNodeMapping/point_scale_2x_diff.png) | 0.0001 | 76.3 | 0.0005 |
| texture inverse | ![](images/ShaderNodeMapping/texture_inverse_bpy.png) | ![](images/ShaderNodeMapping/texture_inverse_torch.png) | ![](images/ShaderNodeMapping/texture_inverse_diff.png) | 0.0000 | 81.8 | 0.0002 |
| vector rot-z 90deg | ![](images/ShaderNodeMapping/vector_rot_z_90deg_bpy.png) | ![](images/ShaderNodeMapping/vector_rot_z_90deg_torch.png) | ![](images/ShaderNodeMapping/vector_rot_z_90deg_diff.png) | 0.0001 | 76.3 | 0.0005 |
