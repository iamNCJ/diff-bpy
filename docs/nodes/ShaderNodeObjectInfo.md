# ShaderNodeObjectInfo

## Status

Implemented and aligned. Forward: `diff_bpy/nodes/object_info.py`
(`@register("ShaderNodeObjectInfo")`). Tests: `tests/nodes/test_object_info.py`.

The non-bpy suite (pure-torch known values, channel shapes, dtype/device
inheritance, and the no-grad constant check) passes. The five constant outputs
(`Location`, `Color`, `Alpha`, `Object Index`, `Material Index`) pass their
`@pytest.mark.bpy` EEVEE value-preview alignment cases with interior max abs
diff well under the `5e-3` tolerance, and `Random` aligns too (the per-object-name
hash, ~9e-5 — see Notes).

There is no differentiable output, so there is no gradcheck: every output is a
baked per-object constant on the canonical scene.

## Semantics

The *Object Info* node exposes attributes of the object the shader runs on. It
has **no input sockets and no properties**. The canonical preview scene is a
single flat plane (`diffbpy_plane`) at the world origin with default object and
material data, so each output reduces to its Blender default:

| Output           | Type   | Canonical value | Source                                  |
| ---------------- | ------ | --------------- | --------------------------------------- |
| `Location`       | vector | `(0, 0, 0)`     | object origin in world space            |
| `Color`          | rgba   | `(1, 1, 1)`     | `object.color` default                  |
| `Alpha`          | float  | `1`             | alpha channel of `object.color`         |
| `Object Index`   | float  | `0`             | `object.pass_index` default             |
| `Material Index` | float  | `0`             | `material.pass_index` default           |
| `Random`         | float  | `0.22006`       | per-object-name hash (`diffbpy_plane`)  |

These were confirmed against Blender 5.0.1 EEVEE on the canonical plane by
routing each output through `Emission.Color`: `Location` renders black
`(0,0,0)`, `Color`/`Alpha` render white `(1,1,1)`, and both index outputs render
black `(0,0,0)`.

## Forward

```text
Location       = (0, 0, 0)          # (...,3) constant, object origin
Color          = (1, 1, 1)          # (...,3) constant, object.color
Alpha          = 1                  # (...,1) constant
Object Index   = 0                  # (...,1) constant
Material Index = 0                  # (...,1) constant
Random         = 0.22006            # (...,1) per-object-name hash (see Notes)
```

The constants inherit the `ShadingContext`'s dtype/device (falling back to
float32/CPU when `ctx is None`), so they compose cleanly with spatially-varying
fields downstream. They carry no `grad_fn` and never break the autograd graph.

## Inputs / parameters and differentiability

The node takes no inputs and exposes no parameters. Every output is a baked
constant on the canonical scene, hence **none are differentiable**. A downstream
differentiable node receives these constants unchanged.

## Notes

* **`Random` is a per-object hash.** Blender derives this output from a hash of
  the object *name* (Blender 5.0 `draw_handle.hh::ObjectRef::random`):
  `BLI_hash_int_2d(BLI_hash_string(name), 0) / 0xFFFFFFFF`. The hash is
  reproduced bpy-free in `nodes/_context.py::object_random` and supplied to the
  node via `ShadingContext.object_random` (computed by `make_plane_context` from
  the object name, default `"diffbpy_plane"` → `0.22006`); EEVEE renders
  `0.21997`, so the forward matches to ~9e-5. With no context (`ctx is None`) the
  node falls back to `0.0`. The value is per *object*, so a differently named
  object hashes differently — the context carries the name, the core never
  imports bpy. All other outputs are canonical-scene constants.

* **`Location` is the object origin, not the surface position.** This is the
  documented Blender behavior (`Object Info > Location` is the object's world
  origin, distinct from `Geometry > Position` / `Texture Coordinate > Object`).
  On the canonical scene the plane's origin is `(0, 0, 0)`, so the output is
  uniformly black; it would not track per-pixel surface position even on a
  translated object.

* **Object/Material color and indices reflect the canonical scene's defaults.**
  A scene that sets `object.color`, `object.pass_index`, or `material.pass_index`
  would produce different (still constant) values; this forward targets the
  canonical preview scene and bakes its defaults.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Location -> (0,0,0) | ![](images/ShaderNodeObjectInfo/location_0_0_0_bpy.png) | ![](images/ShaderNodeObjectInfo/location_0_0_0_torch.png) | ![](images/ShaderNodeObjectInfo/location_0_0_0_diff.png) | 0.0000 | 99.0 | 0.0000 |
| Color -> (1,1,1) | ![](images/ShaderNodeObjectInfo/color_1_1_1_bpy.png) | ![](images/ShaderNodeObjectInfo/color_1_1_1_torch.png) | ![](images/ShaderNodeObjectInfo/color_1_1_1_diff.png) | 0.0000 | 99.0 | 0.0000 |
| Alpha -> 1 | ![](images/ShaderNodeObjectInfo/alpha_1_bpy.png) | ![](images/ShaderNodeObjectInfo/alpha_1_torch.png) | ![](images/ShaderNodeObjectInfo/alpha_1_diff.png) | 0.0000 | 99.0 | 0.0000 |
| Random -> 0.22 (object hash) | ![](images/ShaderNodeObjectInfo/random_0_22_object_hash_bpy.png) | ![](images/ShaderNodeObjectInfo/random_0_22_object_hash_torch.png) | ![](images/ShaderNodeObjectInfo/random_0_22_object_hash_diff.png) | 0.0001 | 80.5 | 0.0001 |
