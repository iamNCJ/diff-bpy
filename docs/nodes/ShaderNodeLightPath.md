# ShaderNodeLightPath

Blender's **Light Path** node reports information about the ray currently being
shaded. It has **no inputs** and **no properties**; it produces a set of scalar
outputs describing the ray type, recursion depths and the ray length.

## Outputs

All outputs are scalars (diff-bpy value model: scalar shape `(..., 1)`).

| Identifier            | Flat-plane value | Notes |
|-----------------------|------------------|-------|
| `Is Camera Ray`       | `1.0`            | Every fragment is hit by the primary camera ray. |
| `Is Shadow Ray`       | `0.0`            | No shadow rays during surface shading. |
| `Is Diffuse Ray`      | `0.0`            | No diffuse-bounce rays. |
| `Is Glossy Ray`       | `0.0`            | No glossy-bounce rays. |
| `Is Singular Ray`     | `0.0`            | No singular (sharp) rays. |
| `Is Reflection Ray`   | `0.0`            | No reflection rays. |
| `Is Transmission Ray` | `0.0`            | No transmission rays. |
| `Is Volume Scatter Ray` | `0.0`          | No volume-scatter rays. |
| `Ray Length`          | `|camera - P|`   | Distance from the camera to the shading point `P`. |
| `Ray Depth`           | `0.0`            | Primary ray: zero bounces so far. |
| `Diffuse Depth`       | `0.0`            | No diffuse bounces. |
| `Glossy Depth`        | `0.0`            | No glossy bounces. |
| `Transparent Depth`   | `0.0`            | No transparent bounces. |
| `Transmission Depth`  | `0.0`            | No transmission bounces. |
| `Portal Depth`        | `0.0`            | No portal bounces. |

## Flat-plane semantics

The diff-bpy canonical scene is a flat plane at `z = 0` shaded by an
orthographic camera placed at `(0, 0, 3)` looking down `-Z`. Under this setup the
only ray that reaches the surface is the **primary camera ray**, so the
classification flags collapse to `Is Camera Ray = 1` with every other `Is *`
flag at `0`, and every depth/bounce counter is `0` (no bounces have happened at
the point of surface shading).

`Ray Length` is the Euclidean distance from the camera origin `(0, 0, 3)` to the
world-space shading point `P = ctx.position`:

```
Ray Length = || ctx.position - (0, 0, 3) ||
```

For a point at the plane center (the origin) this evaluates to `3.0`.

## Differentiability

`Ray Length` is differentiable with respect to the shading position and the
gradient flows through the L2 norm. All remaining outputs are scene-independent
constants and carry no gradient. A float64 `gradcheck` covers `Ray Length`.

## Alignment

Driving `Ray Length` into an Emission color and comparing the diff-bpy value
preview against `oracle.render_material` over a 2px crop is the alignment test
(`tests/nodes/test_light_path.py::test_light_path_value_preview_alignment`,
`@pytest.mark.bpy`). The constant flag/depth outputs are exact by construction;
`Ray Length` matches the orthographic camera distance used by the oracle scene.

## Implementation notes

- The node ignores `inputs` and `props`.
- Constant outputs are materialized as `(..., 1)` fields broadcast to the batch
  shape of `ctx.position`, preserving its `dtype` and `device`.
- This is the flat-plane limit of the Light Path node; in a full path tracer the
  flags and depths vary per bounce. EEVEE / value-preview surface shading only
  ever sees the primary camera ray here, so this limit is exact for the canonical
  scene.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Is Camera Ray (=1) | ![](images/ShaderNodeLightPath/is_camera_ray_1_bpy.png) | ![](images/ShaderNodeLightPath/is_camera_ray_1_torch.png) | ![](images/ShaderNodeLightPath/is_camera_ray_1_diff.png) | 0.0000 | 99.0 | 0.0000 |
| Is Shadow Ray (=0) | ![](images/ShaderNodeLightPath/is_shadow_ray_0_bpy.png) | ![](images/ShaderNodeLightPath/is_shadow_ray_0_torch.png) | ![](images/ShaderNodeLightPath/is_shadow_ray_0_diff.png) | 0.0000 | 99.0 | 0.0000 |
| Ray Length (gradient) | ![](images/ShaderNodeLightPath/ray_length_gradient_bpy.png) | ![](images/ShaderNodeLightPath/ray_length_gradient_torch.png) | ![](images/ShaderNodeLightPath/ray_length_gradient_diff.png) | 0.0000 | 99.0 | 0.0000 |
| Ray Depth (=0) | ![](images/ShaderNodeLightPath/ray_depth_0_bpy.png) | ![](images/ShaderNodeLightPath/ray_depth_0_torch.png) | ![](images/ShaderNodeLightPath/ray_depth_0_diff.png) | 0.0000 | 99.0 | 0.0000 |
