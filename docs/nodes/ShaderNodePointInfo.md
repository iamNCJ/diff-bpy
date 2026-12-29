# Point Info (`ShaderNodePointInfo`)

Exposes per-point attributes of a **point-cloud** geometry. When a material is
shaded on the points of a point cloud, each point shades with its own position,
radius, and a stable per-point random value.

## Outputs

| Socket     | Type   | Meaning                              |
| ---------- | ------ | ------------------------------------ |
| `Position` | vector | World position of the point          |
| `Radius`   | float  | Radius of the point                  |
| `Random`   | float  | Stable per-point random value        |

There are no inputs and no node properties.

The node's default output is `Position`.

## Behavior on the canonical preview plane

The diff-bpy preview scene is a single flat plane mesh with **no point cloud**.
With no point data bound, Blender/EEVEE returns the default for every socket,
which is **0** for all of them:

- `Position = (0, 0, 0)`
- `Radius = 0`
- `Random = 0`

Accordingly, this node's forward ignores its (empty) inputs, reads no geometry
from the shading context, and emits pixel-constant zeros. The vector output is
shaped `(..., 3)` and the scalar outputs `(..., 1)`, broadcast across the pixel
grid and matched to the context's dtype/device (taken from `ctx.position`).

## Differentiability

Every output is a constant `0` and the node has no inputs, so there is no
parameter or input with respect to which a gradient could flow. The outputs are
plain (non-grad) zero tensors (`requires_grad is False`, `grad_fn is None`) and
never break an autograd graph that consumes them. A `gradcheck` is therefore not
applicable; the unit tests instead assert the constant values, the channel/grid
shapes, dtype/device inheritance, and the absence of an autograd path.

## Alignment with EEVEE

Because all outputs are exact constants, routing any output (e.g. `Position`)
through an Emission shader produces a uniform black image that matches the EEVEE
oracle on the canonical scene to tight tolerance (`atol <= 5e-3`). This is exact
rather than approximate: a scene with no point cloud has no point data for EEVEE
to read either, so both sides agree on the zero defaults.

## Limitations

Real point attributes (nonzero `Position`, `Radius`, `Random`) only appear when
the material is shaded on an actual point cloud. The canonical single-plane mesh
scene has none, so this node is only meaningful here in its zero-default limit.
Supporting live point data would require a scene that carries a point cloud and
per-point attribute plumbing, which is out of scope for the flat-plane preview.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Position (0,0,0) | ![](images/ShaderNodePointInfo/position_0_0_0_bpy.png) | ![](images/ShaderNodePointInfo/position_0_0_0_torch.png) | ![](images/ShaderNodePointInfo/position_0_0_0_diff.png) | 0.0000 | 99.0 | 0.0000 |
| Radius (0) | ![](images/ShaderNodePointInfo/radius_0_bpy.png) | ![](images/ShaderNodePointInfo/radius_0_torch.png) | ![](images/ShaderNodePointInfo/radius_0_diff.png) | 0.0000 | 99.0 | 0.0000 |
| Random (0) | ![](images/ShaderNodePointInfo/random_0_bpy.png) | ![](images/ShaderNodePointInfo/random_0_torch.png) | ![](images/ShaderNodePointInfo/random_0_diff.png) | 0.0000 | 99.0 | 0.0000 |
