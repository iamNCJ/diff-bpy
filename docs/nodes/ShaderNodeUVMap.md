# ShaderNodeUVMap

**UV Map** — the named UV layer of the shaded geometry.
Status: implemented.

The node has no inputs. Its single `UV` output is read from the geometry of the
shaded point. We produce the value EEVEE yields on the canonical preview plane
(a flat quad at `z=0` carrying the default UV layer spanning `[0, 1]^2`, an
orthographic camera at `(0, 0, camera_z)` looking `-Z`).

## Outputs

| Output | Canonical-plane value | Source |
| --- | --- | --- |
| `UV` | the UV layer as `(u, v, 0)` | `ctx.uv` padded with a zero z |

The `UV` output is a 3-channel vector `(..., 3)`. On this scene it is identical
to the `UV` output of **Texture Coordinate**.

## Properties

| Property | Type | Default | Effect on the canonical plane |
| --- | --- | --- | --- |
| `from_instancer` | bool | `False` | Read the UV from the instancing object. The canonical plane is not instanced, so this is a no-op. |
| `uv_map` | string | `""` | Name of the UV layer to read. The plane carries a single default UV layer, so any selection resolves to the same `ctx.uv`. |

`uv_map` is a non-numeric (string) property and is therefore not baked into
`props` by the tracer; the forward ignores both properties.

## Differentiability

The node carries no optimizable parameters. The two UV channels are forwarded
straight from `ctx.uv`, so gradients flow through them unchanged (identity
Jacobian); the appended `z` channel is a constant zero with no gradient. A
float64 `gradcheck` on a leaf `uv` tensor verifies this passthrough.

## Divergences from EEVEE

None on the canonical plane. The plane has a single default UV layer that spans
`[0, 1]^2`, so neither `uv_map` (layer selection) nor `from_instancer`
(instancing) changes the result, and the output matches EEVEE to render
precision (interior max abs diff `<= 5e-3`). A scene with multiple named UV
layers or instanced geometry would require those layers in the
`ShadingContext`, which the canonical scene does not carry.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| uv | ![](images/ShaderNodeUVMap/uv_bpy.png) | ![](images/ShaderNodeUVMap/uv_torch.png) | ![](images/ShaderNodeUVMap/uv_diff.png) | 0.0001 | 73.3 | 0.0005 |
