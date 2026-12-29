# Color Attribute (`ShaderNodeVertexColor`)

Reads a named **color attribute** layer (formerly "vertex color") from the mesh
and exposes it as a color plus a separate alpha channel.

## Sockets

| Direction | Identifier | Type  | Notes |
|-----------|------------|-------|-------|
| Output    | `Color`    | rgba  | The sampled color attribute (default output). |
| Output    | `Alpha`    | float | The alpha channel of the color attribute. |

The node has **no inputs**. The layer to sample is chosen by the node's
`layer_name` property in Blender; the schema exposes no differentiable props.

## Behaviour on the canonical plane

The canonical preview plane has no painted color attribute and no attribute
layer matching any requested name. Sampling a **missing** color attribute in
Blender/EEVEE returns the renderer default — opaque black:

```
Color = (0, 0, 0)
Alpha = 1
```

The forward returns these constants and ignores `inputs` and `ctx`. If a future
tracer surfaces real attribute data as constants (`props["__color__"]`,
`props["__alpha__"]`), those values are used instead, keeping the node correct
once color-attribute data is available.

## Differentiability

On this scene the outputs are constants (zero Jacobian), so there is **no
differentiable path** and no gradcheck. The node becomes differentiable only if
attribute data is provided as a parameter by the tracer.

## Alignment

**Exact match** (plain passing assert). Our forward treats an unbound layer as
the renderer default (opaque black), and an empty `layer_name` falls back to the
active render color attribute (Blender source:
`node_shader_vertex_color.cc` → `GPU_attribute_default_color`). The canonical
plane carries no color attribute, so EEVEE samples a missing attribute and
renders opaque black `(0, 0, 0, 1)` — identical to our constants. The bpy
value-preview test measures an interior max difference of `0.0` and asserts
`max_diff <= 1e-4` (the margin only covers EXR rounding). This was previously a
surprised xpass and is now a regular passing assert.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| color (unnamed) | ![](images/ShaderNodeVertexColor/color_unnamed_bpy.png) | ![](images/ShaderNodeVertexColor/color_unnamed_torch.png) | ![](images/ShaderNodeVertexColor/color_unnamed_diff.png) | 0.0000 | 99.0 | 0.0000 |
| color (named 'Col') | ![](images/ShaderNodeVertexColor/color_named_col_bpy.png) | ![](images/ShaderNodeVertexColor/color_named_col_torch.png) | ![](images/ShaderNodeVertexColor/color_named_col_diff.png) | 0.0000 | 99.0 | 0.0000 |
| alpha | ![](images/ShaderNodeVertexColor/alpha_bpy.png) | ![](images/ShaderNodeVertexColor/alpha_torch.png) | ![](images/ShaderNodeVertexColor/alpha_diff.png) | 0.0000 | 99.0 | 0.0000 |
