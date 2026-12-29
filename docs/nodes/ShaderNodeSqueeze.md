# ShaderNodeSqueeze

## Status

Implemented (pure-torch forward, fully differentiable). The value-preview
alignment with the Blender 5.0.1 EEVEE oracle is **tight**: measured max abs
diff <= ~0.0025 across all variations (well under the 5e-3 assertion) -- the node
is an exact analytic logistic identical in EEVEE and Cycles.

- Module: `diff_bpy/nodes/squeeze.py`
- Tests: `tests/nodes/test_squeeze.py`
- Auto-registered via the `diff_bpy.nodes` package import (`@register`).

## Forward

The Squeeze node is a legacy logistic (sigmoid) shaping node. It maps an input
scalar through a sigmoid whose steepness is set by `Width` and whose inflection
point is set by `Center`:

```
output = 1 / (1 + exp(-((Value - Center) * Width)))
```

We implement this as `torch.sigmoid((value - center) * width)`, which is exactly
`1/(1+exp(-x))` and numerically stable.

### Sign / order verification

The task brief quoted `1/(1+exp(-((Value + Center) * Width)))`. The canonical
Blender 5.0 source uses a **minus** in front of `Center`, and both backends
agree:

- EEVEE GLSL (`gpu_shader_material_squeeze.glsl`):

  ```glsl
  void node_squeeze(float val, float width, float center, out float outval)
  {
    outval = 1.0 / (1.0 + exp(-((val - center) * width)));
  }
  ```

- Cycles / CPU multi-function (`node_shader_squeeze.cc`):

  ```cpp
  return 1.0f / (1.0f + std::exp(-((val - center) * width)));
  ```

We follow the Blender source (`Value - Center`) so the value preview matches the
EEVEE oracle (which it does, to ~5e-4).

## Inputs / parameters and differentiability

| Socket identifier | Role   | Type   | Default | Differentiable |
|-------------------|--------|--------|---------|----------------|
| `Value`           | val    | scalar | 0.0     | yes            |
| `Width`           | Width  | scalar | 1.0     | yes            |
| `Center`          | Center | scalar | 0.0     | yes            |

Output:

| Output identifier | Type   |
|-------------------|--------|
| `Value`           | scalar |

The node has **no node-level properties** (`props` is always empty). The output
is smooth and differentiable everywhere with respect to all three inputs; the
formula itself is already smooth, so no surrogate is used and the autograd graph
is exact. Gradients are verified by `torch.autograd.gradcheck` (float64, CPU).

Behavioural notes:
- At `Value == Center` the output is exactly `0.5` for any `Width`.
- For `Width > 0` the output is strictly increasing in `Value` and bounded in
  the open interval `(0, 1)`.
- `Width < 0` mirrors the response about `Center` (decreasing); `Width == 0`
  collapses to a constant `0.5`.

## Divergences

- **None for the core math.** EEVEE and Cycles use the identical formula we
  implement, so the value-preview alignment is tight (measured ~5e-4 max abs
  diff; the alignment test asserts `atol <= 5e-3`).
- The alignment material drives the node from `TexCoord.Generated` (a vector)
  into the scalar `Value` socket. This relies on the implicit vector->value
  socket conversion (component averaging), which matches Blender's vector->value
  conversion. This was confirmed empirically: the torch pipeline output equals
  `sigmoid((mean(u, v, 0.5) - center) * width)`.
- The Squeeze node holds no constants in node properties or output-socket
  defaults, so there is no "tracer cannot see the constant" limitation here; all
  three inputs are real sockets and are optimizable -- when left unlinked their
  baked socket defaults flow through as differentiable tensors.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| width=1, center=0 | ![](images/ShaderNodeSqueeze/width_1_center_0_bpy.png) | ![](images/ShaderNodeSqueeze/width_1_center_0_torch.png) | ![](images/ShaderNodeSqueeze/width_1_center_0_diff.png) | 0.0002 | 70.9 | 0.0005 |
| width=5, center=0.5 | ![](images/ShaderNodeSqueeze/width_5_center_0_5_1_bpy.png) | ![](images/ShaderNodeSqueeze/width_5_center_0_5_1_torch.png) | ![](images/ShaderNodeSqueeze/width_5_center_0_5_1_diff.png) | 0.0002 | 73.5 | 0.0005 |
| width=10, center=0.5 | ![](images/ShaderNodeSqueeze/width_10_center_0_5_bpy.png) | ![](images/ShaderNodeSqueeze/width_10_center_0_5_torch.png) | ![](images/ShaderNodeSqueeze/width_10_center_0_5_diff.png) | 0.0001 | 73.8 | 0.0005 |
| width=-5, center=0.5 | ![](images/ShaderNodeSqueeze/width_5_center_0_5_2_bpy.png) | ![](images/ShaderNodeSqueeze/width_5_center_0_5_2_torch.png) | ![](images/ShaderNodeSqueeze/width_5_center_0_5_2_diff.png) | 0.0002 | 73.5 | 0.0005 |
