# ShaderNodeMapRange

**Status:** implemented (pure torch, differentiable).

Remaps an input from a source range `[FromMin, FromMax]` to a target range
`[ToMin, ToMax]`, optionally with a non-linear interpolation curve and output
clamping. Supports the `FLOAT` and `FLOAT_VECTOR` data types.

## Forward

Per component (identical math for the scalar `FLOAT` and per-channel
`FLOAT_VECTOR` paths):

```
factor = (Value - FromMin) / (FromMax - FromMin)   # 0 when FromMax == FromMin

# interpolation_type:
LINEAR        t = factor
SMOOTHSTEP    c = clamp(factor, 0, 1); t = c*c*(3 - 2c)
SMOOTHERSTEP  c = clamp(factor, 0, 1); t = c*c*c*(c*(c*6 - 15) + 10)
STEPPED       t = floor(factor*(Steps + 1)) / Steps   # 0 when Steps <= 0

out = ToMin + t*(ToMax - ToMin)

if clamp:
    out = clamp(out, min(ToMin, ToMax), max(ToMin, ToMax))
```

The clamp uses `min(ToMin, ToMax)` / `max(ToMin, ToMax)` so it behaves correctly
when the target range is inverted (`ToMin > ToMax`).

## Inputs / params

The node carries two parallel families of sockets; `data_type` selects which one
is active. The executor delivers each socket already converted to its declared
type, so the `FLOAT` sockets arrive as `(..., 1)` and the `FLOAT_VECTOR` sockets
as `(..., 3)`.

### `data_type == FLOAT` (output `Result`, scalar `(..., 1)`)

| Name | Socket id | Type | Differentiable | Notes |
|------|-----------|------|----------------|-------|
| Value | `Value` | float (..,1) | yes | value to remap |
| From Min | `From Min` | float (..,1) | yes | source range low |
| From Max | `From Max` | float (..,1) | yes | source range high |
| To Min | `To Min` | float (..,1) | yes | target range low |
| To Max | `To Max` | float (..,1) | yes | target range high |
| Steps | `Steps` | float (..,1) | yes | step count (STEPPED only) |

### `data_type == FLOAT_VECTOR` (output `Vector`, vector `(..., 3)`)

| Name | Socket id | Type | Differentiable | Notes |
|------|-----------|------|----------------|-------|
| Vector | `Vector` | vector (..,3) | yes | value to remap |
| From Min | `From_Min_FLOAT3` | vector (..,3) | yes | source range low |
| From Max | `From_Max_FLOAT3` | vector (..,3) | yes | source range high |
| To Min | `To_Min_FLOAT3` | vector (..,3) | yes | target range low |
| To Max | `To_Max_FLOAT3` | vector (..,3) | yes | target range high |
| Steps | `Steps_FLOAT3` | vector (..,3) | yes | step count (STEPPED only) |

### Properties (baked constants)

| Name | Type | Default | Values |
|------|------|---------|--------|
| `interpolation_type` | enum | `LINEAR` | `LINEAR`, `STEPPED`, `SMOOTHSTEP`, `SMOOTHERSTEP` |
| `clamp` | bool | `True` | clamp output to the target range |
| `data_type` | enum | `FLOAT` | `FLOAT`, `FLOAT_VECTOR` |

## Supported enum modes

All `interpolation_type` modes (`LINEAR`, `STEPPED`, `SMOOTHSTEP`,
`SMOOTHERSTEP`) and both `data_type` modes (`FLOAT`, `FLOAT_VECTOR`) are
implemented.

## Differentiability

`out` is a plain-torch composition of the differentiable inputs (`Value`,
`From*`, `To*`, `Steps`); autograd flows through every path. Following the
project's "plain ops, no smooth surrogates" policy:

- The zero-denominator guard (`FromMax == FromMin`) and the `Steps <= 0` guard
  use `torch.where`, which keeps the graph intact and yields zero gradient on the
  guarded branch.
- `SMOOTHSTEP` / `SMOOTHERSTEP` use `clamp(factor, 0, 1)`: smooth in the interior
  `(0, 1)`, with a sub-gradient at the `0` / `1` kinks.
- `STEPPED` uses `floor`, which is piecewise-constant (zero gradient almost
  everywhere) but does not break the graph.

## Known divergences

- None known. The forward mirrors Blender's Map Range node (Cycles/EEVEE
  `node_map_range`), including the `safe_divide` zero-denominator behavior, the
  `Steps <= 0` guard, the STEPPED quantization `floor(factor*(Steps+1))/Steps`,
  and the inverted-range-aware output clamp.
- When `data_type == FLOAT`, Blender hides the `FLOAT_VECTOR` sockets (and vice
  versa). The tracer still binds the hidden sockets (as parameters/constants),
  but the forward ignores the inactive family, so this has no effect on the
  result.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| linear | ![](images/ShaderNodeMapRange/linear_bpy.png) | ![](images/ShaderNodeMapRange/linear_torch.png) | ![](images/ShaderNodeMapRange/linear_diff.png) | 0.0002 | 71.5 | 0.0005 |
| stepped (4) | ![](images/ShaderNodeMapRange/stepped_4_bpy.png) | ![](images/ShaderNodeMapRange/stepped_4_torch.png) | ![](images/ShaderNodeMapRange/stepped_4_diff.png) | 0.0000 | 99.0 | 0.0000 |
| smoothstep | ![](images/ShaderNodeMapRange/smoothstep_bpy.png) | ![](images/ShaderNodeMapRange/smoothstep_torch.png) | ![](images/ShaderNodeMapRange/smoothstep_diff.png) | 0.0002 | 72.9 | 0.0005 |
| smootherstep | ![](images/ShaderNodeMapRange/smootherstep_bpy.png) | ![](images/ShaderNodeMapRange/smootherstep_torch.png) | ![](images/ShaderNodeMapRange/smootherstep_diff.png) | 0.0002 | 73.2 | 0.0005 |
| inverted 1->0 | ![](images/ShaderNodeMapRange/inverted_1_0_bpy.png) | ![](images/ShaderNodeMapRange/inverted_1_0_torch.png) | ![](images/ShaderNodeMapRange/inverted_1_0_diff.png) | 0.0001 | 76.0 | 0.0003 |
