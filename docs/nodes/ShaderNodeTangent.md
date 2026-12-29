# ShaderNodeTangent

Tangent input node. Outputs a per-pixel tangent vector used to orient
anisotropic shading and tangent-space effects.

## Outputs

| Identifier | Type   | Description |
| ---------- | ------ | ----------- |
| `Tangent`  | Vector | Per-pixel tangent (unit length, except at the radial singularity). |

This node has **no inputs**; `inputs` is ignored by the forward.

## Properties

| Identifier       | Type | Default  | Values             | Meaning |
| ---------------- | ---- | -------- | ------------------ | ------- |
| `direction_type` | enum | `RADIAL` | `RADIAL`, `UV_MAP` | How the tangent is constructed. |
| `axis`           | enum | `Z`      | `X`, `Y`, `Z`      | Axis for the `RADIAL` construction. |
| `uv_map`         | str  | `""`     | (UV map name)      | UV map for `UV_MAP`; the active map when empty. |

## Semantics on the canonical flat plane

The canonical scene is a flat plane at `z = 0`, world normal `+Z`, with the UV
map sending U/V in `[0, 1]` to world X/Y, and `generated` coordinates in
`[0, 1]` (the degenerate z extent maps to `0.5`).

### `UV_MAP`

The tangent follows increasing U of the UV map. On the flat plane the U axis
maps to world `+X`, so the tangent is the constant vector

```
Tangent = (1, 0, 0)
```

Fed into `Emission.Color` this renders as pure red `(1, 0, 0)` over the whole
plane, which EEVEE reproduces exactly.

### `RADIAL`

Following Blender's construction (Cycles `svm_tangent`, EEVEE GPU shader), the
raw radial vector is derived from the `generated` coordinate, offset by the
`0.5` object centre, as the tangent to circles about `axis`:

| axis | raw radial vector            |
| ---- | ---------------------------- |
| `X`  | `(0, -(g.z-0.5), (g.y-0.5))` |
| `Y`  | `(-(g.z-0.5), 0, (g.x-0.5))` |
| `Z`  | `(-(g.y-0.5), (g.x-0.5), 0)` |

The raw vector is then orthonormalized against the surface normal `N`:

```
B = normalize(cross(T_raw, N))
Tangent = normalize(cross(N, B))
```

On the plane (`N = +Z`) the default `axis = Z` reduces to
`normalize((-(g.y-0.5), (g.x-0.5), 0))`. This is the freshly-created node's
output and varies across the surface. At the object centre on the chosen axis
the raw vector is zero (singularity); the safe normalization returns
`(0, 0, 0)` there.

## Differentiability

The output is a pure-torch function of `ctx.generated` (for `RADIAL`) and is
differentiable away from the radial singularity; a float64 `gradcheck` covers
the `RADIAL` path. `UV_MAP` returns a constant and carries no gradient.

## Alignment

`UV_MAP` aligns with EEVEE to `atol <= 5e-3` (constant `+X`). `RADIAL` follows
Blender's documented construction; the bpy preview test asserts the `UV_MAP`
case and reports the measured gap if it ever drifts.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| RADIAL Z (raw) | ![](images/ShaderNodeTangent/radial_z_raw_bpy.png) | ![](images/ShaderNodeTangent/radial_z_raw_torch.png) | ![](images/ShaderNodeTangent/radial_z_raw_diff.png) | 0.0001 | 77.0 | 0.0005 |
| RADIAL Z (T*0.5+0.5 decoded) | ![](images/ShaderNodeTangent/radial_z_t_0_5_0_5_decoded_bpy.png) | ![](images/ShaderNodeTangent/radial_z_t_0_5_0_5_decoded_torch.png) | ![](images/ShaderNodeTangent/radial_z_t_0_5_0_5_decoded_diff.png) | 0.0001 | 75.4 | 0.0005 |
| RADIAL X (decoded) | ![](images/ShaderNodeTangent/radial_x_decoded_bpy.png) | ![](images/ShaderNodeTangent/radial_x_decoded_torch.png) | ![](images/ShaderNodeTangent/radial_x_decoded_diff.png) | 0.5000 | 6.0 | 0.5000 |
| UV_MAP (decoded) | ![](images/ShaderNodeTangent/uv_map_decoded_bpy.png) | ![](images/ShaderNodeTangent/uv_map_decoded_torch.png) | ![](images/ShaderNodeTangent/uv_map_decoded_diff.png) | 0.0000 | 99.0 | 0.0000 |
