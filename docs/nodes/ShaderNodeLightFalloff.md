# ShaderNodeLightFalloff

## Status

Implemented (surface-shader semantics). Pure-torch forward, fully differentiable
in `Strength`. Value-preview alignment with EEVEE is **tight** (measured max abs
diff ~1e-4): empirically EEVEE renders the `Quadratic` output as the `Strength`
pass-through on the canonical surface plane, matching this forward. See
"Divergences".

## Forward

The Light Falloff node reshapes a light's strength by distance, letting an artist
blend the physical inverse-square falloff toward linear or constant. It is meant
to be wired into a light's strength, where a *light distance* term is available.

In a plain **surface** shader there is no associated light ray and therefore no
distance term. Blender's GPU implementation (`gpu_shader_material.glsl` ->
`node_light_falloff`) handles this directly:

```glsl
void node_light_falloff(float strength, float smoothi,
                        out float quadratic, out float linear, out float constant)
{
  quadratic = strength;
  linear = strength;
  constant = strength;
}
```

so all three outputs collapse to the input `Strength` and `Smooth` has no effect.
This forward reproduces that exactly:

```
Quadratic = Linear = Constant = Strength
```

`Smooth` is accepted and kept attached to the autograd graph (with a zero-valued
contribution) so a differentiable `Smooth` input is never silently dropped, but
it does not change the numeric result, matching Blender.

### Physical falloff (documented, not implemented here)

When a real light distance `d` is available (Cycles, or EEVEE inside the light
loop), the node computes, with strength `s` and smoothing `b`:

```
smooth_factor = d*d / (d*d + b)        # near-light dampening when b > 0
quadratic     = s / max(d*d, eps) * smooth_factor
linear        = s / max(d,   eps) * smooth_factor
constant      = s
```

The canonical flat-plane preview scene exposes no light distance to the tracer,
so only the surface-shader branch is implementable from traced data, and that is
what is shipped.

## Inputs / Parameters

| Socket     | Type   | Channels | Differentiable | Notes |
| ---------- | ------ | -------- | -------------- | ----- |
| `Strength` | value  | `(...,1)`| yes (identity) | Default `100.0`. Passed through to all outputs. |
| `Smooth`   | value  | `(...,1)`| yes (zero grad)| Default `0.0`. No effect in a surface shader. |

Outputs (all `value`, `(...,1)`):

| Output      | Value |
| ----------- | ----- |
| `Quadratic` | `Strength` |
| `Linear`    | `Strength` |
| `Constant`  | `Strength` |

No node-level properties / enums.

### Differentiability

- `d(output)/d(Strength) = 1` for every output (pure pass-through).
- `d(output)/d(Smooth) = 0` (faithful no-op in the surface context).
- No clamping; negative strength passes through unchanged.
- `gradcheck` passes on a float64 CPU stack of all three outputs.

## Divergences

- **Light distance is unavailable** in the canonical surface preview, so the node
  produces the `Strength` pass-through rather than a true distance falloff. This
  is faithful to Blender's surface-shader GPU code, not an approximation error.
- **EEVEE value-preview alignment is tight, not xfail.** Although Light Falloff
  is *designed* to feed a light's strength, routing its `Quadratic` output into an
  `Emission.Color` on the canonical flat plane was measured against EEVEE and the
  rendered pixels match the surface-shader pass-through (`Quadratic = Strength`)
  to within ~1e-4 max abs diff (see the gallery below: all variations 0.0000,
  one at 0.0001). The alignment test (`test_falloff_alignment`) therefore asserts
  a tight bound (`< 5e-3`). This is the expected outcome: with no light distance,
  EEVEE's GPU `node_light_falloff` returns `Strength` unchanged, exactly what this
  forward computes.
- **`Smooth` is inert in the surface context** — both in this forward and in
  EEVEE — because there is no distance to dampen. It is still kept attached to the
  autograd graph (zero gradient) so a differentiable `Smooth` is not dropped.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| strength=0.2 | ![](images/ShaderNodeLightFalloff/strength_0_2_bpy.png) | ![](images/ShaderNodeLightFalloff/strength_0_2_torch.png) | ![](images/ShaderNodeLightFalloff/strength_0_2_diff.png) | 0.0000 | 86.2 | 0.0000 |
| strength=0.5 | ![](images/ShaderNodeLightFalloff/strength_0_5_bpy.png) | ![](images/ShaderNodeLightFalloff/strength_0_5_torch.png) | ![](images/ShaderNodeLightFalloff/strength_0_5_diff.png) | 0.0000 | 99.0 | 0.0000 |
| strength=0.8 | ![](images/ShaderNodeLightFalloff/strength_0_8_bpy.png) | ![](images/ShaderNodeLightFalloff/strength_0_8_torch.png) | ![](images/ShaderNodeLightFalloff/strength_0_8_diff.png) | 0.0002 | 74.2 | 0.0002 |
| strength=0.5 smooth=1.0 | ![](images/ShaderNodeLightFalloff/strength_0_5_smooth_1_0_bpy.png) | ![](images/ShaderNodeLightFalloff/strength_0_5_smooth_1_0_torch.png) | ![](images/ShaderNodeLightFalloff/strength_0_5_smooth_1_0_diff.png) | 0.0000 | 99.0 | 0.0000 |
