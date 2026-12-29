# ShaderNodeNormalMap

## Status

Implemented and aligned with Blender 5.0.1 EEVEE on the canonical flat plane.
Interior max value-preview diff over the alignment cases is **~4.5e-4** (tight;
the test asserts `atol <= 5e-3`). Pure torch, fully differentiable in both
`Color` and `Strength`.

Module: `diff_bpy/nodes/normal_map.py` -- forward `normal_map(inputs, props, ctx)`.

## Forward

```
n      = 2 * Color - 1                          # decode [0,1] -> [-1,1]
mapped = M @ n                                  # transform into world space
out    = normalize( N_geom + (mapped - N_geom) * Strength )
```

* `M` takes the decoded normal from its source space into world space. On the
  canonical plane every supported space reduces to the identity:
  * `TANGENT`: the tangent frame is `T=+X`, `B=+Y`, `N=+Z`, so
    `world = n.x*T + n.y*B + n.z*N = n`.
  * `OBJECT` / `WORLD` (and the `BLENDER_OBJECT` / `BLENDER_WORLD` aliases): the
    object and world frames are axis-aligned with unit scale, so again `M = I`.
* The blend is a `lerp` between the geometric normal and the **un-normalized**
  decoded/mapped normal, with a single `normalize` applied at the very end. This
  ordering (verified empirically, see below) is what reproduces EEVEE: a
  pre-normalize of `mapped` would give a measurably different half-strength
  result.
* `Strength` is used as-is -- it is **not** clamped to `>= 0`; a negative
  strength reflects the perturbation to the opposite side (confirmed against
  EEVEE).

Empirical verification of the formula (EEVEE-emitted world normal, clamped to
`>= 0` by the Emission node):

| Color | Strength | EEVEE | formula |
| --- | --- | --- | --- |
| (0.7, 0.5, 1.0) | 1.0 | (0.371, 0, 0.928) | (0.371, 0, 0.928) |
| (0.7, 0.5, 1.0) | 0.5 | (0.196, 0, 0.981) | (0.196, 0, 0.981) |
| (0.7, 0.6, 1.0) | 2.0 | (0.596, 0.298, 0.745) | (0.596, 0.298, 0.745) |
| (0.7, 0.5, 1.0) | -1.0 | (0, 0, 0.928) | (-0.371, 0, 0.928) -> clamp |

## Inputs / params

| Name | Socket | Channels | Role | Differentiable |
| --- | --- | --- | --- | --- |
| `Strength` | float | (...,1) | Blend factor toward the mapped normal | yes |
| `Color` | rgba | (...,3) | Encoded normal in `[0,1]` (alpha dropped) | yes |
| `space` (prop) | enum | -- | `TANGENT` / `OBJECT` / `WORLD` (+ Blender aliases) | n/a (baked) |

Output: `Normal` -- a unit world-space vector `(...,3)`.

Defaults (from the schema): `Strength = 1.0`, `Color = (0.5, 0.5, 1.0)` which
decodes to `+Z` (the geometric normal), so an unconnected node passes the
geometric normal through unchanged. The geometric normal comes from
`ctx.normal` (the `ShadingContext`); it is `+Z` everywhere on the canonical
plane.

Degenerate handling: if the blended vector has zero length, `normalize` returns
the zero vector (Blender's GPU `normalize` behaviour) instead of producing NaNs.

## Differentiability

The forward is a decode (affine) -> lerp -> `normalize` chain, all plain torch.
Gradients flow through `Color` and `Strength`. The only non-smooth point is the
zero-length cusp of `normalize`, where the safe branch returns 0 with zero
gradient. `gradcheck` (float64, CPU) passes for inputs kept away from that cusp.

## Divergences

* **Space transforms beyond the canonical plane.** `M` is the identity for every
  space on the flat, axis-aligned, unit-scale canonical scene. For a scene with
  a non-trivial tangent basis, object rotation/scale, or world transform, `M`
  would differ; the correct general formula (`world = n.x*T + n.y*B + n.z*N` for
  tangent space, object/world matrices otherwise) is documented here, but the
  data needed to populate `M` is not present in the canonical context, so it is
  not yet wired up. On the canonical plane there is no divergence.
* **No `Tangent`/UV-derived tangent input.** Blender derives the tangent frame
  from the mesh UV tangents; the canonical plane's frame is the axis-aligned one
  used above, which matches EEVEE there.
* Residual diff (~4.5e-4) is rendering precision (EEVEE EXR readback + the
  Emission negative-clamp at near-zero components), not a formula difference.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| tangent | ![](images/ShaderNodeNormalMap/tangent_bpy.png) | ![](images/ShaderNodeNormalMap/tangent_torch.png) | ![](images/ShaderNodeNormalMap/tangent_diff.png) | 0.0001 | 77.0 | 0.0005 |
| object | ![](images/ShaderNodeNormalMap/object_bpy.png) | ![](images/ShaderNodeNormalMap/object_torch.png) | ![](images/ShaderNodeNormalMap/object_diff.png) | 0.0001 | 77.0 | 0.0005 |
| blender_object | ![](images/ShaderNodeNormalMap/blender_object_bpy.png) | ![](images/ShaderNodeNormalMap/blender_object_torch.png) | ![](images/ShaderNodeNormalMap/blender_object_diff.png) | 0.0000 | 89.1 | 0.0002 |
