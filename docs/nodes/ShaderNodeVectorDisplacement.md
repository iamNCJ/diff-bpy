# ShaderNodeVectorDisplacement

**Status:** Implemented and aligned (tight EEVEE match, interior max diff ~1.96e-3).

Pure-torch forward in `diff_bpy/nodes/vector_displacement.py`, registered as
`ShaderNodeVectorDisplacement`. Analytic and fully differentiable w.r.t. its
socket inputs.

## Forward

The node converts a (tangent/object/world-space) displacement vector into a
world-space offset.

```
offset = (Vector - Midlevel) * Scale            # recenter + scale

space == WORLD   : Displacement = offset
space == OBJECT  : Displacement = transform_direction(object_matrix, offset)
space == TANGENT : Displacement = offset.x * T + offset.y * B + offset.z * N
```

On the **canonical flat plane** the object matrix is the identity, so OBJECT and
WORLD both reduce to `Displacement = offset`. The TANGENT basis was *measured*
against EEVEE 5.0 by feeding pure unit displacements through the node and reading
the rendered world vector:

| tangent component | maps to world axis | basis vector |
| --- | --- | --- |
| `offset.x` | `+X` | `T = (1, 0, 0)` |
| `offset.y` | `+Z` | `B = (0, 0, 1)` |
| `offset.z` | `+Y` | `N = (0, 1, 0)` |

So `Displacement_TANGENT = (offset.x, offset.z, offset.y)` on this plane. The
forward reproduces this measured basis exactly.

## Inputs / params and differentiability

| Name | Socket type | Channels | Default | Differentiable |
| --- | --- | --- | --- | --- |
| `Vector` | rgba (color) | `(..., 3)` (alpha dropped by the executor) | `(0,0,0)` | yes |
| `Midlevel` | float | `(..., 1)` | `0.0` | yes |
| `Scale` | float | `(..., 1)` | `1.0` | yes |
| `space` (prop) | enum `{TANGENT, OBJECT, WORLD}` | -- | `TANGENT` | no (baked) |

Output: `Displacement` (vector, `(..., 3)`).

The whole forward is affine in `Vector`, `Midlevel` and `Scale` (the TBN basis is
a constant orthonormal frame), so it is exactly differentiable; `gradcheck`
passes for all three spaces. `Midlevel` and `Scale` arrive as scalar fields and
broadcast over the three colour channels, so they may be per-pixel.

## Divergences

- **TANGENT basis is scene-specific, not a general TBN.** The frame above is the
  one EEVEE produces for the canonical plane mesh (its interpolated normal lands
  on world `+Y`, the bitangent on world `+Z`). It notably differs from the naive
  guess `T=+X, B=+Y, N=+Z`. A general material would need the mesh's per-pixel
  interpolated tangent/normal/handedness attributes, which the tracer does not
  expose; we hard-code the measured canonical-plane basis. For non-canonical
  geometry the TANGENT result would not match.
- **OBJECT space assumes the identity object matrix.** `transform_direction`
  needs the object's world matrix (incl. rotation/scale), which is not available
  to the tracer. On the canonical plane the object transform is the identity, so
  OBJECT == WORLD and the match is exact; for a transformed object it would
  differ.
- **Constant inputs via node defaults are tracer-visible here.** `Midlevel` and
  `Scale` are ordinary float sockets, so when unlinked their default values are
  baked into the IR as parameters by the tracer (they are optimizable). There is
  no node-property constant for this node, unlike Value/RGB/Normal.

## Verification

- `tests/nodes/test_vector_displacement.py`
  - pure-torch known-value / shape / broadcast tests (the `(ox, oz, oy)` TANGENT
    swap, identity OBJECT/WORLD, defaults, spatial fields);
  - `gradcheck` (float64, CPU) on `Displacement` for TANGENT / OBJECT / WORLD;
  - `@pytest.mark.bpy` EEVEE value-preview alignment (TexCoord.Generated ->
    VectorDisplacement -> Emission.Color -> Output), 2 px crop,
    asserting interior `max diff <= 5e-3` (measured ~1.96e-3).

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| tangent | ![](images/ShaderNodeVectorDisplacement/tangent_bpy.png) | ![](images/ShaderNodeVectorDisplacement/tangent_torch.png) | ![](images/ShaderNodeVectorDisplacement/tangent_diff.png) | 0.0001 | 73.3 | 0.0005 |
| object | ![](images/ShaderNodeVectorDisplacement/object_bpy.png) | ![](images/ShaderNodeVectorDisplacement/object_torch.png) | ![](images/ShaderNodeVectorDisplacement/object_diff.png) | 0.0001 | 73.3 | 0.0005 |
| world | ![](images/ShaderNodeVectorDisplacement/world_bpy.png) | ![](images/ShaderNodeVectorDisplacement/world_torch.png) | ![](images/ShaderNodeVectorDisplacement/world_diff.png) | 0.0001 | 73.3 | 0.0005 |
| world scale=2 | ![](images/ShaderNodeVectorDisplacement/world_scale_2_bpy.png) | ![](images/ShaderNodeVectorDisplacement/world_scale_2_torch.png) | ![](images/ShaderNodeVectorDisplacement/world_scale_2_diff.png) | 0.0001 | 76.3 | 0.0005 |
| world midlevel=0.5 | ![](images/ShaderNodeVectorDisplacement/world_midlevel_0_5_bpy.png) | ![](images/ShaderNodeVectorDisplacement/world_midlevel_0_5_torch.png) | ![](images/ShaderNodeVectorDisplacement/world_midlevel_0_5_diff.png) | 0.0000 | 82.3 | 0.0002 |
