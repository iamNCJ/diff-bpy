# ShaderNodeBump

## Status

Implemented (pure torch, differentiable) and **aligned to Blender 5.0.1 EEVEE**
on smooth height fields. The bump *geometry* (tilt direction, sign of `invert`,
response to `Strength`/`Distance`) and smooth-field magnitude match: the tilt
scale was recovered from the Blender 5.0 sources -- EEVEE re-evaluates the
height sub-function at a filter-width-scaled screen offset, so smooth fields use
`dHd = filter_width * dFd(H)`, and `derivative_scale == 1` at full render
resolution. Carrying that `filter_width` factor on the height term (the same
factor that scales the `abs(det) * N` term) fixes the smooth magnitude. For
large-amplitude unresolved hard/noisy height jumps, the forward fades toward
preserving more of the sampled jump to approximate EEVEE's offset re-evaluation
crossing the discontinuity, while shallow grain/groove bumps keep the smooth
filter-width scale.

Module: `diff_bpy/nodes/bump.py` -- forward `bump(inputs, props, ctx)`.

## Forward

EEVEE's `gpu_shader_material_bump.glsl`:

```
N        = normalize(N)
dist    *= invert                                  # FrontFacing == true on the plane
dPdx     = dFdx(P) * derivative_scale              # screen-space position derivatives
dPdy     = dFdy(P) * derivative_scale
Rx       = cross(dPdy, N)
Ry       = cross(N, dPdx)
det      = dot(dPdx, Rx)
dHdx     = smooth_or_amplitude_gated_edge_delta_x(Height)
dHdy     = smooth_or_amplitude_gated_edge_delta_y(Height)
surfgrad = dHdx * Rx + dHdy * Ry
strength = max(strength, 0)
result   = normalize(filter_width * abs(det) * N - dist * sign(det) * surfgrad)
Normal   = normalize( mix(N, result, strength) )
```

We have no rasteriser, so `dFdx`/`dFdy` are replaced by **2x2 pixel-quad
differences** across the canonical pixel grid:

* `dPdx`, `dPdy` come from differencing `ctx.position` along the W (column / +X)
  and H (row / +Y) axes. `derivative_scale == 1` at full render resolution
  (`derivative_scale_get() == 1 / film.scaling_factor`, and the oracle renders at
  `scaling_factor == 1`), so these are the raw pixel-quad position derivatives.
* `dHdx`, `dHdy` come from differencing the already-sampled `Height` field along
  the same axes. Smooth deltas are **scaled by `filter_width`** to match EEVEE's
  filter-width offset re-evaluation. Deltas larger than a smooth unit ramp can
  produce over roughly 2 pixels are treated as unresolved edges; for large
  effective bump amplitudes (`strength * abs(distance)`) they fade toward keeping
  more of the sampled jump, approximating EEVEE re-evaluating the height
  sub-function on the other side of a threshold/noise discontinuity. Shallow
  grain/groove bumps keep the smooth scale to avoid over-tilted normals. Border
  pixels use a one-sided difference (cropped by the alignment test). For a linear
  height ramp, the quad difference equals the hardware `dFdx` slope, so the
  alignment is exact up to the border and AA.

On the canonical plane with the geometric normal `N = +Z` this reduces to a
clean closed form: `Rx = (sy,0,0)`, `Ry = (0,sx,0)`, `det = sx*sy`,
`surfgrad = (dHdx*sy, dHdy*sx, 0)`, so the normal tilts in the **downhill**
direction of the height field (toward `-grad(Height)`), scaled by `Distance`.

If `Height` (or `ctx`) is not a spatial field there is no gradient to take, so
`surfgrad = 0` and the node returns the base normal unchanged.

## Inputs / params

| Name | Socket | Channels | Role | Differentiable |
| --- | --- | --- | --- | --- |
| `Strength` | float | (...,1) | Blend toward the perturbed normal (clamped `>= 0`) | yes |
| `Distance` | float | (...,1) | Perturbation magnitude (sign flipped by `invert`) | yes |
| `Filter Width` | float | (...,1) | Scales the `abs(det)*N` term | yes |
| `Height` | float | (...,1) | The bump height field (differenced for the gradient) | yes |
| `Normal` | vector | (...,3) | Base normal; `(0,0,0)` means "use the geometric normal" | yes |
| `invert` (prop) | bool | -- | Flip the perturbation direction | n/a (baked) |

Output: `Normal` -- a unit perturbed normal `(...,3)`.

Defaults (from the schema): `Strength = 1.0`, `Distance = 0.001`,
`Filter Width = 0.1`, `Height = 1.0`, `Normal = (0,0,0)` (-> geometric normal).
The geometric normal is read from `ctx.normal` (`+Z` on the canonical plane).

Degenerate cases (handled, no NaNs):
* Constant / non-spatial `Height` -> base normal (zero gradient).
* `Strength = 0` -> base normal (`mix(N, ., 0) = N`).
* A base normal lying *in* the position plane (e.g. `+Y`/`+X` on the X-Y plane)
  makes the surface tangent frame degenerate (`det -> 0`); the safe-normalize
  then returns the zero vector. This matches the EEVEE degeneracy.

## Differentiability

The whole forward is plain torch: finite differences are linear, the rest is
`cross` / `dot` / `lerp` / `normalize`. Gradients flow through `Height`,
`Strength`, `Distance`, `Filter Width` and the input `Normal` away from the
piecewise edge gate. Non-smooth points are the edge threshold/gate, the
`normalize` cusp (safe-normalized to 0 with zero gradient), and `abs(det)` /
`sign(det)` -- but `det` depends only on the (constant) position grid, so it
contributes no differentiated-input kink. `gradcheck` (float64, CPU) passes for
`Height`/`Strength`/`Distance` and for the input `Normal` in smooth regions.

## Divergences

* **Screen-space derivatives via finite differences.** EEVEE differentiates the
  height *sub-function* re-evaluated at filter-width-scaled screen offsets
  (`GPU_differentiate_float_function`), with the position derivatives scaled by
  `derivative_scale = 1 / film.scaling_factor`. Both factors are now derived from
  the Blender 5.0 sources rather than fitted: `derivative_scale == 1` at full
  render resolution, and the filter-width offset makes `dHd = filter_width *
  dFd(H)` to first order for smooth fields. We only receive the already-sampled
  `Height` field and take quad differences at the render resolution; on a linear
  height field this matches the per-pixel hardware `dFdx` slope exactly. Large
  sampled jumps fade toward preservation only for large effective bump
  amplitudes, approximating discontinuity crossings during the offset
  re-evaluation without over-tilting shallow texture grain. Measured interior max
  value-preview diff over the smooth alignment cases is **~2e-4** (the test
  asserts `<= 1e-3`):

  | Strength | Distance | invert | max abs diff |
  | --- | --- | --- | ---: |
  | 1.0 | 0.1 | False | ~2e-4 |
  | 0.5 | 0.2 | False | ~2e-4 |
  | 1.0 | 0.05 | True | ~2e-4 |

  The alignment test (`tests/nodes/test_bump.py`, `test_bump_alignment`)
  **passes**. The residual second-order term in EEVEE's offset re-evaluation is
  not reproducible from the sampled field for non-linear height inputs, but the
  dominant first-order magnitude is matched.

* **Object/world space matrices.** Like the other normal nodes, a general object
  transform is not exposed to the tracer; on the canonical plane the object and
  world frames are the identity so this does not contribute here.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| strength=1 dist=0.5 | ![](images/ShaderNodeBump/strength_1_dist_0_5_bpy.png) | ![](images/ShaderNodeBump/strength_1_dist_0_5_torch.png) | ![](images/ShaderNodeBump/strength_1_dist_0_5_diff.png) | 0.0001 | 72.4 | 0.0004 |
| strength=0.5 dist=1.0 | ![](images/ShaderNodeBump/strength_0_5_dist_1_0_bpy.png) | ![](images/ShaderNodeBump/strength_0_5_dist_1_0_torch.png) | ![](images/ShaderNodeBump/strength_0_5_dist_1_0_diff.png) | 0.0000 | 84.4 | 0.0001 |
| strength=1 dist=0.5 invert | ![](images/ShaderNodeBump/strength_1_dist_0_5_invert_bpy.png) | ![](images/ShaderNodeBump/strength_1_dist_0_5_invert_torch.png) | ![](images/ShaderNodeBump/strength_1_dist_0_5_invert_diff.png) | 0.0002 | 72.1 | 0.0004 |
| spherical height | ![](images/ShaderNodeBump/spherical_height_bpy.png) | ![](images/ShaderNodeBump/spherical_height_torch.png) | ![](images/ShaderNodeBump/spherical_height_diff.png) | 0.0010 | 40.7 | 0.3473 |
