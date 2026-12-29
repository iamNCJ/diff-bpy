# ShaderNodeTexVoronoi (Voronoi Texture)

**Status:** Implemented (noise-based, but reproduced bit-for-bit). The cell hash,
distance metrics, feature geometry, fractal octaves and `normalize` all follow
Blender 5.0 EEVEE exactly, so the EEVEE alignment is analytic-grade: measured
interior max diff <= ~0.002 across every dimension / feature / metric / output at
render time (well under the 5e-3 analytic tolerance). Gradients on the
differentiable `Distance` output are gradchecked.

Module: `diff_bpy/nodes/tex_voronoi.py` Tests: `tests/nodes/test_tex_voronoi.py`

## Summary

Procedural Voronoi (Worley) texture. The texture coordinate is scaled, split
into an integer cell and an in-cell local position, and a feature point is placed
in each neighbouring cell at `offset + Randomness * hash(cell + offset)`. The
node then reports a distance/feature, a per-cell color, the winning point
position, and (1D/4D) the `W` coordinate. Mirrors Blender's EEVEE/Cycles Voronoi
node (`gpu_shader_material_voronoi.glsl` / `source/blender/.../svm/voronoi.h`).

### Critical Blender-5.0 detail: the cell hash changed

Blender 4.x and Cycles hash the **float bit-pattern** of the cell coordinate with
the Jenkins lookup3 hash (`hash_float*_to_*`). **Blender 5.0 EEVEE switched the
2D/3D/4D Voronoi cell hash to the PCG integer hash** (`hash_int*_to_vec*`, the
JCGT-2020 PCG with signed/arithmetic-shift arithmetic), keyed on the *integer*
cell index. **1D kept the float lookup3 hash** (there is no 1-int PCG variant).
This was confirmed by probing EEVEE directly (rendering the Color of isolated
known cells): the rendered value equals the PCG hash bit-for-bit, and the float
lookup3 hash does not match. Using the wrong hash leaves the cell *shapes* and
value *range* correct but shuffles every cell (~0.7 image max diff); using the
PCG hash brings the match to ~0.0005.

## Sockets

| Socket | Identifier | Type | Channels | Default | Differentiable |
| --- | --- | --- | --- | --- | --- |
| Vector (in) | `Vector` | vector | `(...,3)` | Generated coords | yes (Distance/Position) |
| W (in) | `W` | float | `(...,1)` | `0.0` | yes (1D/4D) |
| Scale (in) | `Scale` | float | `(...,1)` | `5.0` | yes |
| Detail (in) | `Detail` | float | `(...,1)` | `0.0` | partial (fractional part) |
| Roughness (in) | `Roughness` | float | `(...,1)` | `0.5` | yes (when Detail>0) |
| Lacunarity (in) | `Lacunarity` | float | `(...,1)` | `2.0` | yes (when Detail>0) |
| Smoothness (in) | `Smoothness` | float | `(...,1)` | `1.0` | yes (Smooth F1) |
| Exponent (in) | `Exponent` | float | `(...,1)` | `0.5` | yes (Minkowski) |
| Randomness (in) | `Randomness` | float | `(...,1)` | `1.0` | yes |
| Distance (out) | `Distance` | float | `(...,1)` | -- | yes |
| Color (out) | `Color` | rgba | `(...,3)` | -- | no (hard cell hash) |
| Position (out) | `Position` | vector | `(...,3)` | -- | yes |
| W (out) | `W` | float | `(...,1)` | -- | yes (1D/4D) |
| Radius (out) | `Radius` | float | `(...,1)` | -- | yes (N-Sphere) |

**Texture coordinate.** When `Vector` is connected it arrives as a `(...,3)`
field; when it is absent the forward falls back to `ctx.generated`, matching
Blender's implicit default. In **1D/4D** the coordinate is `W` (1D) or
`(Vector, W)` (4D); in 1D the `Vector` socket is ignored, so a constant `W` gives
a spatially-constant result (Blender-correct). All inputs may be spatial
`(H,W,*)` fields. `Detail`/`Roughness`/`Lacunarity` are treated as uniform
scalars (read from index 0) because the octave count is a discrete loop bound.

## Properties

| Property | Values | Default |
| --- | --- | --- |
| `voronoi_dimensions` | `1D` / `2D` / `3D` / `4D` | `3D` |
| `distance` | `EUCLIDEAN` / `MANHATTAN` / `CHEBYCHEV` / `MINKOWSKI` | `EUCLIDEAN` |
| `feature` | `F1` / `F2` / `SMOOTH_F1` / `DISTANCE_TO_EDGE` / `N_SPHERE_RADIUS` | `F1` |
| `normalize` | bool | `False` |

## Forward algorithm

For a scaled coordinate `p = Vector * Scale` (`W *= Scale` for the extra axis):

```
cell  = floor(p);  local = p - cell
for each integer offset in the neighbourhood window:
    nb     = cell + offset
    point  = offset + Randomness * cell_hash(nb)      # hash in [0,1] per axis
    d      = metric(point - local)                    # Euclidean/Manhattan/Cheb/Mink
... pick F1 (nearest), F2 (2nd), Smooth-F1 (soft-min), Edge, or N-Sphere radius
Distance = d (of the chosen feature)
Color    = color_hash(winning cell)                   # decorrelated [0,1]^3
Position = (cell + point_of_winning_cell) / Scale
```

* `cell_hash`: 1D -> `hash_float_to_float` (lookup3); 2D/3D/4D ->
  `hash_int{2,3,4}_to_vec{2,3,4}` (PCG, arithmetic `>>16`, `& 0x7fffffff` then
  `/0x7fffffff`).
* `color_hash`: 1D -> `hash_float_to_vec3`; 2D -> `hash_int2_to_vec3`
  (= `hash_int3_to_vec3(x,y,0)`); 3D -> `hash_int3_to_vec3`; 4D ->
  `hash_int4_to_vec3` (= `hash_int4_to_vec4(...).xyz`).
* **Metrics:** Euclidean = `sqrt(sum d^2)`; Manhattan = `sum|d|`; Chebychev =
  `max|d|`; Minkowski = `(sum |d|^Exponent)^(1/Exponent)`.
* **F2:** a strictly-smaller distance demotes the current F1 to F2 (Blender's
  branch order), preserved per pixel with masked `where`s.
* **Smooth F1:** soft-min over a 5^dim window with weight
  `h = smoothstep(0.5 + 0.5*(d_acc - d)/s)` (`s = clamp(Smoothness,0,1)*0.5`) and
  Blender's correction term `s*h*(1-h)`, divided by `1+3s` for color/position.
  The first cell uses `h = 1`. `Smoothness == 0` collapses to F1.
* **Distance to Edge:** find the closest point over a 3^dim window, then take the
  min perpendicular-bisector distance `dot(midpoint, normalize(perp))` against
  every other point in the window. Color/Position are left at zero (as Blender's
  node leaves them unset for this feature).
* **N-Sphere Radius:** half the distance between the F1 point and the closest
  other point. Not normalized and not divided by Scale.
* **Fractal (`Detail` > 0):** sums `int(ceil(Detail))+1` octaves with
  `amplitude *= Roughness`, `scale *= Lacunarity`, plus a fractional-remainder
  octave blended by `Detail - floor(Detail)`; Position lerps `oct.Position/scale`.
  `Detail == 0` or `Roughness == 0` collapses to a single octave.
* **`normalize`:** `Distance /= max_amplitude * max_distance`,
  `Color /= max_amplitude`, where `max_distance` is the metric distance from the
  origin to `vec(0.5 + 0.5*Randomness)` (doubled for F2; `0.5+0.5*Randomness` for
  1D and Distance-to-Edge). With the default `Detail = 0`, `max_amplitude = 1`.

## Differentiability

* `Distance`, `Position`, `Radius`, `W` are differentiable w.r.t. the `Vector`
  input and the continuous params (`Randomness`, `Exponent`, `Smoothness`,
  `Scale`, and `Roughness`/`Lacunarity`/fractional `Detail` when `Detail>0`). The
  cell/offset selection is held constant (piecewise smooth), which is the
  analytic derivative away from the measure-zero set where the F1/F2 winner
  switches or a metric kink is crossed -- no smooth surrogate (design D7).
* `Color` is a hard hash of the *integer* winning cell, so it is
  piecewise-constant in the coordinate and detaches from the coordinate graph
  (carries no useful gradient). It is still differentiable as a constant.
* Gradchecks (float64, CPU): `Distance` w.r.t. `Vector` (2D/3D, Euclidean &
  Manhattan), `Distance` w.r.t. `Randomness`, and Smooth-F1 `Distance` w.r.t.
  `Vector` all pass.

## Divergences from EEVEE

* **None structural.** The integer hash, float-bit 1D hash, all five features,
  the four metrics, the fractal octave loop and `normalize` match EEVEE 5.0
  bit-for-bit in float64; the GPU evaluates the same maths in 32-bit float, so
  the only render-time residual is float32 rounding plus the occasional pixel
  sitting exactly on a cell boundary where the F1/F2/Color winner flips. Measured
  interior render max diff: ~0.0005 (most configs), up to ~0.002 for Minkowski /
  fractal Detail (extra `pow`/accumulation rounding). All well under 5e-3.
* `Detail`/`Roughness`/`Lacunarity` are read as uniform scalars (octave count is a
  loop bound); per-pixel fractal control is not supported (Blender bakes these as
  node defaults in practice).

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| F1 euclidean | ![](images/ShaderNodeTexVoronoi/f1_euclidean_bpy.png) | ![](images/ShaderNodeTexVoronoi/f1_euclidean_torch.png) | ![](images/ShaderNodeTexVoronoi/f1_euclidean_diff.png) | 0.0002 | 74.3 | 0.0005 |
| F2 euclidean | ![](images/ShaderNodeTexVoronoi/f2_euclidean_bpy.png) | ![](images/ShaderNodeTexVoronoi/f2_euclidean_torch.png) | ![](images/ShaderNodeTexVoronoi/f2_euclidean_diff.png) | 0.0002 | 71.6 | 0.0005 |
| smooth_f1 | ![](images/ShaderNodeTexVoronoi/smooth_f1_bpy.png) | ![](images/ShaderNodeTexVoronoi/smooth_f1_torch.png) | ![](images/ShaderNodeTexVoronoi/smooth_f1_diff.png) | 0.0001 | 75.5 | 0.0005 |
| distance_to_edge | ![](images/ShaderNodeTexVoronoi/distance_to_edge_bpy.png) | ![](images/ShaderNodeTexVoronoi/distance_to_edge_torch.png) | ![](images/ShaderNodeTexVoronoi/distance_to_edge_diff.png) | 0.0001 | 81.7 | 0.0005 |
| F1 manhattan | ![](images/ShaderNodeTexVoronoi/f1_manhattan_bpy.png) | ![](images/ShaderNodeTexVoronoi/f1_manhattan_torch.png) | ![](images/ShaderNodeTexVoronoi/f1_manhattan_diff.png) | 0.0002 | 73.0 | 0.0005 |
