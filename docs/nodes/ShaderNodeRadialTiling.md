# ShaderNodeRadialTiling

## Status

Implemented (pure torch, differentiable). All four outputs match Blender 5.0
EEVEE to within float32 render precision on the canonical plane: the measured
value-preview interior max diff is **~5e-4** for `Segment Coordinates` /
`Segment Width` / `Segment ID` and **~3.7e-3** for `Segment Rotation` (the latter
being float32 round-off on an angle of magnitude up to ~2pi). The alignment test
asserts a tight `atol <= 5e-3`.

This is a faithful port of Blender's *shared* rounded-polygon implementation, used
verbatim by EEVEE/GLSL, Cycles SVM and OSL:
`intern/cycles/kernel/svm/radial_tiling_shared.h` (the base shared version),
`node_radial_tiling.osl` (output wiring) and the GLSL twin. The forward reproduces
`calculate_out_variables` and `calculate_out_segment_id` line-for-line.

## Forward

The node interprets `Vector.xy` as a 2D coordinate and produces "rounded regular
polygon" tiling fields. Let `sides = max(Sides, 2)`, `roundness = clamp(Roundness,
0, 1)`, `l_coord = |coord|`, and `phi = atan2(y, x)` (wrapped to `[0, 2pi)` via
`+ 2pi` when `y < 0`).

`calculate_out_variables` returns four scalars `(l_angle_bisector, r_gon_parameter,
max_unit_parameter, x_axis_A_angle_bisector)` through one of three regimes:

* **integer `sides`** — regular polygon, with closed-form fast paths for
  `roundness == 0` (straight edges: `r_gon = l_ab * tan|bisector - phi_local|`,
  width `tan(pi/sides)`) and `roundness == 1` (circular: `r_gon = |bisector -
  phi_local|`, width `pi/sides`), and a beveled spline in between;
* **fractional `sides`, `roundness == 0`** — irregular straight polygon (a short
  "last" segment closes the ring);
* **fractional `sides`, `0 < roundness < 1`** — irregular rounded polygon
  (`calculate_out_variables_irregular_circular`), with separate regular / last-
  segment straight / inner-rounded / outer-rounded sub-branches.

A trailer applies: `r_gon = 0` at the exact origin; if `normalize`, `r_gon` is
remapped `0.5*r_gon + 0.5` (and each branch's normalizing divisor is applied
inside), otherwise `l_angle_bisector -= 1` (so the polygon edge sits at 0).

Outputs are then wired exactly as the OSL/GLSL shader does:

* `Segment Coordinates = (r_gon_parameter, l_angle_bisector, 0)` (vec3, default output)
* `Segment Width = max_unit_parameter` (float)
* `Segment Rotation = x_axis_A_angle_bisector` (float)
* `Segment ID = floor(sides * (phi/2pi + [y < 0]))` (float; a separate function)

The vectorised torch implementation computes every regime/sub-branch and selects
with `torch.where` over the `(H, W)` field; all divisions and square roots are
guarded (`safe_divide`, `sqrt(max(x, 0))`) so degenerate samples (the origin, a
zero divisor in an inactive branch) never emit NaN/Inf that could poison the
autograd graph.

## Inputs / parameters and differentiability

| Socket | Type | Default | Differentiable |
| --- | --- | --- | --- |
| `Vector` | vector (only x,y used) | (0, 0, 0) | yes (continuous, piecewise-smooth) |
| `Sides` | float (clamped `>= 2`) | 5.0 | yes on a regime interior; the regime switch at `fract(sides) == 0` is a measure-zero discontinuity |
| `Roundness` | float (clamped `[0, 1]`) | 0.0 | yes on `(0, 1)`; the `roundness in {0, 1}` fast-path boundaries are discontinuities of the formula |

| Property | Type | Default | Notes |
| --- | --- | --- | --- |
| `normalize` | bool | False | remaps `r_gon_parameter` to `[0, 1]` and divides by the local segment width |

The gradient is well defined w.r.t. `Vector` everywhere except on the polygon
seams (segment dividers, bevel starts) and the origin, and w.r.t.
`Sides`/`Roundness` on the interior of a regime. `Segment ID` and the branch
masks use `floor`/comparisons, so they have zero gradient almost everywhere,
matching Blender's GPU code.

## Divergences

* **None in value.** The forward is an exact algebraic port of Blender's shared
  header; the only differences from EEVEE are float32 render round-off (the node
  is evaluated in float64 in tests, float32 in rendering) and EEVEE's pixel
  antialiasing on the stepped `Segment ID` / branch seams (mitigated by the
  oracle's 1-sample / near-zero pixel filter and the 2px border crop).
* **`Segment Coordinates.y` is often negative** (un-normalized `l_angle_bisector
  - 1` is negative inside the polygon). An Emission shader cannot emit negative
  radiance, so both EEVEE and our `render_value_preview` clamp it to 0 in the
  preview; the raw (unclamped) value is what downstream nodes receive and is
  matched exactly.
* **No surrogate smoothing.** Discontinuities at the regime boundaries
  (`fract(sides) == 0`, `roundness in {0, 1}`) and at the per-segment seams are
  reproduced as-is, identical to Blender; gradients there are whatever autograd
  yields.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| SegCoord sides=3 round=0 | ![](images/ShaderNodeRadialTiling/segcoord_sides_3_round_0_bpy.png) | ![](images/ShaderNodeRadialTiling/segcoord_sides_3_round_0_torch.png) | ![](images/ShaderNodeRadialTiling/segcoord_sides_3_round_0_diff.png) | 0.0000 | 90.7 | 0.0002 |
| SegCoord sides=6 round=0 | ![](images/ShaderNodeRadialTiling/segcoord_sides_6_round_0_bpy.png) | ![](images/ShaderNodeRadialTiling/segcoord_sides_6_round_0_torch.png) | ![](images/ShaderNodeRadialTiling/segcoord_sides_6_round_0_diff.png) | 0.0000 | 87.6 | 0.0005 |
| SegCoord sides=6 round=0.5 norm | ![](images/ShaderNodeRadialTiling/segcoord_sides_6_round_0_5_norm_bpy.png) | ![](images/ShaderNodeRadialTiling/segcoord_sides_6_round_0_5_norm_torch.png) | ![](images/ShaderNodeRadialTiling/segcoord_sides_6_round_0_5_norm_diff.png) | 0.0001 | 75.1 | 0.0005 |
| SegCoord sides=5 round=1.0 | ![](images/ShaderNodeRadialTiling/segcoord_sides_5_round_1_0_bpy.png) | ![](images/ShaderNodeRadialTiling/segcoord_sides_5_round_1_0_torch.png) | ![](images/ShaderNodeRadialTiling/segcoord_sides_5_round_1_0_diff.png) | 0.0000 | 84.3 | 0.0005 |
| SegID sides=6 | ![](images/ShaderNodeRadialTiling/segid_sides_6_bpy.png) | ![](images/ShaderNodeRadialTiling/segid_sides_6_torch.png) | ![](images/ShaderNodeRadialTiling/segid_sides_6_diff.png) | 0.0000 | 99.0 | 0.0000 |
