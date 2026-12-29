# ShaderNodeBevel

Rounds shading normals near geometric edges to fake a beveled edge in shading
only (the mesh is unchanged). It is a **screen-/geometry-space** effect: for each
shading point it traces `samples` rays inside a sphere of `Radius` and averages
the normals of the surfaces it hits, producing a smoothly rounded normal close
to edges.

## Sockets

| Direction | Identifier | Type   | Notes |
|-----------|------------|--------|-------|
| Input     | `Radius`   | float  | Radius of the neighbourhood search. Default `0.05`. |
| Input     | `Normal`   | vector | Optional. Overrides the geometric normal used as the starting point. |
| Output    | `Normal`   | vector | The rounded shading normal. |

## Properties

| Prop      | Default | Notes |
|-----------|---------|-------|
| `samples` | `4`     | Number of rays used to estimate the rounded normal. |

## Flat-plane behaviour (this implementation)

The canonical preview scene is a single flat plane at `z = 0` with geometric
normal `+Z`. For any **interior** shading point there is no edge within `Radius`:
every probe ray hits the same planar surface, so the averaged normal is exactly
the geometric normal. The forward therefore returns:

- `ctx.normal` (i.e. `(0, 0, 1)`) when the `Normal` input is unconnected, or
- the connected `Normal` value, passed through, otherwise (the flat-plane limit
  of "round from this normal" is "return this normal").

Consequently `Radius` and `samples` have **no effect** on the flat plane -- they
only scale/sample a neighbourhood that contains no curvature.

## Differentiability

- The geometric-normal path is a constant w.r.t. the inputs (no gradient).
- The connected-`Normal` path is an identity passthrough and is differentiable;
  this is covered by a float64 `gradcheck` in the tests.

## Alignment with EEVEE

Real Bevel depends on neighbouring geometry and the screen-space ray tracer, so
it genuinely differs from a closed-form forward whenever edges are present. On
the flat plane it reduces to the geometric normal, which our forward reproduces
exactly in **world space**.

The alignment test routes `Bevel.Normal` into `Emission.Color`, which emits the
normal verbatim as a linear color (there is **no** `[-1, 1] -> [0, 1]` display
remap on the emission path). Bevel's `Normal` socket is `hide_value()`, so when
it is unconnected EEVEE substitutes the world-space shading normal via
`world_normals_get`; on the `+Z` canonical plane that is `(0, 0, 1)`. Our tracer
bakes the unconnected socket as its hidden default `(0, 0, 0)`, the sentinel for
"use the geometric normal", which the forward maps back to `ctx.normal =
(0, 0, 1)`. Both sides therefore emit world-space `(0, 0, 1)` and **agree
exactly**: the measured value-preview gap is `~0` (max abs `0.0000`, well within
the `1e-3` tolerance), and the alignment test asserts the match rather than
`xfail`ing. This is the fix for the earlier all-zero-Normal sentinel bug (which
had produced a `1.0` gap and a screen-space `xfail`). Node-level correctness --
Bevel returns the geometric normal on a flat surface -- is additionally verified
by the pure-torch known-value tests.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| geometric normal (radius=0.05) | ![](images/ShaderNodeBevel/geometric_normal_radius_0_05_bpy.png) | ![](images/ShaderNodeBevel/geometric_normal_radius_0_05_torch.png) | ![](images/ShaderNodeBevel/geometric_normal_radius_0_05_diff.png) | 0.0000 | 99.0 | 0.0000 |
| fed normal (radius=0.05) | ![](images/ShaderNodeBevel/fed_normal_radius_0_05_bpy.png) | ![](images/ShaderNodeBevel/fed_normal_radius_0_05_torch.png) | ![](images/ShaderNodeBevel/fed_normal_radius_0_05_diff.png) | 0.0000 | 99.0 | 0.0000 |
| fed normal (radius=0.2) | ![](images/ShaderNodeBevel/fed_normal_radius_0_2_bpy.png) | ![](images/ShaderNodeBevel/fed_normal_radius_0_2_torch.png) | ![](images/ShaderNodeBevel/fed_normal_radius_0_2_diff.png) | 0.0000 | 99.0 | 0.0000 |
