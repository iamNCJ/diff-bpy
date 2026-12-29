# ShaderNodeTexChecker (Checker Texture)

**Status:** Implemented (analytic). The default, scale=10, and colored
value-previews match EEVEE essentially pixel-for-pixel (`<= 4e-4` max in the
Blender 5.1.2 gallery). The canonical scale=2 case is an exact-boundary
exception on the current WSL D3D12 backend: EEVEE selects the opposite phase
across the plane (`0.5999` mean error). The parity-to-color assignment is
calibrated to EEVEE away from that ambiguous boundary. Color selection is
gradchecked (float64 CPU), and the bpy-marked alignment test passes at
`5e-3` using a coordinate that does not put the constant Z axis on a boundary.

Module: `diff_bpy/nodes/tex_checker.py` Tests: `tests/nodes/test_tex_checker.py`

## Summary

A 3D checkerboard. The texture coordinate is scaled, and the parity of the
summed integer floors of its three components picks one of two colors. Mirrors
Blender's EEVEE/Cycles Checker node (`node_tex_checker`,
`gpu_shader_material_tex_checker.glsl`).

## Sockets

| Socket | Identifier | Type | Channels | Default | Differentiable |
| --- | --- | --- | --- | --- | --- |
| Vector (in) | `Vector` | vector | `(...,3)` | Generated coords | yes |
| Color1 (in) | `Color1` | rgba | `(...,3)` | `(0.8,0.8,0.8)` | yes |
| Color2 (in) | `Color2` | rgba | `(...,3)` | `(0.2,0.2,0.2)` | yes |
| Scale (in) | `Scale` | float | `(...,1)` | `5.0` | yes |
| Color (out) | `Color` | rgba | `(...,3)` | -- | -- |
| Fac (out) | `Fac` | float | `(...,1)` | -- | -- |

**Texture coordinate.** When `Vector` is connected it arrives as a `(...,3)`
field. When the `Vector` input is absent (a pure-forward call with no binding)
the forward falls back to `ctx.generated`, matching Blender's implicit default
texture coordinate. Note: an *unconnected* `Vector` socket in a traced material
is differentiable per the schema, so the tracer turns it into a `(0,0,0)`
parameter rather than leaving it absent; alignment graphs therefore connect
`Vector` explicitly (as EEVEE itself would supply Generated coords). All inputs
may be spatial `(H,W,*)` fields driven by other nodes, including `Scale`.

## Properties

None (`props == {}`). The node has no enum/bool options.

## Forward formula

```
p  = Vector * Scale
p' = (p + 1e-6) * 0.999999                      # Blender precision nudge
xi, yi, zi = |floor(p'.x)|, |floor(p'.y)|, |floor(p'.z)|
select1 = (xi + yi + zi) is ODD                 # EEVEE: odd parity -> Color1 / Fac 1
Color   = Color1 if select1 else Color2
Fac     = 1.0    if select1 else 0.0
```

`Scale` (shape `(...,1)`) broadcasts over the `(...,3)` coordinate. The decision
is implemented as a per-pixel boolean mask and a hard `torch.where` select, so
`Color == lerp(Color2, Color1, Fac)` cellwise.

**Boundary placement.** The `(p + 1e-6) * 0.999999` nudge and the per-component
`abs(floor(.))` are taken from Blender. Away from exact boundaries they agree
with EEVEE. On an exact float32 boundary, the graphics backend may reassociate
or round the shader arithmetic differently from eager PyTorch and choose the
adjacent cell. The `abs` makes the pattern mirror-symmetric about the origin
(relevant for negative coordinates).

**Parity-to-color assignment (calibrated to EEVEE).** Which of the two
checkerboard phases is `Color1` was determined empirically, not read off the
shader source. Feeding the canonical Generated coordinate into the node and
comparing against `render_material` shows EEVEE assigns **`Color1` (and
`Fac = 1`) to the cell where `xi + yi + zi` is ODD** (and `Color2` / `Fac 0` to
even). With this convention non-boundary value previews match EEVEE tightly.
For the canonical plane `z` is constant at `0.5`, so parity includes
`floor(0.5*scale)`. At scale=2 that component lands on the exact `1.0` boundary;
Blender 5.1.2 through the WSL D3D12 shader path and eager PyTorch currently
round it to opposite sides. Because Z is constant, this one boundary decision
inverts the phase of the entire 2D checker rather than affecting only one grid
line. The render remains the oracle, so the gallery records the discrepancy.

## Differentiability

Plain torch ops; the autograd graph is intact for the differentiable path.

* **Color1 / Color2:** the output is a hard `torch.where` select, i.e. linear in
  the chosen color. Gradients flow exactly to whichever color a pixel selected
  (indicator masks). `gradcheck` passes (float64 CPU) for the `Color` output.
* **Vector / Scale:** the parity/selection is a piecewise-constant function of
  the coordinate (`floor`), so it has zero gradient almost everywhere and is
  non-differentiable on the cell boundaries. Per the design (no smooth
  surrogates), no anti-aliasing/soft-step is applied; gradients w.r.t. the
  coordinate or scale are therefore zero in the interior of every cell. This is
  the faithful EEVEE behavior, not a useful optimization signal.

## Known divergences from Blender

* **Exact boundaries in float32.** Against an independent reference of the same
  formula, the forward is bit-for-bit in float64 over thousands of random
  points. In float32, a coordinate landing exactly on a cell boundary can flip
  by one cell because the `(p+1e-6)*0.999999` nudge is reassociated or rounded
  differently by a GPU shader backend. Usually this affects measure-zero grid
  lines. If a constant coordinate axis lies on the boundary—as Generated.Z does
  on the canonical plane at scale=2—the decision instead flips every pixel.
* **Anti-aliased cell edges.** EEVEE applies no texture filtering on this node,
  so the only edge difference is render-side anti-aliasing where a cell boundary
  crosses a pixel. The alignment test crops a 2 px border (the partial-coverage
  plane edge) like the other analytic nodes; with the calibrated parity the
  interior is otherwise an exact match (measured `<= 1e-4` at 32 px).
* No other intended divergences.

## Alignment / gallery wiring

Both the gallery and the bpy alignment test drive the node from
`TexCoord.Generated`. The gallery uses the spec wiring directly
(`Generated -> Checker.Vector`); the alignment test additionally builds a
`(u, u, 0)` coordinate from the `X` channel only (Separate/Combine), which keeps
the comparison independent of the documented `make_plane_context` vs EEVEE
V-axis convention while still exercising the full trace -> execute -> render path.
The direct Generated comparison is pixel-perfect (`<= 4e-4` max) for the
non-boundary cases. The scale=2 gallery row deliberately retains the current
backend-sensitive whole-plane phase inversion described above.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| scale=2 | ![](images/ShaderNodeTexChecker/scale_2_bpy.png) | ![](images/ShaderNodeTexChecker/scale_2_torch.png) | ![](images/ShaderNodeTexChecker/scale_2_diff.png) | 0.5999 | 4.4 | 0.6000 |
| scale=5 (default) | ![](images/ShaderNodeTexChecker/scale_5_default_bpy.png) | ![](images/ShaderNodeTexChecker/scale_5_default_torch.png) | ![](images/ShaderNodeTexChecker/scale_5_default_diff.png) | 0.0001 | 77.1 | 0.0002 |
| scale=10 | ![](images/ShaderNodeTexChecker/scale_10_bpy.png) | ![](images/ShaderNodeTexChecker/scale_10_torch.png) | ![](images/ShaderNodeTexChecker/scale_10_diff.png) | 0.0001 | 76.9 | 0.0002 |
| scale=5 colored | ![](images/ShaderNodeTexChecker/scale_5_colored_bpy.png) | ![](images/ShaderNodeTexChecker/scale_5_colored_torch.png) | ![](images/ShaderNodeTexChecker/scale_5_colored_diff.png) | 0.0002 | 73.3 | 0.0004 |
