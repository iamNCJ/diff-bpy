# ShaderNodeWavelength

**Status:** Implemented (EEVEE GPU path). Differentiable w.r.t. the `Wavelength`
input. Pure-torch forward verified against an independent numpy reimplementation
of Blender's exact bake + lookup, and aligned against a live Blender 5.0.1 EEVEE
render to a measured interior max diff of ~5e-4 (tight; see below).

Converts a visible-light wavelength (nanometres) into a linear Rec.709 RGB color.

## Sockets / parameters

| Name         | Kind   | Channels          | Differentiable | Notes |
|--------------|--------|-------------------|----------------|-------|
| `Wavelength` | input  | scalar `(...,1)`  | **yes**        | nanometres; node UI range 380-780, default 500 |
| `Color`      | output | color `(...,3)`   | (carries grad) | linear Rec.709, clamped to `[0, 1]` |

There are **no node properties / enums** (`props` is empty).

## Forward

We reproduce Blender's **EEVEE GPU** path, because the alignment oracle renders
with EEVEE. The relevant Blender source:

* `node_shader_gpu_wavelength` (`node_shader_wavelength.cc`) bakes a 1-D ramp of
  `CM_TABLE + 1 = 257` texels via `IMB_colormanagement_wavelength_to_rgb_table`.
  Texel `i` is the color of wavelength `380 + 400/257 * i` nm, computed as

  ```
  xyz = wavelength_to_xyz(wl)        # CIE 1931 2-deg table, 5 nm spacing, lerp
  rgb = xyz_to_scene_linear(xyz)     # CIE XYZ(D65) -> scene-linear (Rec.709)
  rgb = max(rgb, 0)
  ```

  `wavelength_to_xyz` uses `ii = (wl - 380)/5`, `i = int(ii)` (truncate toward
  zero), linear interpolation between rows `i` and `i+1` of the 81-entry
  `cie_color_match` table; wavelengths outside `[380, 780)` give zero XYZ.

* `node_wavelength` (`gpu_shader_material_wavelength.glsl`) samples the ramp:

  ```
  t   = (wavelength - 380) / (780 - 380)
  rgb = texture(spectrummap, vec2(t, layer)).rgb   # GL_LINEAR, clamp-to-edge
  rgb *= 1.0 / 2.52                                # empirical scale, comps <= 1
  color = clamp(rgb, 0, 1)
  ```

Our `diff_bpy/nodes/wavelength.py`:

* embeds Blender's verbatim 81-entry `cie_color_match` table and the
  `XYZ_TO_REC709` matrix (the transpose of Blender's column-major
  `ocio::XYZ_TO_REC709`; for the default OCIO config scene-linear *is* Linear
  Rec.709 / D65, so `xyz_to_scene_linear` equals this matrix),
* bakes the same 257-texel ramp (`_ramp_table`, cached per dtype/device),
* applies `t = (wl - 380) / 400` and samples with `GL_LINEAR` / clamp-to-edge
  semantics (continuous index `u = t*N - 0.5`, clamped to `[0, N-1]`, linearly
  interpolated), then `* 1/2.52` and `clamp(0, 1)`.

### Behavioural notes / quirks reproduced

* The `1/2.52` scale and the final `clamp(0, 1)` are part of the **EEVEE** node;
  the Cycles/CPU node does neither (it returns un-scaled, un-upper-clamped
  scene-linear color). We match EEVEE.
* Out-of-range inputs clamp to the ramp edges: `wl < 380` (`t < 0`) maps to texel
  0, and `wl >= 780` maps to the last texel (~779.45 nm), which is essentially
  black (a residual ~4e-5 in red). 780 nm is therefore (near) black, not the
  first texel.

## Differentiability

The output is a piecewise-linear (hence almost-everywhere differentiable)
function of `Wavelength`; gradients flow through the `t` remap and the linear
ramp interpolation. Kinks occur only at the discrete texel boundaries, at the
`t`-out-of-range clamp limits (380 / 780 nm), and on `clamp(0, 1)` saturation;
all give zero gradient there, matching the underlying behaviour.
`torch.autograd.gradcheck` (float64, CPU) passes for inputs in a ramp interval's
interior with active components strictly inside `(0, 1)`.

The CIE color-matching table and the XYZ->RGB matrix are **constants**, not
optimisable parameters. This is correct: they are physical / color-management
data, not user knobs.

## Divergences

* **Cycles vs. EEVEE.** Cycles' `svm_node_wavelength` uses the same
  `wavelength_to_xyz` + XYZ->RGB conversion but returns the result directly
  (no ramp resampling, no `1/2.52`, no upper clamp). We reproduce the EEVEE GPU
  path (the oracle), so we intentionally diverge from Cycles.
* **XYZ -> scene-linear matrix.** Blender fills this from the active OCIO config
  (`get_xyz_to_scene_linear_matrix()`). We hardcode the default
  Linear-Rec.709/D65 matrix (`ocio::XYZ_TO_REC709`). A non-default OCIO config
  (different primaries / white) would change the colors. This, plus any
  difference between GPU `texture()` bilinear filtering and our exact CPU
  interpolation, is the only expected source of alignment residual.

## Alignment

Test: `tests/nodes/test_wavelength.py::test_wavelength_alignment` (marked
`@pytest.mark.bpy`). It wires
`TexCoord.Generated.x -> Math(*span +380) -> Wavelength.Color -> Emission ->
Output`, renders with the EEVEE oracle, and compares a 2-px interior crop.

Because we reproduce the exact bake + remap + bilinear sampling, the match is
tight: against a live Blender 5.0.1 EEVEE render the interior max diff is
**~5e-4** (mean ~5e-5), so the test asserts `atol < 5e-3` directly (no xfail).
The full-spectrum gallery and three sub-band variations all measure ~1e-3 at the
192-px gallery resolution. The pure-torch forward is additionally verified
exactly (`atol 1e-6`) against an independent numpy reimplementation of the same
bake + lookup, so the forward is known-correct independent of the render.

## Gallery

Build with `docs/nodes/_gallery_ShaderNodeWavelength.py` (uses
`diff_bpy.gallery.build_node_gallery`). It sweeps `wl = 380 + Generated.x * span`
into the node for four ranges (full 380-780 spectrum, blue-green band, green-red
band, and a narrow band), writing a bpy-vs-torch-vs-diff triptych into the
"Visual comparison" section of this file.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 450nm blue | ![](images/ShaderNodeWavelength/450nm_blue_bpy.png) | ![](images/ShaderNodeWavelength/450nm_blue_torch.png) | ![](images/ShaderNodeWavelength/450nm_blue_diff.png) | 0.0001 | 73.2 | 0.0004 |
| 530nm green | ![](images/ShaderNodeWavelength/530nm_green_bpy.png) | ![](images/ShaderNodeWavelength/530nm_green_torch.png) | ![](images/ShaderNodeWavelength/530nm_green_diff.png) | 0.0000 | 88.6 | 0.0001 |
| 580nm yellow | ![](images/ShaderNodeWavelength/580nm_yellow_bpy.png) | ![](images/ShaderNodeWavelength/580nm_yellow_torch.png) | ![](images/ShaderNodeWavelength/580nm_yellow_diff.png) | 0.0001 | 74.2 | 0.0003 |
| 650nm red | ![](images/ShaderNodeWavelength/650nm_red_bpy.png) | ![](images/ShaderNodeWavelength/650nm_red_torch.png) | ![](images/ShaderNodeWavelength/650nm_red_diff.png) | 0.0001 | 74.7 | 0.0003 |
