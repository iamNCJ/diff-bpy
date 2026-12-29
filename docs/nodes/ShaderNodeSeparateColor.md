# ShaderNodeSeparateColor

Status: implemented (RGB, HSV, HSL).

Splits a single color into three scalar channels according to the selected
color model. Implemented in `diff_bpy/nodes/separate_combine_color.py`
alongside its inverse `ShaderNodeCombineColor`.

## Sockets

Inputs:

| identifier | type | meaning |
|------------|------|---------|
| `Color`    | RGBA | input color, `(...,3)` in diff-bpy (alpha dropped) |

Outputs (identifiers are stable across modes; only the Blender UI label changes):

| identifier | type  | RGB | HSV | HSL |
|------------|-------|-----|-----|-----|
| `Red`      | VALUE | R   | H   | H   |
| `Green`    | VALUE | G   | S   | S   |
| `Blue`     | VALUE | B   | V   | L   |

Each output is a scalar `(...,1)` tensor.

## Property

| name | type | options |
|------|------|---------|
| `mode` | ENUM | `RGB`, `HSV`, `HSL` (default `RGB`) |

## Forward formulas

Let the input color be `(r, g, b)`.

- `RGB`: pass-through. `Red=r`, `Green=g`, `Blue=b`.
- `HSV`: `(h, s, v) = rgb_to_hsv(r, g, b)`.
- `HSL`: `(h, s, l) = rgb_to_hsl(r, g, b)`.

`rgb_to_hsv` (matching Blender `intern/math_color.c`):

```
cmax = max(r, g, b);  cmin = min(r, g, b);  delta = cmax - cmin
v = cmax
s = delta / cmax            (0 when cmax == 0)
rc = (cmax - r) / delta;  gc = (cmax - g) / delta;  bc = (cmax - b) / delta
h = (r == cmax) ? bc - gc
  : (g == cmax) ? 2 + rc - bc
  :               4 + gc - rc
h = h / 6;  if h < 0: h += 1;  if delta == 0: h = 0
```

`rgb_to_hsl` (matching Blender `intern/math_color.c`):

```
cmax = max(r, g, b);  cmin = min(r, g, b);  d = cmax - cmin
l = min(1, (cmax + cmin) / 2)
s = (l > 0.5) ? d / (2 - cmax - cmin) : d / (cmax + cmin)   (0 when d == 0)
h = (r == cmax) ? (g - b) / d + (g < b ? 6 : 0)
  : (g == cmax) ? (b - r) / d + 2
  :               (r - g) / d + 4
h = h / 6;  if d == 0: h = 0
```

All divisions use a graph-safe form that returns 0 when the denominator is 0.

## Differentiability

- Plain torch ops throughout; no smooth surrogates and no detaching.
- The `max`/`min` and the hue branch selection are implemented with
  `torch.where`. They are piecewise-smooth: the autograd graph stays intact and
  gradients are well-defined and finite everywhere except at exact channel ties
  (`r == g`, etc.) and the chroma/lightness boundaries, where the subgradient is
  set-valued (this matches the inherent non-smoothness of HSV/HSL).
- `gradcheck` passes on generic in-gamut colors that avoid those measure-zero
  boundaries (see `tests/nodes/test_separate_combine_color.py`).

## Supported enum modes

`RGB`, `HSV`, `HSL` — all implemented and validated against `colorsys`
(equivalent to Blender's standard conversion math) to machine precision.

## Known divergences from Blender

- Alpha is not modeled (diff-bpy colors are 3-channel); Blender's color sockets
  carry alpha but Separate Color does not output it.
- Hue is undefined for achromatic inputs; we report `0`, matching Blender.
- For out-of-gamut inputs (channels outside `[0, 1]`) the formulas still follow
  Blender's arithmetic, but results are only meaningful in `[0, 1]`.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| rgb -> red | ![](images/ShaderNodeSeparateColor/rgb_red_bpy.png) | ![](images/ShaderNodeSeparateColor/rgb_red_torch.png) | ![](images/ShaderNodeSeparateColor/rgb_red_diff.png) | 0.0002 | 71.5 | 0.0005 |
| rgb -> blue | ![](images/ShaderNodeSeparateColor/rgb_blue_bpy.png) | ![](images/ShaderNodeSeparateColor/rgb_blue_torch.png) | ![](images/ShaderNodeSeparateColor/rgb_blue_diff.png) | 0.0000 | 99.0 | 0.0000 |
| hsv -> hue | ![](images/ShaderNodeSeparateColor/hsv_hue_bpy.png) | ![](images/ShaderNodeSeparateColor/hsv_hue_torch.png) | ![](images/ShaderNodeSeparateColor/hsv_hue_diff.png) | 0.0002 | 73.4 | 0.0005 |
| hsv -> value | ![](images/ShaderNodeSeparateColor/hsv_value_bpy.png) | ![](images/ShaderNodeSeparateColor/hsv_value_torch.png) | ![](images/ShaderNodeSeparateColor/hsv_value_diff.png) | 0.0002 | 70.3 | 0.0005 |
| hsl -> lightness | ![](images/ShaderNodeSeparateColor/hsl_lightness_bpy.png) | ![](images/ShaderNodeSeparateColor/hsl_lightness_torch.png) | ![](images/ShaderNodeSeparateColor/hsl_lightness_diff.png) | 0.0002 | 72.9 | 0.0005 |
