# ShaderNodeCombineColor

Status: implemented (RGB, HSV, HSL).

Combines three scalar channels into a single color according to the selected
color model. Inverse of `ShaderNodeSeparateColor`. Implemented in
`diff_bpy/nodes/separate_combine_color.py`.

## Sockets

Inputs (identifiers are stable across modes; only the Blender UI label changes):

| identifier | type  | RGB | HSV | HSL |
|------------|-------|-----|-----|-----|
| `Red`      | VALUE | R   | H   | H   |
| `Green`    | VALUE | G   | S   | S   |
| `Blue`     | VALUE | B   | V   | L   |

Each input is a scalar `(...,1)` tensor. Unconnected inputs default to `0`.

Outputs:

| identifier | type | meaning |
|------------|------|---------|
| `Color`    | RGBA | output color, `(...,3)` in diff-bpy (alpha dropped) |

## Property

| name | type | options |
|------|------|---------|
| `mode` | ENUM | `RGB`, `HSV`, `HSL` (default `RGB`) |

## Forward formulas

Let the three inputs be `(x, y, z)` = `(Red, Green, Blue)`.

- `RGB`: `Color = (x, y, z)`.
- `HSV`: `Color = hsv_to_rgb(x, y, z)` with `(x, y, z) = (h, s, v)`.
- `HSL`: `Color = hsl_to_rgb(x, y, z)` with `(x, y, z) = (h, s, l)`.

`hsv_to_rgb` (matching Blender `intern/math_color.c`):

```
nr = clamp(|h*6 - 3| - 1, 0, 1)
ng = clamp(2 - |h*6 - 2|, 0, 1)
nb = clamp(2 - |h*6 - 4|, 0, 1)
r = ((nr - 1) * s + 1) * v
g = ((ng - 1) * s + 1) * v
b = ((nb - 1) * s + 1) * v
```

`hsl_to_rgb` (matching Blender `intern/math_color.c`):

```
nr = clamp(|h*6 - 3| - 1, 0, 1)
ng = clamp(2 - |h*6 - 2|, 0, 1)
nb = clamp(2 - |h*6 - 4|, 0, 1)
chroma = (1 - |2*l - 1|) * s
r = (nr - 0.5) * chroma + l
g = (ng - 0.5) * chroma + l
b = (nb - 0.5) * chroma + l
```

## Differentiability

- Plain torch ops throughout; no smooth surrogates and no detaching.
- `RGB` mode is a plain concatenation: fully differentiable.
- `HSV`/`HSL` modes are piecewise-linear in `h` (via `abs`/`clamp`) and linear
  in `s` and `v`/`l`. The graph stays intact; gradients are well-defined except
  at the sector kinks (`h*6 in {0,1,2,3,4,5,6}`) and the clamp/lightness
  boundaries, which are measure-zero.
- `gradcheck` passes on inputs that avoid those boundaries (see
  `tests/nodes/test_separate_combine_color.py`).

## Supported enum modes

`RGB`, `HSV`, `HSL` — all implemented and validated against `colorsys`
(equivalent to Blender's standard conversion math) to machine precision. A
`Separate(mode)` followed by `Combine(mode)` reproduces the original color.

## Known divergences from Blender

- Alpha is not modeled (diff-bpy colors are 3-channel); Blender's Combine Color
  has an `Alpha` input that diff-bpy ignores.
- For out-of-range inputs the formulas follow Blender's arithmetic, but results
  are only meaningful for inputs in `[0, 1]`.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| RGB (R gradient) | ![](images/ShaderNodeCombineColor/rgb_r_gradient_bpy.png) | ![](images/ShaderNodeCombineColor/rgb_r_gradient_torch.png) | ![](images/ShaderNodeCombineColor/rgb_r_gradient_diff.png) | 0.0001 | 74.4 | 0.0005 |
| HSV (H gradient) | ![](images/ShaderNodeCombineColor/hsv_h_gradient_bpy.png) | ![](images/ShaderNodeCombineColor/hsv_h_gradient_torch.png) | ![](images/ShaderNodeCombineColor/hsv_h_gradient_diff.png) | 0.0000 | 83.2 | 0.0002 |
| HSL (H gradient) | ![](images/ShaderNodeCombineColor/hsl_h_gradient_bpy.png) | ![](images/ShaderNodeCombineColor/hsl_h_gradient_torch.png) | ![](images/ShaderNodeCombineColor/hsl_h_gradient_diff.png) | 0.0001 | 77.5 | 0.0005 |
