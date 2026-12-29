# ShaderNodeGamma

**Status:** Implemented (full, differentiable).

Module: `diff_bpy/nodes/gamma.py`
Tests: `tests/nodes/test_gamma.py`

## Forward formula

A per-channel power (gamma) curve, with the base clamped at zero (Blender's
`node_gamma` / `gamma_correct`):

```
out = max(Color, 0) ** Gamma
```

`Gamma` is a scalar field applied uniformly to every color channel (the
`(..., 1)` scalar broadcasts over the `(..., 3)` color). With `Gamma = 1` the
node is the identity for non-negative colors.

## Inputs / parameters

| Socket   | Type  | Channels   | Differentiable | Notes |
|----------|-------|------------|----------------|-------|
| `Color`  | rgba  | `(..., 3)` | yes            | Default `(1,1,1,1)` -> `(1,1,1)`; alpha dropped by the value model. Clamped to `>= 0` before the power. |
| `Gamma`  | float | `(..., 1)` | yes            | Default `1`. Broadcasts over the color channels. |

Output: `Color` (rgba), `(..., 3)`.

No node properties (enums/bools).

## Differentiability

Plain torch ops, no smooth surrogates. `out = clamp(Color, 0) ** Gamma` is
differentiable in both inputs:

- w.r.t. `Color`: gradient is `Gamma * Color**(Gamma - 1)` where `Color > 0`,
  and `0` in the clamped region (`Color <= 0`). There is a kink at the clamp
  boundary `Color = 0`, and the derivative is singular at `Color = 0` for
  `Gamma < 1` (standard for a power curve).
- w.r.t. `Gamma`: gradient is `Color**Gamma * log(Color)` for `Color > 0`.

The autograd graph stays intact on the differentiable path (no
detach/item/numpy). `gradcheck` passes for both inputs when `Color` is kept
strictly positive and `Gamma` is away from the boundary (the clamp kink and the
`Color = 0` singularity are avoided, as is standard for testing such ops).

## Supported enum modes

None (this node has no enum/mode properties).

## Known divergences from Blender

- At exactly `Color = 0` and `Gamma = 0`, this forward returns `0 ** 0 = 1`
  (torch's `pow`), whereas Blender's `node_gamma` guards `color <= 0` and
  returns `0`. This is a measure-zero degenerate corner (requires a pixel value
  of exactly `0` together with a gamma of exactly `0`) and is not expected to
  arise in practice.
- For a clamped (negative) base with `Gamma <= 0`, the result is `0 ** Gamma`
  (`+inf` for `Gamma < 0`, `1` for `Gamma == 0`). Blender clamps the base to `0`
  identically, so this only differs in the same degenerate `Gamma <= 0`
  regime; the common case `Gamma > 0` matches Blender (`-> 0`).
- The input `Color` is treated as a 3-channel RGB value; alpha is not part of
  this node's output (consistent with the project's value model, where rgba
  sockets carry `(..., 3)`).
- The alignment test crops a 2px border to ignore antialiased edge pixels of
  the canonical plane (a render artifact, not a node-correctness issue);
  interior tolerance is `atol = 3e-3` vs EEVEE.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| gamma=0.45 | ![](images/ShaderNodeGamma/gamma_0_45_bpy.png) | ![](images/ShaderNodeGamma/gamma_0_45_torch.png) | ![](images/ShaderNodeGamma/gamma_0_45_diff.png) | 0.0002 | 72.7 | 0.0005 |
| gamma=1.0 | ![](images/ShaderNodeGamma/gamma_1_0_bpy.png) | ![](images/ShaderNodeGamma/gamma_1_0_torch.png) | ![](images/ShaderNodeGamma/gamma_1_0_diff.png) | 0.0001 | 74.3 | 0.0005 |
| gamma=2.2 | ![](images/ShaderNodeGamma/gamma_2_2_bpy.png) | ![](images/ShaderNodeGamma/gamma_2_2_torch.png) | ![](images/ShaderNodeGamma/gamma_2_2_diff.png) | 0.0001 | 76.2 | 0.0005 |
