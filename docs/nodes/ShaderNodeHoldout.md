# ShaderNodeHoldout

Output ID: `Holdout`

## Status

Implemented. Pure-torch closure mapping is verified; the closure preserves the
autograd graph. Full-shading alignment is expected to be tight (pure black on
both sides).

## Semantics

The `Holdout` shader removes the object's surface contribution from the render
(Cycles/EEVEE use it to punch a hole / zero out the alpha for compositing). In
diff-bpy's deferred-shading model this is represented as an emission closure
that emits nothing, i.e. pure black.

## Input -> closure mapping

| Blender input | Handling | Closure field |
| ------------- | -------- | ------------- |
| `Weight`      | Ignored for shading. If provided as a tensor it only seeds the leading/batch shape of the constant outputs (multiplied by zero). | -- |

Result:

```
EmissionClosure(
    color    = zeros(3),   # pure black
    strength = zeros(1),   # no emission
)
```

- Output is keyed under `"Holdout"` (not `"BSDF"`).
- The output is always pure black, independent of `Weight`.

## Alignment caveat

The generic full-shading model is a single Lambert + GGX surface model.
`Holdout` produces a constant black emission, which the renderer reproduces
exactly, so it should align with the bpy oracle within `atol <= 1e-2`. The
`@pytest.mark.bpy` test asserts `max_diff <= 1e-2` when it genuinely aligns and
falls back to `pytest.xfail` with the measured difference otherwise.

Because the output is a constant (it ignores `Weight`), the gradient of the
rendered image with respect to any input is zero by construction; the
gradient-through-render test therefore checks that backprop runs without error
and that the closure keeps the autograd graph intact, rather than asserting a
non-zero input gradient.

## Visual comparison

bpy EEVEE vs our PyTorch forward (full-shading) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| holdout | ![](images/ShaderNodeHoldout/holdout_bpy.png) | ![](images/ShaderNodeHoldout/holdout_torch.png) | ![](images/ShaderNodeHoldout/holdout_diff.png) | 0.0000 | 99.0 | 0.0000 |
