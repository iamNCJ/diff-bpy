# ShaderNodeBackground

**Status:** Implemented (W3). Maps to an `EmissionClosure`, identical in behavior
to `ShaderNodeEmission` but exposed on the node's `Background` output socket.

## Output

| Output id    | Type             |
| ------------ | ---------------- |
| `Background` | `EmissionClosure` |

Note the output id is `Background`, **not** `BSDF`.

## Input -> closure mapping

| Node input | Conversion         | Closure field |
| ---------- | ------------------ | ------------- |
| `Color`    | `to_vec3(Color)`   | `color`       |
| `Strength` | `to_float(Strength)` | `strength`  |

Result:

```python
EmissionClosure(color=to_vec3(Color), strength=to_float(Strength))
```

Defaults (when an input socket is absent, mirroring `ShaderNodeEmission`):
`Color` -> `ones(3)`, `Strength` -> `ones(1)`.

The mapping is a pure tensor pass-through, so gradients flow from the rendered
image back to both `Color` and `Strength`.

## Alignment caveat

In `render_full_shading`, emission is folded directly into the output (no
Lambert/GGX scattering applied), so the Background node should align tightly
with the oracle. The `@pytest.mark.bpy` test asserts `max_diff <= 1e-2` and
`xfail`s with the measured difference if the rendering path diverges (for
example if the oracle treats Background as a world/environment light rather than
a surface emitter). Run the bpy suite to confirm the measured alignment in your
environment.

## Visual comparison

bpy EEVEE vs our PyTorch forward (full-shading) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| warm | ![](images/ShaderNodeBackground/warm_bpy.png) | ![](images/ShaderNodeBackground/warm_torch.png) | ![](images/ShaderNodeBackground/warm_diff.png) | 0.0002 | 71.8 | 0.0004 |
| cool | ![](images/ShaderNodeBackground/cool_bpy.png) | ![](images/ShaderNodeBackground/cool_torch.png) | ![](images/ShaderNodeBackground/cool_diff.png) | 0.0001 | 78.0 | 0.0002 |
