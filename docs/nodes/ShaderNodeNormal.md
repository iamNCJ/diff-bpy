# ShaderNodeNormal

## Status

Implemented and aligned. Forward: `diff_bpy/nodes/normal_node.py`
(`@register("ShaderNodeNormal")`). Tests: `tests/nodes/test_normal_node.py`.

The non-bpy suite (pure-torch known values, shapes, and a float64 gradcheck on
the differentiable `Dot` output) passes. The four `@pytest.mark.bpy` EEVEE
value-preview alignment cases pass with interior max abs diff well under the
`5e-3` tolerance (tight match; measured per-pixel agreement ~3e-4, dominated by
EEVEE's 16-bit framebuffer / sRGB quantization).

## Semantics

Blender's *Normal* node carries a **stored direction** and exposes two outputs:

| Output   | Type   | Formula                                              |
| -------- | ------ | ---------------------------------------------------- |
| `Normal` | vector | the stored direction, emitted **verbatim** (raw)     |
| `Dot`    | float  | `dot(normalize(input Normal), stored direction)`     |

The input socket `Normal` is a *direction* socket, so Blender normalizes it
before the dot; the stored direction is used **as-is** (it is not re-normalized,
so a non-unit stored vector comes back non-unit on the `Normal` output and
scales the `Dot` value).

These rules were verified against Blender 5.0.1 EEVEE:

* reading the `Normal` output of a node whose stored direction is `(0.3,0.4,0.5)`
  returns `(0.3,0.4,0.5)` (not the normalized `(0.42,0.57,0.71)`);
* feeding `TexCoord.Generated` (a non-unit field) into `Normal` and reading
  `Dot` matches `dot(normalize(generated), stored)` to render precision, and
  does **not** match `dot(generated, stored)` nor any variant with the stored
  vector normalized.

## Forward

```text
direction = stored direction (props["__direction__"], default (0,0,1))
n_in      = input Normal (default (0,0,1))
Normal    = direction                               # raw, broadcast to field shape
Dot       = sum(safe_normalize(n_in) * direction)   # scalar (...,1)
```

`safe_normalize` maps the zero vector to itself (Blender's `safe_normalize`),
so a zero-length input yields `Dot = 0` with no NaNs.

## Inputs / parameters and differentiability

| Name              | Kind                | Default     | Differentiable |
| ----------------- | ------------------- | ----------- | -------------- |
| `Normal` (input)  | vector socket       | `(0,0,1)`   | yes (when linked; flows through the autograd graph) |
| stored direction  | output-socket value | `(0,0,1)`   | **no** (see limitation) |

The `Dot` output is differentiable w.r.t. the input `Normal` away from the
zero-length cusp (verified by `torch.autograd.gradcheck` in float64). The
`Normal` output is a (broadcast) constant w.r.t. the differentiable inputs.

## Divergences / known limitations

* **Stored direction is not yet traceable.** Like `ShaderNodeValue` /
  `ShaderNodeRGB`, the Normal node keeps its constant in the **output** socket
  default rather than in an input socket or a node property. The canonical
  tracer (`diff_bpy/trace/from_node_tree.py`) only special-cases Value/RGB, so
  it does not surface this node's stored direction. The forward reads it from
  `props["__direction__"]` (default `(0,0,1)`). Until the tracer is extended to
  bake that output default, the stored direction is a baked constant and is
  **not optimizable**, and consumers (the alignment test, the gallery) must
  inject `props["__direction__"]` after tracing. This is the documented,
  expected limitation for output-default constants.
* **No re-normalization of the stored direction.** This matches EEVEE 5.0; the
  Blender manual's wording about a "unit" normal refers to how the UI ball
  widget produces values, not to a runtime normalization of arbitrary stored
  values.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| dot of generated | ![](images/ShaderNodeNormal/dot_of_generated_bpy.png) | ![](images/ShaderNodeNormal/dot_of_generated_torch.png) | ![](images/ShaderNodeNormal/dot_of_generated_diff.png) | 0.0002 | 72.6 | 0.0005 |
| dot of normal | ![](images/ShaderNodeNormal/dot_of_normal_bpy.png) | ![](images/ShaderNodeNormal/dot_of_normal_torch.png) | ![](images/ShaderNodeNormal/dot_of_normal_diff.png) | 0.0000 | 99.0 | 0.0000 |
| dot of object | ![](images/ShaderNodeNormal/dot_of_object_bpy.png) | ![](images/ShaderNodeNormal/dot_of_object_torch.png) | ![](images/ShaderNodeNormal/dot_of_object_diff.png) | 0.0000 | 99.0 | 0.0000 |
| stored normal | ![](images/ShaderNodeNormal/stored_normal_bpy.png) | ![](images/ShaderNodeNormal/stored_normal_torch.png) | ![](images/ShaderNodeNormal/stored_normal_diff.png) | 0.0000 | 99.0 | 0.0000 |
