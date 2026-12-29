# ShaderNodeBsdfMetallic

**Status:** implemented and aligned. The full-shading `@pytest.mark.bpy`
test passes (no longer `xfail`): the conductor matches the EEVEE oracle to
~1.5% mean relative error.

## Summary

The Metallic BSDF is a pure conductor. It maps to
`BsdfClosure(kind="metallic", SurfaceParams(...))` on the `BSDF` output
socket (confirmed via `load_specs()["ShaderNodeBsdfMetallic"]`), carrying
`base_color` (from `Base Color`), `roughness`, `normal`, and a forced
`metallic = 1.0` (there is no dielectric/diffuse component).

## Input mapping

| Blender socket | SurfaceParams field | Notes |
|---|---|---|
| Base Color | `base_color` | F0 (reflectance at normal incidence) |
| Edge Tint | `edge_tint` | grazing-angle (F82) Fresnel tint |
| Roughness | `roughness` | |
| Anisotropy | `anisotropy` | threaded into the closure |
| Anisotropy Rotation | `anisotropy_rotation` | threaded into the closure |
| Normal | `normal` | optional; `(0,0,0)` means "use geometric normal" |
| Tangent | `tangent` | anisotropy frame |
| Weight | (unused) | mix weight; handled by Mix/Add closures upstream |
| (forced) | `metallic = 1.0` | pure conductor |

## Alignment

`render_full_shading` shades each closure with a BRDF derived from EEVEE's
own math (point-light radiance `P / (4*pi^2*d^2)`, plus an optimizable
world-ambient term) rather than the old single calibrated Cook-Torrance
lobe with a magic light constant. The metallic closure is shaded as a
**conductor**: a multiscatter GGX specular lobe with `F0 = base_color` and
F82 edge tint (single-scatter Schlick Fresnel plus a Fernandez-Aguera
multiscatter energy-compensation term, so rough metals keep their energy).
There is no diffuse component (`metallic = 1`).

The conductor highlight is HDR (peak ~50 units on the canonical plane), so
the `@pytest.mark.bpy` test asserts **relative** error: a small relative
error still leaves a large absolute max at the peak pixel. Measured against
the oracle the conductor aligns to **~1.5% mean relative error**, well
inside the test's thresholds (mean rel < 0.05, p95 rel < 0.12). It is no
longer `xfail`.

**Anisotropy (Cycles mode).** EEVEE ignores `Anisotropy` / `Rotation` /
`Tangent` entirely (verified bit-identical), so those inputs align to the
**Cycles** oracle instead: `render_full_shading(engine="CYCLES")` shades them
with the exact anisotropic GGX of `render/cycles_ggx.py` using the **Disney
aspect** mapping (`aspect = sqrt(1 - 0.9a)`, `alpha_x = α/aspect`,
`alpha_y = α·aspect` — positive `a` widens the tangent axis; the same mapping
as Principled, opposite in convention to the Glossy node). Measured vs the
Cycles oracle: aniso 0.9 (default radial tangent and UV tangent) and rotation
0.25 align to **~0.1–0.2% mean relative** (`test_bsdf_anisotropic.py::
test_cycles_alignment_principled_metallic`); the gallery's `[Cycles]` rows
(gold aniso 0.9 / rot 0.25 / aniso 1.0 UV streak) sit at PSNR 63–99.

## Tests

`tests/nodes/test_bsdf_metallic.py`:

- output socket identifier is `BSDF` (from the schema);
- returned closure is `BsdfClosure(kind="metallic", ...)` with the
  expected `SurfaceParams` field values, including the forced
  `metallic = 1.0` and correct broadcasting of the metallic field;
- a float64 `gradcheck` confirming gradients reach `base_color` /
  `roughness` **through** `render_full_shading` (BSDF -> Output graph,
  executed, then shaded);
- a `@pytest.mark.bpy` alignment test (BSDF -> `OutputMaterial.Surface`,
  trace / execute / `render_full_shading` vs `oracle.render_material`,
  2px crop) asserting **relative** error against the oracle (mean rel
  < 0.05, p95 rel < 0.12) -- it passes and is no longer `xfail`.

## Visual comparison

bpy EEVEE vs our PyTorch forward (full-shading) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel. Cases tagged **[Cycles]** are compared against the Cycles oracle instead -- the ground truth for Anisotropy / Rotation / Tangent, which EEVEE does not shade at all.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| gold | ![](images/ShaderNodeBsdfMetallic/gold_bpy.png) | ![](images/ShaderNodeBsdfMetallic/gold_torch.png) | ![](images/ShaderNodeBsdfMetallic/gold_diff.png) | 0.0016 | 49.2 | 0.0459 |
| silver | ![](images/ShaderNodeBsdfMetallic/silver_bpy.png) | ![](images/ShaderNodeBsdfMetallic/silver_torch.png) | ![](images/ShaderNodeBsdfMetallic/silver_diff.png) | 0.0000 | 60.4 | 0.0459 |
| gold aniso 0.9 [Cycles] | ![](images/ShaderNodeBsdfMetallic/gold_aniso_0_9_bpy.png) | ![](images/ShaderNodeBsdfMetallic/gold_aniso_0_9_torch.png) | ![](images/ShaderNodeBsdfMetallic/gold_aniso_0_9_diff.png) | 0.0003 | 66.6 | 0.0037 |
| gold aniso 0.9 rot 0.25 [Cycles] | ![](images/ShaderNodeBsdfMetallic/gold_aniso_0_9_rot_0_25_bpy.png) | ![](images/ShaderNodeBsdfMetallic/gold_aniso_0_9_rot_0_25_torch.png) | ![](images/ShaderNodeBsdfMetallic/gold_aniso_0_9_rot_0_25_diff.png) | 0.0000 | 99.0 | 0.0000 |
| gold aniso 1.0 uv streak [Cycles] | ![](images/ShaderNodeBsdfMetallic/gold_aniso_1_0_uv_streak_bpy.png) | ![](images/ShaderNodeBsdfMetallic/gold_aniso_1_0_uv_streak_torch.png) | ![](images/ShaderNodeBsdfMetallic/gold_aniso_1_0_uv_streak_diff.png) | 0.0002 | 66.9 | 0.0089 |
