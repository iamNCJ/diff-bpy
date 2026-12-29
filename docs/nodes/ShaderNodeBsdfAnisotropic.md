# ShaderNodeBsdfAnisotropic

Anisotropic (Glossy) BSDF — a pure-specular glossy reflection lobe with an
anisotropic microfacet distribution.

## Mapping

| Node input | Type         | diff-bpy handling |
|------------|--------------|-------------------|
| Color      | rgba (..,3)  | `SurfaceParams.base_color` (default 0.8, 0.8, 0.8) |
| Roughness  | float (..,1) | `SurfaceParams.roughness` (default 0.5) |
| Anisotropy | float (..,1) | `SurfaceParams.anisotropy` — inert in EEVEE mode (EEVEE ignores it, verified); **shaded and optimizable** with `engine="CYCLES"` |
| Rotation   | float (..,1) | `SurfaceParams.anisotropy_rotation` — same split as Anisotropy |
| Normal     | vector (..,3)| `SurfaceParams.normal` (0,0,0 -> geometric normal) |
| Tangent    | vector (..,3)| `SurfaceParams.tangent` (per-pixel fields fine) — same split; unconnected defaults to the radial-Z swirl in Cycles mode |
| Weight     | float (..,1) | ignored (closure-mixing weight, unused) |

Prop `distribution` (`BECKMANN` / `GGX` / `ASHIKHMIN_SHIRLEY` / `MULTI_GGX`,
default `MULTI_GGX`): EEVEE renders the first three identically as single-scatter
GGX, so they map to the single-scatter lobe; `MULTI_GGX` maps to the
multiscatter-compensated lobe. (In Cycles mode the same split applies —
BECKMANN / ASHIKHMIN_SHIRLEY, which genuinely differ in Cycles, are approximated
by single-scatter GGX; `MULTI_GGX` gets the Kulla-Conty energy scale.)

- Output socket: `BSDF`.
- Closure: `BsdfClosure(kind="glossy", params=SurfaceParams(...))`.
- `metallic` is forced to **1** (pure specular): the glossy closure is shaded as
  an F82-tinted conductor — no Lambert diffuse, and the specular response is
  tinted by the base color — giving a glossy metal-like reflection.

## Status

- Implemented: closure construction + param mapping; differentiable through the
  registered node forward and `render_full_shading` (gradient reaches Color and
  Roughness and is finite through the GGX specular lobe).
- **Alignment:** the glossy closure is shaded as a multiscatter-GGX / F82
  conductor derived from EEVEE's math (point-light radiance `P/(4·π²·d²)`,
  not a single calibrated Cook-Torrance lobe with a magic light constant). On
  the canonical scene it aligns to the EEVEE oracle at **~0.4% mean relative**
  error. The `@pytest.mark.bpy` alignment test is a passing guard (no longer
  `xfail`).
- **Anisotropy is inert in EEVEE (verified):** EEVEE 5.2 does not shade the
  Anisotropy / Rotation / Tangent inputs at all — renders are **bit-identical**
  for any values, including a connected spatially-varying RADIAL tangent, even
  under a grazing light where an anisotropic lobe would visibly stretch (same
  for Principled's Anisotropic inputs). In the default EEVEE mode the forward
  carries them on `SurfaceParams` but never shades them, so the isotropic lobe
  is **exact alignment, not a simplification**. Pinned by
  `tests/nodes/test_bsdf_anisotropic.py::test_eevee_ignores_anisotropy`, which
  fails loudly if a future Blender starts shading these inputs.
- **Cycles mode shades anisotropy** (`render_full_shading(engine="CYCLES")` vs
  `oracle.render_material(engine="CYCLES")`): the exact anisotropic-GGX model in
  `render/cycles_ggx.py` — `alpha = roughness²` split per axis
  (`alpha·(1∓a)` / `alpha/(1∓a)`, saturated to 1), radial-Z default tangent
  (verified identical to the Tangent node's RADIAL Z), rotation `+2π·rot`,
  height-correlated Smith, Color as closure weight (no Fresnel), and a
  Kulla-Conty MULTI_GGX energy scale with quadrature-derived isotropic albedo
  tables read at `sqrt(alpha_x·alpha_y)`. Aligns to the Cycles oracle at
  **~0.01–0.3% mean relative** across the isotropic sweep, aniso ±0.9, UV/radial
  tangents, rotation, and colored MULTI_GGX; a **procedural per-pixel tangent**
  (UV-driven sin/cos comb, traced through TexCoord/Math/CombineXYZ) bends the
  highlight into a curved arc at ~0.9% mean relative. Anisotropy / Rotation /
  Tangent all receive gradients (anisotropy self-recovery test: 0.6 recovered
  from 0.1).
- **Range-boundary caveat (this node only):** at `|Anisotropy| ≥ ~0.98` with a
  *straight* (e.g. UV) tangent, `alpha_x = α(1-a)` collapses toward zero and the
  streak becomes a sub-pixel, near-singular line (Cycles treats near-zero alpha
  as a singular reflection; the point-sampled forward catches ~8% of the streak
  energy at `a = 0.99`). Same sampling-not-model class as the White Noise xfail;
  asserted tight where resolvable and loosely bounded at the boundary
  (`test_cycles_alignment_glossy_extreme_boundary`). The default radial tangent
  stays aligned even at `a = 1.0` (~0.07%), and the Disney mapping
  (Metallic/Principled) never reaches this regime (`aspect ≥ sqrt(0.1)`).
- **Off-normal boundary (honest xfail):** under an oblique light the ortho
  camera never sees the mirror direction, so the whole image is far-from-peak
  GGX tail. There EEVEE's punctual-light specular is ~1.5-2.4x dimmer than the
  analytic GGX forward at mid roughness (~80% mean relative at roughness 0.4),
  consistent with EEVEE-Next evaluating punctual specular through its LTC
  area-light pipeline (transformed clamped-cosine tails die faster than the GGX
  power-law tail; not verified in source). Roughness 0.8 stays within ~1.6%
  (asserted) and diffuse within ~0.1%; the canonical near-normal scene is
  unaffected (~0.4-1%). See the `test_oblique_alignment_*` tests; light radius
  is not the cause (oracle lights default to radius 0, and radius 0 renders
  identically). **Confirmed vs Cycles:** the same oblique/grazing configs align
  to ~0.1–0.2% mean relative against the Cycles oracle across roughness 0.2–0.8
  — the analytic GGX forward matches a ground-truth path tracer exactly, so the
  gap is EEVEE's punctual-specular approximation, and this xfail would become a
  passing assert under a Cycles reference. (One separate sampling-class effect
  there: extreme aniso + a swirling tangent + oblique light compresses the
  response into a sub-pixel arc — res 32/96/256 gives 6.5%/1.2%/0.26% mean
  relative, converging with resolution, no model error.)

## Override note

For **EEVEE** alignment `Anisotropy`, `Rotation`, and `Tangent` need no forward
path: EEVEE itself ignores them (see above), so carrying them inert on
`SurfaceParams` is the faithful implementation. The **Cycles** engine mode is
where they shade (`render/cycles_ggx.py`); the schema override gives
`Anisotropy` its UI range `[-1, 1]` (the generated soft limits are ±10000) so it
optimizes with a sane transform. The `distribution` prop maps GGX / BECKMANN /
ASHIKHMIN_SHIRLEY to single-scatter and MULTI_GGX to multiscatter compensation
in both modes (Beckmann / Ashikhmin-Shirley genuinely differ in Cycles and are
approximated by GGX there).

## Visual comparison

bpy EEVEE vs our PyTorch forward (full-shading) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel. Cases tagged **[Cycles]** are compared against the Cycles oracle instead -- the ground truth for Anisotropy / Rotation / Tangent, which EEVEE does not shade at all.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| red | ![](images/ShaderNodeBsdfAnisotropic/red_bpy.png) | ![](images/ShaderNodeBsdfAnisotropic/red_torch.png) | ![](images/ShaderNodeBsdfAnisotropic/red_diff.png) | 0.0012 | 50.9 | 0.0384 |
| blue | ![](images/ShaderNodeBsdfAnisotropic/blue_bpy.png) | ![](images/ShaderNodeBsdfAnisotropic/blue_torch.png) | ![](images/ShaderNodeBsdfAnisotropic/blue_diff.png) | 0.0015 | 50.2 | 0.0384 |
| ggx_single_scatter | ![](images/ShaderNodeBsdfAnisotropic/ggx_single_scatter_bpy.png) | ![](images/ShaderNodeBsdfAnisotropic/ggx_single_scatter_torch.png) | ![](images/ShaderNodeBsdfAnisotropic/ggx_single_scatter_diff.png) | 0.0041 | 46.2 | 0.0126 |
| multi_ggx_default | ![](images/ShaderNodeBsdfAnisotropic/multi_ggx_default_bpy.png) | ![](images/ShaderNodeBsdfAnisotropic/multi_ggx_default_torch.png) | ![](images/ShaderNodeBsdfAnisotropic/multi_ggx_default_diff.png) | 0.0035 | 47.9 | 0.0080 |
| aniso 0.9 rot 0.25 (EEVEE ignores) | ![](images/ShaderNodeBsdfAnisotropic/aniso_0_9_rot_0_25_eevee_ignores_bpy.png) | ![](images/ShaderNodeBsdfAnisotropic/aniso_0_9_rot_0_25_eevee_ignores_torch.png) | ![](images/ShaderNodeBsdfAnisotropic/aniso_0_9_rot_0_25_eevee_ignores_diff.png) | 0.0025 | 40.2 | 0.0837 |
| aniso 0.9 radial tangent (EEVEE ignores) | ![](images/ShaderNodeBsdfAnisotropic/aniso_0_9_radial_tangent_eevee_ignores_bpy.png) | ![](images/ShaderNodeBsdfAnisotropic/aniso_0_9_radial_tangent_eevee_ignores_torch.png) | ![](images/ShaderNodeBsdfAnisotropic/aniso_0_9_radial_tangent_eevee_ignores_diff.png) | 0.0025 | 40.2 | 0.0837 |
| aniso 0.9 brushed disk [Cycles] | ![](images/ShaderNodeBsdfAnisotropic/aniso_0_9_brushed_disk_bpy.png) | ![](images/ShaderNodeBsdfAnisotropic/aniso_0_9_brushed_disk_torch.png) | ![](images/ShaderNodeBsdfAnisotropic/aniso_0_9_brushed_disk_diff.png) | 0.0000 | 99.0 | 0.0000 |
| aniso 0.9 uv tangent [Cycles] | ![](images/ShaderNodeBsdfAnisotropic/aniso_0_9_uv_tangent_bpy.png) | ![](images/ShaderNodeBsdfAnisotropic/aniso_0_9_uv_tangent_torch.png) | ![](images/ShaderNodeBsdfAnisotropic/aniso_0_9_uv_tangent_diff.png) | 0.0002 | 64.3 | 0.0141 |
| aniso 0.9 uv rot 0.125 [Cycles] | ![](images/ShaderNodeBsdfAnisotropic/aniso_0_9_uv_rot_0_125_bpy.png) | ![](images/ShaderNodeBsdfAnisotropic/aniso_0_9_uv_rot_0_125_torch.png) | ![](images/ShaderNodeBsdfAnisotropic/aniso_0_9_uv_rot_0_125_diff.png) | 0.0002 | 63.8 | 0.0105 |
| aniso -0.9 multi ggx [Cycles] | ![](images/ShaderNodeBsdfAnisotropic/aniso_0_9_multi_ggx_bpy.png) | ![](images/ShaderNodeBsdfAnisotropic/aniso_0_9_multi_ggx_torch.png) | ![](images/ShaderNodeBsdfAnisotropic/aniso_0_9_multi_ggx_diff.png) | 0.0001 | 70.1 | 0.0097 |
| aniso 0.9 combed tangent arc [Cycles] | ![](images/ShaderNodeBsdfAnisotropic/aniso_0_9_combed_tangent_arc_bpy.png) | ![](images/ShaderNodeBsdfAnisotropic/aniso_0_9_combed_tangent_arc_torch.png) | ![](images/ShaderNodeBsdfAnisotropic/aniso_0_9_combed_tangent_arc_diff.png) | 0.0003 | 53.9 | 0.0524 |
