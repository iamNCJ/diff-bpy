# ShaderNodeBsdfPrincipled

**Principled BSDF** — the main PBR surface. Status: implemented, full-shading.
The shading model is **derived from EEVEE's math**, not a single calibrated lobe:
the point light contributes radiance `P/(4*pi^2*d^2)`, and each closure gets its
own BRDF — Lambert diffuse `base*(1-metallic)` plus an optimizable world-ambient
term, a multiscatter GGX dielectric specular lobe (F0 from the *Specular IOR
Level*, defaulting to 0.04), and a multiscatter GGX conductor lobe for the
metallic part (F0 = base color). Diffuse, dielectric-specular, and metallic
surfaces all align to EEVEE at roughly **1–3% mean relative error** across
roughness; the largest residuals are at the HDR specular highlights. This
replaces the earlier single shared Cook-Torrance lobe with a magic light
constant, and the specular/metallic xfails it carried are now passing.

## Inputs (subset used)
`Base Color`, `Metallic`, `Roughness`, `IOR`, `Alpha`, `Normal`, `Emission
Color`, `Emission Strength`. Produces a `BsdfClosure('principled', ...)`.

## Forward
Produces a `BsdfClosure('principled', ...)`, folded under the canonical point
light by `render`. The fold (`render/eevee_forward.py`) sums, per EEVEE's
closures: Lambert diffuse `base*(1-metallic)` (irradiance + ambient), a
multiscatter GGX (Trowbridge-Reitz D, Smith G1 visibility, Schlick Fresnel)
dielectric lobe weighted by `(1-metallic)` with F0 from *Specular IOR Level*,
and a multiscatter GGX conductor lobe weighted by `metallic` with F0 = base
color. Multiscatter energy is restored via Karis' analytic split-sum so rough
metals keep their energy (EEVEE runs multiscatter GGX by default).

## Anisotropy (Cycles mode)

EEVEE ignores `Anisotropic` / `Anisotropic Rotation` / `Tangent` entirely
(verified bit-identical — see `ShaderNodeBsdfAnisotropic.md`), so those inputs
align to the **Cycles** oracle: `render_full_shading(engine="CYCLES")` shades
them with the exact anisotropic GGX of `render/cycles_ggx.py` using the Disney
aspect mapping (`aspect = sqrt(1 - 0.9a)`; the default unconnected tangent is
the radial-Z swirl, per-pixel tangent fields are supported, rotation is
`+2π·rot`). Measured vs the Cycles oracle (`test_bsdf_anisotropic.py`):

- conductor (`Metallic = 1`): aniso 0.9 / rotation 0.25 — **~0.03–0.13% mean
  relative**; the Blender-UI reference config (Roughness 0.3, Anisotropic 1.0,
  Rotation 0.5) — **~0.3%**, and rotation 0.5 ≡ rotation 0 is pinned on the
  oracle itself (half-turn flips T → −T, the lobe is quadratic in T);
- a **procedural per-pixel tangent** (UV-driven sin/cos comb wired through
  TexCoord → Math → CombineXYZ) bends the highlight into a curved arc and
  aligns to **~0.3% mean relative** — see the `[Cycles]` gallery rows below;
- dielectric (`Metallic = 0`): the aniso lobe shape is right but Cycles layers
  diffuse under specular differently — a known **~4%** residual, bounded (not
  xfail'd) in the tests.

Anisotropic / Rotation / Tangent all receive gradients in Cycles mode (an
anisotropy self-recovery optimization test passes).

## Differentiability
Differentiable w.r.t. all the float/color inputs above.

## Experimental transmission

An explicit `transmission_scene=PlanarTransmission(...)` enables a known
background, single-interface refraction surrogate, including gradients through
`Transmission Weight`, `IOR`, `Roughness`, `Base Color`, and `Normal`. Alpha
composites the background. See [the transport contract](../planar-transmission.md)
for image orientation, assumptions, and limitations. The default opaque EEVEE
alignment, excluded standalone transmission BSDF nodes, and unmodelled SSS
diffusion are unchanged.

An explicit `subsurface_scene=SubsurfaceDiffusion(...)` separately enables a
[planar RGB diffusion surrogate](../subsurface-diffusion.md) for
`Subsurface Weight/Radius/Scale`. These fields are carried by the Principled
closure; default rendering still ignores them. Linked semantic controls can be
optimized and written back without changing default socket policies. Real
closed-mesh Cycles SSS remains the validation renderer for the skin pilot.

## Visual comparison

bpy EEVEE vs our PyTorch forward (full-shading) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel. Cases tagged **[Cycles]** are compared against the Cycles oracle instead -- the ground truth for Anisotropy / Rotation / Tangent, which EEVEE does not shade at all.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| red | ![](images/ShaderNodeBsdfPrincipled/red_bpy.png) | ![](images/ShaderNodeBsdfPrincipled/red_torch.png) | ![](images/ShaderNodeBsdfPrincipled/red_diff.png) | 0.0112 | 36.1 | 0.0335 |
| green | ![](images/ShaderNodeBsdfPrincipled/green_bpy.png) | ![](images/ShaderNodeBsdfPrincipled/green_torch.png) | ![](images/ShaderNodeBsdfPrincipled/green_diff.png) | 0.0102 | 38.1 | 0.0263 |
| grey | ![](images/ShaderNodeBsdfPrincipled/grey_bpy.png) | ![](images/ShaderNodeBsdfPrincipled/grey_torch.png) | ![](images/ShaderNodeBsdfPrincipled/grey_diff.png) | 0.0201 | 33.9 | 0.0263 |
| metal aniso 0.9 [Cycles] | ![](images/ShaderNodeBsdfPrincipled/metal_aniso_0_9_bpy.png) | ![](images/ShaderNodeBsdfPrincipled/metal_aniso_0_9_torch.png) | ![](images/ShaderNodeBsdfPrincipled/metal_aniso_0_9_diff.png) | 0.0002 | 70.8 | 0.0024 |
| metal aniso 0.9 rot 0.25 [Cycles] | ![](images/ShaderNodeBsdfPrincipled/metal_aniso_0_9_rot_0_25_bpy.png) | ![](images/ShaderNodeBsdfPrincipled/metal_aniso_0_9_rot_0_25_torch.png) | ![](images/ShaderNodeBsdfPrincipled/metal_aniso_0_9_rot_0_25_diff.png) | 0.0000 | 99.0 | 0.0000 |
| metal aniso 1.0 uv streak [Cycles] | ![](images/ShaderNodeBsdfPrincipled/metal_aniso_1_0_uv_streak_bpy.png) | ![](images/ShaderNodeBsdfPrincipled/metal_aniso_1_0_uv_streak_torch.png) | ![](images/ShaderNodeBsdfPrincipled/metal_aniso_1_0_uv_streak_diff.png) | 0.0002 | 66.5 | 0.0057 |
| metal aniso 1.0 uv streak rot 0.25 [Cycles] | ![](images/ShaderNodeBsdfPrincipled/metal_aniso_1_0_uv_streak_rot_0_25_bpy.png) | ![](images/ShaderNodeBsdfPrincipled/metal_aniso_1_0_uv_streak_rot_0_25_torch.png) | ![](images/ShaderNodeBsdfPrincipled/metal_aniso_1_0_uv_streak_rot_0_25_diff.png) | 0.0002 | 66.5 | 0.0056 |
| metal aniso 1.0 rot 0.5 [Cycles] | ![](images/ShaderNodeBsdfPrincipled/metal_aniso_1_0_rot_0_5_bpy.png) | ![](images/ShaderNodeBsdfPrincipled/metal_aniso_1_0_rot_0_5_torch.png) | ![](images/ShaderNodeBsdfPrincipled/metal_aniso_1_0_rot_0_5_diff.png) | 0.0001 | 69.1 | 0.0056 |
| metal aniso 1.0 combed tangent [Cycles] | ![](images/ShaderNodeBsdfPrincipled/metal_aniso_1_0_combed_tangent_bpy.png) | ![](images/ShaderNodeBsdfPrincipled/metal_aniso_1_0_combed_tangent_torch.png) | ![](images/ShaderNodeBsdfPrincipled/metal_aniso_1_0_combed_tangent_diff.png) | 0.0002 | 63.9 | 0.0121 |
