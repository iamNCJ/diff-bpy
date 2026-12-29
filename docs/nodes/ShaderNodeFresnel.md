# ShaderNodeFresnel

The **Fresnel** node returns the dielectric Fresnel reflectance factor `Fac` for
the shading point as seen from the camera. It is the standard weight used to
blend a glossy/transmission term into a shader at the correct angle dependence
(more reflection at grazing angles, less head-on).

## Sockets

| Direction | Identifier | Name | Type | Default | Notes |
| --- | --- | --- | --- | --- | --- |
| in | `IOR` | IOR | float | `1.5` | Index of refraction. Differentiable. |
| in | `Normal` | Normal | vector | `(0, 0, 0)` | Shading normal. The all-zero default is Blender's sentinel for "use the geometric normal". Differentiable. |
| out | `Fac` | Factor | float | -- | Reflectance in `[0, 1]`. |

No node-level properties.

## Semantics

Blender 5.0 EEVEE evaluates the node (in
`gpu_shader_material_fresnel.glsl`) as the dielectric Fresnel reflectance at the
cosine of the angle between the normal `N` and the incoming view direction `I`:

```
eta  = max(IOR, 1e-5)
cosi = dot(N, I)                         # I points toward the viewer
Fac  = fresnel_dielectric_cos(cosi, front_facing ? eta : 1/eta)

fresnel_dielectric_cos(cosi, eta):
    c = abs(cosi)
    g = eta*eta - 1 + c*c
    if g > 0:
        g = sqrt(g)
        A = (g - c) / (g + c)
        B = (c*(g + c) - 1) / (c*(g - c) + 1)
        return 0.5 * A*A * (1 + B*B)
    return 1.0                            # total internal reflection (eta < 1)
```

The forward reads the view direction from the shading context (`ctx.view`) and
uses the supplied `Normal`, or `ctx.normal` when the input is the all-zero
sentinel.

## Flat-plane limit

On the canonical preview plane the geometric normal is `+Z` and the orthographic
view direction is `+Z` everywhere, so `cosi = dot(N, V) = 1`. The general formula
then collapses exactly to the Schlick-equivalent normal-incidence reflectance:

```
Fac = ((IOR - 1) / (IOR + 1))^2
```

For example `IOR = 1.5` gives `Fac = 0.04`, and `IOR = 2.0` gives `Fac ≈ 0.111`.
The plane is front-facing toward the camera, so the `eta` branch is taken (no
`1/eta`). Feeding a non-default `Normal` tilts `cosi` below 1 and raises the
reflectance toward the grazing limit of `1`; an `IOR < 1` with a grazing normal
reaches the total-internal-reflection branch (`g <= 0`) and returns exactly `1`.

## Differentiability

The forward is plain torch and differentiable in both `IOR` and `Normal`. The
only non-smooth points are the `abs(cosi)` cusp (not reached on this front-facing
scene), the `g > 0` / TIR branch switch (the TIR side is a flat constant `1` with
zero gradient), and the zero-length cusp of the normal safe-normalize. Gradchecks
in `tests/nodes/test_fresnel.py` cover the smooth dielectric regime for both
inputs.

## Alignment

The node is analytic, so the value-preview render aligns tightly with EEVEE:
`Fac -> Emission.Color` on the canonical plane matches the reference to within
`5e-3` across a sweep of IOR values (`tests/nodes/test_fresnel.py`).

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| IOR=1.1 -> Fac~0.0023 | ![](images/ShaderNodeFresnel/ior_1_1_fac_0_0023_bpy.png) | ![](images/ShaderNodeFresnel/ior_1_1_fac_0_0023_torch.png) | ![](images/ShaderNodeFresnel/ior_1_1_fac_0_0023_diff.png) | 0.0000 | 115.7 | 0.0000 |
| IOR=1.45 -> Fac~0.0337 | ![](images/ShaderNodeFresnel/ior_1_45_fac_0_0337_bpy.png) | ![](images/ShaderNodeFresnel/ior_1_45_fac_0_0337_torch.png) | ![](images/ShaderNodeFresnel/ior_1_45_fac_0_0337_diff.png) | 0.0000 | 97.1 | 0.0000 |
| IOR=1.5 -> Fac=0.04 | ![](images/ShaderNodeFresnel/ior_1_5_fac_0_04_bpy.png) | ![](images/ShaderNodeFresnel/ior_1_5_fac_0_04_torch.png) | ![](images/ShaderNodeFresnel/ior_1_5_fac_0_04_diff.png) | 0.0000 | 93.2 | 0.0000 |
| IOR=2.0 -> Fac~0.1111 | ![](images/ShaderNodeFresnel/ior_2_0_fac_0_1111_bpy.png) | ![](images/ShaderNodeFresnel/ior_2_0_fac_0_1111_torch.png) | ![](images/ShaderNodeFresnel/ior_2_0_fac_0_1111_diff.png) | 0.0000 | 91.3 | 0.0000 |
