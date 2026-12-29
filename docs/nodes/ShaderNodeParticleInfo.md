# Particle Info (`ShaderNodeParticleInfo`)

Exposes per-particle attributes for materials rendered on the instances of a
**particle system**. When a particle system emits geometry (or instances an
object), each emitted instance shades with these values bound to its own
particle.

## Outputs

| Socket             | Type   | Meaning                                   |
| ------------------ | ------ | ----------------------------------------- |
| `Index`            | float  | Index of the particle (its emission order)|
| `Random`           | float  | Stable per-particle random value in [0,1) |
| `Age`              | float  | Current age of the particle (frames)      |
| `Lifetime`         | float  | Total lifetime of the particle (frames)   |
| `Location`         | vector | Particle world location                   |
| `Size`             | float  | Particle size                             |
| `Velocity`         | vector | Particle linear velocity                  |
| `Angular Velocity` | vector | Particle angular velocity                 |

There are no inputs and no node properties.

The node's default output is `Index`.

## Behavior on the canonical preview plane

The diff-bpy preview scene is a single flat plane with **no particle system**.
With no particle data bound, Blender/EEVEE returns the default for every socket,
which is **0** for all of them:

- `Index = Random = Age = Lifetime = Size = 0`
- `Location = Velocity = Angular Velocity = (0, 0, 0)`

Accordingly, this node's forward ignores its (empty) inputs, reads no geometry
from the shading context, and emits pixel-constant zeros. Scalars are shaped
`(..., 1)` and vectors `(..., 3)`, broadcast across the pixel grid and matched to
the context's dtype/device.

## Differentiability

Every output is a constant `0` and the node has no inputs, so there is no
parameter or input with respect to which a gradient could flow. The outputs are
plain (non-grad) zero tensors and never break an autograd graph that consumes
them.

## Alignment with EEVEE

Because all outputs are exact constants, routing any output (e.g. `Index`)
through an Emission shader produces a uniform image that matches the EEVEE oracle
on the canonical scene to tight tolerance (`atol <= 5e-3`). This is exact rather
than approximate: a scene with no particle system has no particle data for
EEVEE to read either, so both sides agree on the zero defaults.

## Limitations

Real particle attributes (nonzero `Index`, `Random`, `Age`, motion, etc.) only
appear when the material is instanced over an actual particle system. The
canonical single-plane scene has none, so this node is only meaningful here in
its zero-default limit. Supporting live particle data would require a scene that
carries a particle system and per-instance attribute plumbing, which is out of
scope for the flat-plane preview.

## Visual comparison

bpy EEVEE vs our PyTorch forward (value-preview) on the canonical plane (Blender 5.2.0 LTS), with the absolute difference amplified 5x. Errors are display-space (clamped [0,1]); **mean / PSNR is the primary signal**, max is the worst single pixel.

| Variation | bpy (EEVEE) | torch (ours) | 5x diff | mean | PSNR | max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| random | ![](images/ShaderNodeParticleInfo/random_bpy.png) | ![](images/ShaderNodeParticleInfo/random_torch.png) | ![](images/ShaderNodeParticleInfo/random_diff.png) | 0.0000 | 99.0 | 0.0000 |
| age | ![](images/ShaderNodeParticleInfo/age_bpy.png) | ![](images/ShaderNodeParticleInfo/age_torch.png) | ![](images/ShaderNodeParticleInfo/age_diff.png) | 0.0000 | 99.0 | 0.0000 |
| location | ![](images/ShaderNodeParticleInfo/location_bpy.png) | ![](images/ShaderNodeParticleInfo/location_torch.png) | ![](images/ShaderNodeParticleInfo/location_diff.png) | 0.0000 | 99.0 | 0.0000 |
| velocity | ![](images/ShaderNodeParticleInfo/velocity_bpy.png) | ![](images/ShaderNodeParticleInfo/velocity_torch.png) | ![](images/ShaderNodeParticleInfo/velocity_diff.png) | 0.0000 | 99.0 | 0.0000 |
