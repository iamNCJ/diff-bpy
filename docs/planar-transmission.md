# Experimental planar transmission

`render_full_shading(..., transmission_scene=PlanarTransmission(...))` adds a
known-background surrogate for a front-facing Principled material on the
canonical plane. It is intended for single-image glass experiments. The opaque
default render path and schema exclusions remain unchanged.

```python
from diff_bpy.render import PlanarTransmission, render_full_shading

# linear_background: (H, W, 3), linear RGB, row zero at world -Y.
transport = PlanarTransmission(linear_background, distance=0.4, plane_size=2.0)
image = render_full_shading(closure, ctx, engine="CYCLES",
                            transmission_scene=transport)
```

The material stays a procedural node graph; the background is a separate scene
input. Do not put the target image into the material graph. A conventional PNG
background must be converted from sRGB to linear RGB and flipped vertically
before constructing the scene. Returned images follow the usual diff-bpy
world -Y row-zero convention; flip them before saving a conventional PNG.

The plane is at world z=0. Refraction crosses one air-to-dielectric interface
with IOR >= 1, then intersects a parallel radiance backdrop at z=-distance.
Snell refraction and bilinear background sampling differentiate through IOR,
normal, and ray coordinates. The background footprint is `plane_size` wide;
samples outside its bounds clamp to its edge. It can have a different pixel
resolution from the shading context.

The Principled `Transmission Weight` and nonmetallic fraction weight the
transmitted lobe. Schlick Fresnel removes reflected energy and
`sqrt(Base Color)` tints the transmission (checked against a smooth Cycles
interface). Nine deterministic Gaussian slope samples, with slope sigma equal
to roughness squared, approximate rough transmission. Gradients flow through
roughness and tint as well as IOR and normals. Existing GGX reflection, coat,
and sheen remain in the surface fold. Alpha uses continuous coverage and
composites the unrefracted background through holes in this opt-in mode.

This is a **single-interface surrogate**, not a path tracer or a complete glass
slab model. The rough transmission quadrature is not Cycles' GGX BTDF. There is
no exit interface, thickness, Beer-Lambert absorption, scene intersection,
caustic transport, total internal reflection from inside a volume, environment
map reflection, or subsurface scattering. `engine="CYCLES"` selects the existing
Cycles reflection model; it does not turn the transmission into path tracing.
`Glass`, `Refraction`, `Transparent`, and `Translucent` standalone BSDF nodes
remain excluded from tracing; use Principled's transmission and alpha inputs.

Tests in `tests/test_planar_transmission.py` cover Snell's law, finite-difference
derivatives, Fresnel/tint limits, roughness gradients, metal suppression, alpha,
orientation, and closure mixing.
