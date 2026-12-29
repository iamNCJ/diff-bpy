# Experimental planar subsurface diffusion

`render_full_shading(..., subsurface_scene=SubsurfaceDiffusion(...))` enables a
screen-space optimization surrogate for a locally flat Principled skin patch.
The closure now carries Subsurface Weight, Radius, and Scale. The existing default
render still uses its opaque Lambert fallback; the standalone SSS node also
retains its previous behavior.

```python
from diff_bpy.render import SubsurfaceDiffusion, render_full_shading

# visibility: linear direct-light multiplier, (H,W,1/3), row zero at world -Y.
scene = SubsurfaceDiffusion(plane_size=0.02, max_radius=0.003,
                            visibility=visibility)
image = render_full_shading(closure, ctx, light=light, engine="CYCLES",
                            subsurface_scene=scene)
```

Visibility multiplies direct irradiance for all surface lobes. The renderer
computes diffuse radiance normally, then blends it with a normalized, separable
RGB Gaussian convolution using Subsurface Weight. Each channel's Gaussian sigma
is `Radius[channel] * Scale`, converted to pixels using the square world-space
footprint. Red radii larger than green/blue create a red fringe in a shadow.
Specular reflections, coat, sheen, and emission are not diffused.

Kernel support is fixed from `max_radius` and resolution, not from a detached
parameter-dependent kernel size. Sigma is capped at `max_radius` and floored at
0.05 pixels for the delta-function limit. Replicated boundaries represent an
extending planar surface. Radius must contain three constant values, and Scale
must be a constant scalar; spatially varying profiles are rejected explicitly.
Weight may be spatial. The mode supports autograd through radius, scale, weight,
albedo, and upstream node controls. Default schema overrides keep unlinked SSS
sockets baked; use linked Value/RGB/CombineXYZ semantic controls for optimization
and source write-back. SSS IOR and anisotropy remain unmodelled.

This is **Gaussian diffusion of the diffuse component**, not Christensen-Burley
diffusion, measured skin optics, or Cycles Random Walk (Skin). It does not model
volume absorption, layered epidermis/dermis, thickness, curved-surface distances,
backlighting through thin features, or silhouette transport. The planar proxy
cannot establish anatomical or physical-parameter recovery from one image.

Tests cover constant-field preservation, the zero-weight limit, red shadow bleed,
finite-difference gradients, parameter forwarding, unchanged default shading,
sharp specular, and unsupported spatial radii.

The [Blender Principled documentation](https://docs.blender.org/manual/en/latest/render/shader_nodes/shader/principled.html)
describes the native Radius/Scale controls and the difference between diffusion
and random-walk methods. This proxy does not reproduce the native volume model.
