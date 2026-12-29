"""Light Falloff shader node (``ShaderNodeLightFalloff``).

The Light Falloff node reshapes a light's *strength* by distance so that an
artist can dial the physical inverse-square falloff toward linear or constant.
It is a light-path utility node: its outputs are only meaningful when the shader
is evaluated for a ray that has a meaningful *light distance* (``Ray Length`` in
Cycles / the distance term in EEVEE's light evaluation).

Surface-shader semantics (what this forward implements)
-------------------------------------------------------
In a plain *surface* shader there is no associated light ray and therefore no
distance term. Blender's GPU implementation
(``gpu_shader_material.glsl`` -> ``node_light_falloff``) reflects this directly::

    void node_light_falloff(float strength, float smoothi,
                            out float quadratic, out float linear, out float constant)
    {
      quadratic = strength;
      linear = strength;
      constant = strength;
    }

i.e. with no distance available all three outputs collapse to the input
``Strength`` and the ``Smooth`` input has no effect. This forward reproduces that
exactly, so the node is fully differentiable in ``Strength`` (identity map) and
the ``Smooth`` input is accepted but, faithfully, does not change the result in
the surface-shader context.

Physical falloff (documented, not used here)
--------------------------------------------
When a light distance ``d`` *is* available (Cycles, or EEVEE inside the light
loop) the node computes, with ``strength`` ``s`` and smoothing ``b``:

    quadratic = s / max(d*d, 1e-7) * smooth_factor
    linear    = s / max(d,   1e-7) * smooth_factor
    constant  = s
    smooth_factor = (b > 0) ? d*d / (d*d + b)   ... near-light dampening

The canonical flat-plane preview scene has no light distance, so we implement the
surface-shader branch (the only one the tracer can feed) and call this out
honestly in the alignment test and docs.
"""

from __future__ import annotations

import torch

from .registry import register


@register("ShaderNodeLightFalloff")
def light_falloff(inputs, props, ctx):
    """Blender Light Falloff node (surface-shader semantics).

    Inputs
        ``Strength`` -- scalar field ``(..., 1)``. Differentiable; passed through
        identically to every output.
        ``Smooth`` -- scalar field ``(..., 1)``. Accepted for completeness but,
        in a surface shader with no light distance, has no effect (matches the
        GPU code). Differentiable inputs are never detached, so a zero-gradient
        path is preserved through it.

    Outputs
        ``Quadratic``, ``Linear``, ``Constant`` -- scalar fields ``(..., 1)``.
        With no light distance all three equal ``Strength``.

    The node has no node-level properties.
    """
    strength = inputs.get("Strength")
    smooth = inputs.get("Smooth")

    if strength is None:
        strength = torch.full((1,), 100.0)

    # Default Smooth to 0. We keep it in the graph (multiplying by a zero-valued,
    # broadcast term derived from it) only to avoid silently dropping a
    # differentiable input from the autograd graph; numerically it is a no-op.
    if smooth is None:
        smooth = torch.zeros_like(strength)

    # Faithful surface-shader behaviour: no distance term -> all outputs = strength.
    # ``+ 0.0 * smooth`` keeps Smooth attached to the graph (zero gradient) without
    # changing the value, mirroring that Blender ignores Smooth here.
    out = strength + 0.0 * smooth.sum(dim=-1, keepdim=True)

    return {"Quadratic": out, "Linear": out, "Constant": out}
