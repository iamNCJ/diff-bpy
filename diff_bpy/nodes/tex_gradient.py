# Adapted for PyTorch by the diff-bpy authors from Blender shader code and data.
# See THIRD_PARTY_NOTICES.md and LICENSES/ for upstream notices and terms.

"""Gradient texture node (``ShaderNodeTexGradient``).

Analytic procedural texture. The output is a single scalar ``fac`` computed from
the (optionally textured) input coordinate and then saturated to ``[0, 1]``;
``Color`` is the greyscale triple ``(fac, fac, fac)`` and ``Fac`` is the scalar
itself. This mirrors Blender 5.1 EEVEE / Cycles
(``gpu_shader_material_tex_gradient.glsl``: ``f = clamp(f, 0.0f, 1.0f)`` /
``node_tex_gradient.osl`` -> ``svm/svm_gradient``: ``f = saturatef(f)``).

Coordinate source
-----------------
The texture coordinate arrives on ``inputs["Vector"]`` as a ``(..., 3)`` field
when the socket is connected. When it is *absent* the node falls back to the
object's Generated coordinate (``ctx.generated``), matching Blender's behaviour
of substituting the Generated attribute for an unconnected texture-vector input.

Gradient types (operate on ``p = (x, y, z)``)
---------------------------------------------
* ``LINEAR``            -> ``x``
* ``QUADRATIC``         -> ``max(x, 0) ** 2``
* ``EASING``            -> smoothstep of ``clamp(x, 0, 1)``: ``3 t**2 - 2 t**3``
* ``DIAGONAL``          -> ``(x + y) / 2``
* ``RADIAL``            -> ``atan2(y, x) / (2*pi) + 0.5``
* ``SPHERICAL``         -> ``max(0.999999 - |p|, 0)``
* ``QUADRATIC_SPHERE``  -> ``max(0.999999 - |p|, 0) ** 2``

The spherical types bias the radius by ``1e-6`` exactly as Blender does, so a
unit-length coordinate yields exactly zero instead of float noise. Every type
is finally saturated to ``[0, 1]`` at the node output — Blender clamps
``Fac``/``Color`` in both EEVEE and Cycles.

Differentiability
-----------------
Every branch is built from plain torch ops (no smooth surrogates), so the
``Color``/``Fac`` outputs are differentiable w.r.t. the input coordinate (and
hence w.r.t. anything upstream, e.g. a Mapping transform). The non-smooth
clamps (``QUADRATIC``/``EASING``/``SPHERICAL`` and the final output saturate)
follow Blender exactly; their gradient is the usual sub-gradient that autograd
produces at the kink, and it is genuinely zero in the saturated regions.
``atan2`` in ``RADIAL`` is differentiable away from the origin (where it is
genuinely undefined, as in Blender).
"""

from __future__ import annotations

import math

import torch

from diff_bpy.nodes.registry import register


def _gradient_fac(p: torch.Tensor, gradient_type: str) -> torch.Tensor:
    """Compute the raw Blender gradient factor for a ``(..., 3)`` coordinate field.

    Returns a scalar field ``(..., 1)``. Mirrors Blender's ``calc_gradient`` /
    ``svm_gradient`` helpers, which return the *unsaturated* factor; the node
    body (:func:`tex_gradient`) applies the final ``clamp(f, 0, 1)`` exactly as
    ``node_tex_gradient`` / ``svm_node_tex_gradient`` do in EEVEE / Cycles.
    """
    x = p[..., 0:1]
    y = p[..., 1:2]

    if gradient_type == "LINEAR":
        return x
    if gradient_type == "QUADRATIC":
        r = x.clamp(min=0.0)
        return r * r
    if gradient_type == "EASING":
        r = x.clamp(0.0, 1.0)
        t = r * r
        return 3.0 * t - 2.0 * t * r
    if gradient_type == "DIAGONAL":
        return (x + y) * 0.5
    if gradient_type == "RADIAL":
        return torch.atan2(y, x) / (2.0 * math.pi) + 0.5
    if gradient_type in ("SPHERICAL", "QUADRATIC_SPHERE"):
        # Distance to the origin over all three axes. Blender biases by 1e-6
        # (max(0.999999 - |p|, 0) in both the EEVEE GLSL and Cycles SVM) so a
        # unit-length coordinate yields exactly zero instead of float noise.
        length = torch.linalg.vector_norm(p, dim=-1, keepdim=True)
        r = (0.999999 - length).clamp(min=0.0)
        if gradient_type == "QUADRATIC_SPHERE":
            return r * r
        return r

    raise NotImplementedError(
        f"ShaderNodeTexGradient gradient_type {gradient_type!r} not implemented"
    )


@register("ShaderNodeTexGradient")
def tex_gradient(inputs, props, ctx):
    """Forward for the Gradient texture node; see the module docstring."""
    vector = inputs.get("Vector")
    if vector is None:
        # Unconnected texture-vector input -> object Generated coordinate.
        vector = ctx.generated

    gradient_type = props.get("gradient_type", "LINEAR")
    fac = _gradient_fac(vector, gradient_type)
    # Blender saturates the factor at the node output: EEVEE's
    # node_tex_gradient does clamp(f, 0, 1) and Cycles' svm_node_tex_gradient
    # does saturatef(f) before writing Fac/Color.
    fac = fac.clamp(0.0, 1.0)

    # Color is the greyscale triple; Fac is the bare scalar (Blender semantics).
    color = fac.expand(*fac.shape[:-1], 3)
    return {"Color": color, "Fac": fac}
