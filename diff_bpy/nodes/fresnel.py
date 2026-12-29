# Adapted for PyTorch by the diff-bpy authors from Blender shader code and data.
# See THIRD_PARTY_NOTICES.md and LICENSES/ for upstream notices and terms.

"""Fresnel node (``ShaderNodeFresnel``).

Computes the dielectric Fresnel reflectance factor for the shading point as seen
from the camera. In Blender 5.0 EEVEE the node is implemented in
``source/blender/gpu/shaders/material/gpu_shader_material_fresnel.glsl`` as::

    float fresnel_dielectric_cos(float cosi, float eta)
    {
      /* compute fresnel reflectance without explicitly computing
       * the refracted direction */
      float c = abs(cosi);
      float g = eta * eta - 1.0 + c * c;
      if (g > 0.0) {
        g = sqrt(g);
        float A = (g - c) / (g + c);
        float B = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
        return 0.5 * A * A * (1.0 + B * B);
      }
      return 1.0;  /* TIR: total internal reflection */
    }

    void node_fresnel(float ior, vec3 N, vec3 I, out float result)
    {
      float eta = max(ior, 0.00001);
      float cosi = dot(N, I);                 /* I points toward the viewer */
      result = fresnel_dielectric_cos(cosi, gl_FrontFacing ? eta : 1.0 / eta);
    }

where ``N`` is the (shading) normal and ``I`` is the *incoming* direction toward
the viewer -- exactly ``ctx.view`` on the canonical plane.

Flat-plane limit
----------------
On the canonical flat plane the geometric normal is ``+Z`` and the (ortho) view
direction is also ``+Z`` everywhere, so ``cosi = dot(N, V) = 1`` and the general
formula collapses to the Schlick-equivalent normal-incidence value
``((ior - 1) / (ior + 1))^2`` (verified: ``fresnel_dielectric_cos(1, eta)`` equals
that closed form exactly). The plane is front-facing toward the camera, so the
``eta`` branch is taken (no ``1/eta``). Tilting the ``Normal`` input away from
``+Z`` lowers ``cosi`` and raises the reflectance toward 1 (grazing angle), and a
total-internal-reflection regime (``g <= 0``, only reachable for ``eta < 1``)
returns exactly ``1``.

Inputs
------
* ``IOR``    -- scalar index of refraction (default ``1.5``). Differentiable.
* ``Normal`` -- vector shading normal (default socket ``(0, 0, 0)``, Blender's
  sentinel for "use the geometric normal"). A missing or all-zero field falls
  back to ``ctx.normal``; otherwise the supplied normal is safe-normalized and
  dotted with ``ctx.view``. Differentiable.

Output
------
* ``Fac`` -- scalar reflectance field ``(..., 1)`` in ``[0, 1]``.

Differentiability
-----------------
The forward is plain torch. ``IOR`` and ``Normal`` flow through smoothly; the
only non-smooth points are the ``abs(cosi)`` cusp (away from grazing on this
scene), the ``g > 0`` TIR branch (a flat constant ``1`` region), and the
zero-length cusp of the normal safe-normalize (returns ``0`` with zero gradient).
This forward is analytic and aligns tightly with EEVEE on the canonical plane.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register

_EPS = 1.0e-5


def _safe_normalize(v: torch.Tensor) -> torch.Tensor:
    """Normalize over the trailing channel dim; zero-length -> zero vector.

    Mirrors Blender's GPU ``normalize`` (degenerate input -> zero vector, no
    NaNs) and keeps the autograd graph intact on the non-degenerate path.
    """
    length = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    safe_len = torch.where(length == 0, torch.ones_like(length), length)
    return torch.where(length == 0, torch.zeros_like(v), v / safe_len)


def fresnel_dielectric_cos(cosi: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
    """Dielectric Fresnel reflectance from ``cos(theta_i)`` and ``eta``.

    Pure-torch port of Blender's ``fresnel_dielectric_cos``. ``cosi`` and ``eta``
    are scalar fields ``(..., 1)`` (broadcastable). Returns ``(..., 1)`` in
    ``[0, 1]``. When ``g <= 0`` (total internal reflection, only for ``eta < 1``)
    the result is exactly ``1``. The autograd graph is preserved on the dielectric
    branch; the TIR branch is a flat constant (zero gradient), matching the
    physics.
    """
    c = cosi.abs()
    g = eta * eta - 1.0 + c * c

    # Compute the dielectric branch on a TIR-safe ``g`` so sqrt never sees a
    # negative argument; ``torch.where`` selects the constant 1.0 where g <= 0.
    g_safe = g.clamp(min=0.0)
    g_root = torch.sqrt(g_safe)

    a = (g_root - c) / (g_root + c)
    # Denominators are >= 1 in magnitude on the dielectric branch, so no guard is
    # needed numerically; the expression mirrors the GPU code exactly.
    b = (c * (g_root + c) - 1.0) / (c * (g_root - c) + 1.0)
    dielectric = 0.5 * a * a * (1.0 + b * b)

    return torch.where(g > 0.0, dielectric, torch.ones_like(dielectric))


@register("ShaderNodeFresnel")
def fresnel(inputs, props, ctx):
    """Blender Fresnel node; see the module docstring for the EEVEE formula.

    Inputs (post socket-type conversion):

    * ``IOR``    -- scalar field ``(..., 1)``; defaults to the schema ``1.5``.
    * ``Normal`` -- vector field ``(..., 3)``; the socket default ``(0, 0, 0)``
      is Blender's sentinel for "geometric normal", so a missing or all-zero
      field falls back to ``ctx.normal``.

    Returns ``{"Fac": (..., 1)}`` -- the dielectric Fresnel reflectance evaluated
    at ``cosi = dot(N, ctx.view)``, front-facing (no ``1/eta``).
    """
    ior = inputs.get("IOR")
    normal = inputs.get("Normal")

    if ior is None:
        ior = torch.full((1,), 1.5)
    eta = ior.clamp(min=_EPS)

    # View direction toward the camera. On the canonical plane this is +Z.
    view = ctx.view if ctx is not None else torch.tensor([0.0, 0.0, 1.0])

    # The Normal socket default (0,0,0) is Blender's sentinel for "use the
    # geometric normal". Substitute ctx.normal for a missing or all-zero field.
    if normal is None or bool((normal == 0).all()):
        normal = ctx.normal if ctx is not None else torch.tensor([0.0, 0.0, 1.0])
        n = _safe_normalize(normal)
    else:
        n = _safe_normalize(normal)

    n = n.to(view.dtype) if torch.is_tensor(view) else n

    # cosi = dot(N, V) over the channel dim, kept as (..., 1).
    cosi = (n * view).sum(dim=-1, keepdim=True)

    fac = fresnel_dielectric_cos(cosi, eta)
    return {"Fac": fac}
