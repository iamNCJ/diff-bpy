"""Layer Weight node (``ShaderNodeLayerWeight``).

A view-dependent weight generator used to build layered/coated materials. It has
two inputs -- ``Blend`` (scalar) and ``Normal`` (vector) -- and two scalar
outputs:

* ``Fresnel`` -- a dielectric Fresnel reflectance whose IOR is driven by
  ``Blend`` (``IOR = 1 / (1 - Blend)``). It is ~0 at facing incidence and rises
  toward 1 at grazing incidence.
* ``Facing`` -- ``1 - |dot(I, N)|`` after a ``Blend``-controlled gamma curve;
  ~0 where the surface faces the camera and ~1 at the silhouette.

Reference (Blender ``gpu_shader_material_layer_weight.glsl``)
-------------------------------------------------------------
::

    void node_layer_weight(float blend, vec3 N, vec3 I, out float fresnel, out float facing)
    {
      N = normalize(N);

      /* fresnel */
      float eta = max(1.0 - blend, 1e-5);
      vec3 I_view = (ProjectionMatrix[3][3] == 0.0) ? normalize(I) : vec3(0.0, 0.0, -1.0);
      fresnel = fresnel_dielectric(I_view, N, gl_FrontFacing ? 1.0 / eta : eta);

      /* facing */
      facing = abs(dot(I_view, N));
      if (blend != 0.5) {
        blend = clamp(blend, 0.0, 0.99999);
        blend = (blend < 0.5) ? 2.0 * blend : 0.5 / (1.0 - blend);
        facing = pow(facing, blend);
      }
      facing = 1.0 - facing;
    }

with the dielectric Fresnel::

    float fresnel_dielectric(vec3 Incoming, vec3 Normal, float eta)
    {
      float c = abs(dot(Incoming, Normal));
      float g = eta * eta - 1.0 + c * c;
      if (g > 0.0) {
        g = sqrt(g);
        float A = (g - c) / (g + c);
        float B = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
        return 0.5 * A * A * (1.0 + B * B);
      }
      return 1.0;  /* total internal reflection */
    }

Canonical-plane mapping
-----------------------
The canonical preview camera is **orthographic**, so ``I_view`` is the constant
ray direction ``(0, 0, -1)`` (the ``ProjectionMatrix[3][3] == 0`` branch).
``ctx.view`` is the unit direction *toward* the camera (``+Z`` on the flat
plane), so the incoming-ray direction is ``-ctx.view``. Both outputs only use
``|dot(I, N)|``, so the overall sign of ``I`` is irrelevant; we still pass the
incoming-ray direction to mirror the GLSL exactly. The front face is visible, so
``gl_FrontFacing`` is true and the Fresnel IOR is ``1 / eta = 1 / (1 - blend)``.

On the flat plane (``N = +Z``, ``I = -Z``) this collapses to
``Fresnel = ((n-1)/(n+1))^2`` with ``n = 1/(1-blend)`` and ``Facing = 0`` (the
surface exactly faces the camera). Both were verified against EEVEE 5.0.1 to
render precision for the facing case *and* for tilted normals fed into the
``Normal`` input (see ``tests/nodes/test_layer_weight.py``).

Normal input
------------
An *unconnected* ``Normal`` socket carries Blender's sentinel default ``(0,0,0)``
and, in the GPU shader, is bound to the shading normal. EEVEE binds *any*
uniformly-zero Normal to the shading normal -- the bare sentinel AND a linked
source that is a constant zero everywhere (e.g. a Light Path ray flag wired into
Normal): verified against the oracle, both give ``Facing = 0``, not ``1``. So
``Normal is None`` or a Normal that is zero everywhere falls back to
``ctx.normal``; a field that is zero only at isolated pixels is a real varying
input and stays zero there (matching EEVEE's per-pixel ``normalize(0) -> 0``).

Differentiability
-----------------
Pure torch throughout. ``Blend`` is differentiable (it drives both the IOR and
the facing gamma). The ``Normal`` input is differentiable via the analytic
``fresnel_dielectric`` / dot-product / ``pow`` chain; the only non-smooth points
are ``normalize`` at zero length (handled by a safe branch) and ``pow`` at
``facing == 0`` for exponents ``< 1`` (the grazing-vs-facing cusp). On the flat
plane the gradients w.r.t. ``Normal`` are well defined.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register


def _safe_normalize(v: torch.Tensor) -> torch.Tensor:
    """Normalize over the trailing channel dim; map the zero vector to itself.

    Mirrors Blender's ``normalize`` on the GPU (zero-length input yields the zero
    vector rather than NaNs). The non-degenerate path stays differentiable.
    """
    length = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    safe_len = torch.where(length == 0, torch.ones_like(length), length)
    return torch.where(length == 0, torch.zeros_like(v), v / safe_len)


def _fresnel_dielectric(incoming: torch.Tensor, normal: torch.Tensor,
                        eta: torch.Tensor) -> torch.Tensor:
    """Blender's ``fresnel_dielectric`` (unpolarized), per channel-reduced inputs.

    ``incoming`` and ``normal`` are vec3 fields ``(..., 3)``; ``eta`` is a scalar
    field ``(..., 1)``. Returns a scalar field ``(..., 1)`` in ``[0, 1]``.
    """
    c = (incoming * normal).sum(dim=-1, keepdim=True).abs()
    g2 = eta * eta - 1.0 + c * c
    # TIR branch (g2 <= 0) -> reflectance 1. Clamp inside sqrt so the gradient is
    # finite there; the result is overwritten by torch.where on that branch.
    g = torch.sqrt(g2.clamp_min(0.0))
    a = (g - c) / (g + c)
    # Guard the B denominator against the exact c==0 / g==... degeneracy.
    b_den = c * (g - c) + 1.0
    b = (c * (g + c) - 1.0) / b_den
    result = 0.5 * a * a * (1.0 + b * b)
    return torch.where(g2 > 0.0, result, torch.ones_like(result))


@register("ShaderNodeLayerWeight")
def layer_weight(inputs, props, ctx):
    """Layer Weight node forward (see module docstring for the formula).

    Inputs (post socket-conversion):
        ``Blend``  -- scalar field ``(..., 1)``; default ``0.5``.
        ``Normal`` -- vec3 field ``(..., 3)``; default sentinel ``(0,0,0)`` means
        "use the shading normal" -> falls back to ``ctx.normal``.

    Returns ``{"Fresnel": (...,1), "Facing": (...,1)}``.
    """
    inputs = inputs or {}
    blend = inputs.get("Blend")
    normal = inputs.get("Normal")

    if blend is None:
        blend = torch.full((1,), 0.5)

    # Geometric/shading normal for the fallback and to set dtype/device.
    if ctx is not None and getattr(ctx, "normal", None) is not None:
        geom = ctx.normal.to(blend.dtype)
    else:
        geom = torch.tensor([0.0, 0.0, 1.0], dtype=blend.dtype, device=blend.device)

    # Resolve the Normal input. EEVEE binds a Normal that is zero *everywhere* to
    # the shading normal -- the unconnected (0,0,0) sentinel AND a linked uniform-
    # zero source (e.g. a Light Path ray flag wired into Normal); the oracle gives
    # Facing=0 for both. A field that is zero only at isolated pixels is a real
    # varying input and stays zero there (EEVEE's per-pixel normalize(0) -> 0).
    if normal is None:
        n = geom
    else:
        normal = normal.to(blend.dtype)
        if bool(torch.all(normal == 0)):
            n = geom
        else:
            n = _safe_normalize(normal)

    n = _safe_normalize(n)

    # Incoming ray direction. The canonical camera is orthographic, so I_view is
    # the constant (0,0,-1); ctx.view points toward the camera, hence I = -view.
    # Both outputs use |dot(I, N)|, so the sign is immaterial -- we keep -view to
    # mirror the GLSL faithfully.
    if ctx is not None and getattr(ctx, "view", None) is not None:
        incoming = (-ctx.view).to(blend.dtype)
    else:
        incoming = torch.tensor([0.0, 0.0, -1.0], dtype=blend.dtype, device=blend.device)

    # Broadcast incoming/normal to a common field shape so dot products line up.
    incoming, n = torch.broadcast_tensors(incoming, n)

    # --- Fresnel --- IOR = 1 / eta with eta = max(1 - blend, 1e-5); front face.
    eta = (1.0 - blend).clamp_min(1e-5)
    fresnel = _fresnel_dielectric(incoming, n, 1.0 / eta)

    # --- Facing --- base = |dot(I, N)|, then a blend-controlled gamma, then 1 - .
    facing_base = (incoming * n).sum(dim=-1, keepdim=True).abs()

    # Gamma exponent: blend<0.5 -> 2*blend (in (0,1)); blend>0.5 -> 0.5/(1-blend)
    # (>1); blend==0.5 -> exponent 1 (identity). Built smoothly so Blend stays
    # differentiable; at exactly 0.5 both branches meet at 1.0.
    b = blend.clamp(0.0, 0.99999)
    exponent = torch.where(b < 0.5, 2.0 * b, 0.5 / (1.0 - b))
    # On the flat plane facing_base == 1 (the plane faces the camera), so the pow
    # is well away from its only non-smooth point (base 0 with a fractional
    # exponent). clamp_min(0) just guards a negative base from float noise.
    facing_gamma = torch.pow(facing_base.clamp_min(0.0), exponent)
    # When blend == 0.5 the GLSL skips the pow entirely (exponent 1 is identity,
    # so facing_gamma already equals facing_base there).
    facing = 1.0 - facing_gamma

    return {"Fresnel": fresnel, "Facing": facing}
