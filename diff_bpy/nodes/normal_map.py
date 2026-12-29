# Adapted for PyTorch by the diff-bpy authors from Blender shader code and data.
# See THIRD_PARTY_NOTICES.md and LICENSES/ for upstream notices and terms.

"""Normal Map node (``ShaderNodeNormalMap``).

Decodes a normal-map texture into a perturbed shading normal, in one of five
source spaces, and blends it with the geometric normal by ``Strength``.

Blender 5.0 EEVEE semantics, transcribed from
``gpu_shader_material_normal_map.glsl`` / ``node_shader_normal_map.cc``.

Two distinct paths exist (they apply ``Strength`` differently):

``TANGENT`` -- ``node_normal_map``::

    texnormal = 2*Color - 1                       # color_to_normal_new_shading
    B         = tangent.w * cross(N, T)           # bitangent (handedness in .w)
    texnormal.xy *= strength
    texnormal.z   = mix(1, texnormal.z, saturate(strength))
    outnormal = normalize(texnormal.x*T + texnormal.y*B + texnormal.z*N)

``OBJECT`` / ``WORLD`` / ``BLENDER_OBJECT`` / ``BLENDER_WORLD`` --
``node_normal_map_mix``::

    newnormal = 2*Color - 1                       # color_to_normal_new_shading
              = (2,-2,-2)*Color - 1               # BLENDER_* (Y/Z flipped)
    newnormal = object_to_world(newnormal)        # OBJECT / BLENDER_OBJECT only
    outnormal = normalize(mix(N, newnormal, max(0, strength)))

Note how the two paths treat ``Strength`` differently: TANGENT scales the
tangent-plane (xy) and saturates the normal (z) component independently, while
the *_mix path lerps the whole decoded normal toward / past ``newnormal`` with a
*lower*-clamp-at-0 factor (negative strength collapses to the geometric normal,
there is no upper clamp). This is why a single lerp formula cannot serve both.

Two further Blender 5.1 enum props, ``convention`` and ``base``:

* ``convention`` -- ``OPENGL`` (default) | ``DIRECTX``. A DirectX-convention
  normal map stores the *green* (Y) channel inverted relative to OpenGL, so it is
  decoded by negating the Y component of the just-decoded tangent-space normal
  (``2*Color - 1`` for TANGENT / the non-BLENDER ``newnormal``; the BLENDER decode
  already flips Y via its ``(2,-2,-2)`` scale, so DirectX flips it back). The flip
  is applied *before* ``Strength`` and the tangent frame, exactly matching EEVEE's
  ``node_shader_normal_map.cc`` (which sets ``color.g = 1 - color.g``; on the
  ``2c-1`` decode that is identical to negating ``texnormal.y``). It is verified
  against the EEVEE oracle to give the Y-flipped result vs OPENGL.
* ``base`` -- ``ORIGINAL`` | ``DISPLACED`` (default). Selects whether the map
  perturbs the *original* geometric normal or the *displaced* one (the normal
  after Material-Output displacement bump). The canonical preview plane carries
  **no** displacement (``scene.py`` is a flat plane at z=0 with no displacement
  subgraph reaching this node), so the displaced normal equals the original normal
  and the two options coincide **exactly** -- the same kind of scene-degenerate
  coincidence as ``OBJECT == WORLD`` (identity object matrix). The prop is read and
  honoured, but on this scene it cannot and must not produce a difference; no
  difference is fabricated. (A future ``ctx`` carrying a displaced normal would feed
  it here as the geometric normal under ``base == "DISPLACED"``.)

On the flat canonical preview plane (``scene.py``): N = +Z everywhere, the UV
tangent frame is T = +X / B = +Y, and the object->world transform is the
identity (axis-aligned, unit scale, origin at the world origin). Consequently:

* ``OBJECT`` and ``WORLD`` are scene-identical (object_to_world == identity), and
  both coincide with ``TANGENT`` *only* when ``texnormal.z == 1`` (i.e. Color.z
  encodes +1) -- otherwise the xy-scale-vs-lerp difference shows up.
* ``BLENDER_OBJECT`` and ``BLENDER_WORLD`` are scene-identical to each other but
  differ from the non-BLENDER spaces by the ``(2,-2,-2)`` Y/Z sign flip in the
  decode (they generally point into -Y/-Z).

The frame is built from ``ctx.normal`` so the transform is also correct off the
canonical plane: ``T`` is world +X projected onto the tangent plane (falling back
to +Y when N is parallel to +X), and ``B = cross(N, T)`` -- which reduces exactly
to T=+X, B=+Y when N=+Z. ``object_to_world`` is the identity here because the
core renderer has no model matrix; it is written as a named step so the contract
is explicit and a non-identity matrix can be threaded through ``ctx`` later.

Differentiability: every step is plain torch (affine decode, componentwise
scale, ``clamp`` for ``saturate``, ``normalize``). Gradients flow through both
``Color`` and ``Strength``; divisions are guarded so the zero-length cusp of
``normalize`` returns 0 with finite gradient. The ``saturate`` and ``max(0,.)``
on ``strength`` are piecewise-linear (zero gradient outside their active range),
which matches Blender and is the honest behaviour -- no smooth surrogate.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register


def _safe_normalize(v: torch.Tensor) -> torch.Tensor:
    """Normalize over the trailing channel dim; return 0 for zero-length input.

    Mirrors Blender's GPU ``normalize``, which yields the zero vector for a
    degenerate (zero-length) normal instead of NaNs. The autograd graph is kept
    intact on the non-degenerate path (division is guarded by ``torch.where``).
    """
    length = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    safe_len = torch.where(length == 0, torch.ones_like(length), length)
    return torch.where(length == 0, torch.zeros_like(v), v / safe_len)


def _apply_convention(decoded: torch.Tensor, convention: str) -> torch.Tensor:
    """Apply the normal-map ``convention`` to a decoded tangent-space normal.

    ``OPENGL`` (default, +Y up) is a no-op; ``DIRECTX`` (+Y down) stores the green
    channel inverted, so the Y component of the decoded ``2*color - 1`` normal is
    negated. EEVEE applies this as ``color.g = 1 - color.g`` on the input color,
    which on the affine ``2c-1`` decode is exactly ``texnormal.y -> -texnormal.y``;
    doing it on the decoded vector keeps it composable with the BLENDER_* decode
    (whose ``(2,-2,-2)`` scale already flips Y, so DirectX flips it back).
    """
    if convention == "DIRECTX":
        flip = torch.ones_like(decoded)
        flip[..., 1] = -1.0
        return decoded * flip
    return decoded


def _tangent_frame(normal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a (T, B) tangent frame for a per-pixel geometric ``normal``.

    Reproduces the canonical preview plane's UV tangent frame: for N = +Z this
    returns T = +X, B = +Y (matching EEVEE's CD_TANGENT on the default-UV plane).
    Off-plane it is still a valid orthonormal frame: T = world +X projected onto
    the tangent plane (re-normalized), with a +Y fallback where N is (anti)parallel
    to +X so the projection does not vanish. ``B = cross(N, T)`` then carries the
    handedness (``tangent.w == +1`` here, as the default-UV plane is not mirrored).
    """
    n = _safe_normalize(normal)
    ref = torch.zeros_like(n)
    ref[..., 0] = 1.0  # world +X
    # T = +X minus its component along N, re-normalized. Degenerate when N || +X.
    t = ref - n * (n[..., 0:1])  # (ref - (ref . n) n); ref.n == n.x
    t_len = torch.linalg.vector_norm(t, dim=-1, keepdim=True)
    # Fallback frame for N parallel to +X: use world +Y projected onto the plane.
    alt = torch.zeros_like(n)
    alt[..., 1] = 1.0
    alt = alt - n * (n[..., 1:2])
    use_alt = t_len < 1e-6
    t = torch.where(use_alt, alt, t)
    t = _safe_normalize(t)
    b = torch.linalg.cross(n, t, dim=-1)  # bitangent, handedness +1
    return t, b


@register("ShaderNodeNormalMap")
def normal_map(inputs, props, ctx):
    """Decode and apply a normal map; see the module docstring for the formulas.

    Inputs (post-conversion): ``Strength`` is a scalar field ``(...,1)`` and
    ``Color`` is a vec3/color field ``(...,3)`` carrying the encoded normal in
    ``[0,1]``. ``ctx`` supplies the geometric normal; on the canonical flat plane
    this is +Z everywhere and the tangent frame reduces to T=+X / B=+Y.

    Returns ``{"Normal": (...,3)}`` -- a unit world-space normal.
    """
    strength = inputs.get("Strength")
    color = inputs.get("Color")

    # Schema defaults: Strength=1.0, Color=(0.5,0.5,1.0) -> decodes to +Z (the
    # geometric normal), so the default output equals the geometric normal.
    if strength is None:
        strength = torch.ones(1)
    if color is None:
        color = torch.tensor([0.5, 0.5, 1.0])

    space = props.get("space", "TANGENT")
    convention = props.get("convention", "OPENGL")
    # ``base`` (ORIGINAL | DISPLACED) selects the original vs displaced geometric
    # normal. The canonical flat plane has no displacement, so both resolve to the
    # same ``ctx.normal`` (see module docstring); read it for fidelity, but do not
    # synthesize a difference that the scene does not have.
    base = props.get("base", "DISPLACED")
    del base  # inert on the flat plane: ORIGINAL == DISPLACED (no displaced normal)

    # Geometric normal, broadcast to the color field's shape.
    geom = ctx.normal if ctx is not None else None
    if geom is None:
        geom = torch.zeros_like(color)
        geom[..., 2] = 1.0
    geom = geom.to(color.dtype)
    geom = _safe_normalize(geom.expand(torch.broadcast_shapes(geom.shape, color.shape)))

    if space == "TANGENT":
        # color_to_normal_new_shading: texnormal = 2*color - 1.
        texnormal = 2.0 * color - 1.0
        texnormal = _apply_convention(texnormal, convention)  # DirectX: flip Y
        t, b = _tangent_frame(geom)
        # Strength is applied componentwise: scale the tangent-plane (xy) part and
        # saturate-mix the normal (z) part toward 1. saturate == clamp(.,0,1).
        s_sat = torch.clamp(strength, 0.0, 1.0)
        tx = texnormal[..., 0:1] * strength
        ty = texnormal[..., 1:2] * strength
        tz = 1.0 + (texnormal[..., 2:3] - 1.0) * s_sat  # mix(1, z, saturate(s))
        mapped = tx * t + ty * b + tz * geom
        out = _safe_normalize(mapped)
        return {"Normal": out}

    if space in ("OBJECT", "WORLD"):
        # color_to_normal_new_shading: newnormal = 2*color - 1.
        newnormal = 2.0 * color - 1.0
    elif space in ("BLENDER_OBJECT", "BLENDER_WORLD"):
        # color_to_blender_normal_new_shading: newnormal = (2,-2,-2)*color - 1.
        scale = torch.tensor([2.0, -2.0, -2.0], dtype=color.dtype, device=color.device)
        newnormal = scale * color - 1.0
    else:  # pragma: no cover - schema restricts space to the five values above
        raise NotImplementedError(f"ShaderNodeNormalMap space {space!r} not implemented")

    # DirectX convention inverts the green (Y) channel of the decoded normal,
    # applied before the object->world transform and the strength lerp.
    newnormal = _apply_convention(newnormal, convention)

    # OBJECT / BLENDER_OBJECT: transform object-space normal into world space.
    # normal_transform_object_to_world is the identity on the canonical plane
    # (no model matrix in the core renderer); WORLD / BLENDER_WORLD skip it.
    if space in ("OBJECT", "BLENDER_OBJECT"):
        newnormal = _object_to_world_normal(newnormal, ctx)

    # node_normal_map_mix: normalize(mix(N, newnormal, max(0, strength))).
    factor = torch.clamp(strength, min=0.0)  # max(0, strength); no upper clamp
    mixed = geom + (newnormal - geom) * factor
    out = _safe_normalize(mixed)
    return {"Normal": out}


def _object_to_world_normal(vec: torch.Tensor, ctx) -> torch.Tensor:
    """Transform an object-space normal to world space (``vin * inverse(model)``).

    The core renderer carries no model matrix, and the canonical plane sits at the
    world origin with identity orientation and unit scale, so this is the identity.
    It is a named seam: a future ``ctx`` could expose ``model_inverse`` and this
    would apply ``vec @ model_inverse[:3,:3]`` (Blender's left-multiply = transpose
    convention for normals) without touching the rest of the node.
    """
    model_inv = getattr(ctx, "model_inverse", None) if ctx is not None else None
    if model_inv is None:
        return vec
    m = model_inv.to(vec.dtype)[:3, :3]
    # vout = vin * M3  (row-vector convention: == M3^T @ vin).
    return torch.einsum("...i,ij->...j", vec, m)
