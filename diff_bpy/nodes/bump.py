"""Bump node (``ShaderNodeBump``).

Perturbs the shading normal from a scalar ``Height`` field. In Blender 5.0 EEVEE
this is a *screen-space* operation: the GPU code takes the screen-space partial
derivatives of the position (``dFdx``/``dFdy`` of ``g_data.P``) and of the height
function, and combines them into a surface-gradient perturbation of the normal
(``source/blender/gpu/shaders/material/gpu_shader_material_bump.glsl``)::

    N = normalize(N);
    dist *= FrontFacing ? invert : -invert;        # FrontFacing == true here
    dPdx = dFdx(P) * derivative_scale;
    dPdy = dFdy(P) * derivative_scale;
    Rx = cross(dPdy, N);
    Ry = cross(N, dPdx);
    det = dot(dPdx, Rx);
    dHd = height_xy - height;                       # (dFdx(H), dFdy(H)) * filter_width
    surfgrad = dHd.x * Rx + dHd.y * Ry;
    strength = max(strength, 0.0);
    result = normalize(filter_width * abs(det) * N - dist * sign(det) * surfgrad);
    result = normalize(mix(N, result, strength));

The key magnitude factor is ``derivative_scale`` and how ``dHd`` is built. Both
are now derivable from the Blender 5.0 sources rather than approximated:

* ``derivative_scale_get()`` returns ``1.0 / film.scaling_factor``
  (``draw/engines/eevee/shaders/eevee_nodetree_lib.glsl``). The oracle renders at
  full resolution (``scaling_factor == 1``), so ``derivative_scale == 1.0`` and
  ``dPdx``/``dPdy`` are the raw screen-space position derivatives.
* ``height_xy`` is the height sub-function re-evaluated at the texture coordinate
  offset by ``dF_impl(texco) = gpu_dfdx(texco) * g_derivative_filter_width`` with
  ``g_derivative_filter_width = filter_width * derivative_scale_get()`` (the
  ``dF_branch`` macro in ``gpu/shaders/gpu_shader_codegen_lib.glsl``). To first
  order this makes ``dHd.x = filter_width * dFdx(H)`` -- i.e. the height
  difference carries the **same ``filter_width`` factor** that multiplies the
  ``abs(det) * N`` term. That factor was the missing piece; with it the per-node
  tilt magnitude matches EEVEE on a smooth/linear height field.

We have no rasteriser, so ``dFdx``/``dFdy`` of the already-sampled height and the
position grid (``ctx.position``) are taken as forward differences across the
canonical pixel grid. For a linear ``Height`` ramp this equals the hardware
``dFdx`` per-pixel slope, and for high-frequency noise this matches the EEVEE
oracle much better than the earlier 2x2 quad pairing; the test asserts a real
bound (with the AA border cropped).
For non-linear height fields the second-order term in EEVEE's offset
re-evaluation is not reproducible from the sampled field. One important case is
an unresolved hard edge: a filter-width offset re-evaluation may cross the
height discontinuity and see the full jump, while ``filter_width * dFdx`` of a
one-pixel sampled field would shrink that jump by 10x at the default
``Filter Width = 0.1``. We therefore treat height deltas larger than a smooth
unit ramp can produce over roughly 2 pixels as unresolved edges. That correction
is faded in only for large effective bump amplitudes; shallow surface grain and
mortar grooves align better with the smooth source-derived filter-width factor.

Differentiability: the forward is plain torch (finite differences are linear,
the rest is ``cross``/``dot``/``mix``/``normalize``). Gradients flow through
``Height``, ``Strength`` and ``Distance`` and the input ``Normal`` away from the
piecewise edge gate. Non-smooth points are the edge threshold/gate, the
``normalize`` cusp (safe-normalised to 0), and the ``abs``/``sign`` of the
determinant (constant sign on a regular grid).
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register

_EDGE_DERIVATIVE_THRESHOLD_PX = 2.0
_EDGE_PRESERVE_MIN_EFFECTIVE_DISTANCE = 0.08
_EDGE_PRESERVE_FADE_DISTANCE = 0.08


def _safe_normalize(v: torch.Tensor) -> torch.Tensor:
    """Normalize over the trailing channel dim; zero-length -> zero vector.

    Matches Blender's GPU ``normalize`` which yields the zero vector for a
    degenerate input instead of NaNs, and keeps the autograd graph intact on the
    non-degenerate path.
    """
    length = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    safe_len = torch.where(length == 0, torch.ones_like(length), length)
    return torch.where(length == 0, torch.zeros_like(v), v / safe_len)


def _quad_diff_x(field: torch.Tensor) -> torch.Tensor:
    """GPU-style forward difference along the W (column / +X) axis.

    ``field`` is ``(H, W, C)``. Each pixel receives ``right - current`` (the
    rightmost column repeats the last valid delta). This stands in for ``dFdx``
    on the canonical plane, where the column index increases with world +X.
    """
    d = torch.zeros_like(field)
    if field.shape[-2] < 2:
        return d
    d[..., :-1, :] = field[..., 1:, :] - field[..., :-1, :]
    d[..., -1, :] = d[..., -2, :]
    return d


def _quad_diff_y(field: torch.Tensor) -> torch.Tensor:
    """GPU-style forward difference along the H (row / +Y) axis.

    ``field`` is ``(H, W, C)``. Each pixel receives ``upper - current`` (the top
    row repeats the last valid delta). On the canonical plane the row index
    increases with world +Y (``v`` increases upward).
    """
    d = torch.zeros_like(field)
    if field.shape[-3] < 2:
        return d
    d[..., :-1, :, :] = field[..., 1:, :, :] - field[..., :-1, :, :]
    d[..., -1, :, :] = d[..., -2, :, :]
    return d


def _cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cross product over the trailing channel dim, broadcasting leading dims."""
    return torch.linalg.cross(a, b, dim=-1)


def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Dot product over the trailing channel dim, kept as ``(..., 1)``."""
    return (a * b).sum(dim=-1, keepdim=True)


def _height_delta(
    raw: torch.Tensor,
    fw: torch.Tensor,
    edge_factor: torch.Tensor,
    h: int,
    w: int,
) -> torch.Tensor:
    """Approximate EEVEE's filter-width offset height re-evaluation.

    Smooth height fields use the first-order source-derived ``fw * dFd(H)``.
    A large one-pixel sampled jump may be an unresolved threshold/noise edge:
    EEVEE's sub-function re-evaluation can cross the discontinuity and see a
    larger fraction of the jump. Preserve that extra jump gradually; applying it
    fully to shallow grain/mortar bumps over-tilts those materials.
    """
    threshold = _EDGE_DERIVATIVE_THRESHOLD_PX / float(max(1, min(h, w)))
    edge_scale = torch.lerp(fw, torch.ones_like(fw), edge_factor)
    scale = torch.where(raw.abs() > threshold, edge_scale, fw)
    return raw * scale


@register("ShaderNodeBump")
def bump(inputs, props, ctx):
    """Blender Bump node; see the module docstring for the EEVEE formula.

    Inputs (after the executor's socket-type conversion):

    * ``Strength``     -- scalar ``(..., 1)`` (clamped to ``>= 0``).
    * ``Distance``     -- scalar ``(..., 1)``; perturbation magnitude.
    * ``Filter Width`` -- scalar ``(..., 1)``; scales the ``abs(det) * N`` term.
      Overridden wholesale (socket value and fallback alike) by the opt-in
      ``ctx.bump_filter_width_override`` knob when that is set.
    * ``Height``       -- scalar field ``(..., 1)``; the bump height.
    * ``Normal``       -- vector ``(..., 3)``; the base normal. The Blender socket
      default ``(0, 0, 0)`` means "use the geometric normal", so an all-zero
      field falls back to ``ctx.normal``.

    Prop ``invert`` (bool) flips the sign of ``Distance``.

    Returns ``{"Normal": (..., 3)}`` -- a unit perturbed normal.

    The screen-space derivatives ``dFdx``/``dFdy`` of position and height are
    approximated by forward differences across the ``ctx`` pixel grid.
    When ``Height`` (or ``ctx``) is not a spatial field there is no gradient to
    take, so the node returns the base normal unchanged.
    """
    strength = inputs.get("Strength")
    distance = inputs.get("Distance")
    filter_width = inputs.get("Filter Width")
    height = inputs.get("Height")
    normal = inputs.get("Normal")

    # Schema defaults. The opt-in ``ctx.bump_filter_width_override`` (a plain,
    # deliberately non-differentiable float; e.g. 1.0 px to approximate Cycles'
    # ray-differential footprint) replaces both the socket value and the 0.1
    # schema fallback; the executor's precise ``_Height_dHd`` branch reads the
    # same override, so the two widths stay consistent.
    if strength is None:
        strength = torch.ones(1)
    if distance is None:
        distance = torch.full((1,), 0.001)
    override = getattr(ctx, "bump_filter_width_override", None)
    if override is not None:
        filter_width = torch.full((1,), float(override))
    elif filter_width is None:
        filter_width = torch.full((1,), 0.1)
    if height is None:
        height = torch.ones(1)

    # The Normal socket default (0,0,0) is Blender's sentinel for "geometric
    # normal". Substitute ctx.normal for a missing or all-zero normal field.
    if normal is None or bool((normal == 0).all()):
        normal = ctx.normal if ctx is not None else torch.tensor([0.0, 0.0, 1.0])

    dtype = height.dtype if torch.is_tensor(height) else torch.float32

    height = height.to(dtype)
    strength = strength.to(dtype)
    distance = distance.to(dtype)
    filter_width = filter_width.to(dtype)

    # Pick a reference spatial shape (H, W) from the height field or the context.
    base_normal = _safe_normalize(normal.to(dtype))

    # We need a (H, W) grid to take screen-space derivatives. Use the height
    # field's spatial dims if it is a field, else fall back to ctx.position.
    height_is_field = torch.is_tensor(height) and height.dim() >= 3
    have_ctx = ctx is not None and getattr(ctx, "position", None) is not None

    invert = -1.0 if props.get("invert", False) else 1.0
    # FrontFacing is always true on the canonical (camera-facing) plane.
    dist = distance * invert

    strength_c = strength.clamp(min=0.0)

    if not (height_is_field and have_ctx):
        # No spatial information to differentiate -> no perturbation. The bump
        # reduces to the (clamped-strength) base normal: mix(N, N, s) = N.
        if have_ctx:
            h, w = ctx.resolution
            out = _broadcast_to_grid(base_normal, h, w)
        else:
            out = base_normal
        return {"Normal": out}

    # Broadcast everything to the height field's (H, W, .) grid.
    h, w = height.shape[-3], height.shape[-2]
    position = ctx.position.to(dtype)  # (H, W, 3)
    N = _broadcast_to_grid(base_normal, h, w)  # (H, W, 3)

    # Screen-space derivatives of position and height.
    # derivative_scale == 1 at full render resolution (oracle case), so dPdx/dPdy
    # are the raw screen-space position derivatives.
    dPdx = _quad_diff_x(position)
    dPdy = _quad_diff_y(position)

    fw = _broadcast_to_grid(filter_width, h, w)

    if props.get("_edge_preserve", True):
        effective_distance = _broadcast_to_grid(dist.abs() * strength_c, h, w)
        edge_factor = (
            (effective_distance - _EDGE_PRESERVE_MIN_EFFECTIVE_DISTANCE) /
            _EDGE_PRESERVE_FADE_DISTANCE
        ).clamp(0.0, 1.0)
    else:
        edge_factor = _broadcast_to_grid(torch.zeros(1, dtype=dtype, device=height.device), h, w)

    # EEVEE builds dHd by re-evaluating the height sub-function at a texco offset
    # of filter_width pixels. When the executor has a connected Height subgraph it
    # supplies that precise re-evaluation directly (``_Height_dHd``, with the
    # filter_width factor already baked in) -- this is what matches EEVEE on
    # high-frequency procedural height that a sampled 1px difference aliases away.
    # Otherwise (constant/baked height, or smooth enough that the 1px difference
    # already matches) fall back to filter_width * dFd(H), with large-amplitude
    # unresolved jumps fading toward preserving more of the sampled jump.
    precise_dHd = inputs.get("_Height_dHd")
    if precise_dHd is not None:
        precise_dHd = precise_dHd.to(dtype)
        dHdx = precise_dHd[..., 0:1]  # (H, W, 1)
        dHdy = precise_dHd[..., 1:2]  # (H, W, 1)
    else:
        dHdx = _height_delta(_quad_diff_x(height), fw, edge_factor, h, w)  # (H, W, 1)
        dHdy = _height_delta(_quad_diff_y(height), fw, edge_factor, h, w)  # (H, W, 1)

    Rx = _cross(dPdy, N)
    Ry = _cross(N, dPdx)
    det = _dot(dPdx, Rx)  # (H, W, 1)

    surfgrad = dHdx * Rx + dHdy * Ry

    d = _broadcast_to_grid(dist, h, w)

    perturbed = fw * det.abs() * N - d * torch.sign(det) * surfgrad
    result = _safe_normalize(perturbed)
    mixed = torch.lerp(N, result, _broadcast_to_grid(strength_c, h, w))
    out = _safe_normalize(mixed)
    return {"Normal": out}


def _broadcast_to_grid(v: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Broadcast a constant or already-gridded value onto an ``(H, W, C)`` grid."""
    if v.dim() == 1:  # (C,) constant
        return v.reshape(1, 1, -1).expand(h, w, v.shape[-1])
    return v
