"""Output (sink) nodes.

The executor usually reads ``ir.output`` (the socket feeding Surface) directly,
so output nodes are normally no-ops. Material Output is evaluated when its
Displacement input is linked because Blender's default material displacement
method is bump-only: the displacement height perturbs the final shading normal.
"""

from __future__ import annotations

from dataclasses import replace

import torch

from diff_bpy import values
from diff_bpy.closure import (
    AddClosure,
    BsdfClosure,
    Closure,
    EmissionClosure,
    MixClosure,
)
from diff_bpy.nodes.bump import _quad_diff_x, _quad_diff_y, _safe_normalize, bump
from diff_bpy.nodes.registry import register


@register("ShaderNodeOutputMaterial", "ShaderNodeOutputWorld", "ShaderNodeOutputLight")
def output_node(inputs, props, ctx):
    surface = inputs.get("Surface")
    displacement = inputs.get("Displacement")
    displacement_dHd = inputs.get("_Displacement_dHd")
    if surface is None:
        return {}
    if displacement is not None and ctx is not None:
        surface = _apply_bump_displacement(surface, displacement, ctx, displacement_dHd)
    return {"Surface": surface}


def _apply_bump_displacement(surface, displacement, ctx, displacement_dHd=None):
    """Apply Material Output bump-only displacement to BSDF leaf normals.

    EEVEE's default material ``displacement_method`` is ``BUMP``. On the
    canonical plane, routing a height directly into Material Output.Displacement
    is equivalent to a Bump node with Strength=1, Distance=1 and Filter Width =
    ``ctx.displacement_filter_width`` (default 0.1, EEVEE's fixed footprint)
    feeding the BSDF Normal socket. A vector displacement is reduced to height by
    its component along the geometric normal; direct float links have already
    been socket-converted to ``(h, h, h)``, so this also recovers ``h``.
    """
    disp = values.to_vec3(displacement)
    geom = _broadcast_to_grid(ctx.normal.to(dtype=disp.dtype, device=disp.device), disp)
    height = (disp * geom).sum(dim=-1, keepdim=True)
    return _with_output_displacement(surface, height, ctx, disp, displacement_dHd)


def _output_bump_normal(height, current, ctx, like, displacement_dHd=None):
    if displacement_dHd is not None:
        return _source_derived_output_normal(displacement_dHd, ctx, like)

    has_current = current is not None and not _is_geometric_normal_sentinel(current)
    distance = torch.ones(1, dtype=like.dtype, device=like.device)
    compose_with_current = has_current
    if _height_is_unresolved(height):
        # When a high-frequency displacement is evaluated at Material Output,
        # EEVEE's derivative re-evaluation is dominated by that output height
        # rather than by an already-linked BSDF Normal or the geometric default.
        # A stronger output bump matches that regime while leaving smooth
        # displacement layers composed with their existing normal.
        distance = torch.full((1,), 64.0, dtype=like.dtype, device=like.device)
        compose_with_current = False
    inputs = {
        "Height": height,
        "Strength": torch.ones(1, dtype=like.dtype, device=like.device),
        "Distance": distance,
        # Opt-in derivative footprint; default 0.1 px is EEVEE's fixed width.
        "Filter Width": torch.full(
            (1,), getattr(ctx, "displacement_filter_width", 0.1),
            dtype=like.dtype, device=like.device,
        ),
    }
    if compose_with_current:
        inputs["Normal"] = current
    # The synthetic displacement bump is driven by displacement_filter_width
    # only; strip the Bump-node knob so it cannot override the socket above
    # (like the precise branch, which never reads it).
    if getattr(ctx, "bump_filter_width_override", None) is not None:
        ctx = replace(ctx, bump_filter_width_override=None)
    # Material Output displacement is EEVEE's bump-only material mode. Keeping
    # the smooth filter-width derivative here matches the observed displacement
    # cases better than the ShaderNodeBump-specific unresolved-edge correction.
    return bump(inputs, {"invert": False, "_edge_preserve": False}, ctx)["Normal"]


def _source_derived_output_normal(displacement_dHd, ctx, like):
    """Material Output displacement bump from EEVEE's precise derivative branch."""
    dtype, device = like.dtype, like.device
    dHd = displacement_dHd.to(dtype=dtype, device=device)
    h, w = dHd.shape[-3], dHd.shape[-2]
    normal = ctx.normal.to(dtype=dtype, device=device)
    if normal.dim() == 1:
        normal = normal.reshape(1, 1, -1).expand(h, w, normal.shape[-1])
    position = ctx.position.to(dtype=dtype, device=device)

    dPdx = _quad_diff_x(position)
    dPdy = _quad_diff_y(position)
    rx = torch.linalg.cross(dPdy, normal, dim=-1)
    ry = torch.linalg.cross(normal, dPdx, dim=-1)
    det = (dPdx * rx).sum(dim=-1, keepdim=True)
    surfgrad = dHd[..., 0:1] * rx + dHd[..., 1:2] * ry

    # Must equal the width the executor used for the ``dHd`` re-evaluation
    # offset; both read ``ctx.displacement_filter_width`` (default 0.1), so
    # they stay equal by construction. Plain float, non-differentiable.
    filter_width = torch.full_like(det, getattr(ctx, "displacement_filter_width", 0.1))
    return _safe_normalize(filter_width * det.abs() * normal - torch.sign(det) * surfgrad)


def _height_variation(height) -> float:
    if not torch.is_tensor(height) or height.dim() < 3:
        return 0.0
    dx = (height[:, 1:, :] - height[:, :-1, :]).abs().mean()
    dy = (height[1:, :, :] - height[:-1, :, :]).abs().mean()
    return float((dx + dy).detach())


def _height_is_unresolved(height) -> bool:
    variation = _height_variation(height)
    if variation <= 0.015:
        return False
    dynamic_range = float((height.max() - height.min()).detach())
    if dynamic_range <= 1e-8:
        return False
    return (variation / dynamic_range) > 0.2


def _with_output_displacement(surface, height, ctx, like, displacement_dHd=None):
    if surface is None:
        return None
    if isinstance(surface, EmissionClosure):
        return surface
    if isinstance(surface, BsdfClosure):
        params = surface.params
        normal = _output_bump_normal(height, params.normal, ctx, like, displacement_dHd)
        return BsdfClosure(surface.kind, replace(params, normal=normal))
    if isinstance(surface, MixClosure):
        return MixClosure(
            surface.fac,
            _with_output_displacement(surface.a, height, ctx, like, displacement_dHd),
            _with_output_displacement(surface.b, height, ctx, like, displacement_dHd),
        )
    if isinstance(surface, AddClosure):
        return AddClosure(
            _with_output_displacement(surface.a, height, ctx, like, displacement_dHd),
            _with_output_displacement(surface.b, height, ctx, like, displacement_dHd),
        )
    if isinstance(surface, Closure):
        return surface
    return surface


def _is_geometric_normal_sentinel(normal) -> bool:
    return torch.is_tensor(normal) and bool((normal == 0).all())


def _broadcast_to_grid(v: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    if like.dim() >= 3 and v.dim() == 1:
        return v.reshape(1, 1, -1).expand(*like.shape[:-1], v.shape[-1])
    return v
