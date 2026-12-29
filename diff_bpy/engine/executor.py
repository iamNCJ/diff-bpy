"""The graph executor: topological evaluation with autograd.

Pure torch, no bpy. Walks the ancestors of ``ir.output`` in topological order
(unreachable side branches are never evaluated), resolves each input binding
(link / const / param), applies Blender's implicit socket type conversion,
dispatches to the registered node forward, and caches outputs. The value at
``ir.output`` (a tensor or a Closure) is returned.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Optional

import torch

from diff_bpy import values
from diff_bpy.closure import Closure
from diff_bpy.ir import GraphIR, InputBinding
from diff_bpy.nodes import registry
from diff_bpy.params import ParamStore


class UnsupportedNodeError(Exception):
    """Raised when a node's ``bl_idname`` has no registered forward."""


def _device_of(ctx) -> torch.device:
    """Target device for the forward, inferred from the context's geometry.

    The first tensor among the context's coordinate grids decides the device, so
    a CUDA/MPS context (built via ``make_plane_context(device=...)``) runs the
    whole graph on the accelerator. With no tensor context it falls back to CPU,
    keeping the CPU path a strict no-op (``with torch.device('cpu')`` does nothing
    and the input moves below are device-preserving).
    """
    if ctx is not None:
        for attr in ("uv", "position", "normal", "generated", "object", "view"):
            value = getattr(ctx, attr, None)
            if torch.is_tensor(value):
                return value.device
    return torch.device("cpu")


def _move_to_device(value: Any, device: torch.device) -> Any:
    """Move a resolved tensor onto ``device``; leave closures / non-tensors as-is.

    This handles tensors the ``torch.device`` context cannot relocate because they
    already exist as CPU leaves -- chiefly ParamStore ``raw`` leaves surfacing via
    ``to_value()``, but also any const tensor the context happened to miss. Moving
    a tensor already on ``device`` is a no-op, so the CPU path is unchanged.
    """
    if torch.is_tensor(value):
        return value.to(device)
    return value


def _const_to_tensor(const: Any) -> Optional[torch.Tensor]:
    if const is None:
        return None
    return values.as_channels(const)


def _resolve(binding: InputBinding, cache: dict, store: ParamStore):
    if binding.kind == "link":
        if binding.link not in cache:
            src_node, src_socket = binding.link
            if any(key[0] == src_node for key in cache):
                # The source node ran (topo order guarantees ancestors run
                # first) but its forward never emitted this socket. The known
                # cause is a stale IR carrying a link from an inactive/
                # unavailable output (Blender: socket.enabled == False, e.g.
                # Mix 'Result_Color' while data_type='FLOAT') -- Blender
                # ignores such links and uses the destination's default, and
                # the tracer now drops them at trace time.
                raise KeyError(
                    f"node {src_node!r} was evaluated but produced no output "
                    f"socket {src_socket!r}. This IR likely carries a link "
                    f"from an inactive/unavailable output socket (Blender "
                    f"marks such links invalid and evaluates the destination "
                    f"input as unlinked, e.g. Mix 'Result_Color' while "
                    f"data_type='FLOAT'); re-trace the material with the "
                    f"current tracer, which drops these links so the "
                    f"destination falls back to its default value."
                )
            raise KeyError(
                f"link source ({src_node!r}, {src_socket!r}) was never "
                f"evaluated: node {src_node!r} is absent from the graph or "
                f"unreachable from the output, so the IR carries a dangling "
                f"link reference."
            )
        return cache[binding.link]
    if binding.kind == "param":
        return store[binding.param_id].to_value()
    return _const_to_tensor(binding.const)


def _source_socket_type(binding: InputBinding, ir: GraphIR, specs: dict) -> Optional[str]:
    if binding.kind != "link" or binding.link is None:
        return None
    src_node_name, src_socket_id = binding.link
    src_node = ir.nodes.get(src_node_name)
    if src_node is None:
        return None
    src_spec = specs.get(src_node.bl_idname)
    if src_spec is None:
        return None
    src_socket = src_spec.get_output(src_socket_id)
    return src_socket.type if src_socket is not None else None


def _resolve_node_inputs(node, ir: GraphIR, cache: dict, store: ParamStore, specs: dict):
    spec = specs.get(node.bl_idname)
    resolved: dict[str, Any] = {}
    for sock_id, binding in node.inputs.items():
        value = _resolve(binding, cache, store)
        if value is not None and not isinstance(value, Closure) and spec is not None:
            isp = spec.get_input(sock_id)
            if isp is not None:
                value = values.convert(
                    value,
                    isp.type,
                    source_type=_source_socket_type(binding, ir, specs),
                )
        resolved[sock_id] = value
    return resolved


def _resolve_node_props(node, cache: dict, store: ParamStore):
    if not node.param_props:
        return node.props
    props = dict(node.props)
    for key, binding in node.param_props.items():
        props[key] = _resolve(binding, cache, store)
    return props


def _evaluate_target(ir: GraphIR, store: ParamStore, ctx, specs: dict, target: tuple):
    """Evaluate one linked socket under ``ctx``.

    Used for Blender's precise derivative branches: the material shader
    re-evaluates a connected subgraph under a subpixel coordinate offset instead
    of differentiating the already-sampled value. Only the ancestors of
    ``target`` are walked, mirroring :func:`execute`.
    """
    device = _device_of(ctx)
    cache: dict[tuple, Any] = {}
    with torch.device(device):
        for name in ir.topo_from(target[0]):
            node = ir.nodes[name]
            fn = registry.get(node.bl_idname)
            if fn is None:
                raise UnsupportedNodeError(node.bl_idname)

            resolved = {
                k: _move_to_device(v, device)
                for k, v in _resolve_node_inputs(node, ir, cache, store, specs).items()
            }
            props = {
                k: _move_to_device(v, device)
                for k, v in _resolve_node_props(node, cache, store).items()
            }
            outputs = fn(resolved, props, ctx)
            for out_id, val in outputs.items():
                cache[(name, out_id)] = val
            if name == target[0]:
                return cache[target]
    raise KeyError(f"target socket {target} was not produced by the graph")


def _offset_context(ctx, axis: str, filter_width: float):
    from diff_bpy.nodes.bump import _quad_diff_x, _quad_diff_y

    diff = _quad_diff_x if axis == "x" else _quad_diff_y
    updates = {}
    for attr in ("uv", "generated", "object", "position", "normal", "view"):
        value = getattr(ctx, attr, None)
        if torch.is_tensor(value):
            updates[attr] = value + filter_width * diff(value)
    return replace(ctx, **updates)


def _material_output_displacement_dhd(
    ir: GraphIR,
    store: ParamStore,
    ctx,
    specs: dict,
    binding: InputBinding,
    displacement,
    *,
    filter_width: float = 0.1,
):
    """Reproduce EEVEE's Material Output displacement derivative.

    Blender's ``displacement_bump`` uses ``dF_branch(nodetree_displacement())``:
    the displacement subgraph is re-run at +dFdx/+dFdy coordinates using the
    fixed 0.1px bump filter width, then the center value is subtracted. Sampling
    the center image and taking a one-pixel finite difference aliases
    high-frequency procedural displacement.

    ``filter_width`` is the derivative footprint in screen pixels. ``execute``
    passes ``ctx.displacement_filter_width`` (default 0.1, the EEVEE fit; 1.0
    approximates Cycles' one-pixel ray differential) and the same context value
    scales the ``abs(det) * N`` term in ``nodes/output.py``, so the two factors
    stay equal by construction. The width is a plain float and deliberately
    non-differentiable.
    """
    if ctx is None or binding.kind != "link" or binding.link is None:
        return None
    if not torch.is_tensor(displacement):
        return None
    if _link_depends_on(ir, binding.link, {"ShaderNodeBump"}):
        return None

    height = (values.to_vec3(displacement) * ctx.normal).sum(dim=-1, keepdim=True)
    if not _height_needs_precise_displacement_branch(height):
        return None

    ctx_x = _offset_context(ctx, "x", filter_width)
    ctx_y = _offset_context(ctx, "y", filter_width)
    disp_x = _evaluate_target(ir, store, ctx_x, specs, binding.link)
    disp_y = _evaluate_target(ir, store, ctx_y, specs, binding.link)

    center = height
    x_val = (values.to_vec3(disp_x) * ctx_x.normal).sum(dim=-1, keepdim=True)
    y_val = (values.to_vec3(disp_y) * ctx_y.normal).sum(dim=-1, keepdim=True)
    return torch.cat((x_val - center, y_val - center), dim=-1)


def _scalar_filter_width(value, default: float = 0.1) -> float:
    """Extract the Bump node's (near-always uniform) Filter Width as a scalar."""
    if not torch.is_tensor(value):
        return default
    flat = value.reshape(-1)
    if flat.numel() == 0:
        return default
    return float(flat[0].detach())


def _bump_height_dhd(
    ir: GraphIR,
    store: ParamStore,
    ctx,
    specs: dict,
    node,
    binding: InputBinding,
    height,
    filter_width_value,
):
    """Reproduce EEVEE's sub-pixel ``ShaderNodeBump`` Height derivative.

    EEVEE builds the bump's height gradient with ``dF_branch``: the Height
    sub-function is re-evaluated at a ``filter_width * dFdx``/``dFdy`` texco
    offset and the center is subtracted. Differencing the already-sampled height
    by one pixel (the ``_quad_diff`` path in ``nodes/bump.py``) instead aliases
    high-frequency procedural height (e.g. detailed noise), so the perturbed
    normal under-tilts and the surface under-darkens. This mirrors
    ``_material_output_displacement_dhd`` for the explicit Bump node.

    Returns ``(..., 2)`` = ``(dHdx, dHdy)`` with the ``filter_width`` factor baked
    in (so ``nodes/bump.py`` must not re-scale it), or ``None`` when there is no
    spatial subgraph to re-evaluate or the height is smooth enough that the 1px
    forward difference already matches EEVEE (keeps smooth-field alignment exact).

    The offset width is the Bump node's Filter Width socket value unless the
    opt-in ``ctx.bump_filter_width_override`` is set, which forces the same
    caller-chosen width the bump forward will use for its ``abs(det) * N``
    term. Either way the width is detached to a plain float (EEVEE treats it
    as a compile-time constant), so it is deliberately non-differentiable.
    """
    if ctx is None or binding.kind != "link" or binding.link is None:
        return None
    if not torch.is_tensor(height) or height.dim() < 3:
        return None
    if getattr(ctx, "position", None) is None:
        return None
    if not _bump_height_aliases(height):
        return None

    override = getattr(ctx, "bump_filter_width_override", None)
    fw = float(override) if override is not None else _scalar_filter_width(filter_width_value)
    if fw == 0.0:
        return None

    spec = specs.get(node.bl_idname)
    height_isp = spec.get_input("Height") if spec is not None else None
    target_type = height_isp.type if height_isp is not None else "float"
    source_type = _source_socket_type(binding, ir, specs)

    ctx_x = _offset_context(ctx, "x", fw)
    ctx_y = _offset_context(ctx, "y", fw)
    h_x = values.convert(
        _evaluate_target(ir, store, ctx_x, specs, binding.link),
        target_type, source_type=source_type,
    )
    h_y = values.convert(
        _evaluate_target(ir, store, ctx_y, specs, binding.link),
        target_type, source_type=source_type,
    )
    h_x = _move_to_device(h_x, height.device)
    h_y = _move_to_device(h_y, height.device)
    return torch.cat((h_x - height, h_y - height), dim=-1)


def _bump_height_aliases(height, rel: float = 0.05) -> bool:
    """Whether a Bump Height field aliases under a 1px difference.

    EEVEE re-evaluates the height sub-function at the sub-pixel offset for every
    bump; the cheaper 1px forward difference (``nodes/bump.py``) only *matches* it
    when the field is locally linear at pixel scale. This compares the slope
    measured over 1px to the slope measured over 2px: equal slopes mean the field
    is locally linear (smooth, or finely enough resolved that the 1px difference
    already equals the sub-pixel re-eval) -> keep the cheap 1px path; disagreeing
    slopes mean sub-pixel procedural content (detailed noise) that the 1px
    difference aliases -> use the precise re-evaluation.

    The metric is a *ratio*, so unlike an absolute per-pixel-variation floor it is
    resolution-robust: for a given procedural height it stays ~constant as render
    resolution rises (measured ~0.19 at 128/256/512 for scale-1 detail-16 noise),
    instead of falling below a floor while the 1px difference is still aliasing.
    Flat/linear fields give ~0 and keep the 1px path (smooth-field alignment, e.g.
    the linear-gradient bump test, stays exact).
    """
    if not torch.is_tensor(height) or height.dim() < 3:
        return False
    if height.shape[-3] < 3 or height.shape[-2] < 3:
        return False
    s1x = (height[:, 1:, :] - height[:, :-1, :]).abs().mean()
    s2x = (height[:, 2:, :] - height[:, :-2, :]).abs().mean() / 2.0
    s1y = (height[1:, :, :] - height[:-1, :, :]).abs().mean()
    s2y = (height[2:, :, :] - height[:-2, :, :]).abs().mean() / 2.0
    s1 = float((s1x + s1y).detach())
    s2 = float((s2x + s2y).detach())
    if s1 + s2 <= 1e-8:
        return False
    return abs(s1 - s2) / (s1 + s2) > rel


def _height_needs_precise_displacement_branch(height) -> bool:
    if not torch.is_tensor(height) or height.dim() < 3:
        return False
    dx = (height[:, 1:, :] - height[:, :-1, :]).abs().mean()
    dy = (height[1:, :, :] - height[:-1, :, :]).abs().mean()
    variation = float((dx + dy).detach())
    if variation <= 0.015:
        return False
    dynamic_range = float((height.max() - height.min()).detach())
    if dynamic_range <= 1e-8:
        return False
    return (variation / dynamic_range) > 0.2


def _link_depends_on(ir: GraphIR, target: tuple, bl_idnames: set[str]) -> bool:
    seen: set[str] = set()
    stack = [target[0]]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        node = ir.nodes.get(name)
        if node is None:
            continue
        if node.bl_idname in bl_idnames:
            return True
        for binding in node.inputs.values():
            if binding.kind == "link" and binding.link is not None:
                stack.append(binding.link[0])
    return False


def execute(ir: GraphIR, store: ParamStore, ctx, specs: Optional[dict] = None):
    """Evaluate ``ir`` and return the value feeding the Material Output surface.

    Only the ancestor set of ``ir.output`` is evaluated (``ir.topo_from``), so a
    traced-but-unreachable side branch -- a dangling excluded node, or a volume
    shader wired only into Material Output's Volume socket -- cannot abort the
    forward. EEVEE likewise never evaluates such nodes for the surface pass.
    ``UnsupportedNodeError`` still fires for any unsupported node the output
    actually depends on. (When Displacement is linked, the tracer points
    ``ir.output`` at the Material Output node itself, which keeps both the
    Surface and Displacement chains reachable.)
    """
    registry.ensure_loaded()
    if specs is None:
        from diff_bpy.schema import load_specs
        specs = load_specs()

    device = _device_of(ctx)
    cache: dict[tuple, Any] = {}
    with torch.device(device):
        for name in ir.topo_from(ir.output[0]):
            node = ir.nodes[name]
            fn = registry.get(node.bl_idname)
            if fn is None:
                raise UnsupportedNodeError(node.bl_idname)

            # Move every resolved input onto the target device. The torch.device
            # context already lands device-naive factories (and as_channels) on
            # ``device``; this also relocates tensors that exist as CPU leaves --
            # chiefly ParamStore raws surfacing through to_value().
            resolved = {
                k: _move_to_device(v, device)
                for k, v in _resolve_node_inputs(node, ir, cache, store, specs).items()
            }

            if node.bl_idname == "ShaderNodeOutputMaterial":
                disp_binding = node.inputs.get("Displacement")
                if disp_binding is not None and resolved.get("Displacement") is not None:
                    dHd = _material_output_displacement_dhd(
                        ir, store, ctx, specs, disp_binding, resolved["Displacement"],
                        filter_width=getattr(ctx, "displacement_filter_width", 0.1),
                    )
                    if dHd is not None:
                        resolved["_Displacement_dHd"] = dHd
            elif node.bl_idname == "ShaderNodeBump":
                height_binding = node.inputs.get("Height")
                if height_binding is not None and resolved.get("Height") is not None:
                    dHd = _bump_height_dhd(
                        ir, store, ctx, specs, node, height_binding,
                        resolved["Height"], resolved.get("Filter Width"),
                    )
                    if dHd is not None:
                        resolved["_Height_dHd"] = dHd

            # Non-socket differentiable parameters (ColorRamp stops, curve points)
            # are resolved to tensors and passed to the forward via the props dict.
            props = {
                k: _move_to_device(v, device)
                for k, v in _resolve_node_props(node, cache, store).items()
            }

            outputs = fn(resolved, props, ctx)
            for out_id, val in outputs.items():
                cache[(name, out_id)] = val

    if ir.output not in cache:
        raise KeyError(f"output socket {ir.output} was not produced by the graph")
    return cache[ir.output]
