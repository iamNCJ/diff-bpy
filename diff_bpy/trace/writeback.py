"""Write optimized parameters back into a live bpy node tree.

Because the tracer keyed each Parameter by ``node.name`` + socket identifier
(its :class:`ParamAddress`), write-back is deterministic: unnormalize + clamp the
optimized value and assign it to the source socket. This module imports bpy.
"""

from __future__ import annotations

from diff_bpy.params import ParamStore


def _find_socket(node, identifier: str):
    sock = node.inputs.get(identifier)
    if sock is not None:
        return sock
    # Fall back to identifier match (names can collide, e.g. MapRange FLOAT3).
    for s in node.inputs:
        if s.identifier == identifier:
            return s
    # Value/RGB constants live on an OUTPUT socket (traced as Parameters); inputs
    # were searched first, so nodes with same-named input+output sockets (e.g.
    # HueSaturation "Color") still resolve to the input their params came from.
    sock = node.outputs.get(identifier)
    if sock is not None:
        return sock
    for s in node.outputs:
        if s.identifier == identifier:
            return s
    return None


def _set_socket_value(socket, value, component) -> None:
    dv = socket.default_value
    if hasattr(dv, "__len__"):  # vector / color array
        if isinstance(value, (list, tuple)):
            for i in range(min(len(dv), len(value))):
                dv[i] = float(value[i])  # leaves any trailing component (e.g. alpha)
        elif component is not None:
            dv[component] = float(value)
        else:
            for i in range(len(dv)):
                dv[i] = float(value)
    else:
        socket.default_value = float(value)


def _set_colorramp_value(node, target: str, value) -> None:
    idx_text, field = target.split(".", 1)
    elem = node.color_ramp.elements[int(idx_text)]
    if field == "position":
        elem.position = float(value)
    elif field == "color":
        color = list(elem.color)
        if isinstance(value, (list, tuple)):
            for i in range(min(3, len(value), len(color))):
                color[i] = float(value[i])
        else:
            for i in range(min(3, len(color))):
                color[i] = float(value)
        elem.color = color
    elif field == "alpha":
        elem.alpha = float(value)
    else:
        raise ValueError(f"unsupported ColorRamp element field {field!r}")


def write_back(store: ParamStore, node_tree) -> list[str]:
    """Write each parameter's optimized value into its source socket.

    Returns a list of human-readable warnings for parameters that could not be
    written (missing node/socket, or an unsupported target kind).
    """
    warnings: list[str] = []
    for pid, param in store.params.items():
        addr = param.address
        node = node_tree.nodes.get(addr.node_name)
        if node is None:
            warnings.append(f"{pid}: node {addr.node_name!r} not found")
            continue
        if addr.target_kind == "socket":
            sock = _find_socket(node, addr.target)
            if sock is None:
                warnings.append(f"{pid}: socket {addr.target!r} not found")
                continue
            _set_socket_value(sock, param.to_blender(), addr.component)
        elif addr.target_kind == "colorramp_elem":
            try:
                _set_colorramp_value(node, addr.target, param.to_blender())
            except Exception as exc:
                warnings.append(f"{pid}: ColorRamp write-back failed: {exc}")
        else:
            warnings.append(
                f"{pid}: write-back for target_kind {addr.target_kind!r} not implemented yet"
            )
    return warnings
