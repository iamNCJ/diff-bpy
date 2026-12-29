"""Canonical tracer: a live bpy shader node_tree -> (GraphIR, ParamStore).

For each atomic node, every input socket becomes a binding:

* linked      -> link to the resolved source socket (reroutes followed),
* unlinked + differentiable (per schema) -> a Parameter in the ParamStore,
* unlinked + non-differentiable          -> a baked constant.

Mute semantics follow EEVEE's tree localization: a muted *link* is absent (the
destination behaves as unconnected), and a muted *node* is bypassed via its
internal pass-through links (``node.internal_links``); when a resolution chain
dead-ends (dangling reroute, muted bypass with an unconnected pass-through
input), EEVEE removes the downstream link, so the destination falls back to its
own unconnected policy rather than baking an intermediate socket's default.
Links touching an *unavailable* socket (``socket.enabled == False``, e.g. a Mix
``Result_Color`` output while ``data_type='FLOAT'``) are ignored the same way:
Blender marks them invalid and evaluates the destination as unconnected.

Node properties (enums/bools/ints) are baked into ``props``. Value/RGB store
their constant in the *output* socket default, which is special-cased. Non-socket
differentiable parameters (ColorRamp stops, curve points) are pulled in by a
per-bl_idname extractor (see ``extractors``).

Node groups (``ShaderNodeGroup``) are **inlined**: the tracer recurses into the
group's node_tree, prefixing inner node names with ``<group>/`` and resolving
links transparently across the group boundary (``NodeGroupInput`` -> the group's
external input source; ``ShaderNodeGroup`` -> the inner ``NodeGroupOutput``
source). Groups may nest. NOTE: write-back of parameters that live *inside* a
group is not supported (a group's node_tree can be shared by several instances,
so writing back would be ambiguous); top-level parameters write back normally.

This module imports bpy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from diff_bpy.ir import GraphIR, InputBinding, NodeInstance, SocketRef
from diff_bpy.params import Parameter, ParamAddress, ParamStore, ParamTransform
from diff_bpy.schema import NodeSpec, load_specs
from diff_bpy.schema.spec import ParamPolicy
from diff_bpy.trace.extractors import get_extractor

_DTYPE = {"float": "float", "vector": "vec3", "rgba": "rgba"}

# Node bl_idnames that are structural (not atomic forwards): handled by inlining.
_STRUCTURAL = {"NodeReroute", "ShaderNodeGroup", "NodeGroupInput", "NodeGroupOutput"}


@dataclass
class _Scope:
    """A trace scope: a node-name prefix and the group's external input bindings.

    ``ext_inputs`` maps the group's input-socket identifier to the InputBinding it
    resolves to in the *parent* scope (used to resolve ``NodeGroupInput`` links).
    For the top-level tree, prefix is "" and ext_inputs is empty.
    """

    prefix: str = ""
    ext_inputs: dict[str, InputBinding] = None  # type: ignore[assignment]

    def __post_init__(self):
        if self.ext_inputs is None:
            self.ext_inputs = {}


def _transform(policy) -> ParamTransform:
    lo = policy.opt_lo if policy.opt_lo is not None else float("-inf")
    hi = policy.opt_hi if policy.opt_hi is not None else float("inf")
    return ParamTransform(lo=lo, hi=hi, space=policy.space)


def _socket_default(socket, stype: str):
    dv = socket.default_value
    if stype == "vector":
        return [float(x) for x in dv]
    if stype == "rgba":
        return [float(x) for x in dv][:3]
    if stype == "int":
        return int(dv)
    if stype == "bool":
        return bool(dv)
    return float(dv)


def _const_or_param_from_socket(socket, sspec, policy, prefix: str, node_name: str,
                                store: ParamStore) -> Optional[InputBinding]:
    """An unlinked input socket -> a const or param binding (or None to skip)."""
    stype = sspec.type if sspec else None
    if stype not in ("float", "vector", "rgba", "int", "bool") or not hasattr(socket, "default_value"):
        return None
    value = _socket_default(socket, stype)
    # EEVEE binds an UNCONNECTED Normal/Tangent socket (a hide_value vector) to the
    # shading normal, ignoring any literal default_value left on it. Bake the
    # (0,0,0) sentinel so the Normal-consuming forwards fall back to ctx.normal,
    # matching EEVEE. The default is already (0,0,0) in the common case, so this
    # only corrects the rare transpiled graph that leaves a non-zero value on an
    # unconnected Normal socket (e.g. bk_edge_emission_gr's LayerWeight.Normal).
    if stype == "vector" and getattr(socket, "hide_value", False):
        value = [0.0, 0.0, 0.0]
    if policy is not None and policy.differentiable:
        pid = f"{prefix}{node_name}/{socket.identifier}"
        addr = ParamAddress(f"{prefix}{node_name}", "socket", socket.identifier, None)
        store.add(pid, Parameter.from_blender_value(
            value, addr, _transform(policy), _DTYPE.get(stype, "float")))
        return InputBinding.from_param(pid)
    return InputBinding.from_const(value)


def _live_link(socket):
    """First live link into ``socket``, or None if effectively unconnected.

    EEVEE drops muted links when localizing the tree for shading, so a socket
    whose only link is muted behaves exactly like an unconnected socket.

    Links touching an **unavailable** socket (``socket.enabled == False`` --
    e.g. a Mix ``Result_Color`` output while ``data_type='FLOAT'``; ``hide``
    would merely be UI-collapsed) are likewise dropped: bpy lets code create
    them but marks them invalid, and at evaluation time Blender ignores them --
    the destination input behaves as unlinked and uses its default value.
    """
    if not socket.is_linked:
        return None
    return next(
        (l for l in socket.links
         if not l.is_muted and l.from_socket.enabled and l.to_socket.enabled),
        None,
    )


def _resolve_output(from_node, from_socket, scope: _Scope, specs: dict,
                    store: ParamStore) -> Optional[InputBinding]:
    """Binding an input should take, given it links from (from_node, from_socket).

    Jumps across structural nodes (reroute / group boundary / muted-node bypass)
    to an atomic output or to an external binding. Returns None if the chain
    dead-ends: EEVEE removes such links entirely, so the caller must treat the
    destination socket as unconnected (its own default / unconnected policy).
    """
    bl = from_node.bl_idname
    if bl == "NodeReroute":
        # Follow the reroute chain. A dangling chain means EEVEE removes the
        # downstream link: return None so the destination falls back to its own
        # unconnected handling, never the reroute's hidden (0,0,0) default.
        link = _live_link(from_node.inputs[0])
        if link is None:
            return None
        return _resolve_output(link.from_node, link.from_socket, scope, specs, store)
    if bl == "NodeGroupInput":
        # The real source is outside this group: look up the group's external
        # binding for this interface socket (already in parent-scope terms).
        return scope.ext_inputs.get(from_socket.identifier)
    if from_node.mute:
        # EEVEE bypasses a muted node (including a muted group) via its internal
        # pass-through links: the output re-links to the pass-through input's
        # own source. Without a pass-through, or with an unconnected one, the
        # downstream link is removed (destination falls back to its default).
        ilink = next((l for l in from_node.internal_links
                      if l.to_socket.identifier == from_socket.identifier), None)
        src = _live_link(ilink.from_socket) if ilink is not None else None
        if src is None:
            return None
        return _resolve_output(src.from_node, src.from_socket, scope, specs, store)
    if bl == "ShaderNodeGroup":
        # The real source is the inner NodeGroupOutput's matching input.
        inner_tree = from_node.node_tree
        if inner_tree is None:
            return None
        go = next((n for n in inner_tree.nodes if n.bl_idname == "NodeGroupOutput"), None)
        if go is None:
            return None
        go_in = go.inputs.get(from_socket.identifier)
        if go_in is None:
            return None
        inner_scope = _group_scope(from_node, scope, specs, store)
        return _resolve_input(go_in, inner_scope, specs, store)
    if _inactive_output_socket(from_node, from_socket):
        return None
    # Atomic node.
    return InputBinding.from_link((f"{scope.prefix}{from_node.name}", from_socket.identifier))


def _inactive_output_socket(node, socket) -> bool:
    """Return true for output sockets that Blender exposes but does not evaluate.

    Linking one of these sockets in bpy leaves the destination input at its own
    default value. The generic case is an **unavailable** socket, one the node's
    current mode deactivates (``socket.enabled == False``). Positional indexing can select
    these sockets, for example Mix ``outputs[2]`` (``Result_Color``) while ``data_type='FLOAT'``, or Voronoi ``outputs[4]``
    (``Radius``) outside N_SPHERE_RADIUS mode. ``_live_link`` already filters
    such links at every hop; this check is the backstop at atomic resolution.
    The explicit Voronoi Radius clause is kept in case a socket's ``enabled``
    state is ever stale: only the N_SPHERE_RADIUS feature produces a real value.
    """
    if not socket.enabled:
        return True
    return (
        node.bl_idname == "ShaderNodeTexVoronoi"
        and socket.identifier == "Radius"
        and getattr(node, "feature", "F1") != "N_SPHERE_RADIUS"
    )


def _resolve_input(socket, scope: _Scope, specs: dict, store: ParamStore) -> Optional[InputBinding]:
    """Binding for an input socket (linked -> resolved source; else const/param)."""
    link = _live_link(socket)
    if link is not None:
        b = _resolve_output(link.from_node, link.from_socket, scope, specs, store)
        if b is not None:
            return b
        # The chain dead-ends (dangling reroute / muted bypass / inactive source
        # socket): EEVEE removes the link, so fall through to the socket's own
        # unconnected handling below.
    # Unlinked: const/param from the socket default. We do not have the owning
    # node's spec here cheaply, so the caller (atomic trace) handles defaults; for
    # group-boundary external inputs an unlinked group input is a plain const.
    if hasattr(socket, "default_value"):
        # Infer a coarse type from the value shape.
        dv = socket.default_value
        try:
            seq = list(dv)
            return InputBinding.from_const([float(x) for x in seq][:3])
        except TypeError:
            return InputBinding.from_const(float(dv))
    return None


def _group_scope(group_node, parent_scope: _Scope, specs: dict, store: ParamStore) -> _Scope:
    """Build the inner scope for a group instance: resolve its external inputs."""
    ext: dict[str, InputBinding] = {}
    for sock in group_node.inputs:
        b = _resolve_input(sock, parent_scope, specs, store)
        if b is not None:
            ext[sock.identifier] = b
    prefix = f"{parent_scope.prefix}{group_node.name}/"
    return _Scope(prefix=prefix, ext_inputs=ext)


def _trace_atomic(node, scope: _Scope, spec: Optional[NodeSpec], store: ParamStore,
                  specs: dict) -> NodeInstance:
    name = f"{scope.prefix}{node.name}"
    inputs: dict[str, InputBinding] = {}
    for socket in node.inputs:
        # nodes/output.py folds only Surface / Displacement; volume shading is
        # excluded by design on the flat-plane IR, and EEVEE renders the surface
        # unchanged by anything wired into Volume/Thickness here. Binding such a
        # link would make an unsupported volume shader an ancestor of ir.output
        # whenever Displacement is linked and crash execute().
        if node.bl_idname == "ShaderNodeOutputMaterial" and socket.identifier in (
            "Volume",
            "Thickness",
        ):
            continue
        sspec = spec.get_input(socket.identifier) if spec else None
        link = _live_link(socket)
        if link is not None:
            b = _resolve_output(link.from_node, link.from_socket, scope, specs, store)
            if b is not None:
                inputs[socket.identifier] = b
                continue
        # No live link, or the chain dead-ends (muted link, dangling reroute,
        # muted bypass, inactive source socket): EEVEE removes the link, so the
        # socket takes the normal unconnected policy below.
        # A texture node's unconnected coordinate input falls back to the Generated
        # texture coordinate at shading time (EEVEE behaviour). Leave it unbound
        # rather than baking the [0,0,0] socket default -- baking the default makes
        # the texture evaluate at the origin, a spatially-constant 'missing' layer.
        # The forwards read ctx.generated when the Vector input is absent.
        if socket.identifier == "Vector" and node.bl_idname.startswith("ShaderNodeTex"):
            continue
        policy = spec.policies.get(socket.identifier) if spec else None
        b = _const_or_param_from_socket(socket, sspec, policy, scope.prefix, node.name, store)
        if b is not None:
            inputs[socket.identifier] = b

    props: dict = {}
    if spec is not None:
        for p in spec.props:
            if hasattr(node, p.name):
                props[p.name] = getattr(node, p.name)

    param_props: dict = {}
    # Value/RGB store their constant on the *output* socket default. These are
    # Blender's native user-facing knobs (a labeled Value/RGB node is the idiomatic
    # exposed parameter), so trace them as real Parameters — optimizable, and
    # writable back to code because the from_code instrumenter spans output-socket
    # ``default_value`` assignments under the same (node name, identifier) key.
    if node.bl_idname in ("ShaderNodeValue", "ShaderNodeRGB"):
        out = node.outputs[0]
        is_value = node.bl_idname == "ShaderNodeValue"
        key, stype = ("__value__", "float") if is_value else ("__color__", "rgba")
        # Value is an unbounded scalar (identity transform, like other wide-range
        # sockets); RGB matches the [0, 1] color-picker box every rgba input
        # socket gets (fitted() still widens for HDR initial values).
        policy = (ParamPolicy(True, "linear", None, None) if is_value
                  else ParamPolicy(True, "linear", 0.0, 1.0))
        pid = f"{scope.prefix}{node.name}/{out.identifier}"
        addr = ParamAddress(f"{scope.prefix}{node.name}", "socket", out.identifier, None)
        store.add(pid, Parameter.from_blender_value(
            _socket_default(out, stype), addr, _transform(policy),
            _DTYPE.get(stype, "float")))
        param_props[key] = InputBinding.from_param(pid)

    extractor = get_extractor(node.bl_idname)
    if extractor is not None:
        pp, const_props = extractor(node, store)
        # Prefix the param ids the extractor created with the scope prefix so
        # they stay unique across group instances. The extractor used node.name;
        # rebuild keys under the scoped name.
        if scope.prefix:
            pp = _reprefix_param_props(pp, store, node.name, scope.prefix)
        param_props.update(pp)
        props.update(const_props)

    return NodeInstance(name=name, bl_idname=node.bl_idname, inputs=inputs,
                        props=props, param_props=param_props)


def _reprefix_param_props(pp: dict, store: ParamStore, node_name: str, prefix: str) -> dict:
    """Re-key extractor params/store entries under the scoped node name.

    Extractors key by ``node.name``; for grouped nodes we want ``prefix+name`` so
    instances don't collide. Rebuild the store entries with prefixed ids and
    addresses, and return param_props pointing at the new ids.
    """
    new_pp = {}
    for key, binding in pp.items():
        old_id = binding.param_id
        if old_id is None or old_id not in store.params:
            new_pp[key] = binding
            continue
        param = store.params.pop(old_id)
        new_id = f"{prefix}{old_id}"
        from dataclasses import replace
        param.address = replace(param.address, node_name=f"{prefix}{node_name}")
        store.params[new_id] = param
        new_pp[key] = InputBinding.from_param(new_id)
    return new_pp


def _collect(node_tree, scope: _Scope, specs: dict, store: ParamStore,
             nodes: dict[str, NodeInstance]) -> None:
    """Recursively collect atomic nodes from ``node_tree`` into ``nodes``."""
    for node in node_tree.nodes:
        if node.bl_idname == "NodeFrame":
            continue  # UI-only layout box: no sockets, no shading contribution
        if node.bl_idname in _STRUCTURAL:
            if (node.bl_idname == "ShaderNodeGroup" and not node.mute
                    and node.node_tree is not None):
                inner = _group_scope(node, scope, specs, store)
                _collect(node.node_tree, inner, specs, store, nodes)
            continue
        if node.mute and node.bl_idname != "ShaderNodeOutputMaterial":
            # EEVEE bypasses muted nodes; consumers re-link past them in
            # _resolve_output, so don't trace or evaluate them (and don't turn
            # their defaults into parameters). Muted output nodes keep tracing:
            # _find_output ignores mute.
            continue
        inst = _trace_atomic(node, scope, specs.get(node.bl_idname), store, specs)
        nodes[inst.name] = inst


def _find_output(node_tree):
    outputs = [n for n in node_tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial"]
    if not outputs:
        raise ValueError("node tree has no ShaderNodeOutputMaterial")
    active = [n for n in outputs if getattr(n, "is_active_output", False)]
    return active[0] if active else outputs[0]


def trace_node_tree(node_tree, specs: Optional[dict] = None) -> tuple[GraphIR, ParamStore]:
    if specs is None:
        specs = load_specs()
    store = ParamStore()
    nodes: dict[str, NodeInstance] = {}
    top = _Scope()
    _collect(node_tree, top, specs, store, nodes)

    out_node = _find_output(node_tree)
    surface = out_node.inputs.get("Surface")
    output_binding = _resolve_input(surface, top, specs, store) if surface is not None else None
    if output_binding is None or output_binding.kind != "link":
        raise ValueError("Material Output has no linked Surface")

    # Most materials can output the Surface source directly. When Material
    # Output.Displacement is *effectively* linked (a live link that resolves to
    # a real source), the output node itself has render semantics: Blender's
    # default material mode is bump-only displacement, so the executor must
    # evaluate OutputMaterial and return its adjusted Surface.
    out_inst = nodes.get(out_node.name)
    disp_binding = out_inst.inputs.get("Displacement") if out_inst is not None else None
    if disp_binding is not None and disp_binding.kind == "link":
        output = (out_node.name, "Surface")
    else:
        output = output_binding.link

    ir = GraphIR(nodes=nodes, output=output).with_order()
    return ir, store


def trace_material(material, specs: Optional[dict] = None) -> tuple[GraphIR, ParamStore]:
    return trace_node_tree(material.node_tree, specs)
