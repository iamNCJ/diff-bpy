"""Core Graph IR dataclasses.

A shader graph is a set of :class:`NodeInstance` objects keyed by a stable
node name (the bpy ``node.name``), plus a single ``output`` socket reference
that feeds the Material Output's Surface input.

Each node input socket is bound to exactly one source via :class:`InputBinding`:

* ``link``  -- wired from another node's output socket,
* ``const`` -- a baked constant (non-differentiable default / enum / bool),
* ``param`` -- a key into a ``ParamStore`` for a differentiable parameter.

This three-way binding is what lets the tracer decide, per unconnected socket,
whether a default value becomes an optimizable Parameter or a frozen constant.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional

# Reference to a specific *output* socket of a node: (node_name, socket_identifier).
SocketRef = tuple[str, str]


@dataclass(frozen=True)
class InputBinding:
    """The source of a single node input socket.

    Use the ``from_*`` constructors rather than the raw fields; ``kind`` is the
    discriminator so that a legitimately-``None`` constant is unambiguous.
    """

    kind: str  # 'link' | 'const' | 'param'
    link: Optional[SocketRef] = None
    const: Any = None
    param_id: Optional[str] = None

    @classmethod
    def from_link(cls, ref: SocketRef) -> "InputBinding":
        return cls(kind="link", link=(ref[0], ref[1]))

    @classmethod
    def from_const(cls, value: Any) -> "InputBinding":
        return cls(kind="const", const=value)

    @classmethod
    def from_param(cls, param_id: str) -> "InputBinding":
        return cls(kind="param", param_id=param_id)

    def __post_init__(self) -> None:
        if self.kind not in ("link", "const", "param"):
            raise ValueError(f"unknown InputBinding kind: {self.kind!r}")
        if self.kind == "link" and self.link is None:
            raise ValueError("link binding requires a SocketRef")
        if self.kind == "param" and self.param_id is None:
            raise ValueError("param binding requires a param_id")


@dataclass(frozen=True)
class NodeInstance:
    """A single node in the graph.

    ``inputs`` maps socket identifier -> binding. ``props`` holds baked,
    non-differentiable node properties (enums, booleans, dimensions, ...).
    Output sockets are implicit from the node's schema.
    """

    name: str
    bl_idname: str
    inputs: dict[str, InputBinding] = field(default_factory=dict)
    props: dict[str, Any] = field(default_factory=dict)
    # Differentiable parameters that are NOT socket inputs (e.g. ColorRamp stop
    # positions/colors, curve control points). Keyed by an arbitrary string; the
    # executor resolves each binding to a tensor and passes it to the forward via
    # the props dict under the same key.
    param_props: dict[str, InputBinding] = field(default_factory=dict)


@dataclass(frozen=True)
class GraphIR:
    """A whole shader graph plus its output socket reference."""

    nodes: dict[str, NodeInstance]
    output: SocketRef
    order: tuple[str, ...] = ()  # cached topological order; computed lazily if empty

    def topo(self) -> tuple[str, ...]:
        if self.order:
            return self.order
        return tuple(topological_order(self.nodes))

    def with_order(self) -> "GraphIR":
        """Return a copy with the topological order cached."""
        return GraphIR(nodes=self.nodes, output=self.output,
                       order=tuple(topological_order(self.nodes)))

    def ancestors(self, root: str) -> frozenset[str]:
        """``root`` plus every node reachable from it through link bindings.

        Follows both socket-input links and ``param_props`` links, i.e. exactly
        the nodes whose outputs must be cached before ``root`` can be resolved.
        Names absent from ``nodes`` (including an unknown ``root``) are skipped.
        """
        seen: set[str] = set()
        stack = [root]
        while stack:
            name = stack.pop()
            if name in seen or name not in self.nodes:
                continue
            seen.add(name)
            node = self.nodes[name]
            for binding in (*node.inputs.values(), *node.param_props.values()):
                if binding.kind == "link" and binding.link is not None:
                    stack.append(binding.link[0])
        return frozenset(seen)

    def topo_from(self, root: str) -> tuple[str, ...]:
        """Dependency-first order over ``root`` and its ancestors only.

        The restriction of :meth:`topo` to :meth:`ancestors`, so dead / excluded
        side branches (traced nodes not reachable from ``root``) are absent. The
        executor walks this instead of the full order: an unsupported node on an
        unreachable branch must not abort an otherwise computable forward.
        """
        keep = self.ancestors(root)
        if not keep:
            return ()
        if self.order:
            # A cached order was already validated when it was built; filtering
            # it is the cheapest path.
            return tuple(name for name in self.order if name in keep)
        # Order the reachable subgraph itself. Calling self.topo() here would
        # validate unrelated dead branches and let an unreachable malformed
        # cycle abort an otherwise evaluable output, defeating topo_from's
        # reachability contract.
        subgraph = {name: self.nodes[name] for name in keep}
        return tuple(topological_order(subgraph))


def topological_order(nodes: dict[str, NodeInstance]) -> list[str]:
    """Kahn's algorithm over link edges. Raises on cycles.

    Edges cover both socket-input links and ``param_props`` links (the same
    dependency relation :meth:`GraphIR.ancestors` walks), so any binding the
    executor resolves from the cache is produced first.
    """
    indeg: dict[str, int] = {n: 0 for n in nodes}
    dependents: dict[str, list[str]] = {n: [] for n in nodes}

    for name, node in nodes.items():
        sources = {
            b.link[0]
            for b in (*node.inputs.values(), *node.param_props.values())
            if b.kind == "link" and b.link is not None and b.link[0] in nodes
        }
        for src in sources:
            dependents[src].append(name)
            indeg[name] += 1

    queue = deque(sorted(n for n in nodes if indeg[n] == 0))
    order: list[str] = []
    while queue:
        n = queue.popleft()
        order.append(n)
        for m in dependents[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                queue.append(m)

    if len(order) != len(nodes):
        cyclic = [n for n in nodes if indeg[n] > 0]
        raise ValueError(f"cycle detected in shader graph among nodes: {cyclic}")
    return order
