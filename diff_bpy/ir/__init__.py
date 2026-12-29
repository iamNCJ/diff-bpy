"""Graph IR: a frozen, serializable representation of a shader node graph.

The IR is produced by ``diff_bpy.trace`` and consumed by ``diff_bpy.engine``.
It is pure data (no bpy, no torch tensors) so it can be cached and diffed.
The only moving part during optimization is the separate ``ParamStore``.
"""

from diff_bpy.ir.graph import (
    SocketRef,
    InputBinding,
    NodeInstance,
    GraphIR,
    topological_order,
)

__all__ = [
    "SocketRef",
    "InputBinding",
    "NodeInstance",
    "GraphIR",
    "topological_order",
]
