"""Front-ends that build the Graph IR. These modules import bpy.

* ``from_node_tree`` -- the canonical tracer: a live bpy node_tree -> GraphIR.
* ``from_code``      -- (M5) exec shader code on real bpy, then trace.
"""

from diff_bpy.trace.code_writeback import write_back_to_code
from diff_bpy.trace.from_code import trace_code
from diff_bpy.trace.from_node_tree import trace_material, trace_node_tree
from diff_bpy.trace.writeback import write_back

__all__ = [
    "trace_material",
    "trace_node_tree",
    "trace_code",
    "write_back",
    "write_back_to_code",
]
