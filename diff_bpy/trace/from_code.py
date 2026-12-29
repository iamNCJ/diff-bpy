"""Code front-end: instrument shader Python code, exec on real bpy, then trace.

Supports the ``def shader_material(material):`` convention (and top-level code
that builds on a provided ``material``). The AST is instrumented so each
``<socket>.default_value = <rhs>`` assignment records the source span of the
RHS; spans for plain literals are flagged ``literal_ok`` so the optimized value
can be written back into the source. This module imports bpy.
"""

from __future__ import annotations

import ast
import dataclasses
from typing import Optional

from diff_bpy.params import SourceSpan
from diff_bpy.trace.from_node_tree import trace_node_tree


def _is_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_literal(node.operand)
    if isinstance(node, (ast.Tuple, ast.List)):
        return len(node.elts) > 0 and all(_is_literal(e) for e in node.elts)
    return False


class _Instrumenter(ast.NodeTransformer):
    """Rewrite ``X.default_value = RHS`` into ``__rec_default(X, RHS, k)``."""

    def __init__(self, spans: dict) -> None:
        self.spans = spans
        self.counter = 0

    def visit_Assign(self, node: ast.Assign):
        self.generic_visit(node)
        tgt = node.targets[0] if len(node.targets) == 1 else None
        if isinstance(tgt, ast.Attribute) and tgt.attr == "default_value":
            rhs = node.value
            k = self.counter
            self.counter += 1
            self.spans[k] = SourceSpan(
                start=(rhs.lineno, rhs.col_offset),
                end=(rhs.end_lineno, rhs.end_col_offset),
                literal_ok=_is_literal(rhs),
            )
            call = ast.Expr(ast.Call(
                func=ast.Name(id="__rec_default", ctx=ast.Load()),
                args=[tgt.value, rhs, ast.Constant(value=k)],
                keywords=[],
            ))
            return ast.copy_location(call, node)
        return node


def trace_code(src: str, specs: Optional[dict] = None, entry: str = "shader_material"):
    """Build a node tree from shader code and trace it.

    Returns ``(GraphIR, ParamStore, src, material)``. Parameters whose default
    came from a literal in ``src`` carry a :class:`SourceSpan` for code write-back.
    """
    import bpy

    tree = ast.parse(src)
    spans: dict[int, SourceSpan] = {}
    _Instrumenter(spans).visit(tree)
    ast.fix_missing_locations(tree)
    code = compile(tree, "<diffbpy-shader>", "exec")

    mat = bpy.data.materials.new("diffbpy_code")
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)

    # bpy returns a fresh wrapper on each socket access (unstable id), so key the
    # span by the stable (node name, socket identifier) -- the same key the tracer
    # uses for parameter addresses.
    span_by_addr: dict[tuple, SourceSpan] = {}

    def __rec_default(target, value, k):
        try:
            target.default_value = value
        except Exception:
            pass
        try:
            span_by_addr[(target.node.name, target.identifier)] = spans[k]
        except Exception:
            pass
        return value

    ns = {"bpy": bpy, "__rec_default": __rec_default, "material": mat}
    exec(code, ns)
    if entry in ns:
        ns[entry](mat)

    ir, store = trace_node_tree(nt, specs)
    for param in store.params.values():
        key = (param.address.node_name, param.address.target)
        if key in span_by_addr:
            param.address = dataclasses.replace(param.address, source=span_by_addr[key])
    return ir, store, src, mat
