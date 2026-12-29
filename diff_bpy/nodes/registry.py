"""Decorator-based node registry, keyed by bpy ``bl_idname``.

Each node module declares its forward with ``@register("ShaderNodeX")``. The
registry lazily imports the ``diff_bpy.nodes`` package on first lookup so all
node modules self-register.
"""

from __future__ import annotations

from typing import Callable, Optional

# forward(inputs: dict[str, Value], props: dict, ctx: ShadingContext) -> dict[str, Value]
NodeForward = Callable[[dict, dict, object], dict]

_REGISTRY: dict[str, NodeForward] = {}
_loaded = False


def register(*bl_idnames: str):
    def deco(fn: NodeForward) -> NodeForward:
        for bl in bl_idnames:
            _REGISTRY[bl] = fn
        return fn

    return deco


def ensure_loaded() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    import diff_bpy.nodes  # noqa: F401  -- importing the package registers all nodes


def get(bl_idname: str) -> Optional[NodeForward]:
    ensure_loaded()
    return _REGISTRY.get(bl_idname)


def registered() -> set[str]:
    ensure_loaded()
    return set(_REGISTRY)
