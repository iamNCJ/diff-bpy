"""Execution engine: evaluate a Graph IR with PyTorch autograd."""

from diff_bpy.engine.executor import UnsupportedNodeError, execute

__all__ = ["execute", "UnsupportedNodeError"]
