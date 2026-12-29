"""Tests for ShaderNodeOutputAOV -- a terminal AOV sink (no outputs)."""
from __future__ import annotations

from diff_bpy.nodes.registry import get as get_node
from diff_bpy.values import to_vec3, to_float


def _run(bl_idname, inputs, props=None):
    fn = get_node(bl_idname)
    return fn(inputs, props or {}, ctx=None)


def test_registered():
    assert get_node("ShaderNodeOutputAOV") is not None


def test_returns_empty_mapping():
    out = _run(
        "ShaderNodeOutputAOV",
        {"Color": to_vec3((0.4, 0.5, 0.6)), "Value": to_float(0.25)},
    )
    assert out == {}


def test_returns_empty_with_no_inputs():
    out = _run("ShaderNodeOutputAOV", {})
    assert out == {}
