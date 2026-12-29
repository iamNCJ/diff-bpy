"""Make the repo root importable so ``import diff_bpy`` works without an install."""

import importlib.util
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import pytest


def pytest_collection_modifyitems(config, items):
    """Skip tests marked ``bpy`` when the bpy module is unavailable."""
    if importlib.util.find_spec("bpy") is not None:
        return
    skip_bpy = pytest.mark.skip(reason="bpy module not installed")
    for item in items:
        if "bpy" in item.keywords:
            item.add_marker(skip_bpy)
