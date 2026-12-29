"""Schema layer: bpy as the single source of truth for node specs.

* ``generated.py`` -- checked-in, produced by ``probe.py`` from bpy introspection.
* ``overrides.py`` -- hand-authored differentiability/range/exclusion overrides.
* ``spec.py``      -- dataclasses + the default-differentiability rule + merge.

Only ``probe.py`` imports bpy. ``spec.py`` / ``overrides.py`` are pure data.
"""

from diff_bpy.schema.spec import (
    NodeSpec,
    ParamPolicy,
    PropSpec,
    SocketSpec,
    default_policy,
    load_specs,
    resolve,
)

__all__ = [
    "SocketSpec",
    "PropSpec",
    "ParamPolicy",
    "NodeSpec",
    "default_policy",
    "resolve",
    "load_specs",
]
