"""Node forwards. Importing this package auto-registers every node module.

Each node is a pure function ``forward(inputs, props, ctx) -> {output_id: value}``
registered via ``@register(bl_idname)``. Adding a node = dropping a new module
in this package (optionally one file per node); it is auto-discovered here, so
no other file needs editing. This is what makes parallel node implementation
conflict-free.
"""

import importlib
import pkgutil
import warnings

# Import every submodule (except private ones and the registry itself) so their
# @register decorators run. Imports are isolated: a broken module is skipped
# (recorded in _IMPORT_ERRORS) rather than breaking the whole registry -- this
# keeps the package importable while many node modules are added in parallel.
_IMPORT_ERRORS: dict[str, str] = {}
for _module_info in pkgutil.iter_modules(__path__):
    _name = _module_info.name
    if _name.startswith("_") or _name == "registry":
        continue
    try:
        importlib.import_module(f"{__name__}.{_name}")
    except Exception as exc:  # pragma: no cover - defensive
        _IMPORT_ERRORS[_name] = repr(exc)
        warnings.warn(f"diff_bpy.nodes: failed to import node module {_name!r}: {exc!r}")
