"""ShaderNodeObjectInfo: per-object metadata, evaluated on the canonical scene.

The *Object Info* node exposes attributes of the object the shader runs on. It
takes no inputs and reads nothing from the surface geometry except the object
origin (``Location``). On the canonical preview scene (a single flat plane named
``diffbpy_plane`` at the world origin, with no custom object/material data) every
output reduces to a Blender default, so this forward emits constants:

================  ======  =========================================  =================
Output            Type    Canonical-scene value                      Differentiable
================  ======  =========================================  =================
``Location``      vector  ``(0, 0, 0)`` -- object origin in world     no (constant)
``Color``         rgba    ``(1, 1, 1)`` -- ``object.color`` default    no (constant)
``Alpha``         float   ``1`` -- alpha of ``object.color``           no (constant)
``Object Index``  float   ``0`` -- ``object.pass_index`` default       no (constant)
``Material Index``float   ``0`` -- ``material.pass_index`` default      no (constant)
``Random``        float   ``0`` (chosen) -- see divergence below       no (constant)
================  ======  =========================================  =================

These were confirmed against Blender 5.0.1 EEVEE on the canonical plane: rendering
each output through ``Emission.Color`` gives ``Location=(0,0,0)``, ``Color=(1,1,1)``,
``Alpha=1``, ``Object Index=0``, ``Material Index=0``. The single exception is
``Random``.

DIVERGENCE -- ``Random``. Blender derives this from a hash of the *object name*,
not from a fixed default, so its value is scene-/object-dependent and cannot be
reproduced from anything this node receives (``inputs``/``props``/``ctx`` carry
geometry only -- no object identity -- and the core may not import bpy).

The exact EEVEE algorithm (Blender 5.0, ``draw_handle.hh::ObjectRef::random()``
for a regular, non-instanced object) is::

    return BLI_hash_int_2d(BLI_hash_string(object->id.name + 2), 0)
           * (1.0f / (float)0xFFFFFFFF);

where ``object->id.name + 2`` is the bare object name (the 2-char ``"OB"`` ID
prefix is skipped), ``BLI_hash_string`` is ``i = i*37 + c`` over the bytes, and
``BLI_hash_int_2d`` is the Jenkins lookup3 ``final`` mix seeded with
``a=b=c = 0xdeadbeef + (2<<2) + 13`` (all uint32). For the canonical plane named
``diffbpy_plane`` this evaluates to ``hash_string=2774842091``,
``hash_int_2d=945170202``, and ``random = 945170202 / 0xFFFFFFFF = 0.22006``,
matching the EEVEE render to render precision (the docstring's earlier "~0.21997"
was the low-precision reported figure; the derived value is 0.22006).

This value is *correct and derivable*, but it depends on the object name, which
only the tracer knows. Reproducing it here requires cross-file plumbing (see the
test's xfail reason): the tracer must bake the object name (or the pre-hashed
random) into ``props`` -- e.g. ``props["__object_name__"] = obj.name`` from
``trace/from_node_tree.py`` -- after which this node can apply the hash above with
zero bpy dependency. Until that plumbing exists we follow the node contract and
emit ``0.0`` (a constant in ``[0, 1]``); the ``Random`` alignment test is an
honest ``xfail`` recording the ~0.22 gap. All other outputs align to render
precision.

All outputs are baked constants, so none are differentiable. The node still emits
plain torch tensors and never touches the autograd graph (constants simply carry
no ``grad_fn``); a downstream differentiable node receives them unchanged.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register

# Canonical-scene constants for the single flat plane at the world origin with
# default object/material data. See the module docstring for the EEVEE evidence.
_LOCATION = (0.0, 0.0, 0.0)
_COLOR = (1.0, 1.0, 1.0)
_ALPHA = 1.0
_OBJECT_INDEX = 0.0
_MATERIAL_INDEX = 0.0
# Random is a per-object-name hash. It is supplied by the context
# (``ShadingContext.object_random``, computed in ``make_plane_context`` from the
# object name via the bpy-free hash documented above); 0.0 when absent. For the
# canonical plane "diffbpy_plane" this is 0.22006 (EEVEE renders 0.21997).


@register("ShaderNodeObjectInfo")
def object_info(inputs, props, ctx):
    """Blender Object Info node forward (canonical-scene constants).

    Parameters
    ----------
    inputs : dict
        Unused -- the node has no input sockets.
    props : dict
        Unused -- the node has no properties.
    ctx : ShadingContext or None
        Used only to inherit dtype/device so the constants compose cleanly with
        spatially-varying fields downstream. ``None`` falls back to float32/CPU.

    Returns
    -------
    dict
        ``Location`` (..., 3), ``Color`` (..., 3), ``Alpha`` (..., 1),
        ``Object Index`` (..., 1), ``Material Index`` (..., 1),
        ``Random`` (..., 1) -- all baked constants for the canonical scene.
    """
    ref = getattr(ctx, "position", None) if ctx is not None else None
    dtype = ref.dtype if torch.is_tensor(ref) else torch.float32
    device = ref.device if torch.is_tensor(ref) else "cpu"
    random = float(getattr(ctx, "object_random", 0.0)) if ctx is not None else 0.0

    def vec(values):
        return torch.tensor(values, dtype=dtype, device=device)

    return {
        "Location": vec(_LOCATION),
        "Color": vec(_COLOR),
        "Alpha": vec([_ALPHA]),
        "Object Index": vec([_OBJECT_INDEX]),
        "Material Index": vec([_MATERIAL_INDEX]),
        "Random": vec([random]),
    }
