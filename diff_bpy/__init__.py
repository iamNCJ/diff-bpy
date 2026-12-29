"""diff-bpy: differentiable Blender shaders.

Trace a bpy shader graph into a serializable Graph IR, run a pure-PyTorch
forward pass aligned to the Blender EEVEE renderer, and optimize node
parameters with autograd.

Architecture invariant
----------------------
The core layers -- ``ir``, ``nodes``, ``engine``, ``render``, ``params`` --
are pure torch and MUST NOT import ``bpy``. ``bpy`` is touched only by the
three edge modules: ``diff_bpy.schema.probe`` (dev-time schema generation),
``diff_bpy.trace`` (front-ends that build the IR), and ``diff_bpy.oracle``
(EEVEE ground-truth rendering for tests).
"""

__version__ = "0.0.1"
