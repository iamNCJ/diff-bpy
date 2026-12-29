"""Ground-truth rendering for tests. This module imports bpy.

The oracle builds the canonical scene (flat plane + orthographic camera + point
light) and renders a given material using the *Standard* view transform,
returning a linear-RGB image to compare against the forward. EEVEE is the
default alignment target; ``render_material(..., engine="CYCLES")`` renders the
same scene with Cycles — the ground truth for anisotropic specular, which EEVEE
does not shade at all.
"""

from diff_bpy.oracle.bpy_render import make_material, render_material, setup_scene

__all__ = ["make_material", "render_material", "setup_scene"]
