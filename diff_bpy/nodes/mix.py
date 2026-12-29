"""The new ``ShaderNodeMix`` node (Blender 3.4+ unified Mix).

This node supersedes the legacy ``ShaderNodeMixRGB`` and ``ShaderNodeMixShader``
for non-shader data. The active behaviour is selected by the ``data_type``
property:

* ``FLOAT``  -- ``Result = lerp(A_Float, B_Float, fac)`` with a scalar factor.
* ``VECTOR`` -- ``Result = lerp(A_Vector, B_Vector, fac)`` per component. The
  factor is a single scalar (``factor_mode == 'UNIFORM'``) or a 3-vector with one
  factor per component (``factor_mode == 'NON_UNIFORM'``).
* ``RGBA``   -- ``Result = lerp(A_Color, blend(A_Color, B_Color, blend_type), fac)``
  with a scalar factor, reusing the exact same blend functions as ``MixRGB``.
* ``ROTATION`` -- unreachable in an EEVEE shader graph and left raising
  ``NotImplementedError`` *by design* (see the note below).

``data_type == 'ROTATION'`` is a Geometry-Nodes-only mode. In Blender 5.0.1 the
shader-tree variant of this node rejects the assignment at runtime
(``mx.data_type = 'ROTATION'`` -> ``enum "ROTATION" not found in
('FLOAT', 'VECTOR', 'RGBA')``); ``'ROTATION'`` only appears in the *static* RNA
``enum_items`` because the node type is shared with the function/geometry node
trees. Consequently no EEVEE material can ever carry a Rotation-mode Mix: the
mode is not assignable, the ``A_Rotation`` / ``B_Rotation`` sockets carry an
``Euler`` ``default_value`` the tracer cannot bake, and ``ShaderNodeMix`` is the
*only* shader node with a Rotation socket, so a ``Result_Rotation`` could not be
routed into anything observable even if it were produced. There is no oracle to
align against, so implementing a forward here would be untestable guesswork.

For the record, Blender's quaternion path (``gpu_shader_material_mix_color.glsl``
``node_mix_rotation`` -> ``interpolate(Quaternion{rot1}, Quaternion{rot2}, fac)``,
matching the CPU ``math::interpolate`` quaternion slerp) interpolates the two
rotations as quaternions, *not* by lerping euler vectors. diff-bpy has no
quaternion/Rotation socket-value type, so representing that would need new
value-type infrastructure outside this node's scope.

``clamp_factor`` (default ``True``) clamps the factor to ``[0, 1]`` before the
interpolation; ``clamp_result`` (default ``False``) clamps the output to
``[0, 1]`` afterwards. Only the output for the active ``data_type`` is returned.

All ops are plain torch so gradients flow through ``A``, ``B`` and the factor on
the differentiable path; the clamps are piecewise-constant (zero grad outside the
range, graph intact).
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.color import blend_colors
from diff_bpy.nodes.registry import register


def _factor(inputs, key, default_shape):
    """Fetch a factor socket, defaulting to 0.5 with the right channel count."""
    fac = inputs.get(key)
    if fac is None:
        fac = torch.full((default_shape,), 0.5)
    return fac


@register("ShaderNodeMix")
def mix(inputs, props, ctx):
    data_type = props.get("data_type", "FLOAT")

    if data_type == "ROTATION":
        # Geometry-Nodes-only mode: a shader ShaderNodeMix cannot be set to
        # ROTATION (the shader-tree runtime enum is ('FLOAT','VECTOR','RGBA')),
        # so this branch is unreachable from any EEVEE material and has no oracle
        # to validate against. Raise honestly rather than emit untestable output.
        # See the module docstring for the full rationale.
        raise NotImplementedError(
            "ShaderNodeMix data_type 'ROTATION' is unsupported: it is a "
            "Geometry-Nodes-only mode that the shader node tree forbids "
            "(shader-tree data_type is restricted to FLOAT/VECTOR/RGBA), so it "
            "cannot appear in an EEVEE material or be aligned against an oracle. "
            "Blender mixes rotations as quaternion slerp "
            "(node_mix_rotation -> interpolate(Quaternion, Quaternion, fac)); "
            "supporting it would require a Rotation/quaternion value type that "
            "diff-bpy does not have."
        )

    clamp_factor = props.get("clamp_factor", True)
    clamp_result = props.get("clamp_result", False)

    if data_type == "FLOAT":
        a = inputs.get("A_Float")
        b = inputs.get("B_Float")
        a = torch.zeros(1) if a is None else a
        b = torch.zeros(1) if b is None else b
        fac = _factor(inputs, "Factor_Float", 1)
        if clamp_factor:
            fac = fac.clamp(0.0, 1.0)
        out = torch.lerp(a, b, fac)  # fac (..,1) over scalars (..,1)
        if clamp_result:
            out = out.clamp(0.0, 1.0)
        return {"Result_Float": out}

    if data_type == "VECTOR":
        a = inputs.get("A_Vector")
        b = inputs.get("B_Vector")
        a = torch.zeros(3) if a is None else a
        b = torch.zeros(3) if b is None else b
        factor_mode = props.get("factor_mode", "UNIFORM")
        if factor_mode == "NON_UNIFORM":
            fac = _factor(inputs, "Factor_Vector", 3)  # (.., 3) per-component
        else:
            fac = _factor(inputs, "Factor_Float", 1)   # (.., 1) broadcasts over 3
        if clamp_factor:
            fac = fac.clamp(0.0, 1.0)
        out = torch.lerp(a, b, fac)
        if clamp_result:
            out = out.clamp(0.0, 1.0)
        return {"Result_Vector": out}

    if data_type == "RGBA":
        a = inputs.get("A_Color")
        b = inputs.get("B_Color")
        a = torch.zeros(3) if a is None else a
        b = torch.zeros(3) if b is None else b
        fac = _factor(inputs, "Factor_Float", 1)
        if clamp_factor:
            fac = fac.clamp(0.0, 1.0)

        # Same blend modes as MixRGB (shared, fac-aware).
        out = blend_colors(props.get("blend_type", "MIX"), a, b, fac)
        if clamp_result:
            out = out.clamp(0.0, 1.0)
        return {"Result_Color": out}

    raise NotImplementedError(f"ShaderNodeMix data_type {data_type!r} not implemented")
