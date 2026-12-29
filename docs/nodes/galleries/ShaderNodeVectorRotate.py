"""Gallery cases for ShaderNodeVectorRotate (rotated vector, value-preview).

The Vector Rotate node rotates ``Vector - Center`` and adds ``Center`` back, with
the parametrization chosen by ``rotation_type`` (AXIS_ANGLE / X_/Y_/Z_AXIS /
EULER_XYZ) and an ``invert`` flag. A TexCoord 'Generated' field feeds the Vector
input, the pivot is the plane centre (0.5, 0.5, 0), and the rotated vector output
is value-previewed via Emission -> Material Output. Cases cover the distinct
forward branches: a Z-axis quarter turn, an arbitrary-axis AXIS_ANGLE rotation,
its inverse, and a EULER_XYZ rotation.
"""

import math

MODE = "preview"

_CENTER = (0.5, 0.5, 0.0)


def _axis_case(rotation_type, angle, axis=None, invert=False):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        r = nt.nodes.new("ShaderNodeVectorRotate")
        r.rotation_type = rotation_type
        r.invert = invert
        r.inputs["Center"].default_value = _CENTER
        if "Angle" in r.inputs:
            r.inputs["Angle"].default_value = angle
        if axis is not None and "Axis" in r.inputs:
            r.inputs["Axis"].default_value = axis
        nt.links.new(tc.outputs["Generated"], r.inputs["Vector"])
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(r.outputs["Vector"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


def _euler_case(rotation):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        r = nt.nodes.new("ShaderNodeVectorRotate")
        r.rotation_type = "EULER_XYZ"
        r.inputs["Center"].default_value = _CENTER
        if "Rotation" in r.inputs:
            r.inputs["Rotation"].default_value = rotation
        nt.links.new(tc.outputs["Generated"], r.inputs["Vector"])
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(r.outputs["Vector"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("z_axis 90deg", _axis_case("Z_AXIS", math.pi / 2)),
    ("axis_angle (1,1,1) 60deg", _axis_case("AXIS_ANGLE", math.pi / 3, axis=(1.0, 1.0, 1.0))),
    ("axis_angle (1,1,1) 60deg invert", _axis_case("AXIS_ANGLE", math.pi / 3, axis=(1.0, 1.0, 1.0), invert=True)),
    ("euler_xyz (0,0,45deg)", _euler_case((0.0, 0.0, math.pi / 4))),
]
