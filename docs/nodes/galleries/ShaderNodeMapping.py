"""Gallery cases for ShaderNodeMapping (value-preview).

Affine vector transform (location / Euler-XYZ rotation / scale) with four
``vector_type`` modes. Feed a TexCoord 'Generated' gradient into Vector and
exercise each mode plus a rotated/scaled POINT transform, previewing the
transformed Vector directly through Emission -> Material Output.
"""

import math

MODE = "preview"


def _case(vector_type="POINT", location=(0.0, 0.0, 0.0),
          rotation=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0)):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n = nt.nodes.new("ShaderNodeMapping")
        n.vector_type = vector_type
        # VECTOR / NORMAL modes hide the Location socket, so set it only when present.
        if "Location" in n.inputs:
            n.inputs["Location"].default_value = location
        n.inputs["Rotation"].default_value = rotation
        n.inputs["Scale"].default_value = scale
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], n.inputs["Vector"])
        nt.links.new(n.outputs["Vector"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("point identity", _case("POINT")),
    ("point rot-z 45deg", _case("POINT", rotation=(0.0, 0.0, math.radians(45.0)))),
    ("point scale 2x", _case("POINT", scale=(2.0, 2.0, 1.0))),
    ("texture inverse", _case("TEXTURE", location=(0.25, 0.25, 0.0), scale=(2.0, 2.0, 1.0))),
    ("vector rot-z 90deg", _case("VECTOR", rotation=(0.0, 0.0, math.radians(90.0)))),
]
