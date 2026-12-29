"""Gallery cases for ShaderNodeInvert (value-preview).

The Invert node blends the original colour with its inverse (1 - Color) by ``Fac``
(out = lerp(Color, 1 - Color, Fac)). A TexCoord 'Generated' gradient feeds the
Color input so the result varies across the plane; cases sweep ``Fac`` from the
identity (0) through the half-blend (0.5) to a full invert (1).
"""

MODE = "preview"


def _case(fac):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n = nt.nodes.new("ShaderNodeInvert")
        n.inputs["Fac"].default_value = fac
        nt.links.new(tc.outputs["Generated"], n.inputs["Color"])
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("fac=0.0", _case(0.0)),
    ("fac=0.25", _case(0.25)),
    ("fac=0.5", _case(0.5)),
    ("fac=1.0", _case(1.0)),
]
