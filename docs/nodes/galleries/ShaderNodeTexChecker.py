"""Gallery cases for ShaderNodeTexChecker (value-preview).

The Checker texture's visually-salient knob is ``Scale`` (cell density). We feed
the TexCoord ``Generated`` coordinate into ``Vector`` and sweep ``Scale`` across
the differentiable Color1/Color2 regime, previewing the ``Color`` output through
Emission. A final case recolors the two cells to show the hard ``where`` select.
"""

MODE = "preview"


def _case(scale, color1=(0.8, 0.8, 0.8), color2=(0.2, 0.2, 0.2)):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        ch = nt.nodes.new("ShaderNodeTexChecker")
        ch.inputs["Scale"].default_value = scale
        ch.inputs["Color1"].default_value = (*color1, 1.0)
        ch.inputs["Color2"].default_value = (*color2, 1.0)
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], ch.inputs["Vector"])
        nt.links.new(ch.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("scale=2", _case(2.0)),
    ("scale=5 (default)", _case(5.0)),
    ("scale=10", _case(10.0)),
    ("scale=5 colored", _case(5.0, color1=(0.85, 0.25, 0.55), color2=(0.1, 0.4, 0.7))),
]
