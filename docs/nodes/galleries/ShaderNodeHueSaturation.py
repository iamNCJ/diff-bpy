"""Gallery cases for ShaderNodeHueSaturation (value-preview).

HSV shift (Hue / Saturation / Value) blended back toward the input by Fac. Feed a
TexCoord 'Generated' gradient into Color so the input spans a colour ramp, then
sweep each HSV control. Preview through Emission -> Material Output.
"""

MODE = "preview"


def _case(hue=0.5, sat=1.0, val=1.0, fac=1.0):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n = nt.nodes.new("ShaderNodeHueSaturation")
        n.inputs["Hue"].default_value = hue
        n.inputs["Saturation"].default_value = sat
        n.inputs["Value"].default_value = val
        n.inputs["Fac"].default_value = fac
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], n.inputs["Color"])
        nt.links.new(n.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("identity", _case()),
    ("hue=0.75", _case(hue=0.75)),
    ("saturation=0.3", _case(sat=0.3)),
    ("value=0.6", _case(val=0.6)),
    ("fac=0.5 hue=0.8", _case(hue=0.8, fac=0.5)),
]
