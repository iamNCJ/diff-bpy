"""Gallery cases for ShaderNodeWavelength (value-preview).

The Wavelength node maps a visible-light wavelength (nm) to a linear Rec.709
color. It has a single scalar input, so each case sets a constant ``Wavelength``
spanning the visible spectrum and previews the flat output color through
Emission: deep blue (~450), green (~530), yellow (~580) and red (~650).
"""

MODE = "preview"


def _case(nm):
    def build(nt):
        w = nt.nodes.new("ShaderNodeWavelength")
        w.inputs["Wavelength"].default_value = nm
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(w.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("450nm blue", _case(450.0)),
    ("530nm green", _case(530.0)),
    ("580nm yellow", _case(580.0)),
    ("650nm red", _case(650.0)),
]
