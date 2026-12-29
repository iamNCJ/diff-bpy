"""Gallery cases for ShaderNodeTexWhiteNoise (value-preview).

Hashes the IEEE-754 bit pattern of the input coordinate into a per-coordinate
pseudo-random value (no spatial coherence). Feed a TexCoord 'Generated' gradient
into Vector and exercise each ``noise_dimensions`` mode plus the Color output,
previewing through Emission -> Material Output. (White Noise is genuinely
irreproducible against EEVEE at non-power-of-two resolution; diffs are recorded.)
"""

MODE = "preview"


def _case(noise_dimensions="3D", output="Value"):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n = nt.nodes.new("ShaderNodeTexWhiteNoise")
        n.noise_dimensions = noise_dimensions
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], n.inputs["Vector"])
        nt.links.new(n.outputs[output], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("2D value", _case("2D", "Value")),
    ("3D value", _case("3D", "Value")),
    ("3D color", _case("3D", "Color")),
    ("4D value", _case("4D", "Value")),
]
