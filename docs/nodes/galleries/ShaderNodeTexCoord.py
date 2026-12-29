"""Gallery cases for ShaderNodeTexCoord (value-preview).

The Texture Coordinate node has no inputs; it emits several coordinate fields from
the shading context. Each case previews one output socket as an emission color so
the coordinate gradient is visible across the plane. Generated / UV are the canonical
spatial gradients; Normal is the flat-plane +Z constant; Object/Window/Reflection
are previewed too (some are documented placeholders in the forward and may diverge).
"""

MODE = "preview"


def _case(output_name):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs[output_name], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("Generated", _case("Generated")),
    ("UV", _case("UV")),
    ("Normal", _case("Normal")),
    ("Object", _case("Object")),
    ("Window", _case("Window")),
]
