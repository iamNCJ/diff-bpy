"""Gallery cases for ShaderNodeNormal (value-preview).

The Normal node carries a stored unit direction (the Normal output socket default,
factory ``(0, 0, 1)``) and exposes two outputs: ``Normal`` (the stored direction,
emitted verbatim) and ``Dot`` (``dot(normalize(input), stored)``). The tracer does
not currently surface a non-default stored direction, so we keep it at the factory
``+Z`` and drive the input ``Normal`` socket with spatially-varying coordinate
fields, previewing each output through Emission -> Material Output.
"""

MODE = "preview"


def _case(coord, output):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n = nt.nodes.new("ShaderNodeNormal")
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs[coord], n.inputs["Normal"])
        nt.links.new(n.outputs[output], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("dot of generated", _case("Generated", "Dot")),
    ("dot of normal", _case("Normal", "Dot")),
    ("dot of object", _case("Object", "Dot")),
    ("stored normal", _case("Generated", "Normal")),
]
