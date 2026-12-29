"""Gallery cases for ShaderNodeLightPath (value-preview).

Light Path has no inputs; every output reports ray state at the shading point.
On the canonical primary-camera-ray scene the flags collapse to constants
(``Is Camera Ray = 1``, everything else 0) and ``Ray Length`` is the only
spatially-varying output (distance from the orthographic camera to the plane).
Each case routes one scalar output through Emission to preview it as a flat or
gradient grey.
"""

MODE = "preview"


def _case(socket):
    def build(nt):
        lp = nt.nodes.new("ShaderNodeLightPath")
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(lp.outputs[socket], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("Is Camera Ray (=1)", _case("Is Camera Ray")),
    ("Is Shadow Ray (=0)", _case("Is Shadow Ray")),
    ("Ray Length (gradient)", _case("Ray Length")),
    ("Ray Depth (=0)", _case("Ray Depth")),
]
