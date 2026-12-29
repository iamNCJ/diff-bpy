"""Gallery cases for ShaderNodePointInfo (value-preview).

Point Info exposes per-point attributes of point-cloud geometry. On the
canonical flat-plane scene there is no point-cloud data, so every output
evaluates to its Blender default (``Position`` -> (0,0,0), ``Radius`` -> 0,
``Random`` -> 0). Each case routes one output through Emission to preview the
constant (flat black). The galleries record the degenerate-scene defaults; there
is no point-cloud geometry to make these vary on this scene.
"""

MODE = "preview"


def _case(socket):
    def build(nt):
        pi = nt.nodes.new("ShaderNodePointInfo")
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(pi.outputs[socket], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("Position (0,0,0)", _case("Position")),
    ("Radius (0)", _case("Radius")),
    ("Random (0)", _case("Random")),
]
