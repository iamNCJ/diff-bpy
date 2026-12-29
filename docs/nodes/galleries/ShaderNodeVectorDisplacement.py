"""Gallery cases for ShaderNodeVectorDisplacement (value-preview).

Vector Displacement recenters and scales an input displacement vector, then maps it
into world space according to the `space` enum (TANGENT / OBJECT / WORLD). A TexCoord
'Generated' gradient feeds the 'Vector' input and the 'Displacement' output (a world-
space vector) is previewed as an emission color. The cases sweep `space` (the
visually-salient enum: TANGENT permutes axes via the EEVEE-measured basis, OBJECT/
WORLD are identity on the canonical plane) plus a Scale and a Midlevel variation.
Sample values follow the node's default Midlevel=0 / Scale=1 regimes.
"""

MODE = "preview"


def _case(*, space="TANGENT", scale=1.0, midlevel=0.0):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        vd = nt.nodes.new("ShaderNodeVectorDisplacement")
        vd.space = space
        vd.inputs["Scale"].default_value = scale
        vd.inputs["Midlevel"].default_value = midlevel
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], vd.inputs["Vector"])
        nt.links.new(vd.outputs["Displacement"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("tangent", _case(space="TANGENT")),
    ("object", _case(space="OBJECT")),
    ("world", _case(space="WORLD")),
    ("world scale=2", _case(space="WORLD", scale=2.0)),
    ("world midlevel=0.5", _case(space="WORLD", midlevel=0.5)),
]
