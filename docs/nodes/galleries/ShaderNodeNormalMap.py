"""Gallery cases for ShaderNodeNormalMap (decoded shading normal, value-preview).

Transcribed from docs/nodes/_gallery_distribution_and_normalmap.py: the three
distinct decode/transform families exercised by the ``space`` enum -- TANGENT,
OBJECT/WORLD, and BLENDER_OBJECT/WORLD. A TexCoord 'Generated' gradient feeds the
encoded-normal Color input; the perturbed Normal output is value-previewed via
Emission -> Material Output.
"""

MODE = "preview"


def _case(space):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.space = space
        nm.inputs["Strength"].default_value = 1.0
        nt.links.new(tc.outputs["Generated"], nm.inputs["Color"])
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(nm.outputs["Normal"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("tangent", _case("TANGENT")),
    ("object", _case("OBJECT")),
    ("blender_object", _case("BLENDER_OBJECT")),
]
