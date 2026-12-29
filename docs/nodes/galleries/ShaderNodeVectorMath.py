"""Gallery cases for ShaderNodeVectorMath (value-preview).

Component-wise / geometric vector operations selected by the ``operation`` enum.
Feed a TexCoord 'Generated' gradient into the first Vector input, set the second
Vector to a fixed constant, and exercise representative operations -- both
vector-producing (Vector output) and scalar-producing (Value output) -- previewing
the relevant socket through Emission -> Material Output.
"""

MODE = "preview"


def _case(operation, output="Vector", b=(0.6, 0.3, 0.8), b_field=False):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n = nt.nodes.new("ShaderNodeVectorMath")
        n.operation = operation
        # inputs[1] is the second Vector ("Vector_001" in the schema).
        if b_field:
            # Feed a spatial coordinate field into the second input so both
            # operands share the plane's (H, W, 3) shape (needed by cross).
            nt.links.new(tc.outputs["Object"], n.inputs[1])
        else:
            n.inputs[1].default_value = b
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], n.inputs[0])
        nt.links.new(n.outputs[output], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("add", _case("ADD", "Vector")),
    ("multiply", _case("MULTIPLY", "Vector")),
    ("cross_product", _case("CROSS_PRODUCT", "Vector", b_field=True)),
    ("normalize", _case("NORMALIZE", "Vector")),
    ("distance", _case("DISTANCE", "Value")),
]
