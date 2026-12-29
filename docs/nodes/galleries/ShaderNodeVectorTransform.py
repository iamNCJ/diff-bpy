"""Gallery cases for ShaderNodeVectorTransform (value-preview).

Converts a vector between WORLD / OBJECT / CAMERA spaces under ``vector_type``
(POINT / VECTOR / NORMAL). The Generated coordinate is fed into ``Vector`` and the
cases sweep the type and the source/target spaces; the WORLD->CAMERA conversions
flip Z (and, for POINT, translate by the camera depth), so the result is shown
both raw and decoded via ``V*0.5 + 0.5`` to expose the signed components. The
output is routed through Emission for value-preview.
"""

MODE = "preview"


def _raw_case(vector_type, convert_from, convert_to):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        vt = nt.nodes.new("ShaderNodeVectorTransform")
        vt.vector_type = vector_type
        vt.convert_from = convert_from
        vt.convert_to = convert_to
        nt.links.new(tc.outputs["Generated"], vt.inputs["Vector"])
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(vt.outputs["Vector"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


def _decoded_case(vector_type, convert_from, convert_to):
    """Result encoded as ``V*0.5 + 0.5`` so signed/flipped components are visible."""
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        vt = nt.nodes.new("ShaderNodeVectorTransform")
        vt.vector_type = vector_type
        vt.convert_from = convert_from
        vt.convert_to = convert_to
        vm = nt.nodes.new("ShaderNodeVectorMath")
        vm.operation = "MULTIPLY_ADD"
        vm.inputs[1].default_value = (0.5, 0.5, 0.5)
        vm.inputs[2].default_value = (0.5, 0.5, 0.5)
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], vt.inputs["Vector"])
        nt.links.new(vt.outputs["Vector"], vm.inputs[0])
        nt.links.new(vm.outputs["Vector"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("VECTOR world->world", _raw_case("VECTOR", "WORLD", "WORLD")),
    ("VECTOR world->camera (decoded)", _decoded_case("VECTOR", "WORLD", "CAMERA")),
    ("POINT world->camera (decoded)", _decoded_case("POINT", "WORLD", "CAMERA")),
    ("NORMAL world->camera (decoded)", _decoded_case("NORMAL", "WORLD", "CAMERA")),
]
