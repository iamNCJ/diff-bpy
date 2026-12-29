"""Gallery cases for ShaderNodeTangent (value-preview).

The Tangent output is a signed world-space vector, so cases preview it both raw
(negative components clamp to black) and decoded via ``T*0.5 + 0.5`` so the swirl
is visible. The cases sweep ``direction_type`` (UV_MAP / RADIAL) and ``axis``
(X / Y / Z); on the flat plane RADIAL/Z gives the familiar rotational field while
RADIAL/X and RADIAL/Y collapse to zero (their in-plane component vanishes).
"""

MODE = "preview"


def _raw_case(direction_type, axis):
    def build(nt):
        tn = nt.nodes.new("ShaderNodeTangent")
        tn.direction_type = direction_type
        tn.axis = axis
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tn.outputs["Tangent"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


def _decoded_case(direction_type, axis):
    """Tangent encoded as ``T*0.5 + 0.5`` so signed components are visible."""
    def build(nt):
        tn = nt.nodes.new("ShaderNodeTangent")
        tn.direction_type = direction_type
        tn.axis = axis
        vm = nt.nodes.new("ShaderNodeVectorMath")
        vm.operation = "MULTIPLY_ADD"
        vm.inputs[1].default_value = (0.5, 0.5, 0.5)
        vm.inputs[2].default_value = (0.5, 0.5, 0.5)
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tn.outputs["Tangent"], vm.inputs[0])
        nt.links.new(vm.outputs["Vector"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("RADIAL Z (raw)", _raw_case("RADIAL", "Z")),
    ("RADIAL Z (T*0.5+0.5 decoded)", _decoded_case("RADIAL", "Z")),
    ("RADIAL X (decoded)", _decoded_case("RADIAL", "X")),
    ("UV_MAP (decoded)", _decoded_case("UV_MAP", "Z")),
]
