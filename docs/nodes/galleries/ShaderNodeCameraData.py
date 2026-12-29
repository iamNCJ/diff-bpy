"""Gallery cases for ShaderNodeCameraData (value-preview).

Transcribed from ``docs/nodes/_gallery_ShaderNodeCameraData.py``. Each case
previews one Camera Data output as an emission color on the canonical orthographic
plane. ``View Vector`` is shown twice: raw (its negative x/y components clamp to
black off-axis) and decoded via ``V*0.5 + 0.5`` so the signed camera-space
direction is visible.
"""

MODE = "preview"


def _output_case(output_name):
    def build(nt):
        cd = nt.nodes.new("ShaderNodeCameraData")
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em.inputs["Strength"].default_value = 1.0
        nt.links.new(cd.outputs[output_name], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


def _view_vector_decoded_case():
    """View Vector encoded as ``V*0.5 + 0.5`` so negative components are visible."""
    def build(nt):
        cd = nt.nodes.new("ShaderNodeCameraData")
        vm = nt.nodes.new("ShaderNodeVectorMath")
        vm.operation = "MULTIPLY_ADD"
        vm.inputs[1].default_value = (0.5, 0.5, 0.5)
        vm.inputs[2].default_value = (0.5, 0.5, 0.5)
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(cd.outputs["View Vector"], vm.inputs[0])
        nt.links.new(vm.outputs["Vector"], em.inputs["Color"])
        em.inputs["Strength"].default_value = 1.0
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("View Vector (raw)", _output_case("View Vector")),
    ("View Vector (V*0.5+0.5 decoded)", _view_vector_decoded_case()),
    ("View Z Depth", _output_case("View Z Depth")),
    ("View Distance", _output_case("View Distance")),
]
