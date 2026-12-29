"""Gallery cases for ShaderNodeSeparateXYZ (value-preview).

SeparateXYZ slices a vector into its three scalar components. We feed the
TexCoord ``Generated`` gradient into ``Vector`` and preview each output channel
(X / Y / Z) through Emission, so each case shows the gradient along one axis of
the plane (X and Y vary across the plane; Z is flat at the surface depth).
"""

MODE = "preview"


def _case(component):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs[component], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("X", _case("X")),
    ("Y", _case("Y")),
    ("Z", _case("Z")),
]
