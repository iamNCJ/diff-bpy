"""Gallery cases for ShaderNodeVertexColor (value-preview).

Authored. The Color Attribute node reads a named color-attribute (vertex color)
layer. On the canonical preview plane there is no painted attribute, so Blender
samples a missing layer and returns the renderer default: opaque black
(``Color = (0, 0, 0)``, ``Alpha = 1``). The render is therefore uniform -- black
for the Color output, white for the Alpha output -- which is the honest expected
value here, not a bug. We preview both outputs, and include a named-layer case to
show it still resolves to the missing-attribute default.
"""

MODE = "preview"


def _case(output, layer_name=""):
    def build(nt):
        vc = nt.nodes.new("ShaderNodeVertexColor")
        if layer_name:
            vc.layer_name = layer_name
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(vc.outputs[output], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("color (unnamed)", _case("Color")),
    ("color (named 'Col')", _case("Color", layer_name="Col")),
    ("alpha", _case("Alpha")),
]
