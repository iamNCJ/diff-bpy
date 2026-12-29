"""Gallery cases for ShaderNodeRGBToBW (luminance, value-preview).

The RGB to BW node collapses a colour to a scalar with the Rec.709 luma weights
(0.2126 R + 0.7152 G + 0.0722 B). The node has no props, so the cases vary the
input colour: a TexCoord 'Generated' gradient (the RGB ramp shows the per-channel
weighting), and two pure-channel tints driven through the gradient's green/blue
emphasis to make the weight asymmetry visible. The scalar ``Val`` output is
value-previewed as greyscale via Emission -> Material Output.
"""

MODE = "preview"


def _gradient_case():
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n = nt.nodes.new("ShaderNodeRGBToBW")
        nt.links.new(tc.outputs["Generated"], n.inputs["Color"])
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["Val"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


def _const_case(color):
    def build(nt):
        n = nt.nodes.new("ShaderNodeRGBToBW")
        n.inputs["Color"].default_value = (*color, 1.0)
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["Val"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("generated gradient", _gradient_case()),
    ("pure red", _const_case((1.0, 0.0, 0.0))),
    ("pure green", _const_case((0.0, 1.0, 0.0))),
    ("pure blue", _const_case((0.0, 0.0, 1.0))),
]
