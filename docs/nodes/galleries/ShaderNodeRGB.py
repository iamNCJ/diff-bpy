"""Gallery cases for ShaderNodeRGB (value-preview).

The RGB node is a constant-color input: it has no inputs and stores its color in
the output socket default (the tracer lifts it into props["__color__"]). There is
no spatially-varying input to drive, so each case is a flat constant color spanning
representative regimes (primaries, a neutral grey, and a mixed pastel). The 'Color'
output is routed through Emission -> Material Output for value-preview.
"""

MODE = "preview"


def _case(rgb):
    def build(nt):
        c = nt.nodes.new("ShaderNodeRGB")
        c.outputs["Color"].default_value = (*rgb, 1.0)
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(c.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("red", _case((0.8, 0.1, 0.1))),
    ("green", _case((0.1, 0.6, 0.2))),
    ("blue", _case((0.1, 0.2, 0.8))),
    ("grey", _case((0.5, 0.5, 0.5))),
    ("pastel", _case((0.85, 0.55, 0.35))),
]
