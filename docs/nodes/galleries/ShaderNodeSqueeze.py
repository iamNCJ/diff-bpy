"""Gallery cases for ShaderNodeSqueeze (value-preview).

Logistic squeeze ``1 / (1 + exp(-((Value - Center) * Width)))``. Drive Value with
a spatial scalar gradient (a Gradient texture Fac) and sweep Width (steepness) and
Center (inflection point), previewing the scalar output through
Emission -> Material Output.
"""

MODE = "preview"


def _case(width=1.0, center=0.0):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        grad = nt.nodes.new("ShaderNodeTexGradient")
        n = nt.nodes.new("ShaderNodeSqueeze")
        n.inputs["Width"].default_value = width
        n.inputs["Center"].default_value = center
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], grad.inputs["Vector"])
        nt.links.new(grad.outputs["Fac"], n.inputs["Value"])
        nt.links.new(n.outputs["Value"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("width=1, center=0", _case(1.0, 0.0)),
    ("width=5, center=0.5", _case(5.0, 0.5)),
    ("width=10, center=0.5", _case(10.0, 0.5)),
    ("width=-5, center=0.5", _case(-5.0, 0.5)),
]
