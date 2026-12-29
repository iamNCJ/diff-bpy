"""Gallery cases for ShaderNodeDisplacement (value-preview).

Displacement turns a scalar Height field into a vector
``(Height - Midlevel) * Scale * normalize(N)`` along the surface normal. We drive
Height with a spatially-varying texture (a Gradient ramp) and sweep Midlevel /
Scale, previewing the resulting Displacement vector directly as a color through
Emission -> Material Output.
"""

MODE = "preview"


def _case(midlevel, scale):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        grad = nt.nodes.new("ShaderNodeTexGradient")
        n = nt.nodes.new("ShaderNodeDisplacement")
        n.inputs["Midlevel"].default_value = midlevel
        n.inputs["Scale"].default_value = scale
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], grad.inputs["Vector"])
        nt.links.new(grad.outputs["Fac"], n.inputs["Height"])
        nt.links.new(n.outputs["Displacement"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("midlevel=0.5, scale=1", _case(0.5, 1.0)),
    ("midlevel=0.0, scale=1", _case(0.0, 1.0)),
    ("midlevel=0.5, scale=2", _case(0.5, 2.0)),
    ("midlevel=0.2, scale=0.5", _case(0.2, 0.5)),
]
