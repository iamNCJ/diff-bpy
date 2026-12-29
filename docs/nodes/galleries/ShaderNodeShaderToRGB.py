"""Gallery cases for ShaderNodeShaderToRGB (value-preview).

Transcribed from scripts/gen_w3_galleries.py (the s2rgb helper): ShaderToRGB bakes
an upstream shader closure back into a flat Color value, so it is previewed (not
shaded). A Diffuse BSDF is fed into the node's "Shader" input, and the node's
"Color" output is routed through Emission -> Material Output for value-preview.
This is the one node whose forward evaluates the generic full-shading model
directly, so it aligns wherever that Lambert+GGX model aligns.
"""

MODE = "preview"


def _case(color):
    def build(nt):
        d = nt.nodes.new("ShaderNodeBsdfDiffuse")
        d.inputs["Color"].default_value = (*color, 1.0)
        s = nt.nodes.new("ShaderNodeShaderToRGB")
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(d.outputs["BSDF"], s.inputs["Shader"])
        nt.links.new(s.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("diffuse red", _case((0.8, 0.1, 0.1))),
    ("diffuse green", _case((0.1, 0.6, 0.2))),
    ("diffuse grey", _case((0.6, 0.6, 0.6))),
]
