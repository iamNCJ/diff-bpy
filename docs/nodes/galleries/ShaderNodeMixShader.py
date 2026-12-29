"""Gallery cases for ShaderNodeMixShader (full-shading).

Mix Shader blends two closures by ``Factor``. We mix a red Diffuse (input A) with
a grey metallic Principled (input B) and sweep ``Factor`` from 0 (pure A) through
0.5 to 1 (pure B), with the mixed Shader linked straight into Material Output's
Surface under the canonical lighting (shaded mode). The two Shader inputs share
the name "Shader", so they are wired by index (inputs[1] = A, inputs[2] = B).
"""

MODE = "shaded"


def _case(fac):
    def build(nt):
        a = nt.nodes.new("ShaderNodeBsdfDiffuse")
        a.inputs["Color"].default_value = (0.8, 0.1, 0.1, 1.0)
        b = nt.nodes.new("ShaderNodeBsdfPrincipled")
        b.inputs["Base Color"].default_value = (0.7, 0.7, 0.7, 1.0)
        b.inputs["Metallic"].default_value = 1.0
        b.inputs["Roughness"].default_value = 0.3
        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.inputs["Factor"].default_value = fac
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(a.outputs["BSDF"], mix.inputs[1])
        nt.links.new(b.outputs["BSDF"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return build


CASES = [
    ("fac=0.0 (red diffuse)", _case(0.0)),
    ("fac=0.5 (blend)", _case(0.5)),
    ("fac=1.0 (grey metallic)", _case(1.0)),
]
