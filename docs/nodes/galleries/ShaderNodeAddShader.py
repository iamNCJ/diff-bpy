"""Gallery cases for ShaderNodeAddShader (additive closure mix, full-shading).

The Add Shader node sums two closures (its two ``Shader`` input sockets, the
second exposed as ``Shader_001``). We feed it a pair of BSDFs and route the summed
``Shader`` output straight into Material Output / Surface (mode="shaded"). Cases
vary the two summed lobes so the additive energy is visible: two diffuse lobes of
different hue, a diffuse + glossy pair, and a diffuse + emission pair.
"""

MODE = "shaded"


def _two_diffuse(c_a, c_b):
    def build(nt):
        a = nt.nodes.new("ShaderNodeBsdfDiffuse")
        a.inputs["Color"].default_value = (*c_a, 1.0)
        b = nt.nodes.new("ShaderNodeBsdfDiffuse")
        b.inputs["Color"].default_value = (*c_b, 1.0)
        add = nt.nodes.new("ShaderNodeAddShader")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(a.outputs["BSDF"], add.inputs[0])
        nt.links.new(b.outputs["BSDF"], add.inputs[1])
        nt.links.new(add.outputs["Shader"], out.inputs["Surface"])
    return build


def _diffuse_plus_glossy(c_diff, c_gloss):
    def build(nt):
        a = nt.nodes.new("ShaderNodeBsdfDiffuse")
        a.inputs["Color"].default_value = (*c_diff, 1.0)
        b = nt.nodes.new("ShaderNodeBsdfAnisotropic")
        b.inputs["Color"].default_value = (*c_gloss, 1.0)
        b.inputs["Roughness"].default_value = 0.3
        add = nt.nodes.new("ShaderNodeAddShader")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(a.outputs["BSDF"], add.inputs[0])
        nt.links.new(b.outputs["BSDF"], add.inputs[1])
        nt.links.new(add.outputs["Shader"], out.inputs["Surface"])
    return build


def _diffuse_plus_emission(c_diff, c_emis, strength):
    def build(nt):
        a = nt.nodes.new("ShaderNodeBsdfDiffuse")
        a.inputs["Color"].default_value = (*c_diff, 1.0)
        e = nt.nodes.new("ShaderNodeEmission")
        e.inputs["Color"].default_value = (*c_emis, 1.0)
        e.inputs["Strength"].default_value = strength
        add = nt.nodes.new("ShaderNodeAddShader")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(a.outputs["BSDF"], add.inputs[0])
        nt.links.new(e.outputs["Emission"], add.inputs[1])
        nt.links.new(add.outputs["Shader"], out.inputs["Surface"])
    return build


CASES = [
    ("red+green diffuse", _two_diffuse((0.8, 0.1, 0.1), (0.1, 0.6, 0.2))),
    ("grey diffuse + blue glossy", _diffuse_plus_glossy((0.5, 0.5, 0.5), (0.1, 0.2, 0.8))),
    ("red diffuse + warm emission", _diffuse_plus_emission((0.6, 0.1, 0.1), (0.9, 0.6, 0.3), 1.0)),
]
