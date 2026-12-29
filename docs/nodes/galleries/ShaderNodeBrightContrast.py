"""Gallery cases for ShaderNodeBrightContrast (value-preview).

Feed a TexCoord 'Generated' gradient into Color and sweep the scalar Bright /
Contrast controls (per-channel affine remap clamped at zero), then route the
result through Emission -> Material Output for value-preview.
"""

MODE = "preview"


def _case(bright, contrast):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n = nt.nodes.new("ShaderNodeBrightContrast")
        n.inputs["Bright"].default_value = bright
        n.inputs["Contrast"].default_value = contrast
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], n.inputs["Color"])
        nt.links.new(n.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("bright=0, contrast=0", _case(0.0, 0.0)),
    ("bright=0.3, contrast=0", _case(0.3, 0.0)),
    ("bright=0, contrast=0.6", _case(0.0, 0.6)),
    ("bright=-0.2, contrast=0.4", _case(-0.2, 0.4)),
    ("bright=0.2, contrast=-0.4", _case(0.2, -0.4)),
]
