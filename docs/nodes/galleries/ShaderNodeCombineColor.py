"""Gallery cases for ShaderNodeCombineColor (value-preview).

Combine Color assembles three scalar channels into a color under the ``mode``
prop (RGB / HSV / HSL). We drive the first channel (Red, or Hue under HSV/HSL)
with the TexCoord ``Generated`` X gradient and hold the other two constant, so
the case shows a spatial sweep interpreted in the selected color model. The
``Color`` output is previewed through Emission.
"""

MODE = "preview"


def _case(mode, g_const=0.8, b_const=0.5):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        cc = nt.nodes.new("ShaderNodeCombineColor")
        cc.mode = mode
        cc.inputs["Green"].default_value = g_const
        cc.inputs["Blue"].default_value = b_const
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], cc.inputs["Red"])
        nt.links.new(cc.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("RGB (R gradient)", _case("RGB")),
    ("HSV (H gradient)", _case("HSV")),
    ("HSL (H gradient)", _case("HSL")),
]
