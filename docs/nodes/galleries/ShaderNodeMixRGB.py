"""Gallery cases for ShaderNodeMixRGB (value-preview).

Transcribed from ``docs/nodes/_gallery_blend_and_ramp.py``: exercise the
``blend_type`` branches (not just the default) so the gallery reflects full
parameter coverage. Color1 is a TexCoord ``Generated`` gradient, Color2 a
constant; the result is routed through Emission for value-preview.
"""

MODE = "preview"

MIX_MODES = ["MIX", "MULTIPLY", "SCREEN", "OVERLAY", "SOFT_LIGHT", "DIFFERENCE",
             "BURN", "DODGE", "EXCLUSION", "HUE", "SATURATION", "COLOR", "VALUE"]


def _case(mode):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        m = nt.nodes.new("ShaderNodeMixRGB")
        m.blend_type = mode
        m.inputs["Fac"].default_value = 0.7
        nt.links.new(tc.outputs["Generated"], m.inputs["Color1"])
        m.inputs["Color2"].default_value = (0.85, 0.25, 0.55, 1.0)
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(m.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [(m.lower(), _case(m)) for m in MIX_MODES]
