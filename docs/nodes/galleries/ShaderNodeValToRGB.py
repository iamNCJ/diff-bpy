"""Gallery cases for ShaderNodeValToRGB / Color Ramp (value-preview).

Transcribed from ``docs/nodes/_gallery_blend_and_ramp.py``. Exercises every
``interpolation`` branch (LINEAR / EASE / B_SPLINE / CARDINAL / CONSTANT) of a
three-stop ramp driven by the Generated X gradient, routed through Emission for
value-preview.
"""

MODE = "preview"

RAMP_INTERPS = ["LINEAR", "EASE", "B_SPLINE", "CARDINAL", "CONSTANT"]


def _case(interp):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        cr = nt.nodes.new("ShaderNodeValToRGB")
        cr.color_ramp.interpolation = interp
        cr.color_ramp.elements[0].position = 0.0
        cr.color_ramp.elements[0].color = (0.05, 0.05, 0.5, 1.0)
        cr.color_ramp.elements[1].position = 1.0
        cr.color_ramp.elements[1].color = (1.0, 0.85, 0.1, 1.0)
        mid = cr.color_ramp.elements.new(0.5)
        mid.color = (0.9, 0.05, 0.2, 1.0)
        nt.links.new(sep.outputs["X"], cr.inputs["Fac"])
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(cr.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [(i.lower(), _case(i)) for i in RAMP_INTERPS]
