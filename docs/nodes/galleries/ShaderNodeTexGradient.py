"""Gallery cases for ShaderNodeTexGradient (procedural gradient, value-preview).

The Gradient texture maps an input coordinate to a scalar via the
``gradient_type`` enum. A TexCoord 'Generated' field feeds the Vector input so the
gradient spans the plane; the greyscale ``Color`` output is value-previewed via
Emission -> Material Output. Cases cover the distinct branches of the forward:
LINEAR, QUADRATIC, EASING (smoothstep), DIAGONAL, RADIAL (atan2 sweep), and
SPHERICAL (distance falloff).
"""

MODE = "preview"

GRADIENT_TYPES = ["LINEAR", "QUADRATIC", "EASING", "DIAGONAL", "RADIAL", "SPHERICAL"]


def _case(gradient_type):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        g = nt.nodes.new("ShaderNodeTexGradient")
        g.gradient_type = gradient_type
        nt.links.new(tc.outputs["Generated"], g.inputs["Vector"])
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(g.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [(gt.lower(), _case(gt)) for gt in GRADIENT_TYPES]
