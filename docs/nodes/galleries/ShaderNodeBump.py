"""Gallery cases for ShaderNodeBump (perturbed shading normal, value-preview).

The Bump forward only perturbs the normal when ``Height`` is a *spatial field*
(it takes screen-space derivatives of the height). We therefore drive ``Height``
from a TexGradient fed by TexCoord 'Generated', giving a linear height ramp across
the plane; the perturbed ``Normal`` output is value-previewed via Emission ->
Material Output. Cases vary the visually-salient ``Strength`` and ``Distance``
inputs and the ``invert`` prop (which flips the tilt direction).
"""

MODE = "preview"


def _height_chain(nt):
    """Wire TexCoord 'Generated' -> TexGradient (linear) and return its Fac output."""
    tc = nt.nodes.new("ShaderNodeTexCoord")
    grad = nt.nodes.new("ShaderNodeTexGradient")
    grad.gradient_type = "LINEAR"
    nt.links.new(tc.outputs["Generated"], grad.inputs["Vector"])
    return grad


def _case(strength=1.0, distance=0.5, invert=False, gradient="LINEAR"):
    def build(nt):
        grad = _height_chain(nt)
        grad.gradient_type = gradient
        bump = nt.nodes.new("ShaderNodeBump")
        bump.invert = invert
        bump.inputs["Strength"].default_value = strength
        bump.inputs["Distance"].default_value = distance
        nt.links.new(grad.outputs["Fac"], bump.inputs["Height"])
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bump.outputs["Normal"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("strength=1 dist=0.5", _case(strength=1.0, distance=0.5)),
    ("strength=0.5 dist=1.0", _case(strength=0.5, distance=1.0)),
    ("strength=1 dist=0.5 invert", _case(strength=1.0, distance=0.5, invert=True)),
    ("spherical height", _case(strength=1.0, distance=1.0, gradient="SPHERICAL")),
]
