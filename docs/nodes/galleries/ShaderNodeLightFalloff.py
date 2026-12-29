"""Gallery cases for ShaderNodeLightFalloff (value-preview).

Authored. In a plain surface shader there is no light-distance term, so Blender's
GPU node collapses all three outputs (Quadratic / Linear / Constant) to the input
``Strength``; ``Smooth`` has no effect. The output is therefore spatially uniform,
so we vary ``Strength`` (small values keep the value-preview in range) across
cases and route the ``Quadratic`` output through Emission. One case also sets
``Smooth`` to document that it is faithfully ignored in the surface context.
"""

MODE = "preview"


def _case(strength, smooth=0.0):
    def build(nt):
        lf = nt.nodes.new("ShaderNodeLightFalloff")
        lf.inputs["Strength"].default_value = strength
        lf.inputs["Smooth"].default_value = smooth
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(lf.outputs["Quadratic"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("strength=0.2", _case(0.2)),
    ("strength=0.5", _case(0.5)),
    ("strength=0.8", _case(0.8)),
    ("strength=0.5 smooth=1.0", _case(0.5, 1.0)),
]
