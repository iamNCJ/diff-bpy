"""Gallery cases for ShaderNodeEmission (emission closure folded by the renderer).

The Emission output is a closure shader, so it is linked straight into Material
Output's Surface and rendered in shaded mode (the renderer folds the
EmissionClosure into linear radiance). Cases sweep the Color (fed a Generated
gradient so it varies across the plane) and the Strength multiplier across a few
representative regimes.
"""

MODE = "shaded"


def _case(strength, color=None):
    def build(nt):
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em.inputs["Strength"].default_value = strength
        if color is None:
            # Spatially-varying color: a Generated-coord gradient into Color.
            tc = nt.nodes.new("ShaderNodeTexCoord")
            nt.links.new(tc.outputs["Generated"], em.inputs["Color"])
        else:
            em.inputs["Color"].default_value = (*color, 1.0)
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("gradient strength=1", _case(1.0)),
    ("gradient strength=2", _case(2.0)),
    ("warm strength=1", _case(1.0, (0.9, 0.6, 0.3))),
    ("cool strength=3", _case(3.0, (0.3, 0.5, 0.9))),
]
