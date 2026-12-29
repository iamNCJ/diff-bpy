"""Gallery cases for ShaderNodeParticleInfo (value-preview).

Authored. On the canonical preview plane there is no particle system, so every
output collapses to its Blender default: all zeros (Index/Random/Age/Lifetime/
Size scalars and Location/Velocity/Angular Velocity vectors). The render is
therefore uniformly black for every output -- this is the honest expected value,
not a bug. We preview a representative scalar and a representative vector output
so the (constant) value is recorded for each kind.
"""

MODE = "preview"


def _case(output):
    def build(nt):
        pi = nt.nodes.new("ShaderNodeParticleInfo")
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(pi.outputs[output], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("random", _case("Random")),
    ("age", _case("Age")),
    ("location", _case("Location")),
    ("velocity", _case("Velocity")),
]
