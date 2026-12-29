"""Gallery cases for ShaderNodeGamma (value-preview).

Each case is (label, build_fn); build_fn(nt) wires a material on the node_tree.
Convention: feed a TexCoord 'Generated' gradient so the node varies spatially,
then route the node output through Emission -> Material Output for value-preview.
"""

MODE = "preview"


def _case(gamma):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        g = nt.nodes.new("ShaderNodeGamma")
        g.inputs["Gamma"].default_value = gamma
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], g.inputs["Color"])
        nt.links.new(g.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("gamma=0.45", _case(0.45)),
    ("gamma=1.0", _case(1.0)),
    ("gamma=2.2", _case(2.2)),
]
