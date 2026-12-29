"""Gallery cases for ShaderNodeUVMap (named UV layer, value-preview).

The UV Map node has no input sockets; it reports the geometry's UV layer as a
vector (u, v, 0). On the canonical single-UV-layer plane its ``from_instancer`` /
``uv_map`` props are inert, so there is one honest case: the bare UV gradient,
value-previewed via Emission -> Material Output (the red/green ramp is u along +X,
v along +Y).
"""

MODE = "preview"


def _case():
    def build(nt):
        n = nt.nodes.new("ShaderNodeUVMap")
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["UV"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("uv", _case()),
]
