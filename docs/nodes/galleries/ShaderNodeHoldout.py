"""Gallery cases for ShaderNodeHoldout (shaded closure).

Transcribed from scripts/gen_w3_galleries.py (the SHADED list): the Holdout shader
output socket ("Holdout") is wired straight into Material Output / Surface. The
Holdout masks the object out (pure-black emission closure), so the rendered result
is black regardless of inputs -- a single representative case.
"""

MODE = "shaded"


def _case():
    def build(nt):
        n = nt.nodes.new("ShaderNodeHoldout")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["Holdout"], out.inputs["Surface"])
    return build


CASES = [
    ("holdout", _case()),
]
