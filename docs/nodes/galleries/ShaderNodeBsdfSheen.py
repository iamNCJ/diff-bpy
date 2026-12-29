"""Gallery cases for ShaderNodeBsdfSheen (shaded BSDF closure).

Transcribed from scripts/gen_w3_galleries.py (the SHADED list): the Sheen BSDF
output socket ("BSDF") is wired straight into Material Output / Surface and folded
through the canonical lighting model. The grazing-angle sheen lobe is not modeled
by the shared Lambert+GGX renderer, so the alignment diff is expected to be large.
"""

MODE = "shaded"


def _case(color):
    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfSheen")
        n.inputs["Color"].default_value = (*color, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])
    return build


CASES = [
    ("white", _case((0.85, 0.85, 0.85))),
    ("red", _case((0.8, 0.2, 0.2))),
]
