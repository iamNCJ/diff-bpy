"""Gallery cases for ShaderNodeBsdfDiffuse (shaded BSDF under canonical lighting).

Transcribed from ``scripts/gen_w3_galleries.py`` (the ``SHADED`` list): the BSDF
output socket is linked straight into Material Output's Surface (no Emission),
and the diffuse Color is swept across a few representative albedos.
"""

MODE = "shaded"


def _case(color):
    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfDiffuse")
        n.inputs["Color"].default_value = (*color, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])
    return build


CASES = [
    ("red", _case((0.8, 0.1, 0.1))),
    ("green", _case((0.1, 0.6, 0.2))),
    ("grey", _case((0.6, 0.6, 0.6))),
]
