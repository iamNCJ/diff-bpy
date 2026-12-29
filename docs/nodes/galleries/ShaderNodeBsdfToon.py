"""Gallery cases for ShaderNodeBsdfToon (full-shading closure).

Transcribed from ``scripts/gen_w3_galleries.py`` (the ``SHADED`` list). The Toon
BSDF folds through the shared Lambert-like closure (metallic=0, roughness=1), so
the cases vary ``Color`` and link the ``BSDF`` output straight into the Material
Output Surface (no Emission wrapper) under the canonical lighting.
"""

MODE = "shaded"


def _case(color):
    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfToon")
        n.inputs["Color"].default_value = (*color, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])
    return build


CASES = [
    ("red", _case((0.8, 0.1, 0.1))),
    ("green", _case((0.1, 0.6, 0.2))),
]
