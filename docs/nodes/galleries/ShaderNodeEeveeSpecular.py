"""Gallery cases for ShaderNodeEeveeSpecular (legacy specular surface, full-shading).

Transcribed from scripts/gen_w3_galleries.py (the ``SHADED`` red/grey Base Color
cases). The BSDF output socket is wired straight into Material Output / Surface
and folded under the canonical lighting (mode="shaded").
"""

MODE = "shaded"


def _case(color):
    def build(nt):
        n = nt.nodes.new("ShaderNodeEeveeSpecular")
        n.inputs["Base Color"].default_value = (*color, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])
    return build


CASES = [
    ("red", _case((0.8, 0.1, 0.1))),
    ("grey", _case((0.6, 0.6, 0.6))),
]
