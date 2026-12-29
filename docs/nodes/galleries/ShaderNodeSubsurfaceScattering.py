"""Gallery cases for ShaderNodeSubsurfaceScattering (BSSRDF, full-shading).

Transcribed from scripts/gen_w3_galleries.py (the ``SHADED`` skin/red Color
cases). The forward folds the BSSRDF to a diffuse dielectric; note the output
socket id is ``BSSRDF`` (not ``BSDF``). Wired straight into Material Output /
Surface and folded under the canonical lighting (mode="shaded").
"""

MODE = "shaded"


def _case(color):
    def build(nt):
        n = nt.nodes.new("ShaderNodeSubsurfaceScattering")
        n.inputs["Color"].default_value = (*color, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSSRDF"], out.inputs["Surface"])
    return build


CASES = [
    ("skin", _case((0.9, 0.6, 0.5))),
    ("red", _case((0.8, 0.1, 0.1))),
]
