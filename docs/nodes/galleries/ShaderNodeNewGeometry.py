"""Gallery cases for ShaderNodeNewGeometry (value-preview).

Transcribed from docs/nodes/_gallery_ShaderNodeNewGeometry.py: each case previews
one Geometry output socket as an emission color. Position / Normal / Incoming align
to render precision; Parametric is the honest divergence (EEVEE reports per-triangle
barycentric coords, approximated here by the continuous ctx.uv), so its diff is
visibly non-zero. The node has no inputs (it reads the shading context only).
"""

MODE = "preview"


def _case(output_name):
    def build(nt):
        ng = nt.nodes.new("ShaderNodeNewGeometry")
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em.inputs["Strength"].default_value = 1.0
        nt.links.new(ng.outputs[output_name], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("Position", _case("Position")),
    ("Normal", _case("Normal")),
    ("Incoming", _case("Incoming")),
    ("Parametric (approx ctx.uv)", _case("Parametric")),
]
