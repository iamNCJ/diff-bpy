"""Gallery cases for ShaderNodeBevel (value-preview).

Bevel rounds the shading normal near geometric edges. On the canonical flat
plane there is no curvature within the search radius, so the forward returns the
input normal unchanged: an unconnected Normal collapses to the geometric (0,0,1)
normal (a flat preview), while a connected normal passes through. We preview the
``Normal`` output through Emission. The default case shows the geometric-normal
limit; the fed-normal cases route a TexCoord ``Normal`` gradient through to make
the pass-through spatially visible, with ``Radius`` swept to document that it has
no effect on a flat surface.
"""

MODE = "preview"


def _default_case(radius):
    def build(nt):
        b = nt.nodes.new("ShaderNodeBevel")
        b.inputs["Radius"].default_value = radius
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(b.outputs["Normal"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


def _fed_case(radius):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        b = nt.nodes.new("ShaderNodeBevel")
        b.inputs["Radius"].default_value = radius
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Normal"], b.inputs["Normal"])
        nt.links.new(b.outputs["Normal"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("geometric normal (radius=0.05)", _default_case(0.05)),
    ("fed normal (radius=0.05)", _fed_case(0.05)),
    ("fed normal (radius=0.2)", _fed_case(0.2)),
]
