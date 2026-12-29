"""Gallery cases for ShaderNodeRadialTiling (value-preview).

Radial Tiling maps a 2D coordinate to rounded-regular-polygon tiling fields. The
Generated coordinate is fed into ``Vector`` and the cases sweep ``Sides``,
``Roundness`` and the ``normalize`` prop. The most visually-salient output is
``Segment Coordinates`` (a vector field of (r_gon_parameter, l_angle_bisector,
0)); it is routed through Emission for value-preview.
"""

MODE = "preview"


def _segcoord_case(sides, roundness, normalize):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        rt = nt.nodes.new("ShaderNodeRadialTiling")
        rt.normalize = normalize
        rt.inputs["Sides"].default_value = sides
        rt.inputs["Roundness"].default_value = roundness
        nt.links.new(tc.outputs["Generated"], rt.inputs["Vector"])
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(rt.outputs["Segment Coordinates"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


def _segid_case(sides):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        rt = nt.nodes.new("ShaderNodeRadialTiling")
        rt.inputs["Sides"].default_value = sides
        nt.links.new(tc.outputs["Generated"], rt.inputs["Vector"])
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(rt.outputs["Segment ID"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("SegCoord sides=3 round=0", _segcoord_case(3.0, 0.0, False)),
    ("SegCoord sides=6 round=0", _segcoord_case(6.0, 0.0, False)),
    ("SegCoord sides=6 round=0.5 norm", _segcoord_case(6.0, 0.5, True)),
    ("SegCoord sides=5 round=1.0", _segcoord_case(5.0, 1.0, False)),
    ("SegID sides=6", _segid_case(6.0)),
]
