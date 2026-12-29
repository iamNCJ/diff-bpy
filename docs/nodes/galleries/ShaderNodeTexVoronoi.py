"""Gallery cases for ShaderNodeTexVoronoi (value-preview).

The Voronoi texture's most visually-salient knobs are the ``feature`` and
``distance`` enum props. We feed the TexCoord ``Generated`` coordinate into
``Vector`` (2D dimensions so the cells read cleanly on the plane) and preview the
``Distance`` output through Emission, sweeping feature (F1 / F2 / SMOOTH_F1 /
DISTANCE_TO_EDGE) and the Manhattan metric. A render-time divergence from EEVEE
is expected for any noise texture (32-bit float bit-hash); diffs are recorded.
"""

MODE = "preview"


def _case(feature="F1", distance="EUCLIDEAN", dimensions="2D", scale=8.0):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        v = nt.nodes.new("ShaderNodeTexVoronoi")
        v.feature = feature
        v.distance = distance
        v.voronoi_dimensions = dimensions
        v.inputs["Scale"].default_value = scale
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], v.inputs["Vector"])
        nt.links.new(v.outputs["Distance"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("F1 euclidean", _case(feature="F1")),
    ("F2 euclidean", _case(feature="F2")),
    ("smooth_f1", _case(feature="SMOOTH_F1")),
    ("distance_to_edge", _case(feature="DISTANCE_TO_EDGE")),
    ("F1 manhattan", _case(feature="F1", distance="MANHATTAN")),
]
