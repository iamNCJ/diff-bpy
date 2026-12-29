"""Gallery cases for ShaderNodeObjectInfo (value-preview).

Transcribed from ``docs/nodes/_gallery_ShaderNodeObjectInfo.py``. Object Info has
only constant outputs on the canonical plane, so each case routes one output
through ``Emission.Color`` and previews the resulting flat color: ``Location``
(black origin), ``Color`` (white), ``Alpha`` (white), and ``Random`` (the
per-object-name hash ~0.22006 for "diffbpy_plane").
"""

MODE = "preview"


def _case(output_name):
    def build(nt):
        oi = nt.nodes.new("ShaderNodeObjectInfo")
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em.inputs["Strength"].default_value = 1.0
        nt.links.new(oi.outputs[output_name], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("Location -> (0,0,0)", _case("Location")),
    ("Color -> (1,1,1)", _case("Color")),
    ("Alpha -> 1", _case("Alpha")),
    ("Random -> 0.22 (object hash)", _case("Random")),
]
