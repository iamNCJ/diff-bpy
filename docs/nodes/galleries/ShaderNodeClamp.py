"""Gallery cases for ShaderNodeClamp (value-preview).

Authored. The Clamp node maps a scalar ``Value`` to ``clamp(Value, Min, Max)``
(MINMAX) or to the sorted interval (RANGE). We drive ``Value`` with a TexCoord
``Generated`` gradient (its X channel, a 0->1 ramp across the plane) so the
saturated plateaus and the active slope are both visible, and vary the bounds /
``clamp_type`` across cases. The scalar output is broadcast to a grey color
through Emission for value-preview.
"""

MODE = "preview"


def _case(lo, hi, clamp_type="MINMAX"):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        c = nt.nodes.new("ShaderNodeClamp")
        c.clamp_type = clamp_type
        c.inputs["Min"].default_value = lo
        c.inputs["Max"].default_value = hi
        nt.links.new(sep.outputs["X"], c.inputs["Value"])
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(c.outputs["Result"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("minmax 0..1", _case(0.0, 1.0)),
    ("minmax 0.25..0.75", _case(0.25, 0.75)),
    ("minmax inverted 0.75..0.25", _case(0.75, 0.25)),
    ("range inverted 0.75..0.25", _case(0.75, 0.25, "RANGE")),
]
