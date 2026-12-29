"""Gallery cases for ShaderNodeMapRange (value-preview).

MapRange remaps a value from [From Min, From Max] to [To Min, To Max] with a
selectable interpolation curve. The X channel of a TexCoord 'Generated' gradient
(split via SeparateXYZ) is fed into the scalar 'Value' input and the 'Result'
output is broadcast to a color through Emission for value-preview. The cases sweep
the interpolation_type enum (LINEAR / STEPPED / SMOOTHSTEP / SMOOTHERSTEP, the
schema's enum_items) so each shows a different remap profile, plus one inverted
To-range case. From-range is 0..1 (matching the Generated gradient), To-range 0..1.
"""

MODE = "preview"


def _case(interp, to_min=0.0, to_max=1.0, steps=4.0):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.interpolation_type = interp
        mr.inputs["From Min"].default_value = 0.0
        mr.inputs["From Max"].default_value = 1.0
        mr.inputs["To Min"].default_value = to_min
        mr.inputs["To Max"].default_value = to_max
        # The FLOAT "Steps" socket is only present/enabled for STEPPED interp;
        # setting it in any other mode raises a key error (and is a no-op there).
        if interp == "STEPPED":
            mr.inputs["Steps"].default_value = steps
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("linear", _case("LINEAR")),
    ("stepped (4)", _case("STEPPED", steps=4.0)),
    ("smoothstep", _case("SMOOTHSTEP")),
    ("smootherstep", _case("SMOOTHERSTEP")),
    ("inverted 1->0", _case("LINEAR", to_min=1.0, to_max=0.0)),
]
