"""Gallery cases for ShaderNodeMath (scalar op, value-preview).

The Math node applies one scalar ``operation`` to its inputs (Value, Value_001,
Value_002). We drive the first input from a TexGradient 'LINEAR' Fac (a 0..1 ramp
across the plane) so the chosen op is visible as a 1-D transfer curve; the scalar
``Value`` output is value-previewed as greyscale via Emission -> Material Output.
Cases span representative op families: unary (SINE), binary (MULTIPLY), a
piecewise step (GREATER_THAN), a periodic fold (PINGPONG), and POWER, with the
second/third operands set to constants that make the curve legible.
"""

MODE = "preview"


def _ramp(nt):
    """TexCoord 'Generated' -> TexGradient LINEAR; return its Fac output socket."""
    tc = nt.nodes.new("ShaderNodeTexCoord")
    grad = nt.nodes.new("ShaderNodeTexGradient")
    grad.gradient_type = "LINEAR"
    nt.links.new(tc.outputs["Generated"], grad.inputs["Vector"])
    return grad.outputs["Fac"]


def _case(operation, b=0.5, c=0.5, use_clamp=False):
    def build(nt):
        ramp = _ramp(nt)
        m = nt.nodes.new("ShaderNodeMath")
        m.operation = operation
        m.use_clamp = use_clamp
        m.inputs[1].default_value = b
        m.inputs[2].default_value = c
        nt.links.new(ramp, m.inputs[0])
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(m.outputs["Value"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("multiply x0.5", _case("MULTIPLY", b=0.5)),
    ("power ^2", _case("POWER", b=2.0)),
    ("sine", _case("SINE")),
    ("greater_than 0.5", _case("GREATER_THAN", b=0.5)),
    ("pingpong scale 0.25", _case("PINGPONG", b=0.25)),
]
