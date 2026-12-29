"""Gallery cases for ShaderNodeSeparateColor (value-preview).

Authored. Separate Color splits a color into three scalar channels whose meaning
follows ``mode`` (RGB / HSV / HSL); the output sockets keep the stable ids
``Red``/``Green``/``Blue``. We feed a TexCoord ``Generated`` gradient (a smooth
RGB ramp over the plane) into ``Color`` and preview one extracted channel per
case, varying ``mode`` so each color-space branch is exercised. The scalar
channel is broadcast to grey through Emission for value-preview.
"""

MODE = "preview"


def _case(mode, channel):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sc = nt.nodes.new("ShaderNodeSeparateColor")
        sc.mode = mode
        nt.links.new(tc.outputs["Generated"], sc.inputs["Color"])
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(sc.outputs[channel], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("rgb -> red", _case("RGB", "Red")),
    ("rgb -> blue", _case("RGB", "Blue")),
    ("hsv -> hue", _case("HSV", "Red")),
    ("hsv -> value", _case("HSV", "Blue")),
    ("hsl -> lightness", _case("HSL", "Blue")),
]
