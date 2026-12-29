"""Gallery cases for ShaderNodeBsdfMetallic (shaded).

Transcribed from ``scripts/gen_w3_galleries.py`` (the ``SHADED`` list): a pure
conductor BSDF folded under canonical lighting. ``Base Color`` drives the
normal-incidence reflectance; the ``BSDF`` output socket wires straight into the
Material Output Surface (no Emission wrapper).
"""

MODE = "shaded"


def _case(color):
    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfMetallic")
        n.inputs["Base Color"].default_value = (*color, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])
    return build


def _aniso_case(aniso, rot=0.0, rough=0.4, tangent=None):
    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfMetallic")
        n.inputs["Base Color"].default_value = (0.9, 0.7, 0.3, 1.0)
        n.inputs["Roughness"].default_value = rough
        n.inputs["Anisotropy"].default_value = aniso
        n.inputs["Rotation"].default_value = rot
        if tangent is not None:
            t = nt.nodes.new("ShaderNodeTangent")
            t.direction_type = tangent
            t.axis = "Z"
            nt.links.new(t.outputs["Tangent"], n.inputs["Tangent"])
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])
    return build


CASES = [
    ("gold", _case((0.9, 0.7, 0.3))),
    ("silver", _case((0.9, 0.9, 0.9))),
    # Cycles ground truth for the Anisotropy / Rotation inputs (Disney aspect
    # mapping; EEVEE ignores them -- verified bit-identical). The UV-tangent
    # case shows the streak; the default radial tangent is rotationally
    # symmetric (blob/ring) under the centred light.
    ("gold aniso 0.9", _aniso_case(0.9), "CYCLES"),
    ("gold aniso 0.9 rot 0.25", _aniso_case(0.9, rot=0.25), "CYCLES"),
    ("gold aniso 1.0 uv streak", _aniso_case(1.0, rough=0.3, tangent="UV_MAP"), "CYCLES"),
]
