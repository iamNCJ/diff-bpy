"""Gallery cases for ShaderNodeBsdfPrincipled (full-shading).

Transcribed from the ``SHADED`` list in ``scripts/gen_w3_galleries.py``: a
constant Base Color is folded under the canonical point-light + ambient lighting,
with the BSDF output linked straight into Material Output's Surface (no Emission
wrapper, per ``bsdf_build``).
"""

MODE = "shaded"


def _case(color):
    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfPrincipled")
        n.inputs["Base Color"].default_value = (*color, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])
    return build


def _aniso_case(aniso, rot=0.0, metallic=1.0, rough=0.4, tangent=None):
    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfPrincipled")
        n.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)
        n.inputs["Metallic"].default_value = metallic
        n.inputs["Roughness"].default_value = rough
        n.inputs["Anisotropic"].default_value = aniso
        n.inputs["Anisotropic Rotation"].default_value = rot
        if tangent is not None:
            t = nt.nodes.new("ShaderNodeTangent")
            t.direction_type = tangent
            t.axis = "Z"
            nt.links.new(t.outputs["Tangent"], n.inputs["Tangent"])
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])
    return build


def _combed_case(aniso=1.0, rough=0.3, turns=1.0):
    """Spatially-varying brush direction T(u) = (cos(pi*u), sin(pi*u), 0) built
    from TexCoord/Math/CombineXYZ nodes -- bends the highlight into an arc."""
    import math as _math

    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfPrincipled")
        n.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)
        n.inputs["Metallic"].default_value = 1.0
        n.inputs["Roughness"].default_value = rough
        n.inputs["Anisotropic"].default_value = aniso
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = _math.pi * turns
        s = nt.nodes.new("ShaderNodeMath")
        s.operation = "SINE"
        c = nt.nodes.new("ShaderNodeMath")
        c.operation = "COSINE"
        comb = nt.nodes.new("ShaderNodeCombineXYZ")
        comb.inputs["Z"].default_value = 0.0
        nt.links.new(tc.outputs["UV"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], mul.inputs[0])
        nt.links.new(mul.outputs["Value"], s.inputs[0])
        nt.links.new(mul.outputs["Value"], c.inputs[0])
        nt.links.new(c.outputs["Value"], comb.inputs["X"])
        nt.links.new(s.outputs["Value"], comb.inputs["Y"])
        nt.links.new(comb.outputs["Vector"], n.inputs["Tangent"])
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])
    return build


CASES = [
    ("red", _case((0.8, 0.1, 0.1))),
    ("green", _case((0.1, 0.6, 0.2))),
    ("grey", _case((0.6, 0.6, 0.6))),
    # Cycles ground truth for Anisotropic / Anisotropic Rotation (Disney aspect
    # mapping; EEVEE ignores them -- verified bit-identical). The default
    # (radial) tangent under the centred light gives rotationally-symmetric
    # blobs/rings; the UV-tangent cases show the unmistakable streak.
    ("metal aniso 0.9", _aniso_case(0.9), "CYCLES"),
    ("metal aniso 0.9 rot 0.25", _aniso_case(0.9, rot=0.25), "CYCLES"),
    ("metal aniso 1.0 uv streak", _aniso_case(1.0, rough=0.3, tangent="UV_MAP"), "CYCLES"),
    ("metal aniso 1.0 uv streak rot 0.25",
     _aniso_case(1.0, rot=0.25, rough=0.3, tangent="UV_MAP"), "CYCLES"),
    # The viewport-screenshot config: metallic, rough 0.3, aniso 1.0, rot 0.5
    # (a half-turn: T -> -T, identical to rot 0 -- the lobe is quadratic in T).
    ("metal aniso 1.0 rot 0.5", _aniso_case(1.0, rot=0.5, rough=0.3), "CYCLES"),
    # Procedural per-pixel tangent (UV-driven sin/cos comb) -> curved arc.
    ("metal aniso 1.0 combed tangent", _combed_case(), "CYCLES"),
]
