"""Gallery cases for ShaderNodeBsdfAnisotropic (glossy BSDF, full-shading).

Transcribed from the scattered generators:
* scripts/gen_w3_galleries.py (the ``SHADED`` red/blue base-colour cases).
* docs/nodes/_gallery_distribution_and_normalmap.py (the ``distribution`` enum
  branch: single-scatter GGX vs the multiscatter MULTI_GGX default, which loses
  energy at high roughness instead of being silently multiscattered).

The two EEVEE ``aniso ...`` cases exercise Anisotropy / Rotation and a connected
spatially-varying RADIAL tangent: EEVEE ignores all three (verified
bit-identical, tests/nodes/test_bsdf_anisotropic.py::test_eevee_ignores_anisotropy),
so the triptychs match the isotropic forward — that *is* the aligned behaviour.

The ``[Cycles]``-tagged cases compare against the **Cycles** oracle instead —
the ground truth for anisotropic specular: the default radial tangent turns the
highlight into the classic brushed-disk ring, a UV tangent into a streak, and
Rotation spins the streak (forward: ``render_full_shading(engine="CYCLES")``,
the exact anisotropic-GGX lobe in ``render/cycles_ggx.py``).

The BSDF output socket is wired straight into Material Output / Surface and folded
under the canonical lighting (mode="shaded").
"""

MODE = "shaded"

import math as _math


def _combed_tangent(nt, bsdf, turns=1.0):
    """Wire a procedural per-pixel tangent T(u) = (cos(pi*turns*u), sin(..), 0)
    into ``bsdf`` -- a spatially-varying brush direction that bends the
    anisotropic highlight into a curved arc (cf. the classic brushed look)."""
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
    nt.links.new(comb.outputs["Vector"], bsdf.inputs["Tangent"])


def _color_case(color):
    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfAnisotropic")
        n.inputs["Color"].default_value = (*color, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])
    return build


def _dist_case(dist, rough=0.8):
    def build(nt):
        g = nt.nodes.new("ShaderNodeBsdfAnisotropic")
        g.distribution = dist
        g.inputs["Roughness"].default_value = rough
        g.inputs["Color"].default_value = (0.8, 0.6, 0.4, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(g.outputs["BSDF"], out.inputs["Surface"])
    return build


def _aniso_case(aniso, rot=0.0, tangent=None, rough=0.4, dist=None):
    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfAnisotropic")
        if dist is not None:
            n.distribution = dist
        n.inputs["Color"].default_value = (0.6, 0.7, 0.9, 1.0)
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


def _combed_case(aniso, rough=0.3):
    def build(nt):
        n = nt.nodes.new("ShaderNodeBsdfAnisotropic")
        n.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1.0)
        n.inputs["Roughness"].default_value = rough
        n.inputs["Anisotropy"].default_value = aniso
        _combed_tangent(nt, n)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["BSDF"], out.inputs["Surface"])
    return build


CASES = [
    ("red", _color_case((0.8, 0.1, 0.1))),
    ("blue", _color_case((0.1, 0.2, 0.8))),
    ("ggx_single_scatter", _dist_case("GGX")),
    ("multi_ggx_default", _dist_case("MULTI_GGX")),
    ("aniso 0.9 rot 0.25 (EEVEE ignores)", _aniso_case(0.9, rot=0.25)),
    ("aniso 0.9 radial tangent (EEVEE ignores)", _aniso_case(0.9, tangent="RADIAL")),
    # Cycles: the only renderer that shades anisotropy -- brushed disk (default
    # radial tangent), UV-tangent streak, rotated streak, negative anisotropy.
    ("aniso 0.9 brushed disk", _aniso_case(0.9), "CYCLES"),
    ("aniso 0.9 uv tangent", _aniso_case(0.9, tangent="UV_MAP"), "CYCLES"),
    ("aniso 0.9 uv rot 0.125", _aniso_case(0.9, rot=0.125, tangent="UV_MAP"), "CYCLES"),
    ("aniso -0.9 multi ggx", _aniso_case(-0.9), "CYCLES"),
    ("aniso 0.9 combed tangent arc", _combed_case(0.9), "CYCLES"),
]
