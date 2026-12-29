"""Gallery cases for ShaderNodeTexNoise (value-preview).

Authored. The Noise texture evaluates a fractal of Perlin noise over the texture
coordinate. We feed a TexCoord ``Generated`` gradient into ``Vector`` (3D noise)
and vary the visually-salient controls: ``Scale`` (feature size), ``Detail``
(octave count), ``Distortion`` (domain warp), and ``noise_type`` (FBM vs the
multiplicative HYBRID_MULTIFRACTAL variant). The ``Color`` output (three
decorrelated fractal channels) is routed through Emission for value-preview.
"""

MODE = "preview"


def _case(scale=5.0, detail=2.0, distortion=0.0, noise_type="FBM"):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n = nt.nodes.new("ShaderNodeTexNoise")
        n.noise_type = noise_type
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        n.inputs["Distortion"].default_value = distortion
        nt.links.new(tc.outputs["Generated"], n.inputs["Vector"])
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("default fbm", _case()),
    ("scale=12", _case(scale=12.0)),
    ("high detail", _case(detail=6.0)),
    ("distorted", _case(distortion=1.5)),
    ("hybrid multifractal", _case(noise_type="HYBRID_MULTIFRACTAL")),
]
