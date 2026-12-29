"""Gallery cases for ShaderNodeTexGabor (value-preview).

Procedural Gabor noise (Hann-windowed Gaussian phasor sum). Feed a TexCoord
'Generated' gradient into Vector and sweep Scale / Anisotropy / Frequency plus the
``gabor_type`` (2D / 3D) prop. The ``Value`` output is previewed through
Emission -> Material Output. Render-time divergence from EEVEE is expected (32-bit
float-bit hashing), so diffs are recorded, not minimized.
"""

MODE = "preview"


def _case(gabor_type="2D", scale=5.0, anisotropy=1.0, frequency=2.0, output="Value"):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n = nt.nodes.new("ShaderNodeTexGabor")
        n.gabor_type = gabor_type
        n.inputs["Scale"].default_value = scale
        n.inputs["Anisotropy"].default_value = anisotropy
        n.inputs["Frequency"].default_value = frequency
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], n.inputs["Vector"])
        nt.links.new(n.outputs[output], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("2D default", _case("2D")),
    ("2D scale=10", _case("2D", scale=10.0)),
    ("2D anisotropy=0", _case("2D", anisotropy=0.0)),
    ("2D intensity", _case("2D", output="Intensity")),
    ("3D default", _case("3D")),
]
