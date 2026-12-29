"""Gallery cases for ShaderNodeTexWave (value-preview).

The Wave texture turns a coordinate into banded / ringed grayscale patterns. A
TexCoord 'Generated' gradient feeds the 'Vector' input and the 'Color' output is
routed through Emission -> Material Output for value-preview. The cases exercise the
visually-salient enum axes from the schema: wave_type (BANDS vs RINGS), the band
profile (SIN / SAW / TRI), a diagonal bands direction, and a distorted case that
turns on the fBm noise perturbation (Distortion > 0). Scale and Distortion sample
values follow the node's regimes; Distortion=0 aligns tightly with EEVEE.
"""

MODE = "preview"


def _case(*, wave_type="BANDS", profile="SIN", bands_dir="X", rings_dir="X",
          scale=5.0, distortion=0.0):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        w = nt.nodes.new("ShaderNodeTexWave")
        w.wave_type = wave_type
        w.wave_profile = profile
        w.bands_direction = bands_dir
        w.rings_direction = rings_dir
        w.inputs["Scale"].default_value = scale
        w.inputs["Distortion"].default_value = distortion
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], w.inputs["Vector"])
        nt.links.new(w.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("bands sin X", _case(wave_type="BANDS", profile="SIN", bands_dir="X")),
    ("bands saw X", _case(wave_type="BANDS", profile="SAW", bands_dir="X")),
    ("bands tri diagonal", _case(wave_type="BANDS", profile="TRI", bands_dir="DIAGONAL")),
    ("rings sin spherical", _case(wave_type="RINGS", profile="SIN", rings_dir="SPHERICAL")),
    ("bands sin distorted", _case(wave_type="BANDS", profile="SIN", distortion=2.0)),
]
