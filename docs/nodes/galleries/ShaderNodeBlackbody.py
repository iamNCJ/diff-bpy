"""Gallery cases for ShaderNodeBlackbody (value-preview).

Blackbody maps a single scalar Temperature (K) to a Rec.709 RGB color. Fixed
temperatures span the visible response (warm red -> incandescent -> daylight ->
cool blue). One ramp case drives Temperature spatially from a TexCoord 'Generated'
gradient (mapped through a MapRange into 1000..12000 K) so the full blackbody
locus is visible across the plane. The output 'Color' is routed through Emission
-> Material Output for value-preview. Sample temperatures echo the node's regimes
in docs/param_coverage.md (default 6500 K plus low/high extremes).
"""

MODE = "preview"


def _fixed(temp):
    def build(nt):
        bb = nt.nodes.new("ShaderNodeBlackbody")
        bb.inputs["Temperature"].default_value = temp
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bb.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


def _ramp(lo, hi):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.0
        mr.inputs["From Max"].default_value = 1.0
        mr.inputs["To Min"].default_value = lo
        mr.inputs["To Max"].default_value = hi
        bb = nt.nodes.new("ShaderNodeBlackbody")
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], bb.inputs["Temperature"])
        nt.links.new(bb.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("warm 1500K", _fixed(1500.0)),
    ("incandescent 3200K", _fixed(3200.0)),
    ("daylight 6500K", _fixed(6500.0)),
    ("cool 10000K", _fixed(10000.0)),
    ("ramp 1000-12000K", _ramp(1000.0, 12000.0)),
]
