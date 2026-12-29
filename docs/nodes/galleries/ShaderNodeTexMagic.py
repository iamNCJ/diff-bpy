"""Gallery cases for ShaderNodeTexMagic (value-preview).

The Magic texture is an analytic sin/cos cascade of the (scaled) coordinate with
a ``turbulence_depth``-deep distortion feedback. The Generated coordinate is fed
into ``Vector`` and the cases sweep ``Scale``, ``Distortion`` and
``turbulence_depth``. The ``Color`` output is routed through Emission for
value-preview.
"""

MODE = "preview"


def _case(scale, distortion, depth):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mg = nt.nodes.new("ShaderNodeTexMagic")
        mg.turbulence_depth = depth
        mg.inputs["Scale"].default_value = scale
        mg.inputs["Distortion"].default_value = distortion
        nt.links.new(tc.outputs["Generated"], mg.inputs["Vector"])
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(mg.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("scale=5 distort=1 depth=2", _case(5.0, 1.0, 2)),
    ("scale=8 distort=1 depth=2", _case(8.0, 1.0, 2)),
    ("scale=5 distort=2.5 depth=2", _case(5.0, 2.5, 2)),
    ("scale=5 distort=1 depth=5", _case(5.0, 1.0, 5)),
    ("scale=5 distort=0 depth=0", _case(5.0, 0.0, 0)),
]
