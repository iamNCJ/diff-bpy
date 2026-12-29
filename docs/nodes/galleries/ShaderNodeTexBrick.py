"""Gallery cases for ShaderNodeTexBrick (value-preview).

Authored. The Brick texture lays an analytic brick lattice in the XY-plane of the
texture coordinate. We feed a TexCoord ``Generated`` gradient into ``Vector`` so
the lattice tiles across the plane, then vary the visually-salient controls:
``Scale`` (lattice density), ``Mortar Size`` (gap width), and the row
``offset``/``squash`` props (running-bond vs stacked layout). The ``Color`` output
is routed through Emission for value-preview.
"""

MODE = "preview"


def _case(scale=5.0, mortar_size=0.02, offset=0.5, squash=1.0, squash_frequency=2):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        b = nt.nodes.new("ShaderNodeTexBrick")
        b.inputs["Scale"].default_value = scale
        b.inputs["Mortar Size"].default_value = mortar_size
        b.offset = offset
        b.squash = squash
        b.squash_frequency = squash_frequency
        b.inputs["Color1"].default_value = (0.8, 0.25, 0.15, 1.0)
        b.inputs["Color2"].default_value = (0.25, 0.35, 0.7, 1.0)
        b.inputs["Mortar"].default_value = (0.05, 0.05, 0.05, 1.0)
        nt.links.new(tc.outputs["Generated"], b.inputs["Vector"])
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(b.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("default", _case()),
    ("scale=10", _case(scale=10.0)),
    ("thick mortar", _case(mortar_size=0.08)),
    ("stacked bond", _case(offset=0.0)),
    ("squashed rows", _case(squash=0.5, squash_frequency=2)),
]
