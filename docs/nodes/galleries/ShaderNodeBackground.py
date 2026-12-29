"""Gallery cases for ShaderNodeBackground (shaded).

Transcribed from ``scripts/gen_w3_galleries.py`` (the ``SHADED`` list): the
Background node is the world/environment emitter, folded under canonical
lighting via its ``Background`` output socket wired straight into the Material
Output Surface (no Emission wrapper).
"""

MODE = "shaded"


def _case(color):
    def build(nt):
        n = nt.nodes.new("ShaderNodeBackground")
        n.inputs["Color"].default_value = (*color, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n.outputs["Background"], out.inputs["Surface"])
    return build


CASES = [
    ("warm", _case((0.9, 0.6, 0.3))),
    ("cool", _case((0.3, 0.5, 0.9))),
]
