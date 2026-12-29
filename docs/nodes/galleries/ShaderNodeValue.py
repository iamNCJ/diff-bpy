"""Gallery cases for ShaderNodeValue (value-preview).

Authored. The Value node emits a single constant scalar, stored in its *output*
socket default (the tracer extracts it as ``__value__``). The result is spatially
uniform, so we vary the constant across cases and broadcast it to grey through
Emission for value-preview.
"""

MODE = "preview"


def _case(value):
    def build(nt):
        v = nt.nodes.new("ShaderNodeValue")
        v.outputs["Value"].default_value = value
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(v.outputs["Value"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("value=0.0", _case(0.0)),
    ("value=0.25", _case(0.25)),
    ("value=0.5", _case(0.5)),
    ("value=0.8", _case(0.8)),
]
