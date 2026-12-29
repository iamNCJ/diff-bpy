"""Gallery cases for ShaderNodeLayerWeight (value-preview).

Layer Weight emits two view-dependent scalars driven by ``Blend``: ``Fresnel``
(dielectric reflectance, IOR = 1/(1-Blend)) and ``Facing`` (1 - |dot(I,N)| after
a Blend-controlled gamma). On the flat plane the surface exactly faces the
orthographic camera, so both outputs are near-constant fields; the cases sweep
``Blend`` and preview each output through Emission.
"""

MODE = "preview"


def _case(output_name, blend):
    def build(nt):
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lw.inputs["Blend"].default_value = blend
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(lw.outputs[output_name], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("Fresnel blend=0.2", _case("Fresnel", 0.2)),
    ("Fresnel blend=0.5", _case("Fresnel", 0.5)),
    ("Fresnel blend=0.8", _case("Fresnel", 0.8)),
    ("Facing blend=0.3", _case("Facing", 0.3)),
    ("Facing blend=0.7", _case("Facing", 0.7)),
]
