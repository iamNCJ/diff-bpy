"""Gallery cases for ShaderNodeAmbientOcclusion (value-preview).

On the unoccluded canonical plane the AO factor is the EEVEE flat-plane constant
``0.9970703125``, so ``Color`` is scaled by that factor and ``AO`` is nearly
white. Cases preview both
outputs: the ``Color`` output is fed a Generated-coord gradient (which it passes
through), and the ``AO`` output is shown as a flat field. Each output is routed
through Emission for value-preview.
"""

MODE = "preview"


def _color_case():
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], ao.inputs["Color"])
        nt.links.new(ao.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


def _color_tinted_case(color):
    def build(nt):
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.inputs["Color"].default_value = (*color, 1.0)
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(ao.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


def _ao_case():
    def build(nt):
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(ao.outputs["AO"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("Color (gradient passthrough)", _color_case()),
    ("Color (red tint)", _color_tinted_case((0.8, 0.1, 0.1))),
    ("AO factor (flat plane)", _ao_case()),
]
