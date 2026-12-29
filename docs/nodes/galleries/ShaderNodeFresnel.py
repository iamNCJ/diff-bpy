"""Gallery cases for ShaderNodeFresnel (value-preview).

Transcribed from ``docs/nodes/_gallery_ShaderNodeFresnel.py``. On the canonical
flat plane the normal and view are both +Z, so ``Fac`` collapses to the analytic
normal-incidence reflectance ``((IOR-1)/(IOR+1))^2``. Each case sweeps IOR and
routes ``Fac`` through ``Emission.Color`` to preview the resulting flat gray.
"""

MODE = "preview"


def _case(ior):
    def build(nt):
        fr = nt.nodes.new("ShaderNodeFresnel")
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        fr.inputs["IOR"].default_value = ior
        em.inputs["Strength"].default_value = 1.0
        nt.links.new(fr.outputs["Fac"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("IOR=1.1 -> Fac~0.0023", _case(1.1)),
    ("IOR=1.45 -> Fac~0.0337", _case(1.45)),
    ("IOR=1.5 -> Fac=0.04", _case(1.5)),
    ("IOR=2.0 -> Fac~0.1111", _case(2.0)),
]
