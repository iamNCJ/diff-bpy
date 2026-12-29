"""Gallery cases for ShaderNodeCombineXYZ (value-preview).

CombineXYZ concatenates three scalar components (X, Y, Z) into a vector. To make
the output vary across the plane, the visually-salient component is driven by a
TexCoord 'Generated' gradient (split with SeparateXYZ), while the other two are
held at fixed constants. The cases sweep which channel carries the gradient (and
one all-from-Generated identity case), so each shows a different colored ramp.
The 'Vector' output is routed through Emission -> Material Output for value-preview.
"""

MODE = "preview"


def _gradient_in(channel, fixed):
    """Drive `channel` (X/Y/Z) from Generated[channel]; set the others to `fixed`."""
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        cx = nt.nodes.new("ShaderNodeCombineXYZ")
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        for ch in ("X", "Y", "Z"):
            if ch == channel:
                nt.links.new(sep.outputs[ch], cx.inputs[ch])
            else:
                cx.inputs[ch].default_value = fixed
        nt.links.new(cx.outputs["Vector"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


def _identity():
    """All three components from Generated -> reconstruct the input gradient."""
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        cx = nt.nodes.new("ShaderNodeCombineXYZ")
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        for ch in ("X", "Y", "Z"):
            nt.links.new(sep.outputs[ch], cx.inputs[ch])
        nt.links.new(cx.outputs["Vector"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("X=gradient", _gradient_in("X", 0.2)),
    ("Y=gradient", _gradient_in("Y", 0.2)),
    ("Z=gradient", _gradient_in("Z", 0.2)),
    ("XYZ=gradient", _identity()),
]
