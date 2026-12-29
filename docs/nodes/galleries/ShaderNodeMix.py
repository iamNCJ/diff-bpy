"""Gallery cases for ShaderNodeMix (unified Mix, value-preview).

The active behaviour is selected by ``data_type``. The visually-salient path is
RGBA, which reuses the MixRGB blend modes, so most cases sweep ``blend_type`` with
a Generated-coord gradient in ``A_Color`` against a constant ``B_Color``. A FLOAT
and a VECTOR case cover the other two shader-tree data types. Each Result socket
is routed through Emission for value-preview.

Note: ShaderNodeMix exposes several same-named sockets ("Factor", "A", "B",
"Result"), so the bpy ``inputs``/``outputs`` collections cannot be keyed by name
or identifier -- sockets are addressed by index:

    inputs:  0 Factor_Float  1 Factor_Vector  2 A_Float  3 B_Float
             4 A_Vector      5 B_Vector       6 A_Color  7 B_Color
    outputs: 0 Result_Float  1 Result_Vector  2 Result_Color
"""

MODE = "preview"

# Socket indices on the live bpy node (collections can't key by identifier here).
_FACTOR_FLOAT = 0
_A_FLOAT, _B_FLOAT = 2, 3
_A_VECTOR, _B_VECTOR = 4, 5
_A_COLOR, _B_COLOR = 6, 7
_RESULT_FLOAT, _RESULT_VECTOR, _RESULT_COLOR = 0, 1, 2

# A representative spread of RGBA blend modes.
RGBA_MODES = ["MIX", "MULTIPLY", "SCREEN", "OVERLAY", "DIFFERENCE", "DODGE",
              "BURN", "HUE", "VALUE"]


def _rgba_case(blend_type):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mx = nt.nodes.new("ShaderNodeMix")
        mx.data_type = "RGBA"
        mx.blend_type = blend_type
        mx.inputs[_FACTOR_FLOAT].default_value = 0.7
        nt.links.new(tc.outputs["Generated"], mx.inputs[_A_COLOR])
        mx.inputs[_B_COLOR].default_value = (0.85, 0.25, 0.55, 1.0)
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(mx.outputs[_RESULT_COLOR], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


def _float_case():
    """FLOAT mix: lerp a Generated-X gradient toward 1.0, previewed as grey."""
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        mx = nt.nodes.new("ShaderNodeMix")
        mx.data_type = "FLOAT"
        mx.inputs[_FACTOR_FLOAT].default_value = 0.5
        nt.links.new(sep.outputs["X"], mx.inputs[_A_FLOAT])
        mx.inputs[_B_FLOAT].default_value = 1.0
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(mx.outputs[_RESULT_FLOAT], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


def _vector_case():
    """VECTOR mix: lerp the Generated gradient toward a constant vector."""
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mx = nt.nodes.new("ShaderNodeMix")
        mx.data_type = "VECTOR"
        mx.inputs[_FACTOR_FLOAT].default_value = 0.6
        nt.links.new(tc.outputs["Generated"], mx.inputs[_A_VECTOR])
        mx.inputs[_B_VECTOR].default_value = (0.9, 0.2, 0.4)
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(mx.outputs[_RESULT_VECTOR], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = (
    [(f"rgba {m.lower()}", _rgba_case(m)) for m in RGBA_MODES]
    + [("float", _float_case()), ("vector", _vector_case())]
)
