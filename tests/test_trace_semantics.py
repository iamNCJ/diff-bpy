"""Tracer semantics that must match EEVEE's node-tree localization:

* a **muted link** is absent -- the destination socket behaves as unconnected
  (its own default, which stays an optimizable Parameter),
* a **muted node** (including a muted group) is bypassed via its internal
  pass-through links; with an unconnected pass-through input the downstream
  link is removed entirely,
* a link from a **dangling reroute** chain is removed -- the destination falls
  back to its own default / unconnected policy, never the reroute's hidden
  (0,0,0) default,
* an initial socket value legally **outside the soft [lo,hi]** range (HDR
  emission color, hard_max=None) survives trace -> forward -> zero-step
  write-back exactly.

Every test builds a real material, renders it with the EEVEE oracle, and
asserts the traced forward matches (interior crop, per tests/nodes template).
"""

import numpy as np
import pytest

RES = 16
M = 2  # crop AA-blended border pixels (partial plane coverage)


def _render_forward(mat):
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    img = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    return ir, store, img


def _render_oracle(mat):
    from diff_bpy.oracle import render_material
    from diff_bpy.scene import CanonicalScene

    return render_material(mat, CanonicalScene(resolution=RES))


def _assert_aligned(ours, ref, tol=3e-3):
    assert ref.shape == ours.shape == (RES, RES, 3)
    o, r = ours[M:-M, M:-M], ref[M:-M, M:-M]
    max_diff = float(np.abs(o - r).max())
    assert max_diff < tol, f"interior max diff {max_diff}"


# ------------------------------------------------------------ #3: muted links


@pytest.mark.bpy
def test_muted_link_is_absent():
    """Value(0.25) -> (muted) -> Emission.Strength: EEVEE uses the destination
    default (1.0), and the default must still become an optimizable Parameter."""
    from diff_bpy.oracle import make_material

    names = {}

    def build(nt):
        val = nt.nodes.new("ShaderNodeValue")
        val.outputs[0].default_value = 0.25
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Color"].default_value = (1.0, 0.0, 0.0, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        lnk = nt.links.new(val.outputs["Value"], emit.inputs["Strength"])
        lnk.is_muted = True
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
        names["emit"] = emit.name

    mat = make_material(build)
    ir, store, ours = _render_forward(mat)

    binding = ir.nodes[names["emit"]].inputs["Strength"]
    assert binding.kind == "param", f"muted link traced as {binding.kind}"
    pid = f"{names['emit']}/Strength"
    assert pid in store.params
    assert float(store[pid].to_value().detach()) == pytest.approx(1.0)

    _assert_aligned(ours, _render_oracle(mat))
    # Sanity: the fix must give full strength red, not the muted 0.25.
    assert ours[RES // 2, RES // 2, 0] > 0.9


# ------------------------------------------------------------ #4: muted nodes


@pytest.mark.bpy
def test_muted_node_bypassed_via_internal_links():
    """RGB(red) -> muted Invert -> Emission: EEVEE relinks past the Invert
    (internal Color->Color pass-through); the IR must not contain it."""
    from diff_bpy.oracle import make_material

    names = {}

    def build(nt):
        rgb = nt.nodes.new("ShaderNodeRGB")
        rgb.outputs[0].default_value = (1.0, 0.0, 0.0, 1.0)
        inv = nt.nodes.new("ShaderNodeInvert")
        inv.mute = True
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(rgb.outputs["Color"], inv.inputs["Color"])
        nt.links.new(inv.outputs["Color"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
        names.update(rgb=rgb.name, inv=inv.name, emit=emit.name)

    mat = make_material(build)
    ir, store, ours = _render_forward(mat)

    assert not any(n.bl_idname == "ShaderNodeInvert" for n in ir.nodes.values())
    binding = ir.nodes[names["emit"]].inputs["Color"]
    assert binding.kind == "link" and binding.link == (names["rgb"], "Color")
    # A bypassed node's defaults must not pollute the ParamStore.
    assert not any(pid.startswith(names["inv"] + "/") for pid in store.params)

    _assert_aligned(ours, _render_oracle(mat))
    assert ours[RES // 2, RES // 2, 0] > 0.9  # red, not the inverted cyan


@pytest.mark.bpy
def test_muted_node_unlinked_passthrough_drops_link():
    """A muted node whose pass-through input is unconnected: EEVEE removes the
    downstream link, so the destination uses its OWN default -- not the muted
    node's input default, and not the evaluated output."""
    from diff_bpy.oracle import make_material

    names = {}

    def build(nt):
        inv = nt.nodes.new("ShaderNodeInvert")
        inv.inputs["Color"].default_value = (0.0, 1.0, 0.0, 1.0)
        inv.mute = True
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Color"].default_value = (0.0, 0.0, 1.0, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(inv.outputs["Color"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
        names["emit"] = emit.name

    mat = make_material(build)
    ir, store, ours = _render_forward(mat)

    assert ir.nodes[names["emit"]].inputs["Color"].kind == "param"
    _assert_aligned(ours, _render_oracle(mat))
    center = ours[RES // 2, RES // 2]
    assert center[2] > 0.9 and center[1] < 0.1  # destination default blue


@pytest.mark.bpy
def test_muted_group_bypassed():
    """A muted ShaderNodeGroup is bypassed exactly like an atomic muted node,
    and its inner nodes are neither traced nor evaluated."""
    import bpy

    from diff_bpy.oracle import make_material

    names = {}

    def build(nt):
        gt = bpy.data.node_groups.new("TraceSemanticsMutedGrp", "ShaderNodeTree")
        gt.interface.new_socket("Color", in_out="INPUT", socket_type="NodeSocketColor")
        gt.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
        gi = gt.nodes.new("NodeGroupInput")
        go = gt.nodes.new("NodeGroupOutput")
        inv = gt.nodes.new("ShaderNodeInvert")
        gt.links.new(gi.outputs["Color"], inv.inputs["Color"])
        gt.links.new(inv.outputs["Color"], go.inputs["Color"])

        rgb = nt.nodes.new("ShaderNodeRGB")
        rgb.outputs[0].default_value = (1.0, 0.0, 0.0, 1.0)
        grp = nt.nodes.new("ShaderNodeGroup")
        grp.node_tree = gt
        grp.mute = True
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(rgb.outputs["Color"], grp.inputs["Color"])
        nt.links.new(grp.outputs["Color"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
        names.update(rgb=rgb.name, emit=emit.name)

    mat = make_material(build)
    ir, store, ours = _render_forward(mat)

    assert not any(n.bl_idname == "ShaderNodeInvert" for n in ir.nodes.values())
    assert ir.nodes[names["emit"]].inputs["Color"].link == (names["rgb"], "Color")
    _assert_aligned(ours, _render_oracle(mat))
    assert ours[RES // 2, RES // 2, 0] > 0.9


# ------------------------------------------------------- #5: dangling reroutes


@pytest.mark.bpy
def test_dangling_reroute_uses_destination_default():
    """Dangling reroute -> Emission.Strength: EEVEE removes the link, so the
    destination default (1.0) applies and stays a differentiable Parameter --
    the reroute's hidden (0,0,0) default must NOT be baked."""
    from diff_bpy.oracle import make_material

    names = {}

    def build(nt):
        rr = nt.nodes.new("NodeReroute")
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Color"].default_value = (1.0, 0.0, 0.0, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(rr.outputs[0], emit.inputs["Strength"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
        names["emit"] = emit.name

    mat = make_material(build)
    ir, store, ours = _render_forward(mat)

    binding = ir.nodes[names["emit"]].inputs["Strength"]
    assert binding.kind == "param", f"dangling reroute traced as {binding.kind}"
    pid = f"{names['emit']}/Strength"
    assert pid in store.params
    assert float(store[pid].to_value().detach()) == pytest.approx(1.0)

    _assert_aligned(ours, _render_oracle(mat))
    assert ours[RES // 2, RES // 2, 0] > 0.9  # red at strength 1, not black


@pytest.mark.bpy
def test_dangling_reroute_chain():
    """reroute -> reroute -> Emission.Strength resolves through the chain."""
    from diff_bpy.oracle import make_material

    def build(nt):
        r1 = nt.nodes.new("NodeReroute")
        r2 = nt.nodes.new("NodeReroute")
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Color"].default_value = (1.0, 0.0, 0.0, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(r1.outputs[0], r2.inputs[0])
        nt.links.new(r2.outputs[0], emit.inputs["Strength"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    _, _, ours = _render_forward(mat)
    _assert_aligned(ours, _render_oracle(mat))
    assert ours[RES // 2, RES // 2, 0] > 0.9


@pytest.mark.bpy
def test_dangling_reroute_into_texture_vector_uses_generated():
    """Dangling reroute -> TexChecker.Vector: the destination follows the normal
    unconnected policy, i.e. the spatial Generated coordinate fallback -- not a
    baked (0,0,0) that would collapse the texture to a constant."""
    from diff_bpy.oracle import make_material

    def build(nt):
        rr = nt.nodes.new("NodeReroute")
        tex = nt.nodes.new("ShaderNodeTexChecker")
        tex.inputs["Scale"].default_value = 4.0
        tex.inputs["Color1"].default_value = (1.0, 0.0, 0.0, 1.0)
        tex.inputs["Color2"].default_value = (0.0, 0.0, 1.0, 1.0)
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(rr.outputs[0], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    _, _, ours = _render_forward(mat)
    ref = _render_oracle(mat)
    assert ours.std() > 0.1, "texture collapsed to a constant (Vector baked)"
    _assert_aligned(ours, ref)


@pytest.mark.bpy
def test_muted_displacement_link_keeps_surface_output():
    """Material Output.Displacement linked only through a muted link: EEVEE has
    no displacement, so the IR must output the Surface source directly."""
    from diff_bpy.oracle import make_material
    from diff_bpy.trace import trace_material

    names = {}

    def build(nt):
        val = nt.nodes.new("ShaderNodeValue")
        val.outputs[0].default_value = 0.5
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Color"].default_value = (1.0, 0.0, 0.0, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        lnk = nt.links.new(val.outputs["Value"], out.inputs["Displacement"])
        lnk.is_muted = True
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
        names["emit"] = emit.name

    mat = make_material(build)
    ir, _ = trace_material(mat)
    assert ir.output == (names["emit"], "Emission")

    # And a live displacement link still routes through the output node.
    def build_live(nt):
        val = nt.nodes.new("ShaderNodeValue")
        val.outputs[0].default_value = 0.5
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(val.outputs["Value"], out.inputs["Displacement"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
        names["out"] = out.name

    ir2, _ = trace_material(make_material(build_live))
    assert ir2.output == (names["out"], "Surface")


# ------------------------------------- #1: out-of-soft-range values (HDR init)


@pytest.mark.bpy
def test_hdr_emission_color_survives_trace_and_writeback():
    """Emission Color (5,5,5) (legal: soft 0..1, hard_max=None) must trace to a
    param with raw in [0,1], align with EEVEE's HDR render, be a clamp_() fixed
    point, and write back bit-for-bit with zero optimization steps."""
    import torch

    from diff_bpy.oracle import make_material
    from diff_bpy.trace.writeback import write_back

    names = {}

    def build(nt):
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Color"].default_value = (5.0, 5.0, 5.0, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
        names["emit"] = emit.name

    mat = make_material(build)
    emit_sock = mat.node_tree.nodes[names["emit"]].inputs["Color"]
    assert tuple(emit_sock.default_value)[:3] == (5.0, 5.0, 5.0)  # bpy kept HDR

    ir, store, ours = _render_forward(mat)
    pid = f"{names['emit']}/Color"
    param = store[pid]
    raw = param.raw.detach()
    assert float(raw.min()) >= 0.0 and float(raw.max()) <= 1.0
    assert param.to_blender() == [5.0, 5.0, 5.0]

    # Forward matches EEVEE in HDR (compare on relative error, values ~5).
    ref = _render_oracle(mat)
    o, r = ours[M:-M, M:-M], ref[M:-M, M:-M]
    rel = float((np.abs(o - r) / 5.0).max())
    assert rel < 3e-3, f"interior max relative diff {rel}"

    # clamp_ is a no-op at init: the forward must not snap from 5 to 1.
    store.clamp_()
    assert torch.equal(param.raw.detach(), raw)

    # Zero-step write-back leaves the material bit-for-bit unchanged.
    warnings = write_back(store, mat.node_tree)
    assert warnings == []
    assert tuple(emit_sock.default_value)[:3] == (5.0, 5.0, 5.0)


# ------------------- followup: Volume/Thickness links pruned at Material Output


@pytest.mark.bpy
def test_volume_link_on_output_is_pruned_and_forward_runs():
    """A volume shader wired into Material Output.Volume must not enter the IR.

    With Displacement linked, ir.output is the output node itself, so an
    unpruned Volume link would make the (unsupported, excluded-by-design)
    volume node an ancestor of the output and crash execute() with
    UnsupportedNodeError. EEVEE renders the flat-plane surface unchanged by
    anything on the Volume/Thickness sockets."""
    from diff_bpy.oracle import make_material

    names = {}

    def build(nt):
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Color"].default_value = (0.2, 0.5, 0.8, 1.0)
        height = nt.nodes.new("ShaderNodeValue")
        height.outputs[0].default_value = 0.5
        vol = nt.nodes.new("ShaderNodeVolumeScatter")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
        nt.links.new(height.outputs["Value"], out.inputs["Displacement"])
        nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
        names["out"] = out.name

    mat = make_material(build)
    ir, store, ours = _render_forward(mat)  # must not raise UnsupportedNodeError
    assert ir.output == (names["out"], "Surface")
    out_inst = ir.nodes[names["out"]]
    assert "Volume" not in out_inst.inputs
    assert "Thickness" not in out_inst.inputs
    _assert_aligned(ours, _render_oracle(mat))


# ----------------------- followup: ColorRamp per-stop alpha write-back (#34)


@pytest.mark.bpy
def test_colorramp_alpha_writes_back():
    """Per-stop alpha Parameters (finding #34) must round-trip through
    write_back onto elements[i].alpha with no warnings."""
    import torch

    from diff_bpy.oracle import make_material
    from diff_bpy.trace import trace_material, write_back

    def build(nt):
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        ramp.color_ramp.elements[0].alpha = 0.25
        ramp.color_ramp.elements[1].alpha = 0.75
        nt.links.new(ramp.outputs["Color"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)

    alpha_params = {
        pid: p
        for pid, p in store.params.items()
        if p.address.target_kind == "colorramp_elem"
        and p.address.target.endswith(".alpha")
    }
    assert len(alpha_params) == 2, sorted(store.params)
    for p in alpha_params.values():
        with torch.no_grad():
            p.raw.copy_(torch.full_like(p.raw, 0.5))

    warnings = write_back(store, mat.node_tree)
    assert warnings == []

    ramp = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeValToRGB")
    for p in alpha_params.values():
        idx = int(p.address.target.split(".", 1)[0])
        want = float(p.to_blender())
        assert abs(ramp.color_ramp.elements[idx].alpha - want) < 1e-5
