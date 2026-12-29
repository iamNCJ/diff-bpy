"""Value/RGB output constants must be real Parameters (optimizable + writable).

They are Blender's native user-facing knobs — a labeled Value/RGB node is the
idiomatic exposed parameter — so freezing them as consts made the natural
"params as input nodes" idiom invisible to the optimizer and to write-back.
"""

import torch

from diff_bpy.oracle import make_material
from diff_bpy.trace import trace_material, write_back
from diff_bpy.trace.from_code import trace_code
from diff_bpy.trace.code_writeback import write_back_to_code


def _build(nt):
    # Emission keeps BOTH constants on the value-preview's gradient path
    # (Roughness would only matter in shaded mode).
    rgb = nt.nodes.new("ShaderNodeRGB")
    rgb.outputs[0].default_value = (0.2, 0.5, 0.8, 1.0)
    val = nt.nodes.new("ShaderNodeValue")
    val.outputs[0].default_value = 0.4
    emit = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(rgb.outputs["Color"], emit.inputs["Color"])
    nt.links.new(val.outputs["Value"], emit.inputs["Strength"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return rgb, val


def test_value_rgb_traced_as_params():
    holder = {}

    def build(nt):
        holder["rgb"], holder["val"] = _build(nt)

    mat = make_material(build)
    ir, store = trace_material(mat)
    rgb, val = holder["rgb"], holder["val"]

    pid_rgb = f"{rgb.name}/Color"
    pid_val = f"{val.name}/Value"
    assert pid_rgb in store.params and pid_val in store.params
    assert store.params[pid_rgb].address.target == "Color"
    assert store.params[pid_val].address.target == "Value"
    # bound into the forward via param_props, not frozen props
    assert "__color__" in ir.nodes[rgb.name].param_props
    assert "__value__" in ir.nodes[val.name].param_props
    assert "__color__" not in ir.nodes[rgb.name].props
    assert "__value__" not in ir.nodes[val.name].props


def test_value_rgb_gradient_flows_and_writes_back_to_tree():
    holder = {}

    def build(nt):
        holder["rgb"], holder["val"] = _build(nt)

    mat = make_material(build)
    ir, store = trace_material(mat)
    rgb, val = holder["rgb"], holder["val"]

    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context

    for p in store.params.values():
        p.raw.requires_grad_(True)
    from diff_bpy.render import render_value_preview

    ctx = make_plane_context(res=8)
    img = render_value_preview(execute(ir, store, ctx), ctx)
    loss = img.sum()
    loss.backward()
    assert store.params[f"{rgb.name}/Color"].raw.grad is not None
    assert store.params[f"{rgb.name}/Color"].raw.grad.abs().sum() > 0
    assert store.params[f"{val.name}/Value"].raw.grad is not None

    # write optimized values back into the live node tree (output sockets)
    with torch.no_grad():
        store.params[f"{val.name}/Value"].raw.fill_(0.9)
    warnings = write_back(store, mat.node_tree)
    assert warnings == []
    assert abs(float(val.outputs[0].default_value) - 0.9) < 1e-6


def test_value_rgb_code_write_back():
    src = (
        "def shader_material(material):\n"
        "    material.use_nodes = True\n"
        "    nodes = material.node_tree.nodes\n"
        "    links = material.node_tree.links\n"
        "    nodes.clear()\n"
        "    p_col = nodes.new(\"ShaderNodeRGB\")\n"
        "    p_rough = nodes.new(\"ShaderNodeValue\")\n"
        "    bsdf = nodes.new(\"ShaderNodeBsdfPrincipled\")\n"
        "    out = nodes.new(\"ShaderNodeOutputMaterial\")\n"
        "    links.new(p_col.outputs[\"Color\"], bsdf.inputs[\"Base Color\"])\n"
        "    links.new(p_rough.outputs[\"Value\"], bsdf.inputs[\"Roughness\"])\n"
        "    links.new(bsdf.outputs[\"BSDF\"], out.inputs[\"Surface\"])\n"
        "    def main_params():\n"
        "        p_col.outputs[0].default_value = (0.2, 0.5, 0.8, 1.0)  # base color\n"
        "        p_rough.outputs[0].default_value = 0.4                 # roughness\n"
        "    main_params()\n"
    )
    ir, store, src_out, mat = trace_code(src)
    rgb_pid = next(p for p in store.params if p.endswith("/Color"))
    val_pid = next(p for p in store.params if p.endswith("/Value"))
    # spans attached (literal assignments inside main_params)
    assert store.params[rgb_pid].address.source is not None
    assert store.params[rgb_pid].address.source.literal_ok
    assert store.params[val_pid].address.source is not None

    with torch.no_grad():
        store.params[val_pid].raw.fill_(0.95)
    new_src, skipped = write_back_to_code(store, src_out)
    assert val_pid not in skipped
    assert "p_rough.outputs[0].default_value = 0.95" in new_src
    assert "# roughness" in new_src
