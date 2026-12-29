"""Code round-trip: trace shader code, then write optimized params back to it."""

import ast
import textwrap
from types import SimpleNamespace

import pytest
import torch

from diff_bpy.params import Parameter, ParamAddress, ParamStore, ParamTransform, SourceSpan
from diff_bpy.trace import write_back_to_code


def _default_value_spans(src: str) -> list[SourceSpan]:
    """Spans of every ``<x>.default_value = <rhs>`` RHS, exactly as
    trace/from_code records them: ast linenos + UTF-8 *byte* column offsets."""
    spans = []
    for node in ast.walk(ast.parse(src)):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Attribute)
            and node.targets[0].attr == "default_value"
        ):
            rhs = node.value
            spans.append(SourceSpan(
                start=(rhs.lineno, rhs.col_offset),
                end=(rhs.end_lineno, rhs.end_col_offset),
                literal_ok=True,
            ))
    return sorted(spans, key=lambda s: s.start)


def _rhs_value(src: str):
    assignment = next(
        node for node in ast.walk(ast.parse(src))
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Attribute)
        and node.targets[0].attr == "default_value"
    )
    return ast.literal_eval(assignment.value)


def _float32_bits(value) -> torch.Tensor:
    return torch.as_tensor(value, dtype=torch.float32).reshape(-1).view(torch.int32)


def test_write_back_to_code_preserves_alpha():
    src = 'x.default_value = (0.2, 0.5, 0.8, 1.0)\n'
    span = SourceSpan(start=(1, 18), end=(1, 38), literal_ok=True)
    store = ParamStore()
    store.add("p", Parameter.from_blender_value(
        [0.9, 0.1, 0.15], ParamAddress("n", "socket", "Color", None, span),
        ParamTransform(0.0, 1.0), "rgba"))

    new_src, skipped = write_back_to_code(store, src)
    assert skipped == []
    assert "(0.9, 0.1, 0.15, 1.0)" in new_src  # RGB rewritten, alpha preserved


def test_write_back_scalar_round_trips_float32_bits():
    src = "x.default_value = 0.25\n"
    value = torch.nextafter(torch.tensor(0.5), torch.tensor(float("inf"))).item()
    store = ParamStore()
    store.add("p", Parameter.from_blender_value(
        value,
        ParamAddress("n", "socket", "Value", None, _default_value_spans(src)[0]),
        ParamTransform(),
    ))

    new_src, skipped = write_back_to_code(store, src)

    assert skipped == []
    assert _rhs_value(new_src) != 0.5
    assert torch.equal(_float32_bits(_rhs_value(new_src)), _float32_bits(value))


def test_write_back_largest_finite_float32_round_trips_bits():
    src = "x.default_value = 0.0\n"
    value = torch.finfo(torch.float32).max
    store = ParamStore()
    store.add("p", Parameter.from_blender_value(
        value,
        ParamAddress("n", "socket", "Value", None, _default_value_spans(src)[0]),
        ParamTransform(),
    ))

    new_src, skipped = write_back_to_code(store, src)

    assert skipped == []
    assert torch.equal(_float32_bits(_rhs_value(new_src)), _float32_bits(value))


def test_write_back_vector_round_trips_float32_bits():
    src = "x.default_value = (0.25, 0.5, 0.75)\n"
    adjacent = torch.nextafter(torch.tensor(0.5), torch.tensor(float("inf"))).item()
    subnormal = torch.nextafter(torch.tensor(0.0), torch.tensor(float("inf"))).item()
    values = [adjacent, subnormal, -subnormal]
    store = ParamStore()
    store.add("p", Parameter.from_blender_value(
        values,
        ParamAddress("n", "socket", "Vector", None, _default_value_spans(src)[0]),
        ParamTransform(),
        "vec3",
    ))

    new_src, skipped = write_back_to_code(store, src)

    assert skipped == []
    assert torch.equal(_float32_bits(_rhs_value(new_src)), _float32_bits(values))


def test_write_back_rgb_round_trips_bits_and_preserves_exact_alpha():
    alpha = 0.12345678901234566
    src = f"x.default_value = (0.2, 0.5, 0.8, {alpha!r})\n"
    values = [
        torch.nextafter(torch.tensor(0.5), torch.tensor(float("inf"))).item(),
        torch.nextafter(torch.tensor(0.25), torch.tensor(float("-inf"))).item(),
        torch.nextafter(torch.tensor(0.75), torch.tensor(float("inf"))).item(),
    ]
    store = ParamStore()
    store.add("p", Parameter.from_blender_value(
        values,
        ParamAddress("n", "socket", "Color", None, _default_value_spans(src)[0]),
        ParamTransform(0.0, 1.0),
        "rgba",
    ))

    new_src, skipped = write_back_to_code(store, src)
    emitted = _rhs_value(new_src)

    assert skipped == []
    assert len(emitted) == 4
    assert torch.equal(_float32_bits(emitted[:3]), _float32_bits(values))
    assert emitted[3] == alpha


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")],
                         ids=["nan", "positive-inf", "negative-inf"])
@pytest.mark.parametrize("dtype, original", [
    ("float", 0.25),
    ("vec3", (0.25, 0.5, 0.75)),
    ("rgba", (0.25, 0.5, 0.75, 0.12345678901234566)),
])
def test_write_back_skips_non_finite_parameter(bad_value, dtype, original):
    src = f"bad.default_value = {original!r}\ngood.default_value = 0.25\n"
    bad_span, good_span = _default_value_spans(src)
    store = ParamStore()
    initial = original if dtype == "float" else original[:3]
    store.add("Bad/Value", Parameter.from_blender_value(
        initial, ParamAddress("Bad", "socket", "Value", None, bad_span),
        ParamTransform(), dtype))
    store.add("Good/Value", Parameter.from_blender_value(
        0.75, ParamAddress("Good", "socket", "Value", None, good_span),
        ParamTransform()))
    with torch.no_grad():
        if dtype == "float":
            store["Bad/Value"].raw.fill_(bad_value)
        else:
            store["Bad/Value"].raw[1] = bad_value

    with pytest.warns(UserWarning) as caught:
        new_src, skipped = write_back_to_code(store, src)

    assert skipped == ["Bad/Value"]
    assert len(caught) == 1
    warning = str(caught[0].message)
    assert "Bad/Value" in warning
    assert "non-finite" in warning
    assert str(bad_value) in warning
    assert new_src == src.replace("good.default_value = 0.25", "good.default_value = 0.75")
    # Parsing alone would accept bare `nan` and `inf`; execute without those
    # names to verify the generated assignments are actually safe to run.
    namespace = {"bad": SimpleNamespace(), "good": SimpleNamespace()}
    exec(new_src, namespace)
    assert namespace["bad"].default_value == original
    assert namespace["good"].default_value == 0.75


@pytest.mark.parametrize("raw_value, expected", [
    (float("inf"), 1.0),
    (float("-inf"), 0.0),
])
@pytest.mark.parametrize("space", ["linear", "identity"])
def test_write_back_non_finite_raw_clamped_to_finite_value(raw_value, expected, space):
    src = "x.default_value = 0.25\n"
    store = ParamStore()
    store.add("p", Parameter.from_blender_value(
        0.25, ParamAddress("n", "socket", "Value", None, _default_value_spans(src)[0]),
        ParamTransform(0.0, 1.0, space)))
    with torch.no_grad():
        store["p"].raw.fill_(raw_value)

    new_src, skipped = write_back_to_code(store, src)

    assert skipped == []
    assert _rhs_value(new_src) == expected


def test_write_back_to_code_skips_non_literal():
    src = "x.default_value = base * 2\n"
    span = SourceSpan(start=(1, 18), end=(1, 26), literal_ok=False)
    store = ParamStore()
    store.add("p", Parameter.from_blender_value(
        0.5, ParamAddress("n", "socket", "Value", None, span), ParamTransform(0.0, 1.0)))

    new_src, skipped = write_back_to_code(store, src)
    assert skipped == ["p"]
    assert new_src == src  # untouched


def test_write_back_utf8_byte_offsets_same_line():
    # ast col offsets are UTF-8 *byte* offsets; non-ASCII before the literal on
    # the same line used to shift the replaced range and corrupt the code
    # (produced "y.default_value = 00.7" and ate the newline).
    src = "x = 'é'; y.default_value = 0.5\n"
    span = _default_value_spans(src)[0]
    store = ParamStore()
    store.add("p", Parameter.from_blender_value(
        0.7, ParamAddress("n", "socket", "Value", None, span), ParamTransform(0.0, 1.0)))

    new_src, skipped = write_back_to_code(store, src)
    assert skipped == []
    assert new_src == "x = 'é'; y.default_value = 0.7\n"
    ast.parse(new_src)  # still valid Python


def test_write_back_non_ascii_comment_round_trips_exactly():
    src = (
        "# 设置发光强度 non-ASCII comment before the literal\n"
        'label = "强度"; node.inputs["Strength"].default_value = 0.5\n'
    )
    span = _default_value_spans(src)[0]
    store = ParamStore()
    store.add("p", Parameter.from_blender_value(
        0.5, ParamAddress("n", "socket", "Strength", None, span), ParamTransform(0.0, 1.0)))

    same_src, skipped = write_back_to_code(store, src)
    assert skipped == []
    assert same_src == src  # unchanged value -> byte-exact round-trip

    with torch.no_grad():
        store["p"].raw.copy_(torch.tensor(0.7))
    new_src, skipped = write_back_to_code(store, src)
    assert skipped == []
    assert new_src == src.replace("= 0.5", "= 0.7")  # only the literal changed
    ast.parse(new_src)


def test_write_back_shared_span_skipped_with_warning():
    # A default_value assignment executed in a loop gives several params one
    # span: a single literal cannot hold several optimized values, so those
    # params are skipped with a warning while independent spans still rewrite.
    src = (
        "for m in (m1, m2):\n"
        "    m.inputs[0].default_value = 0.5\n"
        "other.default_value = 0.25\n"
    )
    loop_span, other_span = _default_value_spans(src)
    store = ParamStore()
    store.add("Math/Value", Parameter.from_blender_value(
        0.123457, ParamAddress("Math", "socket", "Value", None, loop_span),
        ParamTransform(0.0, 1.0)))
    store.add("Math.001/Value", Parameter.from_blender_value(
        0.987654, ParamAddress("Math.001", "socket", "Value", None, loop_span),
        ParamTransform(0.0, 1.0)))
    store.add("Other/Value", Parameter.from_blender_value(
        0.75, ParamAddress("Other", "socket", "Value", None, other_span),
        ParamTransform(0.0, 1.0)))

    with pytest.warns(UserWarning, match=r"'Math/Value', 'Math\.001/Value' share one source span"):
        new_src, skipped = write_back_to_code(store, src)
    assert skipped == ["Math/Value", "Math.001/Value"]
    assert "m.inputs[0].default_value = 0.5" in new_src  # loop line untouched
    assert new_src == src.replace("= 0.25", "= 0.75")    # only 'other' rewritten
    ast.parse(new_src)  # still valid Python


def test_write_back_shared_span_with_non_finite_parameter_skips_all():
    src = "x.default_value = 0.5\n"
    span = _default_value_spans(src)[0]
    store = ParamStore()
    for pid, value in (("Bad/Value", float("nan")), ("Good/Value", 0.75)):
        store.add(pid, Parameter.from_blender_value(
            value, ParamAddress(pid, "socket", "Value", None, span),
            ParamTransform()))

    with pytest.warns(UserWarning, match="share one source span") as caught:
        new_src, skipped = write_back_to_code(store, src)

    assert len(caught) == 1
    assert skipped == ["Bad/Value", "Good/Value"]
    assert new_src == src


SHADER = textwrap.dedent('''
    def shader_material(material):
        nt = material.node_tree
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        emit.inputs["Color"].default_value = (0.2, 0.5, 0.8, 1.0)
        emit.inputs["Strength"].default_value = 2.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
''')


@pytest.mark.bpy
def test_code_roundtrip_end_to_end():
    from diff_bpy.trace import trace_code, write_back_to_code

    ir, store, src, mat = trace_code(SHADER)

    color_pid = next(k for k in store.params if k.endswith("/Color"))
    span = store[color_pid].address.source
    assert span is not None and span.literal_ok

    with torch.no_grad():
        store[color_pid].raw.copy_(torch.tensor([0.9, 0.1, 0.15]))

    new_src, skipped = write_back_to_code(store, src)
    assert "(0.9, 0.1, 0.15, 1.0)" in new_src   # optimized color spliced in, alpha kept
    assert "(0.2, 0.5, 0.8, 1.0)" not in new_src  # old literal replaced
    assert "ShaderNodeEmission" in new_src        # rest of the code untouched


@pytest.mark.bpy
def test_code_roundtrip_bump_non_finite_parameters():
    import bpy
    from diff_bpy.trace import trace_code

    shader = textwrap.dedent('''
        def shader_material(material):
            nt = material.node_tree
            bump = nt.nodes.new("ShaderNodeBump")
            diffuse = nt.nodes.new("ShaderNodeBsdfDiffuse")
            out = nt.nodes.new("ShaderNodeOutputMaterial")
            bump.inputs["Strength"].default_value = 0.5
            bump.inputs["Distance"].default_value = 0.1
            diffuse.inputs["Roughness"].default_value = 0.25
            nt.links.new(bump.outputs["Normal"], diffuse.inputs["Normal"])
            nt.links.new(diffuse.outputs["BSDF"], out.inputs["Surface"])
    ''')
    _, store, src, mat = trace_code(shader)
    rebuilt = None
    try:
        bad_pids = [pid for pid in store.params
                    if pid.endswith(("/Strength", "/Distance"))]
        assert len(bad_pids) == 2
        roughness_pid = next(pid for pid in store.params if pid.endswith("/Roughness"))
        with torch.no_grad():
            for pid in bad_pids:
                store[pid].raw.fill_(float("nan"))
            store[roughness_pid].raw.copy_(torch.as_tensor(
                store[roughness_pid].transform.to_raw(0.75), dtype=torch.float32))

        with pytest.warns(UserWarning, match="non-finite") as caught:
            new_src, skipped = write_back_to_code(store, src)

        assert skipped == bad_pids
        assert len(caught) == 2
        for pid in bad_pids:
            assert any(pid in str(warning.message) for warning in caught)
        assert new_src == src.replace(
            'diffuse.inputs["Roughness"].default_value = 0.25',
            'diffuse.inputs["Roughness"].default_value = 0.75')
        # Execute the uninstrumented generated shader on bpy: no global `nan`
        # binding is available, and the original Bump values must survive.
        namespace = {}
        exec(new_src, namespace)
        rebuilt = bpy.data.materials.new("non_finite_roundtrip")
        namespace["shader_material"](rebuilt)
        bump = next(node for node in rebuilt.node_tree.nodes if node.bl_idname == "ShaderNodeBump")
        diffuse = next(node for node in rebuilt.node_tree.nodes if node.bl_idname == "ShaderNodeBsdfDiffuse")
        assert bump.inputs["Strength"].default_value == 0.5
        assert bump.inputs["Distance"].default_value == pytest.approx(0.1)
        assert diffuse.inputs["Roughness"].default_value == 0.75
    finally:
        bpy.data.materials.remove(mat)
        if rebuilt is not None:
            bpy.data.materials.remove(rebuilt)


SHADER_CJK = textwrap.dedent('''
    def shader_material(material):
        nt = material.node_tree
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        # 发光颜色（非 ASCII 注释）
        emit.label = "发光"; emit.inputs["Color"].default_value = (0.2, 0.5, 0.8, 1.0)
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
''')


@pytest.mark.bpy
def test_code_roundtrip_utf8_source():
    """Non-ASCII text before the literal on the assignment line must not shift
    the rewritten range (ast columns are UTF-8 byte offsets)."""
    from diff_bpy.trace import trace_code, write_back_to_code

    ir, store, src, mat = trace_code(SHADER_CJK)

    color_pid = next(k for k in store.params if k.endswith("/Color"))
    span = store[color_pid].address.source
    assert span is not None and span.literal_ok

    with torch.no_grad():
        store[color_pid].raw.copy_(torch.tensor([0.9, 0.1, 0.15]))

    new_src, skipped = write_back_to_code(store, src)
    assert 'emit.label = "发光"; emit.inputs["Color"].default_value = (0.9, 0.1, 0.15, 1.0)' in new_src
    assert "(0.2, 0.5, 0.8, 1.0)" not in new_src
    # Only the literal changed; everything else (incl. the CJK text) is intact.
    assert new_src.replace("(0.9, 0.1, 0.15, 1.0)", "(0.2, 0.5, 0.8, 1.0)") == src
    ast.parse(new_src)


SHADER_LOOP = textwrap.dedent('''
    def shader_material(material):
        nt = material.node_tree
        m1 = nt.nodes.new("ShaderNodeMath")
        m2 = nt.nodes.new("ShaderNodeMath")
        add = nt.nodes.new("ShaderNodeMath")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        for m in (m1, m2):
            m.inputs[0].default_value = 0.5
        nt.links.new(m1.outputs["Value"], add.inputs[0])
        nt.links.new(m2.outputs["Value"], add.inputs[1])
        nt.links.new(add.outputs["Value"], emit.inputs["Strength"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
''')


@pytest.mark.bpy
def test_code_roundtrip_loop_assigned_default_skipped():
    """A default_value assignment executed in a loop maps several params onto
    one span; write-back must skip them (with a warning) instead of splicing
    overlapping edits that corrupt the source."""
    from diff_bpy.trace import trace_code, write_back_to_code

    ir, store, src, mat = trace_code(SHADER_LOOP)

    spanned = [pid for pid, p in store.params.items()
               if p.address.source is not None and p.address.source.literal_ok]
    assert len(spanned) == 2  # both loop iterations recorded the call-site span
    assert store[spanned[0]].address.source == store[spanned[1]].address.source

    for pid, val in zip(spanned, (0.123457, 0.987654)):
        with torch.no_grad():
            store[pid].raw.copy_(torch.as_tensor(
                store[pid].transform.to_raw(val), dtype=torch.float32))

    with pytest.warns(UserWarning, match="share one source span"):
        new_src, skipped = write_back_to_code(store, src)
    assert sorted(skipped) == sorted(spanned)
    assert new_src == src  # source untouched for the shared span, not corrupted
    ast.parse(new_src)     # still valid Python
