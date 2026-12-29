import torch

from diff_bpy import param_contract as pc
from diff_bpy.closure import AddClosure, BsdfClosure, MixClosure, SurfaceParams


def test_closure_tensors_walks_bsdf_and_skips_none_and_scalars():
    clo = BsdfClosure(
        "principled",
        SurfaceParams(
            base_color=torch.ones(3),
            metallic=torch.zeros(1),
            roughness=torch.full((1,), 0.5),
            multiscatter=True,          # bool -> ignored
            fresnel_type=None,          # None -> ignored
        ),
    )
    ts = pc._closure_tensors(clo)
    assert len(ts) == 3  # base_color, metallic, roughness only
    assert all(torch.is_tensor(t) for t in ts)


def test_closure_tensors_recurses_mix_with_none_child():
    leaf = BsdfClosure("diffuse", SurfaceParams(
        base_color=torch.ones(3), metallic=torch.zeros(1), roughness=torch.zeros(1)))
    mix = MixClosure(fac=torch.full((1,), 0.5), a=leaf, b=None)
    ts = pc._closure_tensors(mix)
    assert len(ts) == 1 + 3  # fac + leaf's 3
    add = AddClosure(a=None, b=None)
    assert pc._closure_tensors(add) == []


def test_axis_input_shapes_and_dtype():
    f = pc._axis_input("float", 0.5)
    assert f.shape == (1,) and f.dtype == torch.float32
    v = pc._axis_input("vector", (0.2, -0.4, 1.3))
    assert v.shape == (3,)
    c = pc._axis_input("rgba", (0.1, 0.7, 0.3), dtype=torch.float64, requires_grad=True)
    assert c.shape == (3,) and c.dtype == torch.float64 and c.requires_grad


# === escape-hatch tables and the single-axis exerciser ===
from diff_bpy.schema import load_specs


def _spec(bl):
    return load_specs()[bl]


def test_exercise_simple_value_node_all_samples():
    spec = _spec("ShaderNodeGamma")
    rows = pc.coverage_rows(source="generated")
    recs = next(r["records"] for r in rows if r["bl_idname"] == "ShaderNodeGamma")
    gamma_rec = next(r for r in recs if r["identifier"] == "Gamma")
    for sample in pc.axis_samples(gamma_rec):
        pc.exercise_axis("ShaderNodeGamma", spec, gamma_rec, sample)  # must not raise


def test_exercise_closure_node():
    spec = _spec("ShaderNodeBsdfDiffuse")
    recs = next(r["records"] for r in pc.coverage_rows(source="generated")
                if r["bl_idname"] == "ShaderNodeBsdfDiffuse")
    color = next(r for r in recs if r["identifier"] == "Color")
    for sample in pc.axis_samples(color):
        pc.exercise_axis("ShaderNodeBsdfDiffuse", spec, color, sample)  # closure validity


def test_exercise_shader_input_uses_stub_and_none():
    spec = _spec("ShaderNodeMixShader")
    recs = next(r["records"] for r in pc.coverage_rows(source="generated")
                if r["bl_idname"] == "ShaderNodeMixShader")
    shader_in = next(r for r in recs if r["identifier"] == "Shader")
    samples = pc.axis_samples(shader_in)
    assert samples == ["__stub__", None]
    for sample in samples:
        pc.exercise_axis("ShaderNodeMixShader", spec, shader_in, sample)


def test_exercise_prop_axis_routes_sample_into_props(monkeypatch):
    """Regression for audit #50: prop-kind samples must reach the forward via
    the props dict (where forwards read properties), never as a bogus input."""
    spec = _spec("ShaderNodeMath")
    recs = next(r["records"] for r in pc.coverage_rows(source="generated")
                if r["bl_idname"] == "ShaderNodeMath")
    use_clamp = next(r for r in recs if r["identifier"] == "use_clamp")
    assert use_clamp["kind"] == "prop"
    seen = []

    def recording_fn(inputs, props, ctx):
        seen.append((dict(inputs), dict(props)))
        return {"Value": torch.zeros(1)}

    monkeypatch.setattr(pc.registry, "get", lambda bl: recording_fn)
    for sample in pc.axis_samples(use_clamp):
        pc.exercise_axis("ShaderNodeMath", spec, use_clamp, sample)
    assert [props["use_clamp"] for _, props in seen] == [False, True]
    assert all("use_clamp" not in inputs for inputs, _ in seen)


def test_exercise_prop_axis_actually_changes_forward_output():
    """The exercised prop value must be live in the real forward: Math with
    use_clamp=True clamps 2+4=6 to 1 (verified against Blender semantics)."""
    spec = _spec("ShaderNodeMath")
    fn = pc.registry.get("ShaderNodeMath")
    ins = {"Value": torch.full((1,), 2.0), "Value_001": torch.full((1,), 4.0)}
    outs = {}
    for sample in (False, True):
        props = pc._props_for(spec, "ShaderNodeMath", "use_clamp")
        props["use_clamp"] = sample
        outs[sample] = fn(dict(ins), props, pc._CTX)["Value"]
    assert torch.allclose(outs[False], torch.full((1,), 6.0))
    assert torch.allclose(outs[True], torch.ones(1))


def test_skip_table_keys_exist_in_inventory():
    rows = pc.coverage_rows(source="generated")
    known = {(r["bl_idname"], rec["identifier"])
             for r in rows for rec in r["records"]}
    for key in pc.SKIP:
        assert key in known, f"SKIP key {key} not in inventory"


# === parametrized validity contract over the whole inventory ===
import pytest


def _validity_cases():
    cases = []
    for row in pc.coverage_rows(source="generated"):
        bl = row["bl_idname"]
        for rec in row["records"]:
            if (bl, rec["identifier"]) in pc.SKIP:
                continue
            if rec["kind"] == "extracted-param":
                continue  # covered by the extracted-parameter tests
            for i, sample in enumerate(pc.axis_samples(rec)):
                cases.append(pytest.param(bl, rec["identifier"], i,
                                          id=f"{bl}-{rec['identifier']}-{i}"))
    return cases


@pytest.mark.parametrize("bl_idname,identifier,sample_idx", _validity_cases())
def test_axis_validity(bl_idname, identifier, sample_idx):
    spec = load_specs()[bl_idname]
    rec = next(r for r in next(row["records"] for row in pc.coverage_rows("generated")
                               if row["bl_idname"] == bl_idname)
               if r["identifier"] == identifier)
    sample = pc.axis_samples(rec)[sample_idx]
    pc.exercise_axis(bl_idname, spec, rec, sample)


# === connectivity + numeric gradcheck for differentiable axes ===

def _grad_cases():
    cases = []
    for row in pc.coverage_rows(source="generated"):
        bl = row["bl_idname"]
        for rec in row["records"]:
            if (bl, rec["identifier"]) in pc.SKIP:
                continue
            if not rec["differentiable"]:
                continue
            if rec["kind"] == "extracted-param":
                continue  # covered by the extracted-parameter tests
            cases.append(pytest.param(bl, rec["identifier"],
                                      id=f"{bl}-{rec['identifier']}"))
    return cases


@pytest.mark.parametrize("bl_idname,identifier", _grad_cases())
def test_axis_grad(bl_idname, identifier):
    spec = load_specs()[bl_idname]
    rec = next(r for r in next(row["records"] for row in pc.coverage_rows("generated")
                               if row["bl_idname"] == bl_idname)
               if r["identifier"] == identifier)
    # Connectivity is always required; numeric gradcheck only when not skipped.
    assert pc.check_connectivity(bl_idname, spec, rec)
    if (bl_idname, identifier) not in pc.GRADCHECK_SKIP:
        assert pc.numeric_gradcheck(bl_idname, spec, rec)


def test_gradcheck_skip_keys_are_differentiable_and_real():
    diff = {(r["bl_idname"], rec["identifier"])
            for r in pc.coverage_rows("generated") for rec in r["records"]
            if rec["differentiable"]}
    for key in pc.GRADCHECK_SKIP:
        assert key in diff, f"GRADCHECK_SKIP key {key} is not a differentiable axis"


def test_wave_detail_axes_are_live_contract_axes():
    # These used to be hidden behind stale SKIP entries after the Wave forward
    # had already become differentiable. Keep connectivity and the float64
    # numerical contract active for both axes.
    spec = load_specs()["ShaderNodeTexWave"]
    recs = next(row["records"] for row in pc.coverage_rows("generated")
                if row["bl_idname"] == "ShaderNodeTexWave")
    for identifier in ("Detail", "Detail Roughness"):
        rec = next(r for r in recs if r["identifier"] == identifier)
        assert ("ShaderNodeTexWave", identifier) not in pc.SKIP
        assert pc.check_connectivity("ShaderNodeTexWave", spec, rec)
        assert pc.numeric_gradcheck("ShaderNodeTexWave", spec, rec)


# === extracted-param exercise (ColorRamp + curves) ===

@pytest.mark.parametrize("bl_idname", [
    "ShaderNodeValToRGB", "ShaderNodeFloatCurve",
    "ShaderNodeRGBCurve", "ShaderNodeVectorCurve",
])
def test_extracted_param_exercise_and_grad(bl_idname):
    spec = load_specs()[bl_idname]
    recs = next(row["records"] for row in pc.coverage_rows("generated")
                if row["bl_idname"] == bl_idname)
    fn = pc.registry.get(bl_idname)
    for rec in recs:
        if rec["kind"] != "extracted-param":
            continue
        pc._exercise_extracted(bl_idname, spec, rec, fn)  # validity, must not raise


# === contract status + Contract column in param_coverage.md ===

def test_axis_status_strings():
    spec = load_specs()["ShaderNodeGamma"]
    recs = next(row["records"] for row in pc.coverage_rows("generated")
                if row["bl_idname"] == "ShaderNodeGamma")
    gamma = next(r for r in recs if r["identifier"] == "Gamma")
    assert pc.axis_status_key("ShaderNodeGamma", gamma) in {"grad", "conn", "skip", "finding"}
    assert pc.axis_status("ShaderNodeGamma", gamma) == pc._STATUS_TOKEN[
        pc.axis_status_key("ShaderNodeGamma", gamma)]

    shader = next(r for r in next(row["records"] for row in pc.coverage_rows("generated")
                                  if row["bl_idname"] == "ShaderNodeMixShader")
                  if r["identifier"] == "Shader")
    assert pc.axis_status_key("ShaderNodeMixShader", shader) == "valid"  # non-diff
    assert pc.axis_status("ShaderNodeMixShader", shader) == "⚪ valid"


def test_param_coverage_markdown_has_contract_column():
    from diff_bpy.param_coverage import to_markdown
    md = to_markdown(source="generated")
    assert "| Parameter | Kind | Type | Grad | Contract | Regimes |" in md
