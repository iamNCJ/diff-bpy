"""Tests for ``ShaderNodeTexVoronoi``: pure-torch values, gradcheck, EEVEE align.

Three layers:

* pure-torch known-value / shape checks, plus a bit-for-bit comparison against an
  independent reference implementation of Blender 5.0's Voronoi (the PCG integer
  cell hash for 2D/3D/4D, the float lookup3 hash for 1D, and the F1/F2/edge/
  radius geometry),
* ``torch.autograd.gradcheck`` on the differentiable ``Distance`` output (smooth
  in the coordinate away from the F1/F2 winner switch), w.r.t. the Vector input
  and the continuous ``Randomness`` param,
* a bpy-marked end-to-end alignment test against EEVEE. Blender 5.0's Voronoi
  hash *is* reproduced bit-for-bit here, so this analytic-grade match asserts
  ``atol <= 5e-3`` rather than being marked xfail.

The independent reference lives in this file (numpy), deliberately re-deriving
the PCG / lookup3 hashing from scratch so it is a true cross-check of the module.
"""

import math
import struct

import numpy as np
import pytest
import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.tex_voronoi import tex_voronoi
from diff_bpy.scene import CanonicalScene

RES = 32
CFG = CanonicalScene(resolution=RES)


# --------------------------------------------------------------------------- #
# Independent numpy reference (Blender 5.0 voronoi.h + hash.glsl).
# --------------------------------------------------------------------------- #
# uint32 arithmetic intentionally wraps; silence numpy's overflow RuntimeWarnings.
@np.errstate(over="ignore")
def _pcg2d(vx, vy):
    M = np.uint32(1664525)
    A = np.uint32(1013904223)
    vx, vy = np.uint32(vx), np.uint32(vy)
    vx = np.uint32(vx * M + A)
    vy = np.uint32(vy * M + A)
    vx = np.uint32(vx + np.uint32(vy * M))
    vy = np.uint32(vy + np.uint32(vx * M))
    vx = np.uint32(np.int32(vx) ^ (np.int32(vx) >> np.int32(16)))
    vy = np.uint32(np.int32(vy) ^ (np.int32(vy) >> np.int32(16)))
    vx = np.uint32(vx + np.uint32(vy * M))
    vy = np.uint32(vy + np.uint32(vx * M))
    return vx, vy


@np.errstate(over="ignore")
def _pcg3d(vx, vy, vz):
    M = np.uint32(1664525)
    A = np.uint32(1013904223)
    vx, vy, vz = np.uint32(vx), np.uint32(vy), np.uint32(vz)
    vx = np.uint32(vx * M + A)
    vy = np.uint32(vy * M + A)
    vz = np.uint32(vz * M + A)
    vx = np.uint32(vx + np.uint32(vy * vz))
    vy = np.uint32(vy + np.uint32(vz * vx))
    vz = np.uint32(vz + np.uint32(vx * vy))
    vx = np.uint32(np.int32(vx) ^ (np.int32(vx) >> np.int32(16)))
    vy = np.uint32(np.int32(vy) ^ (np.int32(vy) >> np.int32(16)))
    vz = np.uint32(np.int32(vz) ^ (np.int32(vz) >> np.int32(16)))
    vx = np.uint32(vx + np.uint32(vy * vz))
    vy = np.uint32(vy + np.uint32(vz * vx))
    vz = np.uint32(vz + np.uint32(vx * vy))
    return vx, vy, vz


_INT31 = float(0x7FFFFFFF)


def _ri2v2(kx, ky):
    hx, hy = _pcg2d(np.int32(kx), np.int32(ky))
    return np.array([float(np.int32(hx) & 0x7FFFFFFF) / _INT31,
                     float(np.int32(hy) & 0x7FFFFFFF) / _INT31])


def _ri3v3(kx, ky, kz):
    h = _pcg3d(np.int32(kx), np.int32(ky), np.int32(kz))
    return np.array([float(np.int32(x) & 0x7FFFFFFF) / _INT31 for x in h])


def _ri2v3(kx, ky):
    return _ri3v3(kx, ky, 0)


# Float lookup3 hash (1D only).
_U = 0xFFFFFFFF


def _rot(x, k):
    return ((x << k) | (x >> (32 - k))) & _U


def _final(a, b, c):
    c ^= b; c = (c - _rot(b, 14)) & _U
    a ^= c; a = (a - _rot(c, 11)) & _U
    b ^= a; b = (b - _rot(a, 25)) & _U
    c ^= b; c = (c - _rot(b, 16)) & _U
    a ^= c; a = (a - _rot(c, 4)) & _U
    b ^= a; b = (b - _rot(a, 14)) & _U
    c ^= b; c = (c - _rot(b, 24)) & _U
    return c


def _h1(kx):
    s = (0xDEADBEEF + (1 << 2) + 13) & _U
    return _final((s + kx) & _U, s, s)


def _h2(kx, ky):
    s = (0xDEADBEEF + (2 << 2) + 13) & _U
    return _final((s + kx) & _U, (s + ky) & _U, s)


def _fb(f):
    return struct.unpack("<I", struct.pack("<f", np.float32(f)))[0]


def _rf1v3(k):
    return np.array([_h1(_fb(k)) / _U, _h2(_fb(k), _fb(1.0)) / _U, _h2(_fb(k), _fb(2.0)) / _U])


def _metric_np(diff, metric, exponent):
    if metric == "EUCLIDEAN":
        return math.sqrt(sum(d * d for d in diff))
    if metric == "MANHATTAN":
        return sum(abs(d) for d in diff)
    if metric == "CHEBYCHEV":
        return max(abs(d) for d in diff)
    return sum(abs(d) ** exponent for d in diff) ** (1.0 / exponent)


def ref_f1(coord, metric="EUCLIDEAN", randomness=1.0, exponent=0.5):
    """Single-octave F1 (distance, color) for a 2D/3D coordinate (numpy)."""
    dim = len(coord)
    cell = [math.floor(c) for c in coord]
    local = [coord[a] - cell[a] for a in range(dim)]
    rng = (-1, 0, 1)
    best = 1e30
    tcell = None
    offsets = ([(i, j) for j in rng for i in rng] if dim == 2
               else [(i, j, k) for k in rng for j in rng for i in rng])
    for off in offsets:
        nb = [cell[a] + off[a] for a in range(dim)]
        h = _ri2v2(*nb) if dim == 2 else _ri3v3(*nb)
        point = [off[a] + randomness * h[a] for a in range(dim)]
        d = _metric_np([point[a] - local[a] for a in range(dim)], metric, exponent)
        if d < best:
            best = d
            tcell = nb
    color = _ri2v3(*tcell) if dim == 2 else _ri3v3(*tcell)
    return best, color


def ref_f2(coord, metric="EUCLIDEAN", randomness=1.0, exponent=0.5):
    """Single-octave F2 distance (second-nearest) for a 2D/3D coordinate."""
    dim = len(coord)
    cell = [math.floor(c) for c in coord]
    local = [coord[a] - cell[a] for a in range(dim)]
    rng = (-1, 0, 1)
    offsets = ([(i, j) for j in rng for i in rng] if dim == 2
               else [(i, j, k) for k in rng for j in rng for i in rng])
    dists = []
    for off in offsets:
        nb = [cell[a] + off[a] for a in range(dim)]
        h = _ri2v2(*nb) if dim == 2 else _ri3v3(*nb)
        point = [off[a] + randomness * h[a] for a in range(dim)]
        dists.append(_metric_np([point[a] - local[a] for a in range(dim)], metric, exponent))
    return sorted(dists)[1]


# --------------------------------------------------------------------------- #
# (a) pure-torch shape / known-value / cross-reference checks
# --------------------------------------------------------------------------- #
def _call(vector, *, dim="3D", feature="F1", metric="EUCLIDEAN", scale=1.0,
          randomness=1.0, exponent=0.5, dtype=torch.float64, **inputs):
    ins = {"Vector": torch.as_tensor(vector, dtype=dtype),
           "Scale": torch.tensor([scale], dtype=dtype),
           "Randomness": torch.tensor([randomness], dtype=dtype),
           "Exponent": torch.tensor([exponent], dtype=dtype)}
    for k, v in inputs.items():
        ins[k] = torch.tensor([v], dtype=dtype)
    return tex_voronoi(ins, {"voronoi_dimensions": dim, "feature": feature,
                             "distance": metric}, None)


def test_registered():
    from diff_bpy.nodes.registry import get

    assert get("ShaderNodeTexVoronoi") is tex_voronoi


def test_output_keys_and_shapes_spatial():
    v = torch.rand(5, 4, 3)
    for dim in ("1D", "2D", "3D", "4D"):
        out = tex_voronoi({"Vector": v, "Scale": torch.tensor([4.0]),
                           "W": torch.rand(5, 4, 1)},
                          {"voronoi_dimensions": dim, "feature": "F1",
                           "distance": "EUCLIDEAN"}, None)
        assert set(out) == {"Distance", "Color", "Position", "W", "Radius"}
        assert out["Distance"].shape == (5, 4, 1)
        assert out["Color"].shape == (5, 4, 3)
        assert out["Position"].shape == (5, 4, 3)
        assert out["W"].shape == (5, 4, 1)
        assert out["Radius"].shape == (5, 4, 1)


@pytest.mark.parametrize("dim", ["2D", "3D"])
@pytest.mark.parametrize("metric", ["EUCLIDEAN", "MANHATTAN", "CHEBYCHEV", "MINKOWSKI"])
def test_f1_distance_matches_numpy_reference(dim, metric):
    rng = np.random.default_rng(7)
    n = 3 if dim == "3D" else 2
    pts = rng.uniform(-3, 3, size=(200, n))
    for p in pts:
        coord = list(p) + ([0.0] if dim == "2D" else [])
        out = _call(coord, dim=dim, feature="F1", metric=metric, scale=1.0,
                    randomness=1.0, exponent=3.0)
        ref_d, _ = ref_f1(list(p), metric=metric, randomness=1.0, exponent=3.0)
        assert out["Distance"].item() == pytest.approx(ref_d, abs=1e-9), (dim, metric, p)


@pytest.mark.parametrize("dim", ["2D", "3D"])
def test_f1_color_matches_numpy_reference(dim):
    rng = np.random.default_rng(99)
    n = 3 if dim == "3D" else 2
    for p in rng.uniform(-4, 4, size=(120, n)):
        coord = list(p) + ([0.0] if dim == "2D" else [])
        out = _call(coord, dim=dim, feature="F1", metric="EUCLIDEAN",
                    scale=1.0, randomness=1.0)
        _, ref_c = ref_f1(list(p), randomness=1.0)
        assert np.allclose(out["Color"][..., :].numpy(), ref_c, atol=1e-9), (dim, p)


def test_1d_color_matches_float_hash_reference():
    # 1D Voronoi keeps the float lookup3 hash; verify the color for known cells.
    for wv, cell in [(0.7, 1), (0.2, 0), (3.6, 4), (-0.3, 0)]:
        out = tex_voronoi(
            {"W": torch.tensor([wv], dtype=torch.float64),
             "Scale": torch.tensor([1.0], dtype=torch.float64),
             "Randomness": torch.tensor([0.0], dtype=torch.float64)},
            {"voronoi_dimensions": "1D", "feature": "F1", "distance": "EUCLIDEAN"}, None)
        # rand=0 -> nearest lattice point = round(w); the winning cell is that int.
        cell = int(round(wv))
        assert np.allclose(out["Color"].numpy(), _rf1v3(float(cell)), atol=1e-9), wv


def test_randomness_zero_is_regular_lattice():
    # rand=0: every cell's point sits at the cell origin; F1 distance == distance
    # to the nearest integer lattice point.
    coord = [0.3, 0.8, 0.1]
    out = _call(coord, feature="F1", scale=1.0, randomness=0.0)
    nearest = [round(c) for c in coord]
    expect = math.sqrt(sum((coord[a] - nearest[a]) ** 2 for a in range(3)))
    assert out["Distance"].item() == pytest.approx(expect, abs=1e-9)


def test_f2_ge_f1():
    rng = np.random.default_rng(3)
    for p in rng.uniform(-2, 2, size=(50, 3)):
        d1 = _call(list(p), feature="F1")["Distance"].item()
        d2 = _call(list(p), feature="F2")["Distance"].item()
        assert d2 >= d1 - 1e-9, (p, d1, d2)


def test_distance_to_edge_nonnegative_and_small():
    v = torch.rand(60, 3) * 4 - 2
    out = tex_voronoi({"Vector": v, "Scale": torch.tensor([1.0])},
                      {"voronoi_dimensions": "3D", "feature": "DISTANCE_TO_EDGE",
                       "distance": "EUCLIDEAN"}, None)
    d = out["Distance"]
    assert (d >= -1e-5).all()
    assert d.max().item() < 1.0  # edge distance stays well under a cell


def test_n_sphere_radius_positive():
    v = torch.rand(40, 3) * 4 - 2
    out = tex_voronoi({"Vector": v, "Scale": torch.tensor([1.0])},
                      {"voronoi_dimensions": "3D", "feature": "N_SPHERE_RADIUS",
                       "distance": "EUCLIDEAN"}, None)
    assert (out["Radius"] >= 0).all()


def test_smooth_f1_with_zero_smoothness_equals_f1():
    coord = [0.41, 0.62, 0.13]
    f1 = _call(coord, feature="F1")["Distance"].item()
    sm = _call(coord, feature="SMOOTH_F1", Smoothness=0.0)["Distance"].item()
    assert sm == pytest.approx(f1, abs=1e-9)


def test_position_divided_by_scale_and_in_cell_neighbourhood():
    # rand=0, scale s: Position = nearest lattice point / s == round(coord*s)/s.
    coord = [0.3, 0.7, 0.2]
    out = _call(coord, feature="F1", scale=2.0, randomness=0.0)
    expect = [round(coord[a] * 2.0) / 2.0 for a in range(3)]
    assert np.allclose(out["Position"].numpy(), expect, atol=1e-9)


def test_w_output_for_4d():
    out = tex_voronoi(
        {"Vector": torch.tensor([0.1, 0.2, 0.3]), "W": torch.tensor([0.5]),
         "Scale": torch.tensor([1.0]), "Randomness": torch.tensor([0.0])},
        {"voronoi_dimensions": "4D", "feature": "F1", "distance": "EUCLIDEAN"}, None)
    # rand=0: W output = round(w*scale)/scale = round(0.5) = 0 or 1 (ties -> even).
    assert out["W"].shape == (1,)
    assert out["Position"].shape == (3,)


def test_normalize_keeps_f1_in_unit_range():
    v = torch.rand(500, 3) * 6 - 3
    out = tex_voronoi({"Vector": v, "Scale": torch.tensor([1.0]),
                       "Randomness": torch.tensor([1.0])},
                      {"voronoi_dimensions": "3D", "feature": "F1",
                       "distance": "EUCLIDEAN", "normalize": True}, None)
    d = out["Distance"]
    assert d.min().item() >= -1e-4
    assert d.max().item() <= 1.0 + 1e-3


def test_vector_absent_falls_back_to_generated():
    ctx = make_plane_context(res=8)
    out = tex_voronoi({}, {"voronoi_dimensions": "3D", "feature": "F1",
                           "distance": "EUCLIDEAN"}, ctx)
    assert out["Distance"].shape == (8, 8, 1)
    ref = tex_voronoi({"Vector": ctx.generated, "Scale": torch.tensor([5.0]),
                       "Randomness": torch.tensor([1.0])},
                      {"voronoi_dimensions": "3D", "feature": "F1",
                       "distance": "EUCLIDEAN"}, ctx)
    assert torch.allclose(out["Distance"], ref["Distance"])
    assert torch.allclose(out["Color"], ref["Color"])


def test_unknown_feature_raises():
    with pytest.raises(NotImplementedError):
        tex_voronoi({"Vector": torch.zeros(3)},
                    {"voronoi_dimensions": "3D", "feature": "NOPE",
                     "distance": "EUCLIDEAN"}, None)


def test_detail_zero_is_single_octave():
    # Detail=0 and Detail tiny-but-roughness-0 both collapse to one octave.
    coord = [0.33, 0.51, 0.22]
    base = _call(coord, feature="F1")["Distance"].item()
    same = tex_voronoi(
        {"Vector": torch.tensor(coord, dtype=torch.float64),
         "Scale": torch.tensor([1.0], dtype=torch.float64),
         "Randomness": torch.tensor([1.0], dtype=torch.float64),
         "Detail": torch.tensor([0.0], dtype=torch.float64)},
        {"voronoi_dimensions": "3D", "feature": "F1", "distance": "EUCLIDEAN"}, None)
    assert same["Distance"].item() == pytest.approx(base, abs=1e-12)


@pytest.mark.parametrize("feature", ["F1", "DISTANCE_TO_EDGE"])
def test_spatial_fractal_controls_match_independent_scalar_pixels(feature):
    # Linked Detail/Roughness/Lacunarity are evaluated per shading point.  The
    # old implementation silently read element zero for Detail/Roughness and
    # let a field-valued Lacunarity broadcast into an invalid global recurrence.
    vector = torch.tensor([
        [0.17, 0.31, 0.11],
        [0.62, 0.23, 0.44],
        [0.28, 0.77, 0.35],
        [0.81, 0.56, 0.19],
    ], dtype=torch.float64)
    detail = torch.tensor([[0.0], [3.0], [1.5], [2.25]], dtype=torch.float64)
    roughness = torch.tensor([[0.8], [0.65], [0.0], [0.55]], dtype=torch.float64)
    lacunarity = torch.tensor([[1.5], [2.0], [3.0], [2.7]], dtype=torch.float64)
    props = {"voronoi_dimensions": "3D", "feature": feature,
             "distance": "EUCLIDEAN", "normalize": True}
    common = {"Scale": torch.tensor([1.0], dtype=torch.float64),
              "Randomness": torch.tensor([0.8], dtype=torch.float64)}
    field = tex_voronoi(
        {**common, "Vector": vector, "Detail": detail,
         "Roughness": roughness, "Lacunarity": lacunarity}, props, None)

    keys = ("Distance",) if feature == "DISTANCE_TO_EDGE" else (
        "Distance", "Color", "Position")
    for i in range(vector.shape[0]):
        scalar = tex_voronoi(
            {**common, "Vector": vector[i], "Detail": detail[i],
             "Roughness": roughness[i], "Lacunarity": lacunarity[i]}, props, None)
        for key in keys:
            assert torch.allclose(field[key][i], scalar[key], atol=1e-12, rtol=1e-12), (
                feature, key, i, field[key][i], scalar[key])


@pytest.mark.parametrize("feature", ["F1", "DISTANCE_TO_EDGE"])
@pytest.mark.parametrize("socket", ["Detail", "Roughness", "Lacunarity"])
def test_spatial_fractal_controls_backward_is_finite_and_nonzero(feature, socket):
    # In particular, the former ``scale *= lacunarity`` update modified an
    # autograd-tracked tensor in-place and crashed backward for linked fields.
    vector = torch.tensor([[0.17, 0.31, 0.11], [0.62, 0.23, 0.44]],
                          dtype=torch.float64)
    values = {
        "Detail": torch.tensor([[1.25], [2.4]], dtype=torch.float64),
        "Roughness": torch.tensor([[0.45], [0.7]], dtype=torch.float64),
        "Lacunarity": torch.tensor([[1.7], [2.3]], dtype=torch.float64),
    }
    leaf = values[socket].clone().requires_grad_(True)
    values[socket] = leaf
    out = tex_voronoi(
        {"Vector": vector, "Scale": torch.tensor([1.0], dtype=torch.float64),
         "Randomness": torch.tensor([0.8], dtype=torch.float64), **values},
        {"voronoi_dimensions": "3D", "feature": feature,
         "distance": "EUCLIDEAN", "normalize": False}, None)["Distance"]
    out.sum().backward()
    assert leaf.grad is not None
    assert torch.isfinite(leaf.grad).all()
    assert leaf.grad.abs().sum().item() > 1e-8


# Bug #15: the F1/F2 min-search seeds with FLT_MAX (Blender), not a finite 8.0
# sentinel; Minkowski exponents < ~0.5 produce distances far above 8.
def test_minkowski_small_exponent_no_sentinel_saturation():
    torch.manual_seed(0)
    v = torch.rand(32, 32, 3, dtype=torch.float64)
    for feat in ("F1", "F2"):
        out = tex_voronoi({"Vector": v, "Scale": torch.tensor([5.0], dtype=torch.float64),
                           "Exponent": torch.tensor([0.2], dtype=torch.float64)},
                          {"voronoi_dimensions": "3D", "feature": feat,
                           "distance": "MINKOWSKI"}, None)
        d = out["Distance"]
        assert torch.isfinite(d).all()
        # True distances at exponent 0.2 reach ~100; the old sentinel clamped
        # everything to exactly 8.0 and zeroed the winning cell/position.
        assert not (d == 8.0).any()
        assert d.max().item() > 8.0
        # The winner bookkeeping must track real cells (Position not all-zero).
        assert (out["Position"].abs().sum(-1) > 0).float().mean().item() > 0.9


@pytest.mark.parametrize("feature", ["F1", "F2"])
def test_minkowski_small_exponent_matches_numpy_reference(feature):
    rng = np.random.default_rng(11)
    for p in rng.uniform(-3, 3, size=(40, 3)):
        out = _call(list(p), dim="3D", feature=feature, metric="MINKOWSKI",
                    scale=1.0, randomness=1.0, exponent=0.2)
        if feature == "F1":
            ref_d, _ = ref_f1(list(p), metric="MINKOWSKI", exponent=0.2)
        else:
            ref_d = ref_f2(list(p), metric="MINKOWSKI", exponent=0.2)
        assert out["Distance"].item() == pytest.approx(ref_d, rel=1e-9), (feature, p)


# Bug #16: 1D max_distance is (0.5 + 0.5*r) * (feature == F2 ? 2 : 1)
# (Cycles SVM voronoi.h:1189, EEVEE node_tex_voronoi_f2_1d).
def test_1d_normalize_max_distance_known_values():
    def dist_1d(w, feature):
        # A float64 Vector pins the field dtype (1D only reads W from it).
        return tex_voronoi(
            {"Vector": torch.zeros(3, dtype=torch.float64),
             "W": torch.tensor([w], dtype=torch.float64),
             "Scale": torch.tensor([1.0], dtype=torch.float64),
             "Randomness": torch.tensor([0.0], dtype=torch.float64),
             "Smoothness": torch.tensor([0.0], dtype=torch.float64)},
            {"voronoi_dimensions": "1D", "feature": feature,
             "distance": "EUCLIDEAN", "normalize": True}, None)["Distance"].item()

    # randomness=0 -> points on the integer lattice; at w=0.2: F1=0.2, F2=0.8.
    # max_distance: F1 -> 0.5, F2 -> 2*0.5 = 1.0.
    assert dist_1d(0.2, "F1") == pytest.approx(0.2 / 0.5, abs=1e-12)
    assert dist_1d(0.2, "F2") == pytest.approx(0.8 / 1.0, abs=1e-12)
    # SMOOTH_F1 keeps the un-doubled half (sm=0 -> plain F1 value).
    assert dist_1d(0.2, "SMOOTH_F1") == pytest.approx(0.2 / 0.5, abs=1e-12)


def test_1d_f2_normalize_stays_in_unit_range():
    w = torch.linspace(0.0, 10.0, 501, dtype=torch.float64).unsqueeze(-1)
    out = tex_voronoi({"W": w, "Scale": torch.tensor([1.0], dtype=torch.float64)},
                      {"voronoi_dimensions": "1D", "feature": "F2",
                       "distance": "EUCLIDEAN", "normalize": True}, None)
    d = out["Distance"]
    assert d.min().item() >= -1e-9
    assert d.max().item() <= 1.0 + 1e-9  # was up to ~1.42 with the missing /2


# Bug #20: SMOOTH_F1 dispatches per pixel (Blender fractal_voronoi_x_fx:
# ``feature == smooth_f1 && smoothness != 0``); sm==0 pixels evaluate plain F1.
def _mixed_grid(n=16):
    i = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    gx, gy = torch.meshgrid(i, i, indexing="ij")
    vec = torch.stack([gx, gy, torch.zeros_like(gx)], dim=-1)
    sm = (gx > 0.5).to(torch.float64)  # exact zeros and ones
    return vec, sm


def test_smooth_f1_mixed_smoothness_dispatches_per_pixel():
    vec, sm = _mixed_grid()
    args = {"Vector": vec, "Scale": torch.tensor([4.0], dtype=torch.float64),
            "Randomness": torch.tensor([0.0], dtype=torch.float64)}
    # randomness=0 puts exact distance ties on the grid diagonal, which the old
    # global dispatch turned into 0/0 = NaN for the sm==0 pixels.
    out = tex_voronoi({**args, "Smoothness": sm.unsqueeze(-1)},
                      {"voronoi_dimensions": "2D", "feature": "SMOOTH_F1",
                       "distance": "EUCLIDEAN"}, None)
    for k in ("Distance", "Color", "Position"):
        assert torch.isfinite(out[k]).all(), k

    f1 = tex_voronoi(args, {"voronoi_dimensions": "2D", "feature": "F1",
                            "distance": "EUCLIDEAN"}, None)
    smooth = tex_voronoi({**args, "Smoothness": torch.tensor([1.0], dtype=torch.float64)},
                         {"voronoi_dimensions": "2D", "feature": "SMOOTH_F1",
                          "distance": "EUCLIDEAN"}, None)
    flat = sm == 0
    for k in ("Distance", "Color", "Position"):
        assert torch.equal(out[k][flat], f1[k][flat]), k       # sm==0 -> plain F1
        assert torch.equal(out[k][~flat], smooth[k][~flat]), k  # sm!=0 -> smooth


def test_smooth_f1_mixed_smoothness_grads_clean():
    vec, sm = _mixed_grid()
    vec = vec.clone().requires_grad_(True)
    sm_leaf = sm.unsqueeze(-1).clone().requires_grad_(True)
    out = tex_voronoi({"Vector": vec, "Scale": torch.tensor([4.0], dtype=torch.float64),
                       "Randomness": torch.tensor([1.0], dtype=torch.float64),
                       "Smoothness": sm_leaf},
                      {"voronoi_dimensions": "2D", "feature": "SMOOTH_F1",
                       "distance": "EUCLIDEAN"}, None)
    (out["Distance"].sum() + out["Color"].sum()).backward()
    # The old code sent every pixel through /sm, so a single sm==0 pixel made
    # DivBackward emit 0/0 and poisoned *all* gradients.
    assert torch.isfinite(vec.grad).all()
    assert torch.isfinite(sm_leaf.grad).all()
    # F1 does not depend on Smoothness: exact zero subgradient at sm==0 pixels.
    assert (sm_leaf.grad[(sm == 0)] == 0).all()
    assert vec.grad.abs().sum().item() > 0


# --------------------------------------------------------------------------- #
# (b) gradcheck on the differentiable Distance output (float64, CPU)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dim", ["2D", "3D"])
@pytest.mark.parametrize("metric", ["EUCLIDEAN", "MANHATTAN"])
def test_gradcheck_distance_wrt_vector(dim, metric):
    # Coordinates chosen well inside a cell so the F1 winner is stable (the
    # distance is then a smooth function of the coordinate).
    n = 3 if dim == "3D" else 2
    base = torch.tensor([[0.37, 0.41, 0.23][:n], [0.62, 0.18, 0.55][:n]], dtype=torch.float64)
    if dim == "2D":
        base = torch.cat([base, torch.zeros(base.shape[0], 1, dtype=torch.float64)], dim=-1)
    base = base.requires_grad_(True)

    def f(vec):
        return tex_voronoi({"Vector": vec, "Scale": torch.tensor([1.0], dtype=torch.float64),
                            "Randomness": torch.tensor([1.0], dtype=torch.float64),
                            "Exponent": torch.tensor([2.0], dtype=torch.float64)},
                           {"voronoi_dimensions": dim, "feature": "F1",
                            "distance": metric}, None)["Distance"]

    assert torch.autograd.gradcheck(f, (base,), eps=1e-6, atol=1e-5)


def test_gradcheck_distance_wrt_randomness():
    v = torch.tensor([[0.37, 0.41, 0.23]], dtype=torch.float64)
    r = torch.tensor([0.6], dtype=torch.float64, requires_grad=True)

    def f(rand):
        return tex_voronoi({"Vector": v, "Scale": torch.tensor([1.0], dtype=torch.float64),
                            "Randomness": rand},
                           {"voronoi_dimensions": "3D", "feature": "F1",
                            "distance": "EUCLIDEAN"}, None)["Distance"]

    assert torch.autograd.gradcheck(f, (r,), eps=1e-6, atol=1e-5)


def test_gradcheck_smooth_f1():
    v = torch.tensor([[0.4, 0.5, 0.0]], dtype=torch.float64, requires_grad=True)

    def f(vec):
        return tex_voronoi({"Vector": vec, "Scale": torch.tensor([1.0], dtype=torch.float64),
                            "Randomness": torch.tensor([1.0], dtype=torch.float64),
                            "Smoothness": torch.tensor([1.0], dtype=torch.float64)},
                           {"voronoi_dimensions": "2D", "feature": "SMOOTH_F1",
                            "distance": "EUCLIDEAN"}, None)["Distance"]

    assert torch.autograd.gradcheck(f, (v,), eps=1e-6, atol=1e-4)


def test_gradcheck_minkowski_small_exponent_wrt_vector():
    # Bug #15 regression: distances > 8 must flow through the FLT_MAX-seeded
    # min-search (the seed is a constant and must never win selection).
    base = torch.tensor([[0.37, 0.41, 0.23], [0.62, 0.18, 0.55]],
                        dtype=torch.float64, requires_grad=True)

    def f(vec):
        return tex_voronoi({"Vector": vec, "Scale": torch.tensor([1.0], dtype=torch.float64),
                            "Randomness": torch.tensor([1.0], dtype=torch.float64),
                            "Exponent": torch.tensor([0.3], dtype=torch.float64)},
                           {"voronoi_dimensions": "3D", "feature": "F1",
                            "distance": "MINKOWSKI"}, None)["Distance"]

    with torch.no_grad():
        assert f(base).max().item() > 8.0  # genuinely past the old sentinel
    assert torch.autograd.gradcheck(f, (base,), eps=1e-6, atol=1e-4)


def test_gradcheck_smooth_f1_mixed_smoothness_wrt_vector():
    # Bug #20 regression: a field mixing sm==0 (F1 branch) and sm!=0 (smooth
    # branch) pixels must have a clean, gradcheck-exact Vector gradient.
    base = torch.tensor([[0.37, 0.41, 0.0], [0.62, 0.18, 0.0], [0.15, 0.72, 0.0]],
                        dtype=torch.float64, requires_grad=True)
    sm = torch.tensor([[0.0], [0.6], [1.0]], dtype=torch.float64)

    def f(vec):
        return tex_voronoi({"Vector": vec, "Scale": torch.tensor([1.0], dtype=torch.float64),
                            "Randomness": torch.tensor([1.0], dtype=torch.float64),
                            "Smoothness": sm},
                           {"voronoi_dimensions": "2D", "feature": "SMOOTH_F1",
                            "distance": "EUCLIDEAN"}, None)["Distance"]

    assert torch.autograd.gradcheck(f, (base,), eps=1e-6, atol=1e-4)


def test_color_is_piecewise_constant_no_coord_grad():
    # The Color output is a hard hash of the (integer) winning cell, so it is
    # piecewise-constant in the coordinate -> it detaches from the Vector graph
    # (no useful coordinate gradient, by design / no smooth surrogate). Distance,
    # by contrast, stays connected.
    v = torch.tensor([0.37, 0.41, 0.23], dtype=torch.float64, requires_grad=True)
    out = tex_voronoi({"Vector": v, "Scale": torch.tensor([1.0], dtype=torch.float64),
                       "Randomness": torch.tensor([1.0], dtype=torch.float64)},
                      {"voronoi_dimensions": "3D", "feature": "F1",
                       "distance": "EUCLIDEAN"}, None)
    assert out["Color"].requires_grad is False
    assert out["Distance"].requires_grad is True


# --------------------------------------------------------------------------- #
# (c) EEVEE alignment (bpy; run centrally). Blender's hash is reproduced exactly,
#     so the match is analytic-grade -> atol <= 5e-3.
# --------------------------------------------------------------------------- #
def _isock(node, identifier):
    return next(s for s in node.inputs if s.identifier == identifier)


def _osock(node, identifier):
    return next(s for s in node.outputs if s.identifier == identifier)


def _build_voronoi(dimensions, feature, metric, scale, output_name,
                   normalize=False, randomness=1.0, detail=0.0,
                   exponent=None, link_w=False, smoothness_step=None):
    """TexCoord.Generated -> Voronoi.Vector; chosen output -> Emission -> Output.

    ``exponent`` sets the Minkowski exponent socket; ``link_w`` drives W from
    ``Generated.x`` (1D/4D coverage); ``smoothness_step`` links Smoothness to
    ``Generated.x > threshold`` — a spatially-varying field of exact 0s and 1s.
    """

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        vor = nt.nodes.new("ShaderNodeTexVoronoi")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        vor.voronoi_dimensions = dimensions
        vor.feature = feature
        vor.distance = metric
        vor.normalize = normalize
        nt.links.new(tc.outputs["Generated"], _isock(vor, "Vector"))
        _isock(vor, "Scale").default_value = scale
        _isock(vor, "Randomness").default_value = randomness
        _isock(vor, "Detail").default_value = detail
        if exponent is not None:
            _isock(vor, "Exponent").default_value = exponent
        if link_w or smoothness_step is not None:
            sep = nt.nodes.new("ShaderNodeSeparateXYZ")
            nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
            if link_w:
                nt.links.new(sep.outputs["X"], _isock(vor, "W"))
            if smoothness_step is not None:
                gt = nt.nodes.new("ShaderNodeMath")
                gt.operation = "GREATER_THAN"
                gt.inputs[1].default_value = smoothness_step
                nt.links.new(sep.outputs["X"], gt.inputs[0])
                nt.links.new(gt.outputs["Value"], _isock(vor, "Smoothness"))
        nt.links.new(_osock(vor, output_name), emit.inputs["Color"])
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return build


@pytest.mark.bpy
@pytest.mark.parametrize(
    "dimensions,feature,metric,output_name,normalize,detail",
    [
        ("2D", "F1", "EUCLIDEAN", "Distance", False, 0.0),
        ("3D", "F1", "EUCLIDEAN", "Color", False, 0.0),
        ("3D", "F1", "MANHATTAN", "Distance", False, 0.0),
        ("3D", "F1", "CHEBYCHEV", "Distance", False, 0.0),
        ("3D", "F2", "EUCLIDEAN", "Distance", False, 0.0),
        ("3D", "SMOOTH_F1", "EUCLIDEAN", "Color", False, 0.0),
        ("2D", "DISTANCE_TO_EDGE", "EUCLIDEAN", "Distance", False, 0.0),
        ("2D", "N_SPHERE_RADIUS", "EUCLIDEAN", "Radius", False, 0.0),
        ("3D", "F1", "EUCLIDEAN", "Distance", True, 0.0),  # normalize
        ("3D", "F1", "EUCLIDEAN", "Color", False, 3.0),    # fractal Detail
        ("2D", "F1", "EUCLIDEAN", "Position", False, 0.0),
        ("1D", "F1", "EUCLIDEAN", "Color", False, 0.0),
    ],
)
def test_voronoi_alignment(dimensions, feature, metric, output_name, normalize, detail):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    mat = make_material(_build_voronoi(dimensions, feature, metric, 5.0,
                                       output_name, normalize, 1.0, detail))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    m = 2  # crop the AA border (partial-coverage edge pixels)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    # The PCG/lookup3 hash and full geometry match EEVEE 5.0 bit-for-bit, so the
    # only residual is float32 rounding plus isolated cell-boundary pixels.
    assert max_diff <= 5e-3, (
        f"{dimensions} {feature} {metric} {output_name} norm={normalize} "
        f"detail={detail}: interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )


@pytest.mark.bpy
@pytest.mark.parametrize(
    "dimensions,feature,metric,output_name,normalize,randomness,extra",
    [
        # Bug #15: Minkowski exponent 0.2 -> true distances reach ~100, far past
        # the old 8.0 sentinel (which rendered a flat saturated field).
        ("3D", "F1", "MINKOWSKI", "Distance", True, 1.0, {"exponent": 0.2}),
        ("3D", "F2", "MINKOWSKI", "Distance", True, 1.0, {"exponent": 0.2}),
        # Bug #16: 1D F2 normalize divides by the doubled max_distance.
        ("1D", "F2", "EUCLIDEAN", "Distance", True, 1.0, {"link_w": True}),
        # Bug #20: Smoothness linked to a 0/1 step field. randomness=0 places
        # exact distance ties on the diagonal, which the old global dispatch
        # turned into NaN; EEVEE evaluates plain F1 on the sm==0 half.
        ("2D", "SMOOTH_F1", "EUCLIDEAN", "Distance", False, 0.0,
         {"smoothness_step": 0.5}),
        ("2D", "SMOOTH_F1", "EUCLIDEAN", "Distance", False, 1.0,
         {"smoothness_step": 0.5}),
    ],
)
def test_voronoi_alignment_bugfix_configs(dimensions, feature, metric, output_name,
                                          normalize, randomness, extra):
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    scale = 4.0 if feature == "SMOOTH_F1" else 5.0  # int scale -> exact ties
    mat = make_material(_build_voronoi(dimensions, feature, metric, scale,
                                       output_name, normalize, randomness, 0.0,
                                       **extra))
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)

    assert ref.shape == ours.shape == (RES, RES, 3)
    assert np.isfinite(ours).all()  # the old SMOOTH_F1 dispatch emitted NaNs
    m = 2  # crop the AA border (partial-coverage edge pixels)
    o, r = ours[m:-m, m:-m], ref[m:-m, m:-m]
    max_diff = float(np.abs(o - r).max())
    assert max_diff <= 5e-3, (
        f"{dimensions} {feature} {metric} {output_name} norm={normalize} "
        f"rand={randomness} {extra}: interior max diff {max_diff}; "
        f"ours[c]={ours[RES // 2, RES // 2]} ref[c]={ref[RES // 2, RES // 2]}"
    )


@pytest.mark.bpy
def test_voronoi_linked_fractal_control_fields_align():
    # Generated.x drives all three fractal controls with different affine
    # ranges. This catches both element-zero collapse and a global recurrence.
    from diff_bpy.engine import execute
    from diff_bpy.oracle import make_material, render_material
    from diff_bpy.render import render_value_preview
    from diff_bpy.trace import trace_material

    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        vor = nt.nodes.new("ShaderNodeTexVoronoi")
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        def affine(multiplier, addend):
            node = nt.nodes.new("ShaderNodeMath")
            node.operation = "MULTIPLY_ADD"
            node.inputs[1].default_value = multiplier
            node.inputs[2].default_value = addend
            nt.links.new(sep.outputs["X"], node.inputs[0])
            return node.outputs[0]

        vor.voronoi_dimensions = "3D"
        vor.feature = "F1"
        vor.distance = "EUCLIDEAN"
        _isock(vor, "Scale").default_value = 4.0
        _isock(vor, "Randomness").default_value = 0.8
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(tc.outputs["Generated"], _isock(vor, "Vector"))
        nt.links.new(affine(3.0, 0.0), _isock(vor, "Detail"))
        nt.links.new(affine(0.7, 0.1), _isock(vor, "Roughness"))
        nt.links.new(affine(1.5, 1.25), _isock(vor, "Lacunarity"))
        nt.links.new(_osock(vor, "Distance"), emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    mat = make_material(build)
    ir, store = trace_material(mat)
    ctx = make_plane_context(res=RES)
    ours = render_value_preview(execute(ir, store, ctx), ctx).detach().cpu().numpy()
    ref = render_material(mat, CFG)
    m = 2
    max_diff = float(np.abs(ours[m:-m, m:-m] - ref[m:-m, m:-m]).max())
    assert max_diff <= 5e-3, f"linked fractal controls: max diff {max_diff}"
