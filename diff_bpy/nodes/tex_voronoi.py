# Adapted for PyTorch by the diff-bpy authors from Blender shader code and data.
# Cycles portions copyright 2011-2022 Blender Foundation (Apache-2.0).
# Voronoi portions copyright (c) 2013 Inigo Quilez (MIT).
# See THIRD_PARTY_NOTICES.md and LICENSES/ for upstream notices and terms.

"""Voronoi Texture node (``ShaderNodeTexVoronoi``).

Reproduces Blender 5.0's procedural Voronoi (Worley) texture (EEVEE / Cycles) in
pure torch, so the result stays differentiable in the continuous
texture-coordinate input.

Pipeline (matching ``blenlib/intern/noise.cc`` -> the ``voronoi_*`` functions
used by the GPU/OSL/SVM backends):

1. The texture coordinate (``inputs["Vector"]`` if linked, else ``ctx.generated``)
   is scaled by ``Scale``. ``voronoi_dimensions`` (1D/2D/3D/4D) selects which axes
   are used; ``W`` supplies the extra coordinate for 1D / 4D.
2. The coordinate is split into ``cell = floor(p)`` and ``local = p - cell``. For
   every neighbouring cell in the 3^dim (or 5^dim for SMOOTH/EDGE/RADIUS) window,
   a feature point is placed at ``offset + randomness * hash(cell + offset)`` and
   the distance from ``local`` to that point is measured under the chosen metric.
3. ``feature`` picks what is reported: F1 (nearest), F2 (2nd nearest), SMOOTH_F1
   (a soft-min blend), DISTANCE_TO_EDGE (half-distance to the nearest cell border),
   N_SPHERE_RADIUS (radius of the largest empty sphere at the F1 point).
4. ``distance`` is the metric: EUCLIDEAN / MANHATTAN / CHEBYCHEV / MINKOWSKI.
5. Outputs: ``Distance`` (the metric value), ``Color`` (a decorrelated hash of the
   winning cell), ``Position`` (the winning point's coordinate, divided back by
   Scale), ``W`` (the winning w-coordinate / Scale, 1D & 4D only), ``Radius``.
   ``normalize`` rescales Distance / Radius into ``[0, 1]``.

The integer/float hashing (Jenkins ``lookup3`` over the reinterpreted float bits)
follows Blender exactly: the cell coordinate's float bit-pattern is fed to
``hash_uint*`` and divided by ``0xFFFFFFFF`` to land in ``[0, 1)``. Hashing uses
int64 with explicit ``& 0xffffffff`` masking to emulate uint32 wraparound.

Differentiability: the cell-point placement is a piecewise-constant function of
the coordinate (the chosen cell/offset is held constant between cell crossings),
but the *distance* to each point is a smooth function of ``local`` (hence of the
Vector input) and of ``Randomness`` / ``Exponent`` / ``Smoothness``. So
``Distance``/``Position``/``Radius`` are differentiable w.r.t. the Vector input
and those continuous params almost everywhere (non-differentiable on the
measure-zero set where the F1/F2 winner switches, and at metric kinks --
no smooth surrogate per the design). ``Color`` is piecewise-constant (a hard
per-pixel hash select), so it carries no useful coordinate gradient.

Render-time divergence from EEVEE is expected for any noise texture: the GPU
evaluates the same algorithm in 32-bit float, so the float bit-hash and the
distance accumulation round slightly differently from this path. The
hash-select winner can also flip on the exact cell boundary, producing isolated
disagreeing pixels in ``Color`` / ``Distance``. Measured max diff is recorded in
the test/doc.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register

_UINT32 = 0xFFFFFFFF
# Blender's hash_uint_to_float divisor (uint32 max). float64-exact.
_UINT32_INV = 1.0 / float(_UINT32)
# PCG output divisor: hash_int*_to_vec* mask with 0x7fffffff and scale by 1/that.
_INT31_MAX = 0x7FFFFFFF
_INT31_INV = 1.0 / float(_INT31_MAX)
_PCG_MUL = 1664525
_PCG_ADD = 1013904223


# ===========================================================================
# 1D cell hashing: Jenkins lookup3 over the float bit-pattern.
# Blender 5.0's 1D Voronoi keeps the float hash (there is no 1-int PCG variant),
# while 2D/3D/4D switched to the PCG integer hash (verified against EEVEE 5.0).
# Reuse the lookup3 primitives the Noise node already validates bit-for-bit.
# ===========================================================================
from diff_bpy.nodes.tex_noise import hash_uint2  # noqa: E402


def _final_lookup3(a, b, c):
    """Bob Jenkins lookup3 ``final`` mix (uint32 via int64 + 0xffffffff masks)."""
    def rot(x, k):
        return ((x << k) | (x >> (32 - k))) & _UINT32
    c = c ^ b; c = (c - rot(b, 14)) & _UINT32
    a = a ^ c; a = (a - rot(c, 11)) & _UINT32
    b = b ^ a; b = (b - rot(a, 25)) & _UINT32
    c = c ^ b; c = (c - rot(b, 16)) & _UINT32
    a = a ^ c; a = (a - rot(c, 4)) & _UINT32
    b = b ^ a; b = (b - rot(a, 14)) & _UINT32
    c = c ^ b; c = (c - rot(b, 24)) & _UINT32
    return c


def _seed1(template):
    return torch.full_like(template, (0xDEADBEEF + (1 << 2) + 13) & _UINT32)


def _hash_uint1(kx):
    """Single-argument lookup3 (Blender ``hash_uint``: a=seed+kx, b=c=seed)."""
    s = _seed1(kx)
    a = (s + kx) & _UINT32
    return _final_lookup3(a, s.clone(), s.clone())


def _float_as_uint(x: torch.Tensor) -> torch.Tensor:
    """Reinterpret a float's 32-bit pattern as a uint32 (Blender ``float_as_uint``)."""
    x32 = x.to(torch.float32).contiguous()
    return x32.view(torch.int32).to(torch.int64) & _UINT32


def _u2f(h: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """uint32 lookup3 hash -> float in ``[0, 1]`` (Blender ``hash_uint_to_float``)."""
    return h.to(like.dtype) * _UINT32_INV


def _h1f(x):
    return _u2f(_hash_uint1(_float_as_uint(x)), x)


def _h2f(x, y):
    return _u2f(hash_uint2(_float_as_uint(x), _float_as_uint(y)), x)


# 1D float-hash -> float3 color (Blender ``hash_float_to_vec3``).
def _hash1_to_3(x):
    one = torch.ones_like(x)
    two = one + 1.0
    return _h1f(x), _h2f(x, one), _h2f(x, two)


# ===========================================================================
# 2D/3D/4D cell hashing: PCG int hash (JCGT 2020), Blender ``hash_pcg{2,3,4}d_i``.
# Implemented with int32 tensors so the multiply wraps mod 2^32 and ``>>`` is the
# arithmetic shift, exactly matching the GLSL/OSL signed-int formulation.
# ===========================================================================
def _to_i32(x):
    return torch.floor(x).to(torch.int32) if x.is_floating_point() else x.to(torch.int32)


def _pcg2d(vx, vy):
    M, A = _PCG_MUL, _PCG_ADD
    vx = vx * M + A; vy = vy * M + A
    vx = vx + vy * M; vy = vy + vx * M
    vx = vx ^ (vx >> 16); vy = vy ^ (vy >> 16)
    vx = vx + vy * M; vy = vy + vx * M
    return vx, vy


def _pcg3d(vx, vy, vz):
    M, A = _PCG_MUL, _PCG_ADD
    vx = vx * M + A; vy = vy * M + A; vz = vz * M + A
    vx = vx + vy * vz; vy = vy + vz * vx; vz = vz + vx * vy
    vx = vx ^ (vx >> 16); vy = vy ^ (vy >> 16); vz = vz ^ (vz >> 16)
    vx = vx + vy * vz; vy = vy + vz * vx; vz = vz + vx * vy
    return vx, vy, vz


def _pcg4d(vx, vy, vz, vw):
    M, A = _PCG_MUL, _PCG_ADD
    vx = vx * M + A; vy = vy * M + A; vz = vz * M + A; vw = vw * M + A
    vx = vx + vy * vw; vy = vy + vz * vx; vz = vz + vx * vy; vw = vw + vy * vz
    vx = vx ^ (vx >> 16); vy = vy ^ (vy >> 16); vz = vz ^ (vz >> 16); vw = vw ^ (vw >> 16)
    vx = vx + vy * vw; vy = vy + vz * vx; vz = vz + vx * vy; vw = vw + vy * vz
    return vx, vy, vz, vw


def _i2f(h: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """PCG int -> float in ``[0, 1]`` (Blender ``float(h & 0x7fffffff) / 0x7fffffff``)."""
    return (h & _INT31_MAX).to(like.dtype) * _INT31_INV


def _hash_int2_to_vec2(x, y, like):
    hx, hy = _pcg2d(_to_i32(x), _to_i32(y))
    return _i2f(hx, like), _i2f(hy, like)


def _hash_int3_to_vec3(x, y, z, like):
    hx, hy, hz = _pcg3d(_to_i32(x), _to_i32(y), _to_i32(z))
    return _i2f(hx, like), _i2f(hy, like), _i2f(hz, like)


def _hash_int4_to_vec4(x, y, z, w, like):
    hx, hy, hz, hw = _pcg4d(_to_i32(x), _to_i32(y), _to_i32(z), _to_i32(w))
    return _i2f(hx, like), _i2f(hy, like), _i2f(hz, like), _i2f(hw, like)


def _hash_int2_to_vec3(x, y, like):
    # Blender: hash_int2_to_vec3(k) = hash_int3_to_vec3(int3(k.x, k.y, 0)).
    zero = torch.zeros_like(_to_i32(x))
    return _hash_int3_to_vec3(_to_i32(x), _to_i32(y), zero, like)


def _hash_int4_to_vec3(x, y, z, w, like):
    a, b, c, _ = _hash_int4_to_vec4(x, y, z, w, like)
    return a, b, c


# --------------------------------------------------------------------------- #
# Distance metrics (Blender ``voronoi_distance``).
# --------------------------------------------------------------------------- #
def _metric(diff, metric, exponent):
    """``diff`` is a list of per-axis (a-b) tensors. Returns the scalar distance."""
    if metric == "EUCLIDEAN":
        return torch.sqrt(sum(d * d for d in diff))
    if metric == "MANHATTAN":
        return sum(d.abs() for d in diff)
    if metric == "CHEBYCHEV":
        out = diff[0].abs()
        for d in diff[1:]:
            out = torch.maximum(out, d.abs())
        return out
    if metric == "MINKOWSKI":
        e = exponent
        s = sum(d.abs().pow(e) for d in diff)
        return s.pow(1.0 / e)
    raise NotImplementedError(f"ShaderNodeTexVoronoi distance {metric!r} not implemented")


def _smoothstep(x):
    """Hermite smoothstep on a clamped [0,1] input (Blender ``smoothstep``)."""
    t = x.clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _huge(like: torch.Tensor) -> torch.Tensor:
    """Min-search seed: the dtype's max (Blender ``FLT_MAX``), grad-free."""
    return torch.full_like(like, torch.finfo(like.dtype).max)


# --------------------------------------------------------------------------- #
# Neighbourhood iterators. ``base`` is the cell index per axis (floats), the
# loops enumerate integer offsets exactly like Blender's nested ``for`` loops.
# --------------------------------------------------------------------------- #
def _offsets(dim, radius):
    """All integer offset tuples in [-radius, radius]^dim (row-major like Blender)."""
    rng = range(-radius, radius + 1)
    if dim == 1:
        return [(i,) for i in rng]
    if dim == 2:
        return [(i, j) for j in rng for i in rng]
    if dim == 3:
        return [(i, j, k) for k in rng for j in rng for i in rng]
    return [(i, j, k, u) for u in rng for k in rng for j in rng for i in rng]


def _cell_hash(dim, cell):
    """Per-axis random offsets in [0,1] for one cell (the point-jitter hash).

    Blender 5.0: 1D uses the float lookup3 hash; 2D/3D/4D use the PCG int hash.
    """
    like = cell[0]
    if dim == 1:
        return (_h1f(cell[0]),)
    if dim == 2:
        return _hash_int2_to_vec2(cell[0], cell[1], like)
    if dim == 3:
        return _hash_int3_to_vec3(cell[0], cell[1], cell[2], like)
    return _hash_int4_to_vec4(cell[0], cell[1], cell[2], cell[3], like)


def _color_hash(dim, cell):
    """Decorrelated [0,1]^3 color for one cell (the color hash).

    Blender 5.0: 1D uses ``hash_float_to_vec3``; 2D/3D/4D use ``hash_int*_to_vec3``.
    """
    like = cell[0]
    if dim == 1:
        return _hash1_to_3(cell[0])
    if dim == 2:
        return _hash_int2_to_vec3(cell[0], cell[1], like)
    if dim == 3:
        return _hash_int3_to_vec3(cell[0], cell[1], cell[2], like)
    return _hash_int4_to_vec3(cell[0], cell[1], cell[2], cell[3], like)


# --------------------------------------------------------------------------- #
# F1 / F2 / Smooth-F1: scan a 3^dim window of cells.
# --------------------------------------------------------------------------- #
def _voronoi_f1_f2(dim, local, cell, metric, exponent, randomness, want_f2):
    """Return dict with F1 (and optionally F2) distance, position, target cell."""
    # Blender seeds the nearest-distance search with FLT_MAX (noise.cc / SVM /
    # OSL / EEVEE GLSL all use ``minDistance = FLT_MAX``). A finite sentinel
    # such as 8.0 would beat real Minkowski distances (exponent < ~0.5 exceeds
    # 8) and saturate the outputs. The init is a constant (no grad) and can
    # never win selection against any finite candidate distance.
    big = _huge(local[0])
    minDist = big
    minDist2 = big.clone()
    # winning point position and target cell, per axis
    targetPos = [torch.zeros_like(local[0]) for _ in range(dim)]
    targetCell = [torch.zeros_like(cell[0]) for _ in range(dim)]
    targetPos2 = [torch.zeros_like(local[0]) for _ in range(dim)]
    targetCell2 = [torch.zeros_like(cell[0]) for _ in range(dim)]

    for offset in _offsets(dim, 1):
        nb_cell = [cell[a] + float(offset[a]) for a in range(dim)]
        ch = _cell_hash(dim, nb_cell)
        point = [float(offset[a]) + randomness * ch[a] for a in range(dim)]
        diff = [point[a] - local[a] for a in range(dim)]
        dist = _metric(diff, metric, exponent)

        is_new = dist < minDist
        # F2 bookkeeping: a new F1 demotes the old F1 to F2 (Blender's order).
        is_second = (~is_new) & (dist < minDist2)
        if want_f2:
            # demote current F1 -> F2 when a strictly-smaller distance arrives
            minDist2 = torch.where(is_new, minDist, minDist2)
            for a in range(dim):
                targetPos2[a] = torch.where(is_new, targetPos[a], targetPos2[a])
                targetCell2[a] = torch.where(is_new, targetCell[a], targetCell2[a])
            # otherwise a between-the-two distance becomes the new F2
            minDist2 = torch.where(is_second, dist, minDist2)
            for a in range(dim):
                targetPos2[a] = torch.where(is_second, point[a], targetPos2[a])
                targetCell2[a] = torch.where(is_second, nb_cell[a], targetCell2[a])

        minDist = torch.where(is_new, dist, minDist)
        for a in range(dim):
            targetPos[a] = torch.where(is_new, point[a], targetPos[a])
            targetCell[a] = torch.where(is_new, nb_cell[a], targetCell[a])

    out = {"dist": minDist, "pos": targetPos, "cell": targetCell}
    if want_f2:
        out.update({"dist2": minDist2, "pos2": targetPos2, "cell2": targetCell2})
    return out


def _voronoi_smooth_f1(dim, local, cell, metric, exponent, randomness, smoothness):
    """Smooth-min F1 (Blender ``voronoi_smooth_f1``): soft-min over a 5^dim window.

    Accumulates distance, color and position with the smooth-min weight ``h``
    (from ``smoothstep``) and Blender's correction term. The very first cell uses
    ``h = 1`` (initialisation), matching ``h == -1 ? 1 : smoothstep(...)``.

    Pixels with ``smoothness == 0`` are routed to plain F1 by the caller
    (``_octave``); the double-where divisor guard below keeps this branch
    NaN-free in forward *and* backward for those masked-out pixels (the 0/0 in
    the ``h`` division would otherwise poison gradients through the outer
    ``torch.where``).
    """
    sm = smoothness
    sm_safe = torch.where(sm == 0, torch.ones_like(sm), sm)
    smoothDist = torch.zeros_like(local[0])
    smoothColor = [torch.zeros_like(local[0]) for _ in range(3)]
    smoothPos = [torch.zeros_like(local[0]) for _ in range(dim)]

    for n, offset in enumerate(_offsets(dim, 2)):
        nb_cell = [cell[a] + float(offset[a]) for a in range(dim)]
        ch = _cell_hash(dim, nb_cell)
        point = [float(offset[a]) + randomness * ch[a] for a in range(dim)]
        diff = [point[a] - local[a] for a in range(dim)]
        dist = _metric(diff, metric, exponent)

        if n == 0:
            h = torch.ones_like(dist)  # h == -1 -> 1 on the first iteration
        else:
            h = _smoothstep(0.5 + 0.5 * (smoothDist - dist) / sm_safe)
        correctionFactor = sm * h * (1.0 - h)
        smoothDist = _mix(smoothDist, dist, h) - correctionFactor
        correctionFactor = correctionFactor / (1.0 + 3.0 * sm)
        col = _color_hash(dim, nb_cell)
        for a in range(3):
            smoothColor[a] = _mix(smoothColor[a], col[a], h) - correctionFactor
        for a in range(dim):
            smoothPos[a] = _mix(smoothPos[a], point[a], h) - correctionFactor

    return {"dist": smoothDist, "color": smoothColor, "pos": smoothPos}


def _mix(a, b, t):
    return a * (1.0 - t) + b * t


# --------------------------------------------------------------------------- #
# Distance to edge & N-sphere radius (need a 5^dim window).
# --------------------------------------------------------------------------- #
def _voronoi_distance_to_edge(dim, local, cell, randomness):
    """Half-distance to the nearest Voronoi edge (Blender ``voronoi_distance_to_edge``).

    First find F1 over a 3^dim window (Euclidean used internally as Blender does
    for the edge geometry), then over a 5^dim window take the min of the
    perpendicular bisector distance between F1's point and every other point.
    """
    big = _huge(local[0])  # Blender: minDistance = FLT_MAX
    # vectorToClosest: F1 point - local, found over a 3^dim window (Blender's
    # optimized -1..1 scan). Distance is squared-Euclidean (only for ranking).
    minDist = big.clone()
    vecToClosest = [torch.zeros_like(local[0]) for _ in range(dim)]
    for offset in _offsets(dim, 1):
        nb_cell = [cell[a] + float(offset[a]) for a in range(dim)]
        ch = _cell_hash(dim, nb_cell)
        vec = [float(offset[a]) + randomness * ch[a] - local[a] for a in range(dim)]
        dist = sum(v * v for v in vec)  # squared Euclidean
        is_new = dist < minDist
        minDist = torch.where(is_new, dist, minDist)
        for a in range(dim):
            vecToClosest[a] = torch.where(is_new, vec[a], vecToClosest[a])

    # Min over the same 3^dim window of the perpendicular-bisector distance
    # between the closest point and every other point (the cell edge).
    minEdgeDist = big.clone()
    for offset in _offsets(dim, 1):
        nb_cell = [cell[a] + float(offset[a]) for a in range(dim)]
        ch = _cell_hash(dim, nb_cell)
        vec = [float(offset[a]) + randomness * ch[a] - local[a] for a in range(dim)]
        perp = [vec[a] - vecToClosest[a] for a in range(dim)]  # perpendicularToEdge
        perp_sq = sum(p * p for p in perp)
        not_same = perp_sq > 1e-4  # Blender's 0.0001 guard against the same point
        # dot(midpoint, normalize(perp)); midpoint = 0.5*(vecToClosest + vec).
        mid = [0.5 * (vecToClosest[a] + vec[a]) for a in range(dim)]
        dot = sum(mid[a] * perp[a] for a in range(dim))
        denom = torch.sqrt(perp_sq.clamp(min=1e-30))
        edge_dist = dot / denom
        cand = torch.where(not_same, torch.minimum(minEdgeDist, edge_dist), minEdgeDist)
        minEdgeDist = cand
    return minEdgeDist


def _voronoi_n_sphere_radius(dim, local, cell, randomness):
    """Radius of the largest empty n-sphere at the F1 point (Blender ``..._radius``).

    Find F1 over a 3^dim window, then scan again for the closest *other* point to
    F1's point; the radius is half that separation.
    """
    big = _huge(local[0])  # Blender: minDistance = FLT_MAX
    minDist = big.clone()
    closestPoint = [torch.zeros_like(local[0]) for _ in range(dim)]
    closestOffset = [torch.zeros_like(local[0]) for _ in range(dim)]
    for offset in _offsets(dim, 1):
        nb_cell = [cell[a] + float(offset[a]) for a in range(dim)]
        ch = _cell_hash(dim, nb_cell)
        point = [randomness * ch[a] for a in range(dim)]  # within-cell position
        dvec = [float(offset[a]) + point[a] - local[a] for a in range(dim)]
        dist = sum(d * d for d in dvec)
        is_new = dist < minDist
        minDist = torch.where(is_new, dist, minDist)
        for a in range(dim):
            closestPoint[a] = torch.where(is_new, point[a], closestPoint[a])
            closestOffset[a] = torch.where(is_new, torch.full_like(local[0], float(offset[a])), closestOffset[a])

    minDist2 = big.clone()
    closestPointToClosest = [torch.zeros_like(local[0]) for _ in range(dim)]
    for offset in _offsets(dim, 1):
        if all(offset[a] == 0 for a in range(dim)):
            continue  # skip the closest point itself (Blender's i==0 && ... guard)
        nb_cell = [cell[a] + closestOffset[a] + float(offset[a]) for a in range(dim)]
        ch = _cell_hash(dim, nb_cell)
        point = [closestOffset[a] + float(offset[a]) + randomness * ch[a] for a in range(dim)]
        dvec = [point[a] - (closestOffset[a] + closestPoint[a]) for a in range(dim)]
        dist = sum(d * d for d in dvec)
        is_new = dist < minDist2
        minDist2 = torch.where(is_new, dist, minDist2)
        for a in range(dim):
            closestPointToClosest[a] = torch.where(is_new, point[a], closestPointToClosest[a])

    sep = [closestPointToClosest[a] - (closestOffset[a] + closestPoint[a]) for a in range(dim)]
    radius = torch.sqrt(sum(s * s for s in sep).clamp(min=0.0)) * 0.5
    return radius


# --------------------------------------------------------------------------- #
# Single octave: dispatch a feature to (distance, color[3], position[dim]) in the
# *scaled* coordinate space (cell + within-cell position; not yet divided by
# Scale). Mirrors the per-octave ``voronoi_fx_Nd`` of Blender's GPU shader.
# --------------------------------------------------------------------------- #
def _octave(feature, dim, coords, metric, exponent, randomness, smoothness):
    cell = [torch.floor(c) for c in coords]
    local = [coords[a] - cell[a] for a in range(dim)]

    if feature == "F2":
        res = _voronoi_f1_f2(dim, local, cell, metric, exponent, randomness, True)
        dist, tcell, tpos = res["dist2"], res["cell2"], res["pos2"]
        color = list(_color_hash(dim, tcell))
        position = [cell[a] + tpos[a] for a in range(dim)]
    elif feature == "SMOOTH_F1" and bool((smoothness != 0).any()):
        res = _voronoi_smooth_f1(dim, local, cell, metric, exponent, randomness, smoothness)
        dist, color = res["dist"], res["color"]
        position = [cell[a] + res["pos"][a] for a in range(dim)]
        if bool((smoothness == 0).any()):
            # Blender dispatches per shading point (``fractal_voronoi_x_fx``:
            # ``feature == smooth_f1 && smoothness != 0``), so pixels of a
            # mixed Smoothness field with sm == 0 evaluate plain F1.
            flat = smoothness == 0
            f1 = _voronoi_f1_f2(dim, local, cell, metric, exponent, randomness, False)
            f1_color = _color_hash(dim, f1["cell"])
            dist = torch.where(flat, f1["dist"], dist)
            color = [torch.where(flat, f1_color[a], color[a]) for a in range(3)]
            position = [torch.where(flat, cell[a] + f1["pos"][a], position[a])
                        for a in range(dim)]
    else:  # F1 (and SMOOTH_F1 with smoothness == 0 everywhere -> F1)
        res = _voronoi_f1_f2(dim, local, cell, metric, exponent, randomness, False)
        dist, tcell, tpos = res["dist"], res["cell"], res["pos"]
        color = list(_color_hash(dim, tcell))
        position = [cell[a] + tpos[a] for a in range(dim)]
    return dist, color, position


def _zero_pos(dim, template):
    return [torch.zeros_like(template) for _ in range(dim)]


def _fractal_voronoi(feature, dim, coords, metric, exponent, randomness,
                     smoothness, detail, roughness, lacunarity, normalize, max_distance):
    """Fractal sum of octaves (Blender ``fractal_voronoi_x_fx``).

    Blender evaluates every socket per shading point, so linked Detail,
    Roughness and Lacunarity may all vary spatially.  The Python loop spans the
    field's maximum octave count while masks freeze pixels whose scalar GLSL
    loop has already ended.  The integer loop structure is detached, while the
    fractional-detail blend and amplitude/scale recurrences retain autograd.
    Returns ``(distance, color[3], position[dim])`` with Position still in
    scaled space.
    """
    template = coords[0]
    detail, roughness, lacunarity, _ = torch.broadcast_tensors(
        detail, roughness, lacunarity, template)

    distance = torch.zeros_like(template)
    color = [torch.zeros_like(template) for _ in range(3)]
    position = _zero_pos(dim, template)

    zero_input = (detail == 0.0) | (roughness == 0.0)
    amplitude = torch.ones_like(template)
    max_amplitude = torch.zeros_like(template)
    scale = torch.ones_like(template)
    ceil_detail = torch.ceil(detail.detach())
    max_oct = int(ceil_detail.max().item())
    for i in range(max_oct + 1):
        oc = [c * scale for c in coords]
        od, oc_color, oc_pos = _octave(feature, dim, oc, metric, exponent, randomness, smoothness)

        # zero_input takes exactly the first octave and then exits in GLSL.
        take_zero = zero_input & (i == 0)
        max_amplitude = torch.where(take_zero, torch.ones_like(max_amplitude), max_amplitude)
        distance = torch.where(take_zero, od, distance)
        color = [torch.where(take_zero, oc_color[a], color[a]) for a in range(3)]
        position = [torch.where(take_zero, oc_pos[a], position[a]) for a in range(dim)]

        take_full = (~zero_input) & (float(i) <= detail)
        max_amplitude = torch.where(take_full, max_amplitude + amplitude, max_amplitude)
        distance = torch.where(take_full, distance + od * amplitude, distance)
        color = [torch.where(take_full, color[a] + oc_color[a] * amplitude, color[a])
                 for a in range(3)]
        position = [torch.where(
            take_full, _mix(position[a], oc_pos[a] / scale, amplitude), position[a])
            for a in range(dim)]

        remainder = detail - torch.floor(detail)
        take_remainder = ((~zero_input) & (ceil_detail == i) &
                          (float(i) > detail) & (remainder != 0.0))
        max_amplitude = torch.where(
            take_remainder,
            _mix(max_amplitude, max_amplitude + amplitude, remainder),
            max_amplitude)
        distance = torch.where(
            take_remainder,
            _mix(distance, distance + od * amplitude, remainder),
            distance)
        color = [torch.where(
            take_remainder,
            _mix(color[a], color[a] + oc_color[a] * amplitude, remainder),
            color[a]) for a in range(3)]
        position = [torch.where(
            take_remainder,
            _mix(position[a], _mix(position[a], oc_pos[a] / scale, amplitude), remainder),
            position[a]) for a in range(dim)]

        # Functional updates avoid autograd's in-place version-counter failure
        # when linked Lacunarity or Roughness requires gradients.
        scale = torch.where(take_full, scale * lacunarity, scale)
        amplitude = torch.where(take_full, amplitude * roughness, amplitude)

    if normalize:
        denom = max_amplitude * max_distance
        distance = distance / denom
        for a in range(3):
            color[a] = color[a] / max_amplitude
    return distance, color, position


def _fractal_distance_to_edge(dim, coords, randomness, detail, roughness,
                              lacunarity, normalize, max_distance):
    """Fractal Distance-to-Edge (Blender ``fractal_voronoi_distance_to_edge``)."""
    template = coords[0]
    detail, roughness, lacunarity, max_distance, _ = torch.broadcast_tensors(
        detail, roughness, lacunarity, max_distance, template)

    amplitude = torch.ones_like(template)
    max_amplitude = max_distance
    scale = torch.ones_like(template)
    dist = torch.full_like(template, 8.0)
    zero_input = (detail == 0.0) | (roughness == 0.0)
    ceil_detail = torch.ceil(detail.detach())
    max_oct = int(ceil_detail.max().item())
    for i in range(max_oct + 1):
        cell = [torch.floor(c * scale) for c in coords]
        local = [c * scale - cell[a] for a, c in enumerate(coords)]
        od = _voronoi_distance_to_edge(dim, local, cell, randomness)

        take_zero = zero_input & (i == 0)
        dist = torch.where(take_zero, od, dist)

        take_full = (~zero_input) & (float(i) <= detail)
        max_amplitude = torch.where(
            take_full, _mix(max_amplitude, max_distance / scale, amplitude), max_amplitude)
        dist = torch.where(
            take_full, _mix(dist, torch.minimum(dist, od / scale), amplitude), dist)

        remainder = detail - torch.floor(detail)
        take_remainder = ((~zero_input) & (ceil_detail == i) &
                          (float(i) > detail) & (remainder != 0.0))
        lerp_amplitude = _mix(max_amplitude, max_distance / scale, amplitude)
        max_amplitude = torch.where(
            take_remainder, _mix(max_amplitude, lerp_amplitude, remainder), max_amplitude)
        lerp_distance = _mix(dist, torch.minimum(dist, od / scale), amplitude)
        dist = torch.where(
            take_remainder,
            _mix(dist, torch.minimum(dist, lerp_distance), remainder),
            dist)

        scale = torch.where(take_full, scale * lacunarity, scale)
        amplitude = torch.where(take_full, amplitude * roughness, amplitude)
    if normalize:
        dist = dist / max_amplitude
    return dist


def _max_distance(dim, metric, feature, randomness, exponent):
    """Blender's per-config ``max_distance`` for the ``normalize`` divisor.

    From ``node_tex_voronoi.*``: the distance from origin to ``vec(0.5+0.5*r)``
    under the metric, doubled for F2; DISTANCE_TO_EDGE uses ``0.5+0.5*r``, and
    1D uses ``(0.5+0.5*r) * (feature == F2 ? 2 : 1)`` (SVM ``voronoi.h:1189``,
    EEVEE ``node_tex_voronoi_f2_1d``).
    """
    half = 0.5 + 0.5 * randomness  # scalar tensor
    if feature == "DISTANCE_TO_EDGE":
        return half
    if dim == 1:
        return half * 2.0 if feature == "F2" else half
    diff = [half for _ in range(dim)]
    md = _metric(diff, metric, exponent)
    if feature == "F2":
        md = md * 2.0
    return md


# --------------------------------------------------------------------------- #
# The node forward.
# --------------------------------------------------------------------------- #
_DIM = {"1D": 1, "2D": 2, "3D": 3, "4D": 4}


@register("ShaderNodeTexVoronoi")
def tex_voronoi(inputs, props, ctx):
    """Procedural Voronoi texture. Returns the five Blender outputs.

    ``inputs`` provides scaled socket fields (scalar -> ``(..,1)``, vector ->
    ``(..,3)``). When ``Vector`` is unlinked it falls back to ``ctx.generated``.
    ``props`` carries ``voronoi_dimensions`` / ``distance`` / ``feature`` /
    ``normalize``.
    """
    dim = _DIM[props.get("voronoi_dimensions", "3D")]
    metric = props.get("distance", "EUCLIDEAN")
    feature = props.get("feature", "F1")
    normalize = bool(props.get("normalize", False))

    vector = inputs.get("Vector")
    if vector is None:
        vector = ctx.generated if ctx is not None else torch.zeros(3)

    scale = _scalar(inputs.get("Scale"), 5.0, vector)
    randomness = _scalar(inputs.get("Randomness"), 1.0, vector)[..., 0].clamp(0.0, 1.0)
    exponent = _scalar(inputs.get("Exponent"), 0.5, vector)[..., 0]
    smoothness_in = _scalar(inputs.get("Smoothness"), 1.0, vector)[..., 0]
    w_in = _scalar(inputs.get("W"), 0.0, vector)[..., 0]
    detail = _scalar(inputs.get("Detail"), 0.0, vector)[..., 0].clamp(0.0, 15.0)
    roughness = _scalar(inputs.get("Roughness"), 0.5, vector)[..., 0].clamp(0.0, 1.0)
    lacunarity = _scalar(inputs.get("Lacunarity"), 2.0, vector)[..., 0]

    # Blender clamps Smoothness to [0, 1] then halves it for the soft-min.
    smoothness = (smoothness_in.clamp(0.0, 1.0) * 0.5)

    p = vector * scale            # (...,3)
    sc = scale[..., 0]
    px, py, pz = p[..., 0], p[..., 1], p[..., 2]
    w = w_in * sc

    if dim == 1:
        coords = [w]
    elif dim == 2:
        coords = [px, py]
    elif dim == 3:
        coords = [px, py, pz]
    else:  # 4D
        coords = [px, py, pz, w]

    template = coords[0]
    max_distance = _max_distance(dim, metric, feature, randomness, exponent)

    distance = torch.zeros_like(template)
    color = [torch.zeros_like(template) for _ in range(3)]
    position = _zero_pos(dim, template)
    radius = torch.zeros_like(template)

    if feature in ("F1", "F2", "SMOOTH_F1"):
        distance, color, position = _fractal_voronoi(
            feature, dim, coords, metric, exponent, randomness, smoothness,
            detail, roughness, lacunarity, normalize, max_distance)
    elif feature == "DISTANCE_TO_EDGE":
        distance = _fractal_distance_to_edge(
            dim, coords, randomness, detail, roughness, lacunarity, normalize, max_distance)
        # Color / Position stay zero for this feature (Blender leaves them unset).
    elif feature == "N_SPHERE_RADIUS":
        cell = [torch.floor(c) for c in coords]
        local = [coords[a] - cell[a] for a in range(dim)]
        radius = _voronoi_n_sphere_radius(dim, local, cell, randomness)
        # Radius is not normalized and not divided by Scale (Blender's behaviour).
    else:
        raise NotImplementedError(f"ShaderNodeTexVoronoi feature {feature!r} not implemented")

    # ----- assemble outputs ------------------------------------------------- #
    # Position is divided back by Scale (Blender ``safe_divide(Position, scale)``).
    sc_safe = torch.where(sc != 0, sc, torch.ones_like(sc))
    pos_field = [torch.where(sc != 0, position[a] / sc_safe, torch.zeros_like(position[a]))
                 for a in range(dim)]

    zeros = torch.zeros_like(template)
    if dim == 1:
        position_out = torch.stack([zeros, zeros, zeros], dim=-1)
        w_out = pos_field[0].unsqueeze(-1)
    elif dim == 2:
        position_out = torch.stack([pos_field[0], pos_field[1], zeros], dim=-1)
        w_out = zeros.unsqueeze(-1)
    elif dim == 3:
        position_out = torch.stack(pos_field, dim=-1)
        w_out = zeros.unsqueeze(-1)
    else:  # 4D
        position_out = torch.stack([pos_field[0], pos_field[1], pos_field[2]], dim=-1)
        w_out = pos_field[3].unsqueeze(-1)

    color_out = torch.stack(color, dim=-1)

    return {
        "Distance": distance.unsqueeze(-1),
        "Color": color_out,
        "Position": position_out,
        "W": w_out,
        "Radius": radius.unsqueeze(-1),
    }


# --------------------------------------------------------------------------- #
# Input coercion: optional socket tensor -> (...,1) float matching the coord
# field's dtype/device.
# --------------------------------------------------------------------------- #
def _scalar(value, default, like: torch.Tensor) -> torch.Tensor:
    dtype, device = like.dtype, like.device
    if value is None:
        return torch.full((1,), float(default), dtype=dtype, device=device)
    if not torch.is_tensor(value):
        value = torch.as_tensor(value, dtype=dtype, device=device)
    value = value.to(dtype=dtype, device=device)
    if value.dim() == 0:
        value = value.reshape(1)
    if value.shape[-1] != 1:
        value = value.mean(dim=-1, keepdim=True)
    return value
