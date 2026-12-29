"""Cycles-aligned anisotropic GGX specular (``engine="CYCLES"``).

EEVEE does not shade the Anisotropy / Rotation / Tangent inputs at all --
renders are bit-identical for any values (see ``nodes/bsdf_anisotropic.py``) --
so **Cycles is the ground truth for anisotropic specular**. This module holds
the pure-torch pieces of that model, exercised by ``render_full_shading(...,
engine="CYCLES")``. Every rule below was verified against Cycles 5.2 renders on
the canonical scene (tests/nodes/test_bsdf_anisotropic.py; the isotropic sweep
matches to ~0.01-0.2% mean relative, anisotropic cases to ~0.1-0.8%):

* ``alpha = roughness^2``, split per axis by the **node-specific** anisotropy
  mapping, then saturated to ``[1e-7, 1]`` (Cycles clamps alpha to 1 -- without
  the clamp the extreme-anisotropy cases misalign by ~40%):

  - Glossy (``ShaderNodeBsdfAnisotropic``), ``a`` in [-1, 1] (Cycles clamps to
    +/-0.99): ``a >= 0 -> (alpha*(1-a), alpha/(1-a))``; ``a < 0`` swaps the roles
    (division by ``1+a``). Positive ``a`` therefore *narrows* the tangent axis.
  - Metallic / Principled (Disney): ``aspect = sqrt(1 - 0.9*clamp(a, 0, 1))``,
    ``(alpha/aspect, alpha*aspect)`` -- positive ``a`` *widens* the tangent axis.

* The **default tangent** (socket unconnected) is the radial swirl about object
  +Z -- exactly the Tangent node's RADIAL Z field (verified bit-identical) --
  and ``Rotation`` rotates the tangent about the shading normal by ``+2*pi*rot``
  (rotation 0.25 equals swapping the axes, i.e. flipping the anisotropy sign).

* Single scatter is the exact analytic anisotropic GGX: Heitz D with
  height-correlated Smith G2 (lambda form; at the canonical view ``V == N`` the
  separable form is numerically identical, so the choice follows Cycles'
  implementation). The Glossy node's Color is a plain closure **weight** (no
  Fresnel), unlike EEVEE's F82 conductor; Metallic / Principled keep F82.

* ``MULTI_GGX`` is single scatter times a **Kulla-Conty conductor energy
  scale** ``1 + Fms * (1-E)/E`` with ``Fms = F0*Eavg / (1 - F0*(1-Eavg))``,
  where ``E``/``Eavg`` are *isotropic* GGX directional albedos looked up at the
  effective roughness ``alpha_gm = sqrt(alpha_x*alpha_y)`` (Cycles reads its
  isotropic energy tables at that roughness; using the true anisotropic albedo
  overpredicts the a=0.9 boost 1.85x vs the measured 1.016x). The albedo tables
  here are **derived, not calibrated**: built once per process by exact
  quadrature of this module's own single-scatter lobe (half-vector integration
  warped through the GGX CDF), then bilinearly interpolated -- so the gradient
  w.r.t. roughness/anisotropy through the scale is the table's piecewise-linear
  slope (the dominant lobe gradient is exact).

The per-image energy scale was verified against Cycles' measured MULTI_GGX/GGX
ratio to <=0.1% over roughness {0.1..1.0}, color {0.3, 0.5, 0.8, 1.0}, a tilted
shading normal (mu_o < 1), and anisotropy 0.9.
"""

from __future__ import annotations

import math

import torch

_PI = math.pi

# ---------------------------------------------------------------------------
# Per-node anisotropy -> (alpha_x, alpha_y) mappings.
# ---------------------------------------------------------------------------


def _saturate_alpha(a: torch.Tensor) -> torch.Tensor:
    return a.clamp(1e-7, 1.0)


def glossy_alphas(roughness: torch.Tensor, anisotropy: torch.Tensor):
    """Cycles Glossy/Anisotropic BSDF mapping (anisotropy in [-1, 1])."""
    a = roughness * roughness
    aniso = anisotropy.clamp(-0.99, 0.99)
    neg = aniso < 0.0
    ax = torch.where(neg, a / (1.0 + aniso), a * (1.0 - aniso))
    ay = torch.where(neg, a * (1.0 + aniso), a / (1.0 - aniso))
    return _saturate_alpha(ax), _saturate_alpha(ay)


def disney_alphas(roughness: torch.Tensor, anisotropy: torch.Tensor):
    """Cycles Metallic / Principled mapping (Disney aspect; anisotropy in [0, 1])."""
    a = roughness * roughness
    aspect = torch.sqrt(1.0 - 0.9 * anisotropy.clamp(0.0, 1.0))
    return _saturate_alpha(a / aspect), _saturate_alpha(a * aspect)


# ---------------------------------------------------------------------------
# Tangent frame.
# ---------------------------------------------------------------------------


def _normalize(v: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return v / torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp(min=eps)


def default_radial_tangent(ctx, like: torch.Tensor) -> torch.Tensor:
    """Cycles' default BSDF tangent: the radial swirl about object +Z.

    Identical to the Tangent node's RADIAL Z output (verified bit-identical in
    Cycles). Falls back to +X when no geometry context is available.
    """
    pos = getattr(ctx, "position", None) if ctx is not None else None
    if pos is None:
        t = torch.zeros_like(like)
        t[..., 0] = 1.0
        return t
    swirl = torch.stack(
        [-pos[..., 1], pos[..., 0], torch.zeros_like(pos[..., 0])], dim=-1)
    return swirl.to(like.dtype)


def tangent_frame(n: torch.Tensor, tangent: torch.Tensor, rotation) -> tuple:
    """Orthonormal (T, B) about ``n`` from a (possibly per-pixel) tangent field.

    Projects the tangent onto the plane orthogonal to ``n``; a degenerate
    projection (zero tangent, e.g. the exact swirl centre) falls back to a
    vector orthogonal to ``n``. ``rotation`` (Blender [0, 1]) rotates T about
    ``n`` by ``+2*pi*rotation`` (sign verified against Cycles).
    """
    proj = tangent - (tangent * n).sum(-1, keepdim=True) * n
    length = torch.linalg.vector_norm(proj, dim=-1, keepdim=True)
    # Fallback: any direction orthogonal to n (pick the larger of two crosses).
    ref = torch.zeros_like(n)
    ref[..., 0] = 1.0
    alt = torch.zeros_like(n)
    alt[..., 1] = 1.0
    fb = torch.linalg.cross(n, ref, dim=-1)
    fb_len = torch.linalg.vector_norm(fb, dim=-1, keepdim=True)
    fb = torch.where(fb_len > 1e-6, fb, torch.linalg.cross(n, alt, dim=-1))
    t = _normalize(torch.where(length > 1e-6, proj, fb))
    b = _normalize(torch.linalg.cross(n, t, dim=-1))
    if rotation is not None:
        ang = 2.0 * _PI * rotation
        t = t * torch.cos(ang) + b * torch.sin(ang)
        b = _normalize(torch.linalg.cross(n, t, dim=-1))
    return t, b


# ---------------------------------------------------------------------------
# Anisotropic GGX single-scatter lobe.
# ---------------------------------------------------------------------------


def _smith_lambda(w, t, b, n, ax, ay):
    wx = (w * t).sum(-1, keepdim=True)
    wy = (w * b).sum(-1, keepdim=True)
    wz = (w * n).sum(-1, keepdim=True).clamp(min=1e-6)
    return 0.5 * (-1.0 + torch.sqrt(
        1.0 + (ax * ax * wx * wx + ay * ay * wy * wy) / (wz * wz)))


def specular_lobe(n, t, b, view, light_dir, ax, ay) -> torch.Tensor:
    """Anisotropic GGX ``D * G2_height-correlated / (4 N.V)``.

    The ``N.L`` denominator is omitted -- it cancels against the irradiance's
    ``N.L`` exactly as in the EEVEE path, so callers multiply by ``irr`` only.
    """
    half = _normalize(light_dir + view)
    hx = (half * t).sum(-1, keepdim=True)
    hy = (half * b).sum(-1, keepdim=True)
    hz = (half * n).sum(-1, keepdim=True)
    q = hx * hx / (ax * ax) + hy * hy / (ay * ay) + hz * hz
    d = 1.0 / (_PI * ax * ay * q * q + 1e-12)
    g2 = 1.0 / (1.0 + _smith_lambda(view, t, b, n, ax, ay)
                + _smith_lambda(light_dir, t, b, n, ax, ay))
    n_dot_v = (n * view).sum(-1, keepdim=True).clamp(min=1e-4)
    n_dot_l = (n * light_dir).sum(-1, keepdim=True)
    return torch.where(n_dot_l > 0.0, d * g2 / (4.0 * n_dot_v),
                       torch.zeros_like(d))


# ---------------------------------------------------------------------------
# MULTI_GGX energy scale (Kulla-Conty with quadrature-derived iso albedos).
# ---------------------------------------------------------------------------

_N_R, _N_MU = 33, 33          # table grid: r = sqrt(alpha) in [0,1], mu in [0,1]
_QUAD_U, _QUAD_PH = 64, 128   # half-vector quadrature resolution


def _iso_E_grid(rs: torch.Tensor, mus: torch.Tensor) -> torch.Tensor:
    """E(alpha=r^2, mu) for grids ``rs`` (Nr,) and ``mus`` (Nmu,) by exact
    quadrature in half-vector space, theta_h warped through the GGX CDF.
    Vectorized over (mu-chunk, r, u, phi) -- a per-mu Python loop of tiny ops is
    thread-sync bound and ~50x slower."""
    nr, nmu = rs.shape[0], mus.shape[0]
    alpha = (rs * rs).clamp(min=1e-7)                              # (Nr,)
    u = (torch.arange(_QUAD_U, dtype=torch.float64) + 0.5) / _QUAD_U
    ph = (torch.arange(_QUAD_PH, dtype=torch.float64) + 0.5) * (2.0 * _PI / _QUAD_PH)

    c = (alpha * alpha)[:, None]                                   # (Nr, 1)
    t2 = c * u[None, :] / (1.0 - u[None, :])                       # (Nr, Nu)
    ct = 1.0 / torch.sqrt(1.0 + t2)
    st = torch.sqrt((1.0 - ct * ct).clamp(min=0.0))
    dt2_du = c / (1.0 - u[None, :]) ** 2
    dth_dt2 = 1.0 / (2.0 * torch.sqrt(t2.clamp(min=1e-18)) * (1.0 + t2))
    sin_th = torch.sqrt(t2 / (1.0 + t2))
    jac = (sin_th * dth_dt2 * dt2_du)[..., None]                   # (Nr, Nu, 1)

    # mu-independent pieces, (Nr, Nu, Nph).
    hx = st[..., None] * torch.cos(ph)
    hy = st[..., None] * torch.sin(ph)
    hz = ct[..., None].expand(-1, -1, _QUAD_PH)
    c3 = c[..., None]
    q = (hx * hx + hy * hy) / c3 + hz * hz
    d = 1.0 / (_PI * c3 * q * q)

    mu_all = mus.clamp(min=1e-4)                                   # (Nmu,)
    so_all = torch.sqrt((1.0 - mus * mus).clamp(min=0.0))
    E = torch.empty(nr, nmu, dtype=torch.float64)
    for lo in range(0, nmu, 8):                                    # chunk over mu
        mu = mu_all[lo:lo + 8].reshape(-1, 1, 1, 1)                # (M,1,1,1)
        so = so_all[lo:lo + 8].reshape(-1, 1, 1, 1)
        voh = hx * so + hz * mu                                    # (M, Nr, Nu, Nph)
        wiz = 2.0 * voh * hz - mu
        wix = 2.0 * voh * hx - so
        wiy = 2.0 * voh * hy
        mask = (wiz > 1e-6) & (voh > 1e-6)
        lam_o = 0.5 * (-1.0 + torch.sqrt(1.0 + c3 * (so * so) / (mu * mu)))
        wiz_c = wiz.clamp(min=1e-9)
        lam_i = 0.5 * (-1.0 + torch.sqrt(
            1.0 + c3 * (wix * wix + wiy * wiy) / (wiz_c * wiz_c)))
        g2 = 1.0 / (1.0 + lam_o + lam_i)
        integ = torch.where(mask, d * g2 * voh / mu, torch.zeros_like(voh))
        E[:, lo:lo + 8] = ((integ * jac).sum(dim=(2, 3))
                           * (2.0 * _PI / _QUAD_PH) / _QUAD_U).transpose(0, 1)
    return E.clamp(1e-4, 1.0)


_TABLES: dict = {}


def _tables():
    """(rs, mus, E, Eavg) tables on CPU float64, built once per process (~0.5s)."""
    if "E" not in _TABLES:
        rs = torch.linspace(0.0, 1.0, _N_R, dtype=torch.float64)
        mus = torch.linspace(0.0, 1.0, _N_MU, dtype=torch.float64)
        E = _iso_E_grid(rs, mus)
        # Eavg(alpha) = 2 * int_0^1 E(mu) mu dmu -- Gauss-Legendre over mu.
        import numpy as np
        xs, ws = np.polynomial.legendre.leggauss(32)
        gl_mu = torch.tensor((xs + 1.0) / 2.0, dtype=torch.float64)
        gl_w = torch.tensor(ws / 2.0, dtype=torch.float64)
        E_gl = _iso_E_grid(rs, gl_mu)                              # (Nr, 32)
        Eavg = (2.0 * E_gl * gl_mu * gl_w).sum(dim=1).clamp(1e-4, 1.0)
        _TABLES.update(rs=rs, mus=mus, E=E, Eavg=Eavg)
    return _TABLES["rs"], _TABLES["mus"], _TABLES["E"], _TABLES["Eavg"]


def _interp1d(x: torch.Tensor, grid: torch.Tensor, vals: torch.Tensor) -> torch.Tensor:
    """Differentiable linear interpolation of ``vals`` (N,) at ``x`` (broadcast)."""
    n = grid.shape[0]
    xq = x.clamp(grid[0], grid[-1])
    idx = (xq * (n - 1)).clamp(0, n - 2)
    i0 = idx.detach().floor().long()
    f = xq * (n - 1) - i0.to(xq.dtype)
    return vals[i0] * (1.0 - f) + vals[i0 + 1] * f


def ggx_E(alpha_gm: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """Isotropic single-scatter GGX directional albedo E(alpha, mu) (bilinear)."""
    rs, mus, E, _ = _tables()
    dtype, device = alpha_gm.dtype, alpha_gm.device
    Et = E.to(dtype=dtype, device=device)
    nr, nm = Et.shape
    r = alpha_gm.clamp(0.0, 1.0).sqrt()
    ri = (r * (nr - 1)).clamp(0, nr - 2)
    mi = (mu.clamp(0.0, 1.0) * (nm - 1)).clamp(0, nm - 2)
    r0 = ri.detach().floor().long()
    m0 = mi.detach().floor().long()
    fr = ri - r0.to(dtype)
    fm = mi - m0.to(dtype)
    e00 = Et[r0, m0]
    e01 = Et[r0, m0 + 1]
    e10 = Et[r0 + 1, m0]
    e11 = Et[r0 + 1, m0 + 1]
    return (e00 * (1 - fr) * (1 - fm) + e01 * (1 - fr) * fm
            + e10 * fr * (1 - fm) + e11 * fr * fm)


def ggx_Eavg(alpha_gm: torch.Tensor) -> torch.Tensor:
    """Isotropic GGX average albedo Eavg(alpha) (linear interpolation)."""
    rs, _, _, Eavg = _tables()
    t = Eavg.to(dtype=alpha_gm.dtype, device=alpha_gm.device)
    return _interp1d(alpha_gm.clamp(0.0, 1.0).sqrt(), rs.to(alpha_gm), t)


def multiscatter_energy_scale(f0: torch.Tensor, ax: torch.Tensor,
                              ay: torch.Tensor, n_dot_v: torch.Tensor) -> torch.Tensor:
    """Cycles MULTI_GGX energy scale (Kulla-Conty conductor form).

    ``f0`` is the per-channel normal-incidence reflectance (the Glossy node's
    Color, a conductor's base colour, or a dielectric F0); the albedos are read
    at the effective isotropic roughness ``alpha_gm = sqrt(ax*ay)``.
    """
    a_gm = torch.sqrt(ax * ay)
    e = ggx_E(a_gm, n_dot_v)
    eavg = ggx_Eavg(a_gm)
    f = f0.clamp(0.0, 1.0)
    fms = f * eavg / (1.0 - f * (1.0 - eavg)).clamp(min=1e-6)
    return 1.0 + fms * (1.0 - e) / e.clamp(min=1e-4)
