"""Fold the executor's output value into a linear-RGB image.

value-preview is implemented now (sufficient for non-shading node alignment).
full-shading (BSDF closures + lighting) is added in milestone M4.
"""

from __future__ import annotations

import dataclasses
import math

import torch

from diff_bpy import values
from diff_bpy.closure import (
    AddClosure,
    BsdfClosure,
    Closure,
    EmissionClosure,
    MixClosure,
)
from diff_bpy.render.antialias import gaussian_downsample
from diff_bpy.render.transmission import PlanarTransmission, transmitted_radiance
from diff_bpy.render.subsurface import SubsurfaceDiffusion
from diff_bpy.scene import DEFAULT, CanonicalScene


def _device_of(ctx) -> torch.device:
    """Target device for rendering, inferred from the context's geometry.

    Mirrors ``engine.executor._device_of`` (duplicated so ``render`` stays free of
    any engine dependency). With no tensor context it falls back to CPU, so the
    ``with torch.device('cpu')`` wrap below is a strict no-op on the CPU path.
    """
    if ctx is not None:
        for attr in ("uv", "position", "normal", "generated", "object", "view"):
            value = getattr(ctx, attr, None)
            if torch.is_tensor(value):
                return value.device
    return torch.device("cpu")


def _broadcast_hw(rgb: torch.Tensor, ctx) -> torch.Tensor:
    """Ensure the result is a full (H, W, 3) image."""
    rgb = values.to_vec3(rgb)
    h, w = ctx.resolution
    if rgb.dim() == 1:  # (3,) constant -> fill frame
        rgb = rgb.reshape(1, 1, 3).expand(h, w, 3)
    return rgb


def render_value_preview(value, ctx) -> torch.Tensor:
    """Return a linear-RGB (H, W, 3) image of a node value or an EmissionClosure."""
    # Belt-and-suspenders: keep any factory in the fold on the context's device.
    with torch.device(_device_of(ctx)):
        if isinstance(value, EmissionClosure):
            rgb = value.color * value.strength
        elif isinstance(value, BsdfClosure):
            rgb = value.params.base_color  # unlit preview of a BSDF's albedo
        elif isinstance(value, (MixClosure, AddClosure, Closure)):
            # Empty Mix/Add branches have no tensor of their own.  Seed their
            # black value from a real closure tensor when possible (or the
            # context otherwise) so nested empty closures preserve dtype and
            # device instead of silently introducing a CPU float32 tensor.
            like = _closure_reference_tensor(value)
            rgb = _closure_albedo(value, like=like if like is not None else ctx.normal)
        else:
            rgb = value  # plain tensor (scalar or color field)
        rgb = _broadcast_hw(rgb, ctx)
        # An Emission shader cannot emit negative radiance; EEVEE clamps it. Match
        # that so value-preview aligns with the oracle when a node outputs negatives.
        return rgb.clamp(min=0.0)


def _closure_leaf_tensor(closure) -> torch.Tensor | None:
    """Find a concrete BSDF/emission tensor, ignoring Mix factors."""
    if isinstance(closure, EmissionClosure):
        return closure.color
    if isinstance(closure, BsdfClosure):
        return closure.params.base_color
    if isinstance(closure, (MixClosure, AddClosure)):
        for child in (closure.a, closure.b):
            ref = _closure_leaf_tensor(child)
            if ref is not None:
                return ref
    return None


def _closure_reference_tensor(closure) -> torch.Tensor | None:
    """Find a tensor whose dtype/device should govern an albedo closure fold.

    Concrete closure values take precedence over factors, including factors in
    nested all-empty Mix closures. This keeps a typed empty branch compatible
    with its real sibling when their incidental factor dtypes differ.
    """
    ref = _closure_leaf_tensor(closure)
    if ref is not None:
        return ref
    if isinstance(closure, (MixClosure, AddClosure)):
        if isinstance(closure, MixClosure) and torch.is_tensor(closure.fac):
            return closure.fac
        for child in (closure.a, closure.b):
            ref = _closure_reference_tensor(child)
            if ref is not None:
                return ref
    return None


def _closure_albedo(closure: Closure, *, like: torch.Tensor | None = None) -> torch.Tensor:
    if isinstance(closure, EmissionClosure):
        return closure.color * closure.strength
    if isinstance(closure, BsdfClosure):
        return closure.params.base_color
    if isinstance(closure, MixClosure):
        a, b = _albedo_pair(closure.a, closure.b, like=like)
        # Directly-constructed closure trees may carry a higher-precision Mix
        # factor than their concrete children. ``torch.lerp`` requires an exact
        # dtype/device match for tensor weights, so evaluate the factor in the
        # endpoint domain (the conversion remains differentiable).
        fac = closure.fac.to(a) if torch.is_tensor(closure.fac) else closure.fac
        return torch.lerp(a, b, fac)
    if isinstance(closure, AddClosure):
        a, b = _albedo_pair(closure.a, closure.b, like=like)
        return a + b
    raise TypeError(f"cannot preview closure of type {type(closure).__name__}")


def _albedo_pair(a, b, *, like: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold a Mix/Add Shader child pair for the albedo preview.

    An unconnected shader socket (``None`` child) contributes nothing: EEVEE
    renders an empty Mix/Add input as black, so fold it as zeros -- the same
    semantics ``_shade`` applies when lighting. ``zeros_like`` keeps the
    sibling's dtype/device/shape (``torch.lerp`` does not promote dtypes).
    """
    ta = _closure_albedo(a, like=like) if a is not None else None
    tb = _closure_albedo(b, like=like) if b is not None else None
    if ta is None and tb is None:
        zero = like.new_zeros(3) if like is not None else torch.zeros(3)
        return zero, zero
    if ta is None:
        ta = torch.zeros_like(tb)
    if tb is None:
        tb = torch.zeros_like(ta)
    return ta, tb


def _normalize(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return v / v.pow(2).sum(-1, keepdim=True).clamp(min=eps).sqrt()


def _shading_normal(params, ctx) -> torch.Tensor:
    n = params.normal
    if n is None:
        return ctx.normal
    n = values.to_vec3(n)
    mag = n.pow(2).sum(-1, keepdim=True)
    # Blender uses a (0, 0, 0) Normal input to mean "use the geometric normal".
    return torch.where(mag > 1e-8, _normalize(n), ctx.normal)


def _fract(x: torch.Tensor) -> torch.Tensor:
    return x - torch.floor(x)


def _transparency_hash(a: torch.Tensor) -> torch.Tensor:
    x, y = a[..., 0], a[..., 1]
    return _fract(1e4 * torch.sin(17.0 * x + 0.1 * y) *
                  (0.1 + torch.abs(torch.sin(13.0 * y + x))))


def _transparency_hash_3d(a: torch.Tensor) -> torch.Tensor:
    return _transparency_hash(torch.stack((_transparency_hash(a[..., :2]), a[..., 2]), dim=-1))


def _hashed_alpha_threshold(ctx, *, hash_scale: float = 0.1) -> torch.Tensor:
    from diff_bpy.nodes.bump import _quad_diff_x, _quad_diff_y

    p = ctx.position
    max_deriv = torch.maximum(
        torch.linalg.vector_norm(_quad_diff_x(p), dim=-1),
        torch.linalg.vector_norm(_quad_diff_y(p), dim=-1),
    ).clamp_min(1e-8)
    pix_scale = 1.0 / (hash_scale * max_deriv)
    pix_scale_log = torch.log2(pix_scale)
    scale0 = torch.exp2(torch.floor(pix_scale_log))
    scale1 = torch.exp2(torch.ceil(pix_scale_log))

    alpha0 = _transparency_hash_3d(torch.floor(scale0[..., None] * p))
    alpha1 = _transparency_hash_3d(torch.floor(scale1[..., None] * p))
    fac = _fract(pix_scale_log)
    x = torch.lerp(alpha0, alpha1, fac)

    a = torch.minimum(fac, 1.0 - fac)
    one_a = 1.0 - a
    denom = 1.0 / (2.0 * a * one_a).clamp_min(1e-8)
    one_x = 1.0 - x
    case0 = x * x * denom
    case1 = (x - 0.5 * a) / one_a.clamp_min(1e-8)
    case2 = 1.0 - one_x * one_x * denom
    return torch.where(x < one_a, torch.where(x < a, case0, case1), case2).clamp(1e-6, 1.0)


def _alpha_has_spatial_variation(alpha: torch.Tensor) -> bool:
    if not torch.is_tensor(alpha) or alpha.dim() < 3:
        return False
    dynamic_range = float((alpha.max() - alpha.min()).detach())
    if dynamic_range <= 1e-4:
        return False
    dx = (alpha[:, 1:, :] - alpha[:, :-1, :]).abs().mean()
    dy = (alpha[1:, :, :] - alpha[:-1, :, :]).abs().mean()
    return float((dx + dy).detach()) > 1e-4


def _hashed_alpha_coverage(alpha: torch.Tensor, ctx, samples: int = 64) -> torch.Tensor:
    """Approximate EEVEE's DITHERED alpha coverage under TAA accumulation."""
    alpha = alpha.clamp(0.0, 1.0)
    threshold = _hashed_alpha_threshold(ctx).to(dtype=alpha.dtype, device=alpha.device)
    offsets = torch.arange(samples, dtype=alpha.dtype, device=alpha.device).reshape(samples, 1, 1, 1)
    offsets = offsets / float(samples)
    coverage = (
        _fract(threshold.reshape(1, *threshold.shape, 1) + offsets) >=
        (1.0 - alpha).reshape(1, *alpha.shape)
    ).to(alpha.dtype).mean(dim=0)
    # Forward follows hashed coverage; backward keeps the useful continuous alpha gradient.
    return alpha + (coverage - alpha).detach()


def _alpha_coverage(alpha: torch.Tensor, ctx) -> torch.Tensor:
    if ctx is not None and _alpha_has_spatial_variation(alpha):
        return _hashed_alpha_coverage(alpha, ctx)
    return alpha


# ---------------------------------------------------------------------------
# EEVEE-derived surface BRDFs (point light + uniform ambient).
#
# Radiometry is derived from EEVEE Next, not calibrated:
#   * point light: radiant intensity I = P/(4*pi); irradiance E = I*color*NL/d^2
#   * diffuse:  Lambert albedo*(E/pi) + ambient albedo*Lw   (no Fresnel)
#   * specular: GGX (Trowbridge-Reitz) D + Smith G1 visibility + Schlick Fresnel,
#     with a multiscatter energy restoration (1/Ess via Karis' analytic split-sum)
#     so rough metals keep their energy (EEVEE runs multiscatter GGX by default).
# The specular lobe's N.L cancels against the irradiance's N.L, so the lobe is
# written D*G/(4*NV) and multiplied by ``irr`` (= I*color/d^2) directly.
# ---------------------------------------------------------------------------

_PI = math.pi
_DIFFUSE_KINDS = {"diffuse", "principled", "specular", "toon", "sheen", "sss"}
_METAL_KINDS = {"glossy", "metallic", "principled"}      # conductor lobe (F0 = base)
_DIELECTRIC_KINDS = {"specular", "principled"}           # dielectric lobe


def _ggx_d(n_dot_h, alpha):
    a2 = alpha * alpha
    d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0
    return a2 / (_PI * d * d + 1e-12)


def _smith_g1(n_dot_x, alpha):
    """EEVEE's Smith G1 masking term: 2*NX / (NX + sqrt(a^2 + (1-a^2) NX^2))."""
    a2 = alpha * alpha
    nx = n_dot_x.clamp(min=1e-4)
    return 2.0 * nx / (nx + torch.sqrt(a2 + (1.0 - a2) * nx * nx) + 1e-12)


def _env_ab(rough, n_dot_v):
    """Karis (2014) analytic split-sum DFG approximation -> (scale A, bias B)."""
    rx = -rough + 1.0
    ry = -0.0275 * rough + 0.0425
    rz = -0.572 * rough + 1.04
    rw = 0.022 * rough - 0.04
    a004 = torch.minimum(rx * rx, torch.exp2(-9.28 * n_dot_v)) * rx + ry
    a = (-1.04 * a004 + rz).clamp(0.0, 1.0)
    b = (1.04 * a004 + rw).clamp(0.0, 1.0)
    return a, b


def _ms_tilt_falloff(n_dot_v, rough):
    """View/tilt-dependent attenuation of the multiscatter energy lobe.

    The split-sum directional albedo ``Ess = a + b`` from :func:`_env_ab` is
    ``n_dot_v``-independent (the ``a004`` term cancels in ``a + b``), so the
    derived missed-energy ``ems = 1 - Ess`` -- and thus the additive multiscatter
    lobe ``ms`` -- never falls off as the shading normal tilts. EEVEE's
    multiscatter GGX does: measured on a flat, constant-tilted metal, its
    multiscatter contribution (ref minus a no-multiscatter render) decays to ~0 by
    ~30deg of tilt -- and the rougher the surface, the *later* that falloff begins.

    This returns a factor ``f`` that is ``1`` *exactly* at ``n_dot_v == 1`` (so the
    canonical flat plane, where the aligned metals live, is bit-for-bit unchanged)
    and smoothstep-decays to 0 as ``n_dot_v`` drops below a roughness-dependent knee
    ``lo = 1 - 0.46 * rough`` -- empirically fit to the tilt sweep so a smooth metal
    sheds its multiscatter near grazing while a rough one keeps it much longer. It
    is clamped non-negative: the lobe is an energy-*restoration* term, so it is
    never allowed to subtract energy (the small negative tail EEVEE shows at extreme
    grazing is left as residual rather than reproduced with a sign flip).
    """
    lo = (1.0 - 0.46 * rough).clamp(max=0.999)
    t = ((n_dot_v - lo) / (1.0 - lo).clamp(min=1e-3)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _schlick(f0, cos_theta):
    return f0 + (1.0 - f0) * (1.0 - cos_theta).clamp(0.0, 1.0) ** 5


def _f0_from_ior(ior: torch.Tensor) -> torch.Tensor:
    """Dielectric reflectance at normal incidence: ((ior - 1) / (ior + 1))^2."""
    return ((ior - 1.0) / (ior + 1.0)) ** 2


def _f82_tint(f0, edge_tint, cos_theta):
    """EEVEE's F82-tint conductor Fresnel (direct form of ``brdf_f82_tint``).

    ``edge_tint`` is the Metallic BSDF "Edge Tint" (reflectance near the ~82deg
    grazing dip); white reduces this exactly to Schlick. ``cos_theta`` is the
    micro-facet angle (V.H). Follows Blender 5.0 eevee_nodetree_lib.glsl.
    """
    f = 6.0 / 7.0
    f5 = f ** 5
    f6 = f ** 6
    schlick82 = f0 + (1.0 - f0) * f5
    b = schlick82 * (7.0 / f6) * (1.0 - edge_tint)
    cosm = (1.0 - cos_theta).clamp(0.0, 1.0)
    cosm5 = cosm ** 5
    return (f0 + (1.0 - f0) * cosm5 - b * cos_theta * cosm5 * cosm).clamp(min=0.0)


def _dielectric_f0(p, like):
    """Dielectric reflectance at normal incidence as a (..., 3) tensor.

    Precedence: Principled "Specular IOR Level" (EEVEE 5.1: F0 = F0_from_ior(ior)
    * 2*level, times the Specular Tint, clamped to [0, 1] -- only at the default
    IOR 1.5 does this equal the familiar 0.08*level) > an explicit specular-tint
    colour used directly as F0 (EEVEE Specular node) > F0 from IOR > the 0.04
    default.
    """
    tint = values.to_vec3(p.specular_tint) if p.specular_tint is not None else None
    if p.specular_ior_level is not None:
        level = values.to_float(p.specular_ior_level).clamp(min=0.0)
        ior = (values.to_float(p.ior) if p.ior is not None
               else torch.full_like(level, 1.5)).clamp(min=1e-5)
        f0 = _f0_from_ior(ior) * 2.0 * level
        f0 = f0 * (tint if tint is not None else torch.ones_like(like))
        return f0.clamp(0.0, 1.0)
    if tint is not None:
        return tint
    if p.ior is not None:
        ior = values.to_float(p.ior)
        return _f0_from_ior(ior) * torch.ones_like(like)
    return torch.full_like(like, 0.04)


def _normal_from_input(normal, fallback: torch.Tensor) -> torch.Tensor:
    if normal is None:
        return fallback
    n = values.to_vec3(normal)
    if torch.is_tensor(n) and bool((n == 0).all()):
        return fallback
    return _normalize(n)


def _cycles_specular(p, kind, base, metallic, rough, n, ctx, light_dir, view,
                     irr, ambient, n_dot_v, v_dot_h) -> torch.Tensor:
    """Cycles-mode specular: exact anisotropic GGX (see ``render/cycles_ggx``).

    EEVEE ignores Anisotropy / Rotation / Tangent entirely, so this path is the
    one that shades them, aligned to the **Cycles** oracle instead: node-specific
    (alpha_x, alpha_y) mappings, radial-Z default tangent, height-correlated
    Smith, and the Kulla-Conty MULTI_GGX energy scale. The Glossy node's Color
    acts as a closure weight (Fresnel == 1, unlike EEVEE's F82 conductor);
    Metallic / Principled keep F82. Ambient (0 on the canonical scenes) reuses
    the EEVEE split-sum approximation for continuity.
    """
    from diff_bpy.render import cycles_ggx

    aniso = (values.to_float(p.anisotropy).clamp(-1.0, 1.0)
             if p.anisotropy is not None else torch.zeros_like(rough))
    rot = (values.to_float(p.anisotropy_rotation)
           if p.anisotropy_rotation is not None else None)
    if kind == "glossy":
        ax, ay = cycles_ggx.glossy_alphas(rough, aniso)
    else:
        ax, ay = cycles_ggx.disney_alphas(rough, aniso)

    tangent = None
    if p.tangent is not None:
        t_in = values.to_vec3(p.tangent)
        if not bool((t_in == 0).all()):      # (0,0,0) = unconnected socket default
            tangent = t_in
    if tangent is None:
        tangent = cycles_ggx.default_radial_tangent(ctx, n)
    t, b = cycles_ggx.tangent_frame(n, tangent, rot)
    lobe = cycles_ggx.specular_lobe(n, t, b, view, light_dir, ax, ay)

    multiscatter = bool(getattr(p, "multiscatter", True))
    a_lut, b_lut = _env_ab(rough, n_dot_v)   # ambient-only split-sum terms
    spec = torch.zeros_like(base)
    f_env = torch.zeros_like(base)
    if kind in _METAL_KINDS:
        mw = metallic if kind == "principled" else torch.ones_like(metallic)
        if kind == "glossy":
            f_direct = base                  # colour = weight, no Fresnel
        else:
            if kind == "principled":
                edge = (values.to_vec3(p.specular_tint).clamp(0.0, 1.0)
                        if p.specular_tint is not None else torch.ones_like(base))
            else:
                edge = p.edge_tint if p.edge_tint is not None else torch.ones_like(base)
            f_direct = _f82_tint(base, edge, v_dot_h)
        scale = (cycles_ggx.multiscatter_energy_scale(base, ax, ay, n_dot_v)
                 if multiscatter else torch.ones_like(base))
        spec = spec + mw * f_direct * scale * lobe * irr
        f_env = f_env + mw * (base * a_lut + b_lut)
    if kind in _DIELECTRIC_KINDS:
        dw = (1.0 - metallic) if kind == "principled" else torch.ones_like(metallic)
        f0d = _dielectric_f0(p, base)
        scale_d = (cycles_ggx.multiscatter_energy_scale(f0d, ax, ay, n_dot_v)
                   if multiscatter else torch.ones_like(base))
        spec = spec + dw * _schlick(f0d, v_dot_h) * scale_d * lobe * irr
        f_env = f_env + dw * (f0d * a_lut + b_lut)
    return spec + f_env * ambient


def _shade_bsdf(closure: BsdfClosure, ctx, light, engine: str = "EEVEE",
                transmission_scene: PlanarTransmission | None = None,
                subsurface_scene: SubsurfaceDiffusion | None = None) -> torch.Tensor:
    """Fold one BSDF closure into radiance under the point light + ambient.

    Dispatches on ``closure.kind`` so each EEVEE closure gets its own BRDF
    (diffuse is pure Lambert; metals a conductor lobe; the Principled closure
    blends both by ``metallic``) rather than the previous single shared lobe.
    ``engine="CYCLES"`` swaps the specular lobe for the Cycles-aligned
    anisotropic GGX (the only renderer that shades Anisotropy / Rotation /
    Tangent); everything else -- diffuse, coat, sheen, emission -- keeps the
    EEVEE-derived model.
    """
    from diff_bpy.render.lighting import light_vectors

    p = closure.params
    kind = closure.kind
    n = _shading_normal(p, ctx)
    # Geometric (un-bumped) normal. EEVEE's Principled coat lobe defaults to the
    # geometric normal -- NOT the bumped base shading normal ``n`` -- when its
    # Coat Normal socket is unconnected (verified by ablation; see the coat block).
    geom_n = ctx.normal if ctx is not None and ctx.normal is not None else n
    light_dir, irr = light_vectors(ctx, light)       # irr = I*color/d^2  (..., 3)
    if subsurface_scene is not None:
        irr = irr * subsurface_scene.light_visibility(ctx)
    view = ctx.view
    ambient = light.ambient                          # world radiance Lw

    # Node forwards already deliver base_color as a (..., 3) tensor; use it
    # directly (values.to_vec3 would down-cast to float32 and break the float64
    # gradchecks).
    base = p.base_color
    metallic = (p.metallic if p.metallic is not None
                else torch.zeros_like(base[..., :1]))
    rough = (p.roughness if p.roughness is not None
             else torch.full_like(base[..., :1], 0.5)).clamp(1e-3, 1.0)
    micro_alpha = rough * rough
    closure_alpha = (
        values.to_float(p.alpha).clamp(0.0, 1.0)
        if p.alpha is not None
        else torch.ones_like(base[..., :1])
    )
    coverage = (closure_alpha if transmission_scene is not None
                else _alpha_coverage(closure_alpha, ctx))
    transmission = (
        values.to_float(p.transmission_weight).clamp(0.0, 1.0)
        if kind == "principled" and p.transmission_weight is not None
        else torch.zeros_like(base[..., :1])
    )
    opaque = 1.0 - transmission

    n_dot_l = (n * light_dir).sum(-1, keepdim=True).clamp(min=0.0)
    n_dot_v = (n * view).sum(-1, keepdim=True).clamp(min=1e-4)
    half = _normalize(light_dir + view)
    n_dot_h = (n * half).sum(-1, keepdim=True).clamp(0.0, 1.0)
    v_dot_h = (view * half).sum(-1, keepdim=True).clamp(0.0, 1.0)

    radiance = torch.zeros_like(base)

    # Diffuse (Lambert) + uniform ambient. No Fresnel: EEVEE's diffuse closure is
    # plain albedo/pi (the 1/pi is folded into the light integral here).
    if kind in _DIFFUSE_KINDS:
        albedo = base * (1.0 - metallic) * opaque if kind == "principled" else base
        diffuse = albedo * (irr * n_dot_l / _PI + ambient)
        if subsurface_scene is not None and kind == "principled":
            sss_weight = (p.subsurface_weight if p.subsurface_weight is not None
                          else torch.zeros_like(base[..., :1]))
            sss_radius = (p.subsurface_radius if p.subsurface_radius is not None
                          else base.new_tensor([1.0, 0.2, 0.1]))
            sss_scale = (p.subsurface_scale if p.subsurface_scale is not None
                         else base.new_tensor([0.05]))
            diffuse = subsurface_scene.diffuse(diffuse, sss_radius, sss_scale, sss_weight)
        radiance = radiance + diffuse

    # Specular: one GGX lobe, with metal and/or dielectric Fresnel reflectance
    # (blended by ``metallic`` for the Principled closure).
    if engine == "CYCLES" and (kind in _METAL_KINDS or kind in _DIELECTRIC_KINDS):
        radiance = radiance + _cycles_specular(
            p, kind, base, metallic, rough, n, ctx, light_dir, view, irr,
            ambient, n_dot_v, v_dot_h)
    elif kind in _METAL_KINDS or kind in _DIELECTRIC_KINDS:
        a_lut, b_lut = _env_ab(rough, n_dot_v)
        ess = a_lut + b_lut                           # single-scatter directional albedo
        ems = (1.0 - ess).clamp(min=0.0)              # energy missed by single scatter
        lobe = (_ggx_d(n_dot_h, micro_alpha) * _smith_g1(n_dot_v, micro_alpha)
                * _smith_g1(n_dot_l, micro_alpha) / (4.0 * n_dot_v))

        f_direct = torch.zeros_like(base)             # angular Fresnel (point light)
        f_env = torch.zeros_like(base)                # preintegrated single-scatter reflectance
        f0_eff = torch.zeros_like(base)               # effective normal-incidence reflectance
        if kind in _METAL_KINDS:
            # EEVEE splits the conductor lobe off FIRST: ``weight *= (1 -
            # metallic)`` runs before the transmission split, so Transmission
            # Weight never attenuates the metal reflection (a full metal renders
            # identically at any Transmission Weight).
            mw = metallic if kind == "principled" else torch.ones_like(metallic)
            # Conductor Fresnel is F82 with F0 = Base Color. The edge tint is the
            # Metallic BSDF's own "Edge Tint" input; the Principled conductor uses
            # min(Specular Tint, 1) (EEVEE: brdf_f82_tint_lut(F0 = base_color,
            # F82 = specular_tint)), dyeing the grazing reflectance. The env/ambient
            # split-sum below carries no F82 correction (it is ~0 near normal
            # incidence); the angular direct term carries the full tint.
            if kind == "principled":
                edge = (values.to_vec3(p.specular_tint).clamp(0.0, 1.0)
                        if p.specular_tint is not None else torch.ones_like(base))
            else:
                edge = p.edge_tint if p.edge_tint is not None else torch.ones_like(base)
            f_direct = f_direct + mw * _f82_tint(base, edge, v_dot_h)
            f_env = f_env + mw * (base * a_lut + b_lut)
            f0_eff = f0_eff + mw * base
        if kind in _DIELECTRIC_KINDS:
            dw = (1.0 - metallic) if kind == "principled" else torch.ones_like(metallic)
            f0d = _dielectric_f0(p, base)
            f_direct = f_direct + dw * _schlick(f0d, v_dot_h)
            f_env = f_env + dw * (f0d * a_lut + b_lut)
            f0_eff = f0_eff + dw * f0d

        # Single-scatter GGX direct lobe (the N.L cancels against irr's N.L).
        spec = lobe * f_direct * irr
        # Multiscatter energy compensation (Fernandez-Aguera): an additive,
        # ~Lambertian lobe carrying the energy single-scatter GGX loses. It is
        # ~0 at low roughness and grows as the lobe widens, matching EEVEE's
        # multiscatter GGX without over-boosting the (already-correct) peak.
        # For a single-scatter distribution (GGX/BECKMANN/ASHIKHMIN_SHIRLEY, which
        # EEVEE renders without multiscatter energy) this term is dropped, so the
        # rough lobe correctly loses energy instead of being silently multiscattered.
        favg = f0_eff + (1.0 - f0_eff) / 21.0
        ms = f_env * ems * favg / (1.0 - favg * ems + 1e-6)
        # Attenuate the multiscatter lobe as the shading normal tilts away from the
        # view: the split-sum ``ems`` above is n_dot_v-independent, but EEVEE's
        # multiscatter energy falls off with tilt (faster the smoother the surface).
        # ``f == 1`` at n_dot_v == 1, so the flat plane is unchanged; both the
        # point-light lobe and the ambient term below use the same attenuated ``ms``.
        ms = ms * _ms_tilt_falloff(n_dot_v, rough)
        if not getattr(p, "multiscatter", True):
            ms = torch.zeros_like(ms)
        spec = spec + ms * irr * n_dot_l / _PI
        # World radiance reflected by the specular (single + multiscatter).
        spec = spec + (f_env + ms) * ambient
        radiance = radiance + spec

    if transmission_scene is not None and kind == "principled":
        radiance = radiance + transmission * (1.0 - metallic) * transmitted_radiance(
            p, n, ctx, transmission_scene)

    # Principled Clearcoat: an extra WHITE dielectric GGX layer over the base
    # material, controlled by Coat Weight/Roughness/IOR/Tint. EEVEE layers it on
    # top (5.1 GLSL): the coat highlight itself is white (coat_data.color =
    # vec3(1)); the layers *beneath* it -- diffuse, specular AND emission -- are
    # attenuated by (1 - coat_weight * reflectance) and, for a non-white Coat
    # Tint, multiplied by the coat's volume absorption mix(1, pow(tint, 1/NT),
    # coat_weight). The tint never colours the coat's own highlight.
    # Accumulated attenuation for components at the bottom of the Principled
    # stack (notably emission).  Coat and sheen each attenuate those components.
    lower_atten = None
    coat_atten = None  # (1 - w*reflectance) * absorption, applied to the layers below
    if kind == "principled" and p.coat_weight is not None:
        # Socket constants are constrained to [0, 1] by Blender's UI, but a
        # linked field may exceed one. EEVEE only clamps the lower bound.
        coat_weight = values.to_float(p.coat_weight).clamp(min=0.0)
        coat_rough = (
            values.to_float(p.coat_roughness)
            if p.coat_roughness is not None
            else torch.full_like(rough, 0.03)
        ).clamp(1e-3, 1.0)
        # When Coat Normal is unconnected the coat reflects off the GEOMETRIC
        # normal, not the bumped base normal ``n``. This is what gives a fine
        # bump/normal-map material (e.g. a glitter coat over a Voronoi-perturbed
        # metal) its single bright central clearcoat highlight even while the base
        # GGX lobe is scattered into glitter dots -- matching EEVEE, which keeps
        # the coat lobe smooth unless its own Normal input is driven.
        coat_n = _normal_from_input(p.coat_normal, geom_n)
        c_n_dot_l = (coat_n * light_dir).sum(-1, keepdim=True).clamp(min=0.0)
        c_n_dot_v = (coat_n * view).sum(-1, keepdim=True).clamp(min=1e-4)
        c_half = _normalize(light_dir + view)
        c_n_dot_h = (coat_n * c_half).sum(-1, keepdim=True).clamp(0.0, 1.0)
        c_v_dot_h = (view * c_half).sum(-1, keepdim=True).clamp(0.0, 1.0)
        c_alpha = coat_rough * coat_rough
        coat_ior = (
            values.to_float(p.coat_ior)
            if p.coat_ior is not None
            else torch.full_like(coat_rough, 1.5)
        ).clamp(min=1.0)                     # EEVEE: coat_ior = max(coat_ior, 1.0)
        coat_f0 = _f0_from_ior(coat_ior)
        c_lobe = (_ggx_d(c_n_dot_h, c_alpha) * _smith_g1(c_n_dot_v, c_alpha)
                  * _smith_g1(c_n_dot_l, c_alpha) / (4.0 * c_n_dot_v))
        c_a_lut, c_b_lut = _env_ab(coat_rough, c_n_dot_v)
        c_direct = _schlick(coat_f0, c_v_dot_h)
        # Preintegrated directional albedo of the coat lobe -- the analog of
        # EEVEE's bsdf_lut(coat_NV, coat_roughness, coat_ior) "reflectance",
        # which both drives the coat's environment response and attenuates the
        # base layers.
        c_env = coat_f0 * c_a_lut + c_b_lut
        coat = c_lobe * c_direct * irr + c_env * ambient
        coat_atten = (1.0 - coat_weight * c_env).clamp(min=0.0)
        if p.coat_tint is not None:
            coat_tint = values.to_vec3(p.coat_tint).clamp(min=0.0)
            # Volume absorption through the coat: pow(tint, 1/NT), with NT the
            # refracted-path cosine computed from the *base* shading normal's
            # n_dot_v (EEVEE uses NV here, not coat_NV).
            neta = 1.0 / coat_ior
            n_t = torch.sqrt(
                (1.0 - neta * neta * (1.0 - n_dot_v * n_dot_v)).clamp(min=1e-8))
            # mix(1, tint^(1/NT), coat_weight), written promotion-safe.
            absorb = 1.0 + coat_weight * (coat_tint ** (1.0 / n_t) - 1.0)
            coat_atten = coat_atten * absorb
        # Extrapolated linked weights/tints can otherwise make the lower layer
        # negative. EEVEE's running closure weight is non-negative.
        coat_atten = coat_atten.clamp(min=0.0)
        lower_atten = coat_atten
        radiance = radiance * coat_atten + coat_weight * coat

    # Principled / Sheen-BSDF microfiber sheen (Zeltner 2022 LTC). Despite the
    # label, EEVEE folds the lobe into a scaled-diffuse closure (Lambert in L;
    # the LTC shapes only the view-dependent weight/albedo -- see render/sheen.py
    # for the verification), so do NOT re-introduce a per-light LTC evaluation
    # here. EEVEE composites
    # it as a TOP layer: it attenuates every layer beneath it -- diffuse AND the
    # specular highlight -- by (1 - w*A) (verified: a glossy peak dims by exactly
    # that), then adds the sheen lobe. ``A``/``Bd`` are EEVEE-measured tables (see
    # render/sheen.py). The whole contribution is multiplied by Sheen Weight ``w``,
    # so when ``w == 0`` the additive term is exactly 0.0 and the attenuation is
    # exactly 1.0 -- a Sheen-Weight-0 material renders bit-for-bit identically.
    if p.sheen_weight is not None:
        from diff_bpy.render.sheen import sheen_layer

        # As with Coat Weight, linked values are allowed above the socket's UI
        # maximum and scale the lobe rather than being saturated at one.
        sheen_w = values.to_float(p.sheen_weight).clamp(min=0.0)
        sheen_rough = (
            values.to_float(p.sheen_roughness)
            if p.sheen_roughness is not None
            else torch.full_like(rough, 0.5)
        )
        sheen_tint = (
            values.to_vec3(p.sheen_tint) if p.sheen_tint is not None
            else torch.ones_like(base)
        )
        one_minus_wa, sheen_add = sheen_layer(
            sheen_weight=sheen_w,
            sheen_roughness=sheen_rough,
            sheen_tint=sheen_tint,
            n_dot_v=n_dot_v,
            n_dot_l=n_dot_l,
            light_dir=light_dir,
            view=view,
            normal=n,
            irr=irr,
            ambient=ambient,
        )
        radiance = radiance * one_minus_wa + sheen_add
        lower_atten = (one_minus_wa if lower_atten is None
                       else lower_atten * one_minus_wa)

    if p.emission_color is not None and p.emission_strength is not None:
        emission = values.to_vec3(p.emission_color) * p.emission_strength
        if lower_atten is not None:
            # Emission sits beneath both Principled top layers. Its closure
            # weight therefore includes the accumulated coat absorption /
            # reflectance attenuation and the sheen directional-albedo loss.
            emission = emission * lower_atten
        radiance = radiance + emission
    if transmission_scene is not None:
        background = transmission_scene.sample(-ctx.view, ctx)
        return radiance * coverage + background * (1.0 - coverage)
    return radiance * coverage


def _shade(closure, ctx, light, engine: str = "EEVEE",
           transmission_scene: PlanarTransmission | None = None,
           subsurface_scene: SubsurfaceDiffusion | None = None) -> torch.Tensor:
    if closure is None:
        # An unconnected Mix/Add Shader input contributes no light: EEVEE renders
        # an empty shader socket as black, so fold it as a zero radiance.
        return torch.zeros_like(ctx.normal)
    if isinstance(closure, EmissionClosure):
        return values.to_vec3(closure.color) * closure.strength
    if isinstance(closure, BsdfClosure):
        return _shade_bsdf(closure, ctx, light, engine, transmission_scene, subsurface_scene)
    if isinstance(closure, MixClosure):
        return torch.lerp(_shade(closure.a, ctx, light, engine, transmission_scene, subsurface_scene),
                          _shade(closure.b, ctx, light, engine, transmission_scene, subsurface_scene), closure.fac)
    if isinstance(closure, AddClosure):
        return (_shade(closure.a, ctx, light, engine, transmission_scene, subsurface_scene)
                + _shade(closure.b, ctx, light, engine, transmission_scene, subsurface_scene))
    return values.to_vec3(closure)  # plain tensor fallback


# ---------------------------------------------------------------------------
# Prefiltered shading (Toksvig / LEAN, vMF normal-variance -> GGX roughness).
#
# Opt-in via ``render_full_shading(..., prefilter_c=...)``: instead of shading
# the whole supersample grid and downsampling the radiance, pool the *shader
# parameters* down to target res and shade once. The normal variance the
# pooling removes is re-injected as extra specular roughness, so a bumpy
# specular surface keeps its (Cycles-measured) filtered appearance at 1/K^2 of
# the shading cost.
# ---------------------------------------------------------------------------

# Never-binding gradient guard for the widened alpha^2. ``1e-12 ** 0.25 ==
# 1e-3`` -- exactly the lower roughness clamp ``_shade_bsdf`` applies anyway --
# so the rendered image is bit-for-bit what the unguarded formula gives, while
# the infinite slope of ``x ** 0.25`` at zero can no longer emit NaN gradients
# on zero-roughness, zero-variance pixels.
_PREFILTER_ALPHA2_EPS = 1e-12


def _pool_spatial(v, k: int, filter_size: float, hi_res) -> torch.Tensor | None:
    """Gaussian-pool a full-frame supersample tensor down to target res.

    Returns the pooled ``(H, W, C)`` tensor when ``v`` is a spatial
    ``(k*H, k*W, C)`` tensor matching the supersampled context, else ``None``
    (non-tensor fields and per-closure constants such as ``(3,)`` colours or
    ``(1,)`` scalars pass through the prefilter untouched).
    """
    if not (torch.is_tensor(v) and v.dim() == 3
            and v.shape[0] == hi_res[0] and v.shape[1] == hi_res[1]):
        return None
    return gaussian_downsample(v, k, filter_size)


def _prefilter_surface_params(p, k: int, filter_size: float, c: float, hi_res):
    """Pool a ``SurfaceParams``' spatial fields and Toksvig-widen its roughness.

    Every spatial tensor field is Gaussian-pooled with the film kernel. When the
    (unit) normal field is spatial, the length of its pooled mean measures the
    angular spread the pooling removed -- ``sigma^2 = (1 - |n_mean|) / |n_mean|``
    is the corresponding vMF/Toksvig slope variance -- and the specular
    roughness is widened by ``alpha'^2 = alpha^2 + c * sigma^2`` (with
    ``alpha = roughness^2``), exactly the measured prototype's mapping. Only
    ``roughness`` is widened; coat/sheen roughness, anisotropy and tangent
    fields are pooled like any other field.
    """
    pooled = {}
    for f in dataclasses.fields(p):
        low = _pool_spatial(getattr(p, f.name), k, filter_size, hi_res)
        if low is not None:
            pooled[f.name] = low
    if "normal" in pooled:
        n_mean = pooled["normal"]
        n_len = n_mean.norm(dim=-1, keepdim=True).clamp(1e-4, 1.0)
        sigma2 = (1.0 - n_len) / n_len
        pooled["normal"] = n_mean / n_len                # safe-normalize
        rough = pooled.get("roughness", p.roughness)
        if rough is None:
            # Match _shade_bsdf's default so an unset roughness still widens.
            rough = n_len.new_full((1,), 0.5)
        r_mean = rough.clamp(0.0, 1.0)
        a2 = (r_mean ** 2) ** 2 + c * sigma2
        pooled["roughness"] = a2.clamp(_PREFILTER_ALPHA2_EPS, 1.0) ** 0.25
    return dataclasses.replace(p, **pooled) if pooled else p


def _prefilter_closure(closure, k: int, filter_size: float, c: float, hi_res):
    """Recursively prefilter a closure tree from the supersample grid.

    Pools every spatial ``(k*H, k*W, C)`` tensor -- ``SurfaceParams`` fields,
    Mix factors, emission colour/strength -- down to ``(H, W, C)`` and widens
    each BSDF's roughness by its pooled-out normal variance. Returns a new
    tree; the caller's closures are never mutated.
    """
    if closure is None:                                  # empty Mix/Add branch
        return None
    if isinstance(closure, BsdfClosure):
        return dataclasses.replace(
            closure,
            params=_prefilter_surface_params(closure.params, k, filter_size, c, hi_res))
    if isinstance(closure, EmissionClosure):
        color = _pool_spatial(closure.color, k, filter_size, hi_res)
        strength = _pool_spatial(closure.strength, k, filter_size, hi_res)
        return dataclasses.replace(
            closure,
            color=color if color is not None else closure.color,
            strength=strength if strength is not None else closure.strength)
    if isinstance(closure, MixClosure):
        fac = _pool_spatial(closure.fac, k, filter_size, hi_res)
        return MixClosure(
            fac=fac if fac is not None else closure.fac,
            a=_prefilter_closure(closure.a, k, filter_size, c, hi_res),
            b=_prefilter_closure(closure.b, k, filter_size, c, hi_res))
    if isinstance(closure, AddClosure):
        return AddClosure(
            a=_prefilter_closure(closure.a, k, filter_size, c, hi_res),
            b=_prefilter_closure(closure.b, k, filter_size, c, hi_res))
    pooled = _pool_spatial(closure, k, filter_size, hi_res)
    return pooled if pooled is not None else closure     # plain-tensor fallback


def _decimate_context(ctx, k: int):
    """Target-res view of a supersampled context.

    Takes the centre sub-sample of every ``k x k`` block of each per-pixel
    geometry grid. With odd ``k`` those sub-samples land exactly on the target
    pixel centres, so this reproduces (to float rounding) the context
    ``make_plane_context`` would have built directly at target res -- geometry
    must be *sampled* at the shading points, not blurred like shader params.
    """
    kh, kw = ctx.resolution
    if kh % k or kw % k:
        raise ValueError(
            f"context resolution {(kh, kw)} is not a multiple of supersample={k}")
    updates = {"resolution": (kh // k, kw // k)}
    for f in dataclasses.fields(ctx):
        v = getattr(ctx, f.name)
        if torch.is_tensor(v) and v.dim() == 3 and v.shape[0] == kh and v.shape[1] == kw:
            updates[f.name] = v[k // 2::k, k // 2::k]
    return dataclasses.replace(ctx, **updates)


def render_full_shading(closure: Closure, ctx, light=None, scene: CanonicalScene = DEFAULT,
                        engine: str = "EEVEE", supersample: int = 1,
                        filter_size: float = 1.5,
                        prefilter_c: float | None = None,
                        transmission_scene: PlanarTransmission | None = None,
                        subsurface_scene: SubsurfaceDiffusion | None = None) -> torch.Tensor:
    """Fold a Closure tree into a linear-RGB image under a point light.

    ``light`` is a (possibly optimizable) ``LightParams``; if omitted it is built
    from ``scene``. ``engine`` selects the specular model: ``"EEVEE"`` (default
    alignment target; Anisotropy / Rotation / Tangent are inert, exactly as EEVEE
    renders them) or ``"CYCLES"`` (anisotropic GGX aligned to the Cycles oracle
    -- the ground truth for anisotropy, which EEVEE does not shade).

    ``transmission_scene`` opts into a known-background, single-interface planar
    surrogate for Principled transmission and alpha compositing. Refraction is
    Snell's law; roughness uses Gaussian slope quadrature, not Cycles' GGX BTDF.
    It does not model an exit surface, volume transport, caustics, or SSS. Without
    this argument the existing opaque EEVEE path is unchanged.

    ``subsurface_scene`` opts into planar RGB Gaussian diffusion of the
    Principled diffuse lobe and optional known direct-light visibility. It reads
    Subsurface Weight/Radius/Scale, leaving specular sharp. This is a screen-space
    surrogate, not Cycles random-walk volume transport or a curved-skin model.

    ``supersample`` (opt-in; the default 1 leaves the point-sampled output
    bit-identical) enables pixel-footprint integration: when > 1 (must be
    **odd**), ``ctx`` must have been built at ``supersample * target_res`` and
    ``closure`` executed under it. The folded **linear** radiance is then
    Gaussian-downsampled to ``target_res`` with EEVEE's film reconstruction
    kernel (``sigma = 0.284 * filter_size`` output pixels) -- before any sRGB
    transform, which stays the caller's business. ``filter_size = 1.5`` is
    Blender's default (and a Gaussian fit of Cycles' Blackman-Harris, so the
    same kernel is right for Cycles-matching renders too).

    ``prefilter_c`` (opt-in; the default ``None`` keeps both paths above
    bit-identical) switches ``supersample`` from radiance supersampling to
    **prefiltered shading** (Toksvig 2005 / LEAN-style): every spatial
    ``(K*H, K*W, C)`` tensor in the closure tree (``SurfaceParams`` fields,
    Mix factors, emission) is Gaussian-pooled to ``(H, W, C)`` with the same
    ``filter_size`` film kernel, the pooled unit-normal length is mapped to a
    vMF slope variance ``sigma^2 = (1 - |n_mean|) / |n_mean|``, each BSDF's
    specular roughness is widened by ``alpha'^2 = alpha^2 + prefilter_c *
    sigma^2`` (``alpha = roughness^2``), and the surface is shaded **once** at
    target res. This approximates the ``supersample -> inf`` radiance integral
    at ``1/K^2`` of the shading cost: the widened lobe carries the highlight
    energy that per-sample shading only recovers in the many-sample limit.
    ``prefilter_c ~ 2`` is the theoretical vMF-to-GGX constant; larger values
    compensate for normal variance missed by a finite sampling grid. The mode is for
    **Cycles-matching consumers** (it approximates Cycles' converged film
    integral); the library defaults are untouched and keep the EEVEE
    point-sample alignment. Requires ``supersample > 1`` -- there is no
    supersample grid to measure normal variance on otherwise -- and raises
    ``ValueError`` rather than silently no-op'ing.
    """
    if engine not in ("EEVEE", "CYCLES"):
        raise ValueError(f"engine must be EEVEE or CYCLES, got {engine!r}")
    if prefilter_c is not None:
        if supersample <= 1:
            raise ValueError(
                "prefilter_c requires supersample > 1: normal variance is "
                f"measured on the supersample grid (got supersample={supersample})")
        if supersample % 2 == 0:
            raise ValueError(
                f"supersample factor k must be a positive odd integer (got {supersample})")
        if prefilter_c < 0.0:
            raise ValueError(f"prefilter_c must be >= 0 (got {prefilter_c})")
        # Prefiltered shading: pool params, widen roughness, then shade ONCE at
        # target res on the decimated context -- no radiance downsample after.
        closure = _prefilter_closure(closure, supersample, filter_size,
                                     float(prefilter_c), ctx.resolution)
        ctx = _decimate_context(ctx, supersample)
        supersample = 1
    device = _device_of(ctx)
    # Belt-and-suspenders: any factory inside the closure fold lands on ``device``.
    with torch.device(device):
        if light is None:
            from diff_bpy.render.lighting import LightParams
            # The default light builds its leaves on CPU unless told otherwise (its
            # ``leaf`` passes an explicit ``device=``, which the context manager
            # cannot override), so build it directly on the context's device.
            light = LightParams.from_scene(scene, device=device)
        rgb = _shade(closure, ctx, light, engine, transmission_scene, subsurface_scene)
        h, w = ctx.resolution
        if rgb.dim() == 1:
            rgb = rgb.reshape(1, 1, 3).expand(h, w, 3)
        rgb = rgb.clamp(min=0.0)
        if supersample > 1:
            # Pixel-footprint integration: fold EEVEE's reconstruction filter
            # over the supersampled radiance while it is still linear.
            rgb = gaussian_downsample(rgb, supersample, filter_size)
        return rgb
