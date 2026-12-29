"""Opt-in, single-interface planar transmission surrogate (pure torch).

The background is known scene radiance, never part of the material graph. Rays
cross one air-to-dielectric interface and hit a parallel background plane.
Rough transmission uses nine Gaussian slope samples, not Cycles' GGX BTDF.
This is intentionally separate from the default opaque EEVEE alignment path.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class PlanarTransmission:
    """Known background for a front-facing interface at world z=0.

    ``background`` is linear RGB ``(H, W, 3)``, with row zero at world -Y
    (the same convention as ``make_plane_context``). Its world footprint is a
    square of side ``plane_size``. Samples outside it clamp to its border.
    ``distance`` is the positive world-space distance to the background.
    No exit interface, thickness, volume absorption, caustics, or SSS is modelled.
    """

    background: torch.Tensor
    distance: float = 0.4
    plane_size: float = 2.0

    def __post_init__(self):
        if self.background.ndim != 3 or self.background.shape[-1] != 3:
            raise ValueError("background must have shape (H, W, 3)")
        if not self.background.is_floating_point():
            raise ValueError("background must be floating-point linear RGB")
        if not math.isfinite(self.distance) or self.distance <= 0:
            raise ValueError("distance must be finite and positive")
        if not math.isfinite(self.plane_size) or self.plane_size <= 0:
            raise ValueError("plane_size must be finite and positive")

    def sample(self, direction, ctx):
        """Intersect one or more direction fields with the background plane."""
        # direction: (S, H, W, 3) or (H, W, 3), pointing away from camera.
        single = direction.ndim == 3
        if single:
            direction = direction.unsqueeze(0)
        dz = direction[..., 2:3]
        travel = (-self.distance - ctx.position[..., 2:3]) / dz.clamp(max=-1e-5)
        xy = ctx.position[..., :2] + travel * direction[..., :2]
        grid = 2.0 * xy / self.plane_size
        background = self.background.to(device=direction.device, dtype=direction.dtype)
        texture = background.permute(2, 0, 1).unsqueeze(0).expand(direction.shape[0], -1, -1, -1)
        image = F.grid_sample(texture, grid, mode="bilinear", padding_mode="border",
                              align_corners=False).permute(0, 2, 3, 1)
        # Invalid/backward rays contribute no light, including at extreme normals.
        image = image * (dz < -1e-5).to(image.dtype)
        return image[0] if single else image


def refract_into(view, normal, ior):
    """Snell refraction from air into IOR >= 1, for front-facing unit vectors."""
    eta = 1.0 / ior.clamp(min=1.0)
    cosine = (view * normal).sum(-1, keepdim=True).clamp(0.0, 1.0)
    k = (1.0 - eta.square() * (1.0 - cosine.square())).clamp(min=1e-8)
    return -eta * view + (eta * cosine - k.sqrt()) * normal


def transmitted_radiance(params, normal, ctx, scene: PlanarTransmission):
    """Filtered refracted background times dielectric throughput and tint.

    Roughness broadens microfacet slopes with sigma=roughness**2. This smooth,
    deterministic quadrature provides useful gradients without claiming a
    path-traced GGX match. Principled transmission tint is sqrt(Base Color).
    """
    like = ctx.normal
    ior = params.ior if params.ior is not None else like.new_tensor([1.5])
    rough = params.roughness.clamp(0.0, 1.0)
    n = normal.expand_as(like)
    axis = torch.zeros_like(n)
    axis[..., 0] = 1.0
    tangent = axis - (axis * n).sum(-1, keepdim=True) * n
    # Front-facing planar normals have a valid projection unless N is exactly X.
    alt = torch.zeros_like(n)
    alt[..., 1] = 1.0
    tangent = torch.where(tangent.norm(dim=-1, keepdim=True) > 1e-6, tangent, alt)
    tangent = F.normalize(tangent, dim=-1)
    bitangent = torch.linalg.cross(n, tangent, dim=-1)
    slopes = like.new_tensor([-math.sqrt(3.0), 0.0, math.sqrt(3.0)])
    weights = like.new_tensor([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0])
    sy, sx = torch.meshgrid(slopes, slopes, indexing="ij")
    sample_n = n + rough.square() * (
        sx.reshape(9, 1, 1, 1) * tangent + sy.reshape(9, 1, 1, 1) * bitangent)
    sample_n = F.normalize(sample_n, dim=-1)
    direction = refract_into(ctx.view, sample_n, ior)
    cosine = (ctx.view * sample_n).sum(-1, keepdim=True).clamp(0.0, 1.0)
    f0 = ((ior.clamp(min=1.0) - 1.0) / (ior.clamp(min=1.0) + 1.0)).square()
    fresnel = f0 + (1.0 - f0) * (1.0 - cosine).pow(5)
    valid = ((ctx.view * sample_n).sum(-1, keepdim=True) > 0).to(like.dtype)
    radiance = scene.sample(direction, ctx) * (1.0 - fresnel) * valid
    quadrature = (weights[:, None] * weights[None, :]).reshape(9, 1, 1, 1)
    tint = params.base_color.clamp(min=1e-8, max=1.0).sqrt()
    return (radiance * quadrature).sum(0) * tint
