"""Opt-in screen-space RGB diffusion surrogate for a locally flat surface.

This filters the diffuse component only. It is not volumetric random-walk SSS.
The scene footprint and incident-light visibility are explicit scene priors.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SubsurfaceDiffusion:
    """RGB Gaussian diffusion on a square world-space footprint.

    ``visibility`` is an optional linear direct-light multiplier (H,W,1/3), with
    row zero at world -Y. It also shadows direct specular, which is never blurred.
    Radius and scale must be spatially constant. ``max_radius`` bounds kernel
    support and the effective sigma, in world units, independently of parameters.
    """

    plane_size: float = 0.02
    max_radius: float = 0.003
    visibility: torch.Tensor | None = None

    def __post_init__(self):
        for name in ("plane_size", "max_radius"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.visibility is not None:
            if self.visibility.ndim != 3 or self.visibility.shape[-1] not in (1, 3):
                raise ValueError("visibility must have shape (H, W, 1/3)")
            if not self.visibility.is_floating_point():
                raise ValueError("visibility must be floating point")

    def light_visibility(self, ctx):
        if self.visibility is None:
            return torch.ones_like(ctx.normal[..., :1])
        value = self.visibility.to(ctx.normal)
        if value.shape[:2] != ctx.resolution:
            value = F.interpolate(value.permute(2, 0, 1).unsqueeze(0),
                                  size=ctx.resolution, mode="bilinear",
                                  align_corners=False)[0].permute(1, 2, 0)
        return value.clamp(0, 1)

    def diffuse(self, radiance, radius, scale, weight):
        """Blend local diffuse radiance with normalized per-channel diffusion."""
        if radius.numel() != 3 or scale.numel() != 1:
            raise ValueError("screen-space diffusion needs constant RGB radius and scalar scale")
        h, w, c = radiance.shape
        if c != 3 or h != w:
            raise ValueError("diffusion expects a square (H, W, 3) radiance image")
        # Fixed support avoids differentiating through kernel size. Replicated
        # boundaries represent an extending planar surface, not its silhouette.
        support = min(h - 1, max(1, math.ceil(3 * self.max_radius * h / self.plane_size)))
        sigma = (radius.reshape(3).to(radiance).clamp(min=0)
                 * scale.reshape(()).to(radiance).clamp(min=0))
        sigma = sigma.clamp(max=self.max_radius) * h / self.plane_size
        sigma = sigma.clamp(min=0.05)
        offsets = torch.arange(-support, support + 1, dtype=radiance.dtype,
                               device=radiance.device)
        kernel = torch.exp(-0.5 * (offsets[None, :] / sigma[:, None]).square())
        kernel = kernel / kernel.sum(-1, keepdim=True)
        data = radiance.permute(2, 0, 1).unsqueeze(0)
        data = F.pad(data, (support, support, 0, 0), mode="replicate")
        data = F.conv2d(data, kernel[:, None, None, :], groups=3)
        data = F.pad(data, (0, 0, support, support), mode="replicate")
        data = F.conv2d(data, kernel[:, None, :, None], groups=3)
        scattered = data[0].permute(1, 2, 0)
        return torch.lerp(radiance, scattered, weight.clamp(0, 1))
