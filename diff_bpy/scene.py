"""Canonical preview-scene configuration, shared by the oracle and the renderer.

The default scene uses a flat plane, an orthographic camera, and a point light.
Blender and the differentiable renderer share these settings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


_4PI = 4.0 * math.pi


def pick_device() -> torch.device:
    """Best available torch device: CUDA, then MPS, else CPU.

    Pure torch, no bpy. Lets callers build the context / move the ParamStore onto
    the accelerator the forward should run on (the CPU path is the fallback and is
    unchanged: ``torch.device('cpu')`` is what every existing test already uses).
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass(frozen=True)
class CanonicalScene:
    resolution: int = 64            # square render resolution (pixels)
    plane_size: float = 2.0         # plane spans [-plane_size/2, +plane_size/2]^2 at z=0
    camera_z: float = 3.0           # orthographic camera at (0, 0, camera_z), looking -Z
    light_location: tuple = (0.0, 0.0, 2.8)
    light_energy: float = 300.0     # point light radiant power (W)
    # Uniform world radiance. The oracle writes this into the World Background
    # node and the torch renderer uses the same value as its ambient term.
    world_ambient: float = 0.0
    # EEVEE TAA render samples. EEVEE-Next stochastically samples multi-closure
    # surfaces (Add/Mix Shader, and any multi-lobe BSDF like Principled/Metallic),
    # so a single sample is a noisy single-closure pick, NOT the converged value
    # the analytic torch forward computes in one pass. 64 converges it (measured:
    # taa64 == taa256 to ~2e-3) so the oracle matches the forward's exact result.
    # Spatial point-sampling is kept separately via the near-zero pixel filter.
    taa_samples: int = 64
    # EEVEE pixel reconstruction-filter width. Default 0.0 -> box (no spatial TAA
    # jitter, point-sample at pixel centres), so the 1-sample-per-pixel forward
    # matches EEVEE and hash/discontinuous textures stay bit-exact. Set to 1.5
    # (Blender's default) to render WITH spatial AA -- then the forward must
    # Gaussian-supersample (`render.gaussian_downsample`) to match.
    filter_size: float = 0.0
    # Cycles sample count for ``engine="CYCLES"`` oracle renders (ground truth
    # for anisotropic specular, which EEVEE does not shade). The canonical
    # scene's delta point light makes direct lighting noise-free per sample --
    # samples only dither the sub-pixel filter position -- so a small count is
    # already converged.
    cycles_samples: int = 16

    @property
    def camera_ortho_scale(self) -> float:
        # Frame the plane exactly within the square view.
        return self.plane_size

    @property
    def light_intensity(self) -> float:
        # EEVEE point light: an isotropic source of radiant power P emits radiant
        # intensity I = P / (4*pi) [W/sr]. This is *derived*, not calibrated --
        # it reproduces EEVEE's diffuse falloff exactly (far-field sphere light,
        # radiance P/(4*pi^2*r^2) integrated over the light's solid angle).
        return self.light_energy / _4PI


DEFAULT = CanonicalScene()
