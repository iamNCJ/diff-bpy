"""Point-light + ambient parameters and geometry for full-shading.

Following diffmat's design, the light is an *external, optimizable* input rather
than a baked constant: build :class:`LightParams` from the canonical scene (or
from your own values), optionally mark intensity/color/location/ambient as
``requires_grad``, and feed ``light.parameters()`` to the optimizer alongside
the material ``ParamStore``.

Units are derived from EEVEE, not calibrated. ``intensity`` is the light's
radiant intensity ``I = P / (4*pi)`` [W/sr] for a point source of radiant power
``P`` (watts); the per-pixel irradiance is then ``I * color * cos(theta) / d^2``.
``ambient`` is a uniform world radiance ``Lw``. The oracle writes the canonical
scene's ``world_ambient`` into Blender's World Background node and the forward
renderer uses the same value, so nonzero environment light can be reproduced and
optimized rather than calibrated away.
"""

from __future__ import annotations

import math
from typing import Iterator, Sequence

import torch

from diff_bpy.scene import DEFAULT, CanonicalScene


class LightParams:
    """A point light + ambient whose intensity / color / location / ambient may
    be optimized.

    ``intensity`` is a scalar tensor (radiant intensity ``I = P/(4*pi)``),
    ``color`` and ``location`` are 3-vectors, and ``ambient`` is a uniform world
    radiance (scalar or 3-vector). Any field flagged optimizable becomes a leaf
    with ``requires_grad=True`` and is yielded by :meth:`parameters`.
    """

    def __init__(
        self,
        intensity: float | None = None,
        color: Sequence[float] = (1.0, 1.0, 1.0),
        location: Sequence[float] = (0.0, 0.0, 2.8),
        ambient: float | Sequence[float] | None = None,
        *,
        power: float | None = None,
        kind: str = "POINT",
        elevation: float = math.pi / 2.0,   # SUN direction, radians; pi/2 = straight down
        azimuth: float = 0.0,                # SUN direction, radians
        optimize_intensity: bool = False,
        optimize_color: bool = False,
        optimize_location: bool = False,
        optimize_ambient: bool = False,
        optimize_elevation: bool = False,
        optimize_azimuth: bool = False,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        def leaf(value, grad):
            t = torch.as_tensor(value, dtype=dtype, device=device).clone()
            return t.requires_grad_(grad)

        self.kind = str(kind).upper()
        if self.kind not in ("POINT", "SUN"):
            raise ValueError(f"light kind must be POINT or SUN, got {kind!r}")

        if intensity is None:
            if self.kind == "SUN":
                # A sun's irradiance is used directly (no 1/d^2), so treat energy as
                # the irradiance scale rather than dividing by 4*pi.
                intensity = DEFAULT.light_energy if power is None else float(power)
            else:
                # Radiant intensity of an isotropic point source: I = P / (4*pi).
                intensity = (
                    DEFAULT.light_energy if power is None else float(power)
                ) / (4.0 * math.pi)
        if ambient is None:
            ambient = DEFAULT.world_ambient

        self.intensity = leaf(float(intensity), optimize_intensity)  # scalar ()
        self.color = leaf(list(color), optimize_color)               # (3,)
        self.location = leaf(list(location), optimize_location)      # (3,) POINT only
        self.ambient = leaf(ambient, optimize_ambient)               # () or (3,)
        self.elevation = leaf(float(elevation), optimize_elevation)  # scalar () SUN only
        self.azimuth = leaf(float(azimuth), optimize_azimuth)        # scalar () SUN only

    @classmethod
    def from_scene(cls, scene: CanonicalScene = DEFAULT, **kwargs) -> "LightParams":
        return cls(
            intensity=scene.light_intensity,         # = energy / (4*pi)
            location=scene.light_location,
            ambient=scene.world_ambient,
            **kwargs,
        )

    def parameters(self) -> Iterator[torch.Tensor]:
        """Leaf tensors with ``requires_grad`` (for ``torch.optim``). SUN yields its
        elevation/azimuth; POINT yields its location."""
        common = (self.intensity, self.color, self.ambient)
        geom = (self.elevation, self.azimuth) if self.kind == "SUN" else (self.location,)
        for t in (*common, *geom):
            if t.requires_grad:
                yield t


def light_vectors(ctx, light: LightParams):
    """Per-pixel direction to the light and its radiant-intensity-over-distance.

    Returns ``(direction, irr_per_sr)`` where ``direction`` is the unit vector
    toward the light and ``irr_per_sr = I * color / d^2`` (the irradiance *before*
    the ``cos(theta)`` term, so callers multiply by ``N.L`` for the true
    irradiance and the specular lobe cancels the ``N.L`` analytically).

    A SUN is a distant directional source: a constant unit direction (from
    elevation/azimuth) and no ``1/d^2`` falloff. The direction convention matches
    tools/render_core.setup_scene's Blender euler ``(90-elev, 0, az)`` on a sun's
    local +Z, i.e. ``[cos(e)sin(a), -cos(e)cos(a), sin(e)]`` (elev pi/2 -> +Z, down).
    """
    if light.kind == "SUN":
        e, a = light.elevation, light.azimuth
        d = torch.stack([torch.cos(e) * torch.sin(a),
                         -torch.cos(e) * torch.cos(a),
                         torch.sin(e)])                        # (3,) toward the sun
        shape = ctx.position.shape
        direction = d.reshape((1,) * (len(shape) - 1) + (3,)).expand(shape)
        irr_per_sr = (light.intensity * light.color).reshape(
            (1,) * (len(shape) - 1) + (3,)).expand(shape)
        return direction, irr_per_sr

    to_light = light.location - ctx.position             # (H, W, 3)
    dist2 = (to_light * to_light).sum(-1, keepdim=True).clamp(min=1e-8)
    direction = to_light / dist2.sqrt()
    irr_per_sr = (light.intensity * light.color) / dist2  # (H, W, 3)
    return direction, irr_per_sr
