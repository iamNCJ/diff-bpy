"""Target-free routing between radiance supersampling and prefiltered shading.

``render_full_shading`` offers two footprint-integration modes: radiance
supersampling (unbiased in linear, but a finite ``K x K`` grid under-resolves
dense sub-pixel normal detail) and Toksvig prefiltered shading
(``prefilter_c``: pool the shader params, widen specular roughness by the
pooled-out normal variance, shade once). Prefiltering is a large win exactly on
bumpy low-roughness specular surfaces and a regression elsewhere, so the choice
must be made per material. This module provides the validated, **target-free**
router signal (no ground-truth render enters it): the *widening response*
``csens``, measured with three folds of the same closure through the public
``render_full_shading``, and a thresholded routing decision on top of it.
"""

from __future__ import annotations

from typing import Iterable

import torch

from diff_bpy.render.eevee_forward import render_full_shading
from diff_bpy.render.lighting import LightParams
from diff_bpy.scene import DEFAULT, CanonicalScene

__all__ = ["prefilter_widening_response", "should_prefilter"]


def prefilter_widening_response(closure, ctx, lights: Iterable[LightParams], *,
                                supersample: int, prefilter_c: float = 4.0,
                                filter_size: float = 1.5,
                                scene: CanonicalScene = DEFAULT,
                                engine: str = "EEVEE") -> float:
    """Toksvig widening response ``csens`` of a closure, averaged over lights.

    Per light, three folds of the *same* executed closure/context through the
    public :func:`render_full_shading`, all compared in LINEAR radiance (before
    any sRGB transform):

    * ``R``   -- radiance supersampling (``supersample=K``, no prefilter),
    * ``P_c`` -- prefiltered shading with the roughness widening on
      (``prefilter_c``, default 4.0),
    * ``P_0`` -- prefiltered shading with the widening off (``prefilter_c=0.0``,
      the pool-only control),

    giving the per-light response ``mean|P_c - P_0| / (mean(R) + 1e-6)``, whose
    arithmetic mean over ``lights`` is returned. ``P_c`` and ``P_0`` share the
    exact same parameter pooling, so the Jensen/pooling bias of shading pooled
    parameters cancels in their difference: what survives is purely how strongly
    the image responds to the Toksvig roughness widening -- large exactly on the
    dense sub-pixel normal detail the widening exists to repair, ~0 when the
    pooled surface is already smooth (where prefiltering can only hurt).

    The signal requires no ground-truth render.

    Runs under ``torch.no_grad`` internally (it is a routing probe, not a loss
    term) and returns a plain float. Decide ONCE per material -- before
    optimization, not per optimizer step -- so the optimization view
    (prefiltered vs supersampled) stays fixed and the loss landscape is stable.
    """
    responses = []
    with torch.no_grad():
        for light in lights:
            kwargs = dict(light=light, scene=scene, engine=engine,
                          supersample=supersample, filter_size=filter_size)
            radiance = render_full_shading(closure, ctx, **kwargs)
            widened = render_full_shading(closure, ctx, prefilter_c=prefilter_c,
                                          **kwargs)
            pooled = render_full_shading(closure, ctx, prefilter_c=0.0, **kwargs)
            responses.append(float((widened - pooled).abs().mean())
                             / (float(radiance.mean()) + 1e-6))
    if not responses:
        raise ValueError("prefilter_widening_response requires at least one light")
    return sum(responses) / len(responses)


def should_prefilter(closure, ctx, lights: Iterable[LightParams], *,
                     supersample: int, prefilter_c: float = 4.0,
                     filter_size: float = 1.5, scene: CanonicalScene = DEFAULT,
                     engine: str = "EEVEE", threshold: float = 0.1) -> bool:
    """Route to prefiltered shading iff the widening response exceeds ``threshold``.

    A higher threshold selects prefiltering for fewer materials.
    """
    return prefilter_widening_response(
        closure, ctx, lights, supersample=supersample, prefilter_c=prefilter_c,
        filter_size=filter_size, scene=scene, engine=engine) > threshold
