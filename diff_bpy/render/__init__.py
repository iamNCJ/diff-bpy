"""EEVEE-aligned forward renderer (pure torch).

Two modes (see the design spec):

* value-preview: show a node's output value directly (mirrors wiring it into an
  Emission shader); used for per-node alignment of non-shading nodes.
* full-shading: fold a Closure tree into radiance under the canonical lighting.
"""

from diff_bpy.render.antialias import aa_sigma, gaussian_downsample
from diff_bpy.render.colorspace import linear_to_srgb, srgb_to_linear, to_uint8
from diff_bpy.render.eevee_forward import render_full_shading, render_value_preview
from diff_bpy.render.lighting import LightParams
from diff_bpy.render.transmission import PlanarTransmission
from diff_bpy.render.subsurface import SubsurfaceDiffusion
from diff_bpy.render.routing import prefilter_widening_response, should_prefilter

__all__ = [
    "render_value_preview",
    "render_full_shading",
    "prefilter_widening_response",
    "should_prefilter",
    "gaussian_downsample",
    "aa_sigma",
    "LightParams",
    "PlanarTransmission",
    "SubsurfaceDiffusion",
    "linear_to_srgb",
    "srgb_to_linear",
    "to_uint8",
]
