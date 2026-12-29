"""Gamma node.

``ShaderNodeGamma`` applies a per-channel power (gamma) curve to a color::

    out[c] = Color[c] ** Gamma   if Color[c] > 0
    out[c] = Color[c]            otherwise (non-positive channels pass through)

matching EEVEE's ``node_gamma``, which guards each channel with ``> 0`` before
calling ``compatible_pow`` — negative channels survive unchanged, and a zero
channel stays zero for *any* gamma (including gamma <= 0, where naive ``pow``
would yield 1 or inf). Verified against bpy 5.1.2 EEVEE oracle renders; note
Cycles SVM additionally maps ``gamma == 0`` to pure white, but EEVEE does not,
and EEVEE is the alignment target.

Gradients: the pass-through branch is the identity (gradient 1 w.r.t. Color,
0 w.r.t. Gamma), and the positive branch is plain ``pow``. The double-where
below only sanitizes the *discarded* branch so ``pow``'s NaN/inf on
non-positive bases cannot poison the backward pass — no smooth surrogate.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register


@register("ShaderNodeGamma")
def gamma(inputs, props, ctx):
    color = inputs.get("Color")
    g = inputs.get("Gamma")
    if color is None:
        color = torch.ones(3)
    if g is None:
        g = torch.ones(1)

    # Per-channel EEVEE guard: pow only where the channel is strictly positive,
    # pass non-positive channels through unchanged. Double-where keeps the
    # discarded pow branch NaN/inf-free (e.g. (-0.5)**1.5 or 0**-1) so it
    # cannot poison gradients. ``pow`` broadcasts gamma (..., 1) over (..., 3).
    pos = color > 0.0
    safe_base = torch.where(pos, color, torch.ones_like(color))
    out = torch.where(pos, safe_base.pow(g), color)
    return {"Color": out}
