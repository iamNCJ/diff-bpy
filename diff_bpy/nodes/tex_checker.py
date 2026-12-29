# Adapted for PyTorch by the diff-bpy authors from Blender shader code and data.
# Cycles portions copyright 2011-2022 Blender Foundation (Apache-2.0).
# See THIRD_PARTY_NOTICES.md and LICENSES/ for upstream notices and terms.

"""Checker texture node (``ShaderNodeTexChecker``).

Blender 5.0 EEVEE/Cycles 3D checkerboard. The texture coordinate is scaled and
the parity of the summed integer floors of its three components selects one of
two colors:

    p  = vector * scale
    p' = (p + 1e-6) * 0.999999                       # Blender's precision nudge
    xi, yi, zi = |floor(p'.x)|, |floor(p'.y)|, |floor(p'.z)|
    select1 = ((xi + yi + zi) & 1) == 1              # ODD parity -> Color1 / Fac 1
    Color   = Color1 if select1 else Color2
    Fac     = 1.0    if select1 else 0.0

The ``(p + 1e-6) * 0.999999`` nudge and the per-component ``abs(floor(.))`` are
taken from Blender (``node_tex_checker``). Away from exact boundaries this
matches EEVEE; at a boundary, GPU shader reassociation/rounding can choose the
adjacent cell. The ``abs`` makes the pattern mirror-symmetric about the origin
(relevant for negative coordinates).

The parity-to-color assignment was calibrated against real EEVEE renders rather
than read off the shader source: feeding the canonical Generated coordinate into
the node and comparing to ``render_material`` shows EEVEE assigns **Color1 (and
Fac = 1) to the ODD-parity cell** (and Color2 / Fac 0 to even). With this
convention the non-boundary value previews match EEVEE tightly (see
``tests/nodes/test_tex_checker.py`` and the doc). The canonical ``Generated``
gallery's scale=2 case is a documented exception: its constant Z coordinate
lands exactly on a backend-sensitive boundary.

Value model: ``Vector`` is a ``(..., 3)`` field, ``Scale`` a scalar ``(..., 1)``
field, ``Color1``/``Color2`` ``(..., 3)`` color fields. Outputs ``Color`` is
``(..., 3)`` and ``Fac`` is ``(..., 1)``.

Texture coordinate: when the ``Vector`` input is connected it arrives as a
``(..., 3)`` field; when it is absent (pure-forward call with no binding) we fall
back to ``ctx.generated`` -- Blender's implicit default texture coordinate.

Differentiability: the parity/selection is a piecewise-constant function of the
coordinate, so it has zero gradient almost everywhere and is non-differentiable
on the cell boundaries (no smooth surrogate per the design). The output is fully
differentiable w.r.t. ``Color1``/``Color2`` (a per-pixel hard ``where`` select,
linear in the chosen color), which is the useful gradient path here.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register


def _checker_select1(p: torch.Tensor) -> torch.Tensor:
    """Boolean ``(..., 1)`` mask: True where the cell is the Color1 / Fac=1 cell.

    Faithful port of Blender's checker cell test, calibrated to EEVEE:

    * nudge the (already scaled) coordinate by ``(p + 1e-6) * 0.999999`` to dodge
      precision issues on exact unit coordinates (with backend-dependent
      float32 behavior if the result still lies exactly on a boundary),
    * ``xi/yi/zi = abs(int(floor(.)))`` per component,
    * the *selected* (Color1 / Fac 1) cell is the one where ``(xi + yi + zi)`` is
      **odd**. EEVEE picks Color1 on the odd-parity cell (verified against
      ``render_material`` away from ambiguous exact-boundary inputs).

    The integer floors are computed in float and compared with a 0.5 tolerance so
    the parity test is robust to floating-point representation.
    """
    pn = (p + 1e-6) * 0.999999
    pf = torch.floor(pn).abs()  # abs(floor(.)) per component, as float
    s = pf[..., 0:1] + pf[..., 1:2] + pf[..., 2:3]
    parity = torch.fmod(s, 2.0)  # 0 (even) or 1 (odd); s >= 0 so no sign issue
    return parity > 0.5          # odd -> Color1 / Fac 1


@register("ShaderNodeTexChecker")
def tex_checker(inputs, props, ctx):
    """Forward for the Checker texture; see module docstring for the formula."""
    vector = inputs.get("Vector")
    if vector is None:
        # No coordinate plugged in -> Blender uses the Generated coordinate.
        vector = ctx.generated

    scale = inputs.get("Scale")
    if scale is None:
        scale = torch.full((1,), 5.0)  # Blender's default Scale

    color1 = inputs.get("Color1")
    if color1 is None:
        color1 = torch.tensor([0.8, 0.8, 0.8])  # Blender default (light grey)
    color2 = inputs.get("Color2")
    if color2 is None:
        color2 = torch.tensor([0.2, 0.2, 0.2])  # Blender default (dark grey)

    p = vector * scale  # scale broadcasts (..,1) over (..,3)
    select1 = _checker_select1(p)  # (..., 1) bool: True -> Color1 / Fac 1

    color = torch.where(select1, color1, color2)
    fac = torch.where(select1, torch.ones_like(p[..., :1]), torch.zeros_like(p[..., :1]))
    return {"Color": color, "Fac": fac}
