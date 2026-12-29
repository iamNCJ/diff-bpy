# Adapted for PyTorch by the diff-bpy authors from Blender shader code and data.
# Cycles portions copyright 2011-2022 Blender Foundation (Apache-2.0).
# See THIRD_PARTY_NOTICES.md and LICENSES/ for upstream notices and terms.

"""Magic texture generator node (``ShaderNodeTexMagic``).

A faithful pure-torch port of Blender 5.0 EEVEE's Magic texture
(``gpu_shader_material_tex_magic.glsl`` / ``node_tex_magic.osl`` /
``node_tex_magic.cc``). It is an *analytic* pattern -- a fixed cascade of
``sin``/``cos`` of the (scaled) texture coordinate, with a sequential
distortion feedback whose depth is ``turbulence_depth`` -- so it matches EEVEE
to framebuffer precision.

Algorithm (``depth = turbulence_depth``):

    p = mod(co * scale, 2*pi)
    x =  sin(( p.x + p.y + p.z) * 5)
    y =  cos((-p.x + p.y - p.z) * 5)
    z = -cos((-p.x - p.y + p.z) * 5)
    if depth > 0:
        x,y,z *= distortion
        y = -cos(x - y + z) * distortion
        if depth > 1: x =  cos(x - y - z) * distortion
        if depth > 2: z =  sin(-x - y - z) * distortion
        if depth > 3: x = -cos(-x + y - z) * distortion
        if depth > 4: y = -sin(-x + y + z) * distortion
        if depth > 5: y = -cos(-x + y + z) * distortion
        if depth > 6: x =  cos( x + y + z) * distortion
        if depth > 7: z =  sin( x + y - z) * distortion
        if depth > 8: x = -cos(-x - y + z) * distortion
        if depth > 9: y = -sin( x - y + z) * distortion
    if distortion != 0:
        x,y,z /= (distortion * 2)
    Color = (0.5 - x, 0.5 - y, 0.5 - z)
    Fac   = (Color.r + Color.g + Color.b) / 3

The ``mod(co * scale, 2*pi)`` wrap is EEVEE's own first step (GLSL
``mod`` / OSL ``mod(p.x * scale, M_2PI)``): Blender added it to prevent
``(p.x+p.y+p.z)*5`` overflowing to Inf (whose sin is NaN) and to avoid
precision banding at large coordinates (see the comment in Cycles'
``svm/magic.h``). Because the trig multiplier ``5`` is an integer, the wrap
removes whole periods only, so for moderate coordinates it is a no-op up to
float rounding -- and for ``0 <= co*scale < 2*pi`` it is a bitwise no-op.
``torch.remainder`` is the same floor-mod as GLSL ``mod`` (negative inputs
map into ``[0, 2*pi)``).

The cascade is fully mod/sin/cos/mul/div, so the output is differentiable
w.r.t. the texture coordinate, ``Scale`` and ``Distortion`` everywhere (no
clamps, no smooth surrogates; ``remainder`` has unit derivative in its
dividend almost everywhere, keeping the autograd graph connected).
``turbulence_depth`` is a baked integer prop and just selects how many
feedback steps run; gradients flow through whichever steps execute.

Value model: ``Vector`` arrives as a ``(...,3)`` field; ``Scale`` and
``Distortion`` are scalar ``(...,1)`` fields (or constants). ``Color`` is a
``(...,3)`` field and ``Fac`` a ``(...,1)`` field. When the ``Vector`` input is
unconnected, the tracer leaves the socket unbound and Blender substitutes the
Generated texture coordinate, so this forward falls back to ``ctx.generated``
when the input is absent.
"""

from __future__ import annotations

import math

import torch

from diff_bpy.nodes.registry import register

_TWO_PI = 2.0 * math.pi


def _coordinate(inputs, ctx):
    """Resolve the texture coordinate.

    Returns ``inputs["Vector"]`` when the socket is bound. The tracer leaves
    an *unconnected* texture ``Vector`` socket unbound (absent from
    ``inputs``) because Blender feeds the Generated coordinate to an
    unconnected texture vector input at shading time; that case falls back to
    ``ctx.generated``. A **linked** all-zero vector is a legitimate
    coordinate -- the texture evaluates at the origin and yields a uniform
    color, exactly as EEVEE does -- so it is used as-is (no zero-vector
    sentinel). If no context is available, the bpy socket default
    ``(0, 0, 0)`` is used.
    """
    vec = inputs.get("Vector")
    if vec is None:
        return ctx.generated if ctx is not None else torch.zeros(3)
    return vec


def magic_color(co: torch.Tensor, scale: torch.Tensor, distortion: torch.Tensor,
                depth: int) -> torch.Tensor:
    """Magic Color for a coordinate field ``co`` ``(...,3)``.

    ``scale`` / ``distortion`` are ``(...,1)`` (or scalar) and broadcast over the
    spatial dims. Mirrors Blender's ``magic`` cascade exactly, including the
    ``mod(co * scale, 2*pi)`` wrap EEVEE applies before the trig cascade (see
    module docstring); returns ``(...,3)``.
    """
    # EEVEE: p = mod(co * scale, 2.0 * M_PI). torch.remainder is the same
    # floor-mod; scale broadcasts over the channel dim. The wrap keeps the
    # (px+py+pz)*5 sums finite at extreme coordinates and is a no-op (up to
    # float rounding) elsewhere because the trig multiplier 5 is an integer.
    p = torch.remainder(co * scale, _TWO_PI)  # (...,3), in [0, 2*pi)
    px = p[..., 0:1]
    py = p[..., 1:2]
    pz = p[..., 2:3]

    x = torch.sin((px + py + pz) * 5.0)
    y = torch.cos((-px + py - pz) * 5.0)
    z = -torch.cos((-px - py + pz) * 5.0)

    d = distortion
    if depth > 0:
        x = x * d
        y = y * d
        z = z * d
        y = -torch.cos(x - y + z) * d
        if depth > 1:
            x = torch.cos(x - y - z) * d
            if depth > 2:
                z = torch.sin(-x - y - z) * d
                if depth > 3:
                    x = -torch.cos(-x + y - z) * d
                    if depth > 4:
                        y = -torch.sin(-x + y + z) * d
                        if depth > 5:
                            y = -torch.cos(-x + y + z) * d
                            if depth > 6:
                                x = torch.cos(x + y + z) * d
                                if depth > 7:
                                    z = torch.sin(x + y - z) * d
                                    if depth > 8:
                                        x = -torch.cos(-x - y + z) * d
                                        if depth > 9:
                                            y = -torch.sin(x - y + z) * d

    # Normalize by 2*distortion where distortion != 0 (Blender guards the /0).
    two_d = distortion * 2.0
    nz = two_d != 0
    safe = torch.where(nz, two_d, torch.ones_like(two_d))
    x = torch.where(nz, x / safe, x)
    y = torch.where(nz, y / safe, y)
    z = torch.where(nz, z / safe, z)

    return torch.cat([0.5 - x, 0.5 - y, 0.5 - z], dim=-1)


@register("ShaderNodeTexMagic")
def tex_magic(inputs, props, ctx):
    """Magic texture forward; see module docstring for the cascade."""
    co = _coordinate(inputs, ctx)

    scale = inputs.get("Scale")
    if scale is None:
        scale = torch.full((1,), 5.0)
    distortion = inputs.get("Distortion")
    if distortion is None:
        distortion = torch.full((1,), 1.0)

    depth = int(props.get("turbulence_depth", 2))

    color = magic_color(co, scale, distortion, depth)
    fac = color.mean(dim=-1, keepdim=True)
    return {"Color": color, "Fac": fac}
