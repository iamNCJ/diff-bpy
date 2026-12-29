# Adapted for PyTorch by the diff-bpy authors from Blender shader code and data.
# Cycles portions copyright 2011-2022 Blender Foundation (Apache-2.0).
# See THIRD_PARTY_NOTICES.md and LICENSES/ for upstream notices and terms.

"""White Noise Texture node (``ShaderNodeTexWhiteNoise``).

Pure-torch port of Blender 5.0 EEVEE's White Noise texture
(``gpu_shader_material_tex_white_noise.glsl`` + ``gpu_shader_common_hash.glsl``,
mirrored by ``blenlib/intern/noise.cc`` and the OSL ``node_white_noise.osl``).

Unlike Perlin noise, White Noise does *not* interpolate a lattice: it hashes the
raw IEEE-754 **bit pattern** of the (already scaled, by an upstream Mapping node
if any) input coordinate and turns that integer hash into a float in ``[0, 1]``.
The result is therefore a per-exact-coordinate pseudo-random value -- it changes
at every representable float, with no spatial coherence.

Algorithm (``dim = {1D:1, 2D:2, 3D:3, 4D:4}`` from ``noise_dimensions``):

* 1D: ``k = w``           Value ``= H1(w)``;        Color ``= (H1(w), H2(w,1), H2(w,2))``
* 2D: ``k = Vector.xy``   Value ``= H2(x,y)``;      Color ``= (H2(x,y), H3(x,y,1), H3(x,y,2))``
* 3D: ``k = Vector.xyz``  Value ``= H3(x,y,z)``;    Color ``= (H3(x,y,z), H4(x,y,z,1), H4(x,y,z,2))``
* 4D: ``k = (Vector.xyz, w)`` Value ``= H4(x,y,z,w)``;
      Color ``= (H4(x,y,z,w), H4(z,x,w,y), H4(w,z,y,x))``

where ``HN(...) = uint_to_float_01(hash_uintN(float_as_uint(arg)...))``,
``uint_to_float_01(h) = h / 0xFFFFFFFF`` and ``hash_uintN`` is the Jenkins
``lookup3`` hash Blender uses everywhere (``BLI_hash`` / Cycles ``hash.h``). The
``float_as_uint`` reinterpretation, the ``1.0`` / ``2.0`` channel offsets and the
``zxwy`` / ``wzyx`` 4D permutations are copied verbatim from the GLSL above.

Hashing is done in int64 with explicit ``& 0xffffffff`` masking to emulate
uint32 wraparound (exact). ``float_as_uint`` is a bit reinterpretation of the
float32 coordinate (``tensor.view(torch.int32)``), so it matches the GPU's
``floatBitsToUint`` bit-for-bit when the coordinate is float32 -- which it is on
the canonical preview plane. The expensive Perlin lattice / quintic fade are
absent here, so the GPU and this path run the *same* integer hash on the *same*
32-bit input and agree to framebuffer precision.

Differentiability: NONE. The output depends on the input only through its float
bit pattern, i.e. it is piecewise-constant with zero analytic derivative almost
everywhere (undefined at the jumps). The bit reinterpretation also detaches the
autograd graph, so ``Value`` / ``Color`` carry no ``grad_fn`` -- a faithful model
of a genuinely non-differentiable texture. ``noise_dimensions`` is a discrete
prop. (Gradcheck is therefore not applicable; see the test module.)
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register

_UINT32 = 0xFFFFFFFF


# --------------------------------------------------------------------------- #
# Integer hashing: Jenkins lookup3 (Blender ``BLI_hash`` / Cycles ``hash.h``).
# int64 tensors with explicit 32-bit masking reproduce the uint32 wraparound.
# These are deliberately self-contained (no cross-node import) so this module
# stays correct independently of the Perlin-noise module that shares the math.
# --------------------------------------------------------------------------- #
def _rot(x: torch.Tensor, k: int) -> torch.Tensor:
    return ((x << k) | (x >> (32 - k))) & _UINT32


def _mix(a, b, c):
    a = (a - c) & _UINT32; a = a ^ _rot(c, 4); c = (c + b) & _UINT32
    b = (b - a) & _UINT32; b = b ^ _rot(a, 6); a = (a + c) & _UINT32
    c = (c - b) & _UINT32; c = c ^ _rot(b, 8); b = (b + a) & _UINT32
    a = (a - c) & _UINT32; a = a ^ _rot(c, 16); c = (c + b) & _UINT32
    b = (b - a) & _UINT32; b = b ^ _rot(a, 19); a = (a + c) & _UINT32
    c = (c - b) & _UINT32; c = c ^ _rot(b, 4); b = (b + a) & _UINT32
    return a, b, c


def _final(a, b, c):
    c = c ^ b; c = (c - _rot(b, 14)) & _UINT32
    a = a ^ c; a = (a - _rot(c, 11)) & _UINT32
    b = b ^ a; b = (b - _rot(a, 25)) & _UINT32
    c = c ^ b; c = (c - _rot(b, 16)) & _UINT32
    a = a ^ c; a = (a - _rot(c, 4)) & _UINT32
    b = b ^ a; b = (b - _rot(a, 14)) & _UINT32
    c = c ^ b; c = (c - _rot(b, 24)) & _UINT32
    return c


def _seed(template: torch.Tensor, n: int) -> torch.Tensor:
    """Initial lookup3 register value (``0xdeadbeef + (len<<2) + 13``)."""
    return torch.full_like(template, (0xDEADBEEF + (n << 2) + 13) & _UINT32)


def hash_uint(kx):
    # Blender: a = b = c = seed; a += kx; final(a, b, c) -- b and c stay at the
    # seed (they are NOT seed+kx; see BLI_hash.h / noise.cc hash_uint).
    s = _seed(kx, 1)
    a = s.clone(); b = s.clone(); c = s.clone()
    a = (a + kx) & _UINT32
    return _final(a, b, c)


def hash_uint2(kx, ky):
    s = _seed(kx, 2)
    a = s.clone(); b = s.clone(); c = s.clone()
    b = (b + ky) & _UINT32
    a = (a + kx) & _UINT32
    return _final(a, b, c)


def hash_uint3(kx, ky, kz):
    s = _seed(kx, 3)
    a = s.clone(); b = s.clone(); c = s.clone()
    c = (c + kz) & _UINT32
    b = (b + ky) & _UINT32
    a = (a + kx) & _UINT32
    return _final(a, b, c)


def hash_uint4(kx, ky, kz, kw):
    s = _seed(kx, 4)
    a = s.clone(); b = s.clone(); c = s.clone()
    a = (a + kx) & _UINT32
    b = (b + ky) & _UINT32
    c = (c + kz) & _UINT32
    a, b, c = _mix(a, b, c)
    a = (a + kw) & _UINT32
    return _final(a, b, c)


# --------------------------------------------------------------------------- #
# Float -> uint32 (IEEE-754 bit reinterpretation = GLSL ``floatBitsToUint``).
# --------------------------------------------------------------------------- #
def _float_as_uint(f: torch.Tensor) -> torch.Tensor:
    """Reinterpret a float32 tensor's bits as uint32 (int64 carrying 0..2^32-1).

    ``f`` is cast to float32 first so the bit pattern matches the GPU's 32-bit
    coordinate exactly; the result detaches autograd (an integer view has no
    meaningful gradient), which is correct for a hash of bits.
    """
    f32 = f.detach().to(torch.float32).contiguous()
    bits = f32.view(torch.int32)            # reinterpret, not convert
    return bits.to(torch.int64) & _UINT32


def _const_like(template: torch.Tensor, value: float) -> torch.Tensor:
    """A uint32 constant (e.g. ``float_as_uint(1.0)``) broadcastable to ``template``."""
    return _float_as_uint(torch.full_like(template, value, dtype=torch.float32))


def _u01(h: torch.Tensor) -> torch.Tensor:
    """``uint_to_float_01``: map a uint32 hash to ``[0, 1]`` (Blender constant)."""
    return h.to(torch.float32) / float(_UINT32)


# --------------------------------------------------------------------------- #
# hash_floatN_to_float / hash_floatN_to_float3 (Blender ``noise.cc`` / GLSL).
# Inputs are float coordinate tensors; outputs are float tensors in [0, 1].
# --------------------------------------------------------------------------- #
def _hf1(x):
    return _u01(hash_uint(_float_as_uint(x)))


def _hf2(x, y):
    return _u01(hash_uint2(_float_as_uint(x), _float_as_uint(y)))


def _hf3(x, y, z):
    return _u01(hash_uint3(_float_as_uint(x), _float_as_uint(y), _float_as_uint(z)))


def _hf4(x, y, z, w):
    return _u01(hash_uint4(
        _float_as_uint(x), _float_as_uint(y), _float_as_uint(z), _float_as_uint(w)))


def white_noise(dim: int, x, y, z, w):
    """White-noise ``(value, color)`` for coordinate components.

    ``x, y, z, w`` are float tensors with a common broadcast shape (no trailing
    channel dim). ``value`` has that shape; ``color`` is ``stack([...], dim=-1)``
    with a trailing length-3 channel. Mirrors ``node_white_noise_{dim}d`` plus
    ``hash_*_to_vec3`` exactly (channel offsets 1.0 / 2.0; 4D ``zxwy`` / ``wzyx``).
    """
    if dim == 1:
        one = _const_like(w, 1.0)
        two = _const_like(w, 2.0)
        wx = _float_as_uint(w)
        value = _u01(hash_uint(wx))
        cg = _u01(hash_uint2(wx, one))
        cb = _u01(hash_uint2(wx, two))
        color = torch.stack([value, cg, cb], dim=-1)
        return value, color

    if dim == 2:
        one = _const_like(x, 1.0)
        two = _const_like(x, 2.0)
        xu, yu = _float_as_uint(x), _float_as_uint(y)
        value = _u01(hash_uint2(xu, yu))
        cg = _u01(hash_uint3(xu, yu, one))
        cb = _u01(hash_uint3(xu, yu, two))
        color = torch.stack([value, cg, cb], dim=-1)
        return value, color

    if dim == 3:
        one = _const_like(x, 1.0)
        two = _const_like(x, 2.0)
        xu, yu, zu = _float_as_uint(x), _float_as_uint(y), _float_as_uint(z)
        value = _u01(hash_uint3(xu, yu, zu))
        cg = _u01(hash_uint4(xu, yu, zu, one))
        cb = _u01(hash_uint4(xu, yu, zu, two))
        color = torch.stack([value, cg, cb], dim=-1)
        return value, color

    # 4D: color channels are the 4D hash of cyclic permutations (xyzw, zxwy, wzyx).
    xu, yu, zu, wu = (_float_as_uint(x), _float_as_uint(y),
                      _float_as_uint(z), _float_as_uint(w))
    value = _u01(hash_uint4(xu, yu, zu, wu))
    cg = _u01(hash_uint4(zu, xu, wu, yu))
    cb = _u01(hash_uint4(wu, zu, yu, xu))
    color = torch.stack([value, cg, cb], dim=-1)
    return value, color


# --------------------------------------------------------------------------- #
# The node forward.
# --------------------------------------------------------------------------- #
_DIM = {"1D": 1, "2D": 2, "3D": 3, "4D": 4}


def _coordinate(inputs, ctx):
    """Resolve the texture coordinate field ``(...,3)``.

    Blender substitutes the Generated coordinate only when the ``Vector``
    socket has *no link*; the tracer mirrors that by leaving the socket
    unbound, so absence (``None``) is the sole "unconnected" signal here. Any
    present value -- including a linked, legitimately all-zero constant such
    as a default CombineXYZ, or the baked default of an externally-unlinked
    group input (EEVEE-verified: both evaluate the texture at the origin and
    output one uniform color) -- is a genuine coordinate, used as-is.
    """
    vec = inputs.get("Vector")
    if vec is None:
        return ctx.generated if ctx is not None else torch.zeros(3)
    return vec


def _w_value(inputs, like: torch.Tensor) -> torch.Tensor:
    """The W input as a scalar field ``(...)`` matching ``like``'s dtype/device."""
    w = inputs.get("W")
    dtype, device = like.dtype, like.device
    if w is None:
        return torch.zeros((), dtype=dtype, device=device)
    if not torch.is_tensor(w):
        w = torch.as_tensor(w, dtype=dtype, device=device)
    w = w.to(dtype=dtype, device=device)
    if w.shape and w.shape[-1] == 1:
        w = w[..., 0]
    elif w.shape and w.shape[-1] == 3:        # vector arriving on a float socket
        w = w.mean(dim=-1)
    return w


@register("ShaderNodeTexWhiteNoise")
def tex_white_noise(inputs, props, ctx):
    """White Noise texture forward. Returns ``{"Value", "Color"}``.

    ``inputs`` provides socket fields (vector -> ``(...,3)``, scalar -> ``(...,1)``);
    an unconnected ``Vector`` falls back to ``ctx.generated``. ``props`` carries
    ``noise_dimensions``. Output ``Value`` is ``(...,1)`` and ``Color`` is
    ``(...,3)`` (see schema: outputs are ``Value`` float and ``Color`` rgba).
    """
    dim = _DIM.get(props.get("noise_dimensions", "3D"), 3)

    co = _coordinate(inputs, ctx)             # (...,3)
    w = _w_value(inputs, co)                  # (...)

    x = co[..., 0]
    y = co[..., 1]
    z = co[..., 2]
    # Broadcast w to the coordinate's spatial shape so stacking/hashing aligns.
    if w.shape != x.shape:
        w = torch.broadcast_to(w, x.shape)

    value, color = white_noise(dim, x, y, z, w)
    return {"Value": value.unsqueeze(-1), "Color": color}
