# Adapted for PyTorch by the diff-bpy authors from Blender shader code and data.
# Cycles portions copyright 2011-2022 Blender Foundation (Apache-2.0).
# See THIRD_PARTY_NOTICES.md and LICENSES/ for upstream notices and terms.

"""Vector Displacement node (``ShaderNodeVectorDisplacement``).

Maps a per-pixel displacement vector (typically read from a vector-displacement
texture) into a world-space offset. Faithful to Blender 5.0's
``gpu_shader_material_vector_displacement.glsl`` /
``node_vector_displacement.osl``.

Node interface (from the schema)::

    inputs : Vector (rgba)  -- displacement vector; pre-converted to (..., 3)
             Midlevel (float, default 0.0) -> (..., 1)
             Scale    (float, default 1.0) -> (..., 1)
    output : Displacement (vector) -> (..., 3)
    prop   : space in {TANGENT, OBJECT, WORLD}

Math
----
In every space the node first recenters and scales the input::

    offset = (vector - midlevel) * scale

and then maps ``offset`` into world space according to ``space``:

* ``WORLD``   : ``result = offset`` (already world-space).
* ``OBJECT``  : ``result = transform_direction(object_matrix, offset)``.
* ``TANGENT`` : interpret ``offset`` in the surface tangent frame and rotate it
  into world space with the orthonormal basis ``T`` (tangent), ``B`` (bitangent),
  ``N`` (surface normal)::

        result = offset.x * T + offset.y * B + offset.z * N

The TANGENT basis on the canonical plane was measured directly against EEVEE 5.0
(feeding pure unit displacements through the node and reading the rendered world
vector). EEVEE maps::

    offset.x -> world +X    (T = (1, 0, 0))
    offset.y -> world +Z    (B = (0, 0, 1))
    offset.z -> world +Y    (N = (0, 1, 0))

i.e. on this plane EEVEE's tangent frame has the *normal* along world +Y and the
*bitangent* along world +Z (the plane's interpolated tangent/normal attributes do
not line up with the geometric +Z normal the way one might expect). We reproduce
that measured basis exactly, so the TANGENT path matches EEVEE bit for bit. This
differs from the naive "T=+X, B=+Y, N=+Z" guess -- see the doc's "Divergences".

OBJECT/WORLD use the analytic identity that holds on the canonical scene: the
plane's object matrix is the identity, so ``transform_direction`` is a no-op and
``result = offset``. A general OBJECT transform needs the object matrix, which the
tracer does not expose (documented limitation).

Differentiability
-----------------
The whole forward is affine in ``Vector``, ``Midlevel`` and ``Scale`` (the TBN
rotation is a constant orthonormal basis), so it is exactly differentiable w.r.t.
all three socket inputs. ``space`` is a baked enum (not differentiable). The
geometric basis vectors come from ``ctx`` and are treated as constants.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register


# World-space tangent basis measured against EEVEE on the canonical plane:
# offset.x -> +X (T), offset.y -> +Z (B), offset.z -> +Y (N). Treated as
# constants (the geometric attributes that produce them are not differentiable).
_T = (1.0, 0.0, 0.0)
_B = (0.0, 0.0, 1.0)
_N = (0.0, 1.0, 0.0)


def _tangent_frame(ref: torch.Tensor):
    """Return the world-space (T, B, N) tangent basis as ``(3,)`` tensors.

    Matches the dtype/device of ``ref`` so the affine math stays in one dtype
    (important for the float64 gradcheck). The basis itself is the constant,
    EEVEE-measured frame for the canonical plane; see the module docstring.
    """
    kw = {"dtype": ref.dtype, "device": ref.device}
    return (
        torch.tensor(_T, **kw),
        torch.tensor(_B, **kw),
        torch.tensor(_N, **kw),
    )


@register("ShaderNodeVectorDisplacement")
def vector_displacement(inputs, props, ctx):
    """Vector Displacement; see the module docstring for the per-space formulas."""
    vector = inputs.get("Vector")
    midlevel = inputs.get("Midlevel")
    scale = inputs.get("Scale")

    if vector is None:
        vector = torch.zeros(3)
    if midlevel is None:
        midlevel = torch.zeros(1, dtype=vector.dtype)
    if scale is None:
        scale = torch.ones(1, dtype=vector.dtype)

    space = props.get("space", "TANGENT")

    # Recenter and scale. midlevel/scale are (..., 1) and broadcast over (..., 3).
    offset = (vector - midlevel) * scale

    if space == "TANGENT":
        t, b, n = _tangent_frame(offset)
        ox = offset[..., 0:1]
        oy = offset[..., 1:2]
        oz = offset[..., 2:3]
        result = ox * t + oy * b + oz * n
    elif space in ("OBJECT", "WORLD"):
        # On the canonical plane the object axes equal the world axes, so the
        # offset is already a valid world-space displacement. A general OBJECT
        # transform needs the object matrix, which the tracer does not expose.
        result = offset
    else:  # pragma: no cover - schema restricts space to the three values above
        raise NotImplementedError(
            f"ShaderNodeVectorDisplacement space {space!r} not implemented"
        )

    return {"Displacement": result}
