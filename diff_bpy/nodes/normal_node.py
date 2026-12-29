"""ShaderNodeNormal: a stored unit-direction generator and dot product.

Blender's *Normal* node has one input (``Normal``, a direction socket) and two
outputs:

* ``Normal`` -- the **stored direction** that the node carries. In the UI this
  is set by dragging the normal-ball widget; it is persisted as the
  *default value of the ``Normal`` output socket* (not a node property, not an
  input). The node emits it verbatim, without re-normalizing.
* ``Dot``   -- ``dot(normalize(input Normal), stored direction)``. The input is
  a direction socket, so Blender normalizes it before the dot; the stored
  direction is used as-is (raw, possibly non-unit).

These semantics were confirmed against Blender 5.0.1 EEVEE: feeding a varying
field into ``Normal`` and reading ``Dot`` matches ``dot(normalize(in), stored)``
to render precision, and reading the ``Normal`` output reproduces the raw stored
vector (an un-normalized stored vector comes back un-normalized).

KNOWN LIMITATION -- the stored direction lives in the *output* socket default,
exactly like ``ShaderNodeValue`` / ``ShaderNodeRGB`` keep their constants. The
canonical tracer (``trace.from_node_tree``) only special-cases Value/RGB, so it
does not currently surface this node's stored direction. This forward therefore
reads it from ``props['__direction__']`` (defaulting to ``(0, 0, 1)``, the
factory default of the output socket). Until the tracer is extended to bake that
default, the stored direction is a baked constant and is *not* optimizable. The
input ``Normal`` (when linked) flows through the autograd graph normally.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register

# Factory default of the Normal output socket: the geometric +Z direction.
_DEFAULT_DIRECTION = (0.0, 0.0, 1.0)


def _safe_normalize(v: torch.Tensor) -> torch.Tensor:
    """Normalize over the trailing channel dim, mapping the zero vector to itself.

    Matches Blender's ``safe_normalize``: a zero-length input yields the zero
    vector instead of NaNs. The non-degenerate path stays differentiable.
    """
    length = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    safe_len = torch.where(length == 0, torch.ones_like(length), length)
    return torch.where(length == 0, torch.zeros_like(v), v / safe_len)


@register("ShaderNodeNormal")
def normal_node(inputs, props, ctx):
    """Blender Normal node forward.

    Parameters
    ----------
    inputs : dict
        May contain ``Normal`` -- the per-pixel direction field ``(..., 3)``.
        When absent (unlinked) it defaults to the socket default ``(0, 0, 1)``.
    props : dict
        ``__direction__`` -- the stored direction ``(x, y, z)`` (the ``Normal``
        output socket default). Defaults to ``(0, 0, 1)``.
    ctx : ShadingContext
        Unused; the node carries no geometry dependence of its own.

    Returns
    -------
    dict
        ``Normal`` -- the raw stored direction ``(..., 3)`` (not normalized).
        ``Dot``    -- ``dot(normalize(input), stored)`` as a scalar field
        ``(..., 1)``.
    """
    n_in = inputs.get("Normal")
    if n_in is None:
        n_in = torch.tensor(_DEFAULT_DIRECTION)
    elif not torch.is_tensor(n_in):
        n_in = torch.as_tensor(n_in)
    # Broadcast a scalar input ``(..., 1)`` up to a vec3 *without* the float32
    # downcast that ``values.to_vec3`` would apply -- preserving the input dtype
    # (e.g. float64) is what keeps the ``Dot`` gradcheck honest.
    if n_in.shape[-1] == 1:
        n_in = n_in.expand(*n_in.shape[:-1], 3)

    # The stored direction is a baked constant; match it to the input's
    # dtype/device so the dot product stays in a single precision.
    direction = torch.as_tensor(
        props.get("__direction__", _DEFAULT_DIRECTION),
        dtype=n_in.dtype,
        device=n_in.device,
    )

    # Output Normal: the stored direction, emitted verbatim. Broadcast it up to
    # the shape of the input field so a downstream node sees a per-pixel value.
    out_normal = direction.expand_as(n_in) if n_in.dim() > direction.dim() else direction

    # Dot: normalize the (direction) input, then dot with the raw stored vector.
    dot = (_safe_normalize(n_in) * direction).sum(dim=-1, keepdim=True)

    return {"Normal": out_normal, "Dot": dot}
