"""Particle Info node (``ShaderNodeParticleInfo``).

Exposes per-particle attributes when a material is rendered on the instances of
a particle system. On the canonical preview plane there is no particle system,
so every output collapses to its Blender default: all zeros.

Outputs (all constants here):

* ``Index``            -- particle index (scalar)        -> 0
* ``Random``           -- per-particle random in [0, 1)  -> 0
* ``Age``              -- current age in frames          -> 0
* ``Lifetime``         -- total lifetime in frames       -> 0
* ``Location``         -- world location (vector)        -> (0, 0, 0)
* ``Size``             -- particle size (scalar)         -> 0
* ``Velocity``         -- linear velocity (vector)       -> (0, 0, 0)
* ``Angular Velocity`` -- angular velocity (vector)      -> (0, 0, 0)

The node ignores its (empty) inputs and reads nothing geometric from ``ctx``;
the outputs are pixel-constant. We still broadcast to the spatial grid so the
executor and value-preview renderer receive uniformly shaped fields. Outputs are
plain zero tensors (no parameters / no grad), matching EEVEE on a scene with no
particle system.
"""

from __future__ import annotations

import torch

from diff_bpy.nodes.registry import register


@register("ShaderNodeParticleInfo")
def particle_info(inputs, props, ctx):
    # Match the spatial grid and device/dtype of the context so downstream
    # broadcasting and rendering behave uniformly. ctx.normal is (H, W, 3).
    hw = ctx.normal.shape[:-1]
    ref = ctx.normal
    scalar = torch.zeros((*hw, 1), dtype=ref.dtype, device=ref.device)
    vector = torch.zeros((*hw, 3), dtype=ref.dtype, device=ref.device)
    return {
        "Index": scalar,
        "Random": scalar,
        "Age": scalar,
        "Lifetime": scalar,
        "Location": vector,
        "Size": scalar,
        "Velocity": vector,
        "Angular Velocity": vector,
    }
