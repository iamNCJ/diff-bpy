"""ShadingContext: per-pixel geometry for the canonical preview plane.

Centralizes the coordinate grids that input nodes (Texture Coordinate, Geometry)
read from. The geometric
normal lives here as a default; perturbed normals (Bump/Normal Map) flow as
ordinary vector values through sockets.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from diff_bpy.scene import DEFAULT, CanonicalScene


def object_random(name: str) -> float:
    """EEVEE's per-object ObjectInfo ``Random`` value: a hash of the object name
    in [0, 1]. Pure reproduction of Blender's ``BLI_hash_string`` +
    ``BLI_hash_int_2d`` (Jenkins lookup3), matching ``draw_handle.hh``
    ``ObjectRef::random()``. For the canonical plane "diffbpy_plane" -> 0.22006.
    """
    def u32(x):
        return x & 0xFFFFFFFF

    def rot(x, k):
        return u32((x << k) | (x >> (32 - k)))

    i = 0
    for ch in name.encode():
        i = u32(i * 37 + ch)              # BLI_hash_string
    a = b = c = u32(0xDEADBEEF + (2 << 2) + 13)   # BLI_hash_int_2d(i, 0)
    a = u32(a + i)
    c ^= b; c = u32(c - rot(b, 14))
    a ^= c; a = u32(a - rot(c, 11))
    b ^= a; b = u32(b - rot(a, 25))
    c ^= b; c = u32(c - rot(b, 16))
    a ^= c; a = u32(a - rot(c, 4))
    b ^= a; b = u32(b - rot(a, 14))
    c ^= b; c = u32(c - rot(b, 24))
    return c / 0xFFFFFFFF


@dataclass
class ShadingContext:
    uv: torch.Tensor          # (H, W, 2)
    generated: torch.Tensor   # (H, W, 3) -- object bbox normalized to [0, 1]
    object: torch.Tensor      # (H, W, 3) -- object-local coordinates
    position: torch.Tensor    # (H, W, 3) -- world position on the plane
    normal: torch.Tensor      # (H, W, 3) -- geometric normal (+Z)
    view: torch.Tensor        # (H, W, 3) -- direction toward camera
    resolution: tuple[int, int]
    camera_z: float = DEFAULT.camera_z
    # ObjectInfo Random: a per-object-name hash in [0, 1] (the canonical plane is
    # "diffbpy_plane"). Default 0.0 keeps non-canonical contexts unchanged.
    object_random: float = 0.0
    # --- Opt-in derivative-footprint knobs (defaults keep the EEVEE fit) -----
    # Filter width, in screen pixels, of Material Output's bump-only
    # displacement derivative (both the cheap synthetic-Bump path and the
    # precise subgraph re-evaluation). EEVEE hard-codes 0.1 px; 1.0 px
    # approximates Cycles' one-pixel ray-differential footprint. Plain float:
    # deliberately non-differentiable.
    displacement_filter_width: float = 0.1
    # When set, overrides every Bump node's "Filter Width" socket value (the
    # cheap forward-difference branch, the missing-socket 0.1 fallback, and
    # the precise re-evaluation offset). ``None`` keeps per-node socket
    # values. Plain float: deliberately non-differentiable.
    bump_filter_width_override: float | None = None


def make_plane_context(
    res: int | None = None,
    scene: CanonicalScene = DEFAULT,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    object_name: str = "diffbpy_plane",
    displacement_filter_width: float = 0.1,
    bump_filter_width_override: float | None = None,
    perspective_view: bool = False,
    generated_object_size: float | None = None,
) -> ShadingContext:
    """Build a context for the flat canonical plane at z=0.

    Pixel centers sample ``[0, 1]^2``; v increases upward (Blender UV convention).
    Coordinate conventions here are validated against EEVEE in the node-alignment
    tests and refined there as needed.

    Caller-facing convention — **Generated coordinates span the rendered region**:
    by default, ``generated`` x/y run 0..1 across the camera footprint (the plane
    is assumed to exactly fill the view). In Blender, Generated maps the *object
    bounding box* to [0, 1], so a capture rig whose plane extends beyond the
    camera (e.g. a 12-unit tiled plane with the camera seeing a 4-unit footprint)
    has Blender Generated spanning the full plane — shaders driven by Generated
    coordinates then render here at a larger texture scale (3x in that example)
    unless the mapping is corrected. UV-driven shaders are unaffected: ``uv`` is
    0..1 over the rendered region in both places by construction.
    ``generated_object_size`` is now the built-in way to model such rigs: set it
    to the world-space bbox size (12.0 in that example) and ``generated`` x/y
    become ``0.5 + object_xy / generated_object_size`` — a bbox of that size,
    centered at the origin, maps to [0, 1], so the rendered footprint covers a
    centered sub-range (~[1/3, 2/3] for a 4-unit footprint on a 12-unit plane).
    z stays 0.5 either way (Blender maps a degenerate bbox axis to 0.5).
    ``None`` (default) keeps the footprint-spanning convention; ``plane_size``
    still only sets the world-space span of ``object``/``position``.

    Perspective view (opt-in): ``perspective_view=True`` makes ``view`` the
    per-pixel unit direction toward a pinhole camera at ``(0, 0,
    scene.camera_z)`` — ``normalize(camera_pos - position)`` — instead of the
    constant ``+Z``. Perspective capture rigs have real view vectors that tilt
    toward the frame edge (e.g. ~18° for a 37° horizontal fov), which shapes
    specular hotspots and view-dependent terms (Fresnel, Layer Weight). The
    default ``False`` keeps the EEVEE-canonical orthographic view (+Z
    everywhere) that alignment is calibrated against; the geometric ``normal``
    stays +Z either way (the plane is flat).

    Derivative-footprint knobs (opt-in, non-differentiable): the default
    ``displacement_filter_width=0.1`` px is the EEVEE-fit footprint of the
    bump/displacement derivative; ``1.0`` px approximates Cycles' one-pixel
    ray-differential footprint (for Cycles-matching consumers).
    ``bump_filter_width_override`` forces every Bump node's Filter Width to
    the given value instead of its socket value; ``None`` (default) leaves
    per-node sockets in charge.
    """
    n = int(res or scene.resolution)
    coords = (torch.arange(n, dtype=dtype, device=device) + 0.5) / n
    v, u = torch.meshgrid(coords, coords, indexing="ij")  # rows=v, cols=u
    z0 = torch.zeros_like(u)

    uv = torch.stack([u, v], dim=-1)                       # (H, W, 2)
    half = scene.plane_size / 2.0
    obj = torch.stack([u * scene.plane_size - half,
                       v * scene.plane_size - half, z0], dim=-1)
    position = obj.clone()

    # Generated maps the object bbox to [0, 1]. A flat plane has zero z-extent, and
    # Blender maps a degenerate bbox axis to 0.5 (not 0).
    z_half = torch.full_like(u, 0.5)
    if generated_object_size is None:
        # Default convention: the bbox is the rendered footprint itself.
        generated = torch.stack([u, v, z_half], dim=-1)
    else:
        # Capture-rig convention: a bbox of the given world size, centered at the
        # origin, maps to [0, 1]; the footprint covers a centered sub-range.
        bbox = float(generated_object_size)
        generated = torch.stack([0.5 + obj[..., 0] / bbox,
                                 0.5 + obj[..., 1] / bbox, z_half], dim=-1)

    normal = torch.zeros_like(generated)
    normal[..., 2] = 1.0
    if perspective_view:
        # Per-pixel direction toward the pinhole at (0, 0, camera_z). The camera
        # sits strictly above the z=0 plane, so the length never degenerates.
        camera_pos = torch.zeros_like(position)
        camera_pos[..., 2] = scene.camera_z
        to_camera = camera_pos - position
        view = to_camera / torch.linalg.vector_norm(to_camera, dim=-1, keepdim=True)
    else:
        # EEVEE-canonical orthographic view: constant +Z.
        view = torch.zeros_like(generated)
        view[..., 2] = 1.0

    return ShadingContext(uv, generated, obj, position, normal, view, (n, n),
                          camera_z=scene.camera_z,
                          object_random=object_random(object_name),
                          displacement_filter_width=displacement_filter_width,
                          bump_filter_width_override=bump_filter_width_override)
