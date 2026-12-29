"""Build the canonical scene and render materials with EEVEE or Cycles (linear output).

EEVEE is the project's default alignment target. Cycles (``engine="CYCLES"``) is
the ground truth for features EEVEE does not shade at all — anisotropic specular
(Glossy / Metallic / Principled Anisotropy, Rotation, Tangent) — where EEVEE
falls back to the isotropic lobe (verified bit-identical) and only a path tracer
exercises the parameters. On the canonical scene the only light is a delta point
light and there is nothing to bounce, so Cycles converges at tiny sample counts
and stays comparable to the analytic forward.
"""

from __future__ import annotations

import itertools
import os
import tempfile
from typing import Callable

import numpy as np

from diff_bpy.scene import DEFAULT, CanonicalScene

# Monotonic counter so each render gets a distinct EXR filename. Combined with the
# process id below, this makes the readback path unique per (process, call): a
# fixed shared path is silently clobbered when any *other* process renders an
# oracle concurrently (the gallery generator, a parallel survey, a second test
# run), and the reader then sees the wrong render -- the wrong *resolution* raises
# "cannot reshape array of size N" and the wrong *material* corrupts the reference
# into a spurious alignment failure. Both are eliminated by not sharing the file.
_RENDER_SEQ = itertools.count()


def _clear_objects():
    import bpy

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


# Cycles compute device, resolved once per process: "GPU" when a CUDA device is
# available to Cycles, else "CPU". (The canonical scene renders in well under a
# second either way; GPU just keeps sweeps fast.)
_CYCLES_DEVICE: str | None = None


def _cycles_device() -> str:
    global _CYCLES_DEVICE
    if _CYCLES_DEVICE is not None:
        return _CYCLES_DEVICE
    import bpy

    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"
        prefs.refresh_devices()
        cuda = [d for d in prefs.devices if d.type == "CUDA"]
        for d in prefs.devices:
            d.use = d.type == "CUDA"
        _CYCLES_DEVICE = "GPU" if cuda else "CPU"
    except Exception:
        _CYCLES_DEVICE = "CPU"
    return _CYCLES_DEVICE


def _configure_cycles(scene, cfg: CanonicalScene) -> None:
    """Deterministic, denoise-free Cycles settings for the canonical scene.

    The scene's single delta point light makes direct lighting noise-free (every
    sample evaluates the same analytic closure sum), so a small sample count is
    already converged; samples only dither the sub-pixel filter position, and
    ``filter_size=0`` requests a (min-width) box filter at the pixel centre to
    match the point-sampled forward, mirroring the EEVEE box-filter path.
    """
    scene.render.engine = "CYCLES"
    scene.cycles.device = _cycles_device()
    scene.cycles.samples = cfg.cycles_samples
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.seed = 0
    scene.cycles.pixel_filter_type = "BOX" if cfg.filter_size == 0.0 else "BLACKMAN_HARRIS"


def setup_scene(cfg: CanonicalScene = DEFAULT, engine: str = "EEVEE"):
    """Configure the active scene: Standard view transform, plane, ortho cam, light.

    ``engine`` is ``"EEVEE"`` (default alignment target) or ``"CYCLES"`` (ground
    truth for anisotropic specular, which EEVEE does not shade).
    """
    import bpy

    scene = bpy.context.scene
    if engine == "CYCLES":
        _configure_cycles(scene, cfg)
    elif engine == "EEVEE":
        scene.render.engine = "BLENDER_EEVEE"
    else:
        raise ValueError(f"engine must be EEVEE or CYCLES, got {engine!r}")
    scene.render.resolution_x = cfg.resolution
    scene.render.resolution_y = cfg.resolution
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False

    # Plain linear->sRGB, no AGX/Filmic tone mapping, so output is predictable.
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    # Two orthogonal sampling axes, set so EEVEE matches the analytic forward:
    #  * filter_size = 0 -> BOX filter, which EEVEE takes when filter_radius < 0.01
    #    (eevee_film.cc); critically this path takes NO spatial TAA jitter, so every
    #    sample lands exactly on the pixel center -- matching the forward's
    #    1-sample-per-pixel grid AND keeping hash/discontinuous textures (White Noise,
    #    Voronoi cells, Gabor) bit-exact. (EEVEE's non-box filter is a Gaussian-fitted
    #    Blackman-Harris, sigma=0.284*filter_size, eevee_film_shared.hh; its jitter --
    #    even at the old filter_size=0.01, just above the box threshold -- blurred the
    #    hash textures once taa>1.)
    #  * taa_samples high -> converge EEVEE's STOCHASTIC closure sampling. EEVEE-Next
    #    picks one closure per sample on multi-lobe surfaces, so 1 sample is a single
    #    random lobe; the forward already computes the exact converged sum analytically,
    #    so the oracle needs many samples (random closure picks at the fixed center) to
    #    agree. Box filter disables only the *spatial* jitter, not this convergence.
    try:
        scene.eevee.taa_render_samples = cfg.taa_samples
    except Exception:
        pass
    try:
        scene.render.filter_size = cfg.filter_size
    except Exception:
        pass

    if scene.world is None:
        scene.world = bpy.data.worlds.new("diffbpy_world")
    ambient = float(cfg.world_ambient)
    scene.world.color = (ambient, ambient, ambient)
    # Blender 5.2 worlds are node-based by default (use_nodes deprecated, removed in 6.0).
    if scene.world.node_tree is not None:
        nodes = scene.world.node_tree.nodes
        links = scene.world.node_tree.links
        bg = nodes.get("Background") or nodes.new("ShaderNodeBackground")
        out = nodes.get("World Output") or nodes.new("ShaderNodeOutputWorld")
        bg.inputs["Color"].default_value = (ambient, ambient, ambient, 1.0)
        bg.inputs["Strength"].default_value = 1.0
        for link in list(out.inputs["Surface"].links):
            links.remove(link)
        links.new(bg.outputs["Background"], out.inputs["Surface"])

    _clear_objects()
    coll = scene.collection

    # Flat plane at z=0 facing +Z, built without bpy.ops (headless-safe).
    half = cfg.plane_size / 2.0
    mesh = bpy.data.meshes.new("diffbpy_plane")
    verts = [(-half, -half, 0.0), (half, -half, 0.0), (half, half, 0.0), (-half, half, 0.0)]
    mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
    mesh.update()
    uv = mesh.uv_layers.new(name="UVMap")
    for loop_idx, uvcoord in enumerate([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
        uv.data[loop_idx].uv = uvcoord
    plane = bpy.data.objects.new("diffbpy_plane", mesh)
    coll.objects.link(plane)

    cam_data = bpy.data.cameras.new("diffbpy_cam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = cfg.camera_ortho_scale
    cam = bpy.data.objects.new("diffbpy_cam", cam_data)
    coll.objects.link(cam)
    cam.location = (0.0, 0.0, cfg.camera_z)
    cam.rotation_euler = (0.0, 0.0, 0.0)  # looking down -Z
    scene.camera = cam

    light_data = bpy.data.lights.new("diffbpy_light", type="POINT")
    light_data.energy = cfg.light_energy
    light = bpy.data.objects.new("diffbpy_light", light_data)
    coll.objects.link(light)
    light.location = cfg.light_location

    return scene, plane


def make_material(build_fn: Callable, name: str = "diffbpy_test"):
    """Create a node-based material and let ``build_fn(node_tree)`` populate it."""
    import bpy

    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    build_fn(nt)
    return mat


def render_material(material, cfg: CanonicalScene = DEFAULT, engine: str = "EEVEE") -> np.ndarray:
    """Render ``material`` on the canonical plane; return linear RGB (H, W, 3), top-down."""
    import bpy

    scene, plane = setup_scene(cfg, engine)
    plane.data.materials.clear()
    plane.data.materials.append(material)

    # Unique per (process, call) so a concurrent oracle render in another process
    # cannot clobber the file between write and read-back (see ``_RENDER_SEQ``).
    path = os.path.join(
        tempfile.gettempdir(),
        f"diffbpy_oracle_{os.getpid()}_{next(_RENDER_SEQ)}.exr",
    )
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "32"
    scene.render.use_file_extension = False  # write exactly to ``path``
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)

    img = bpy.data.images.load(path, check_existing=False)
    try:
        px = np.array(img.pixels[:], dtype=np.float32).reshape(cfg.resolution, cfg.resolution, 4)
    finally:
        bpy.data.images.remove(img)
        try:
            os.remove(path)
        except OSError:
            pass

    # Blender stores pixels bottom-up (row 0 = bottom of frame). make_plane_context
    # uses the same convention (row 0 = small v), so we do NOT flip -- the arrays
    # align row-for-row.
    return px[..., :3].copy()
