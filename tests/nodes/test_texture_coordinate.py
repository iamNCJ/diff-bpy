"""Tests for ShaderNodeTexCoord."""

import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.input import tex_coord
from diff_bpy.scene import CanonicalScene


def test_camera_coordinates_use_scene_camera_depth():
    scene = CanonicalScene(resolution=8, camera_z=5.5)
    ctx = make_plane_context(scene=scene)

    camera = tex_coord({}, {}, ctx)["Camera"]

    expected_z = torch.full_like(camera[..., 2], scene.camera_z)
    assert torch.allclose(camera[..., :2], ctx.position[..., :2])
    assert torch.allclose(camera[..., 2], expected_z)
