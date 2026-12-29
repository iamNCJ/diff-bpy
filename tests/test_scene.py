import math

import pytest

from diff_bpy.render import LightParams
from diff_bpy.scene import DEFAULT, CanonicalScene


def test_canonical_scene_default_light_energy_is_300w():
    scene = CanonicalScene()
    assert scene.light_energy == 300.0
    assert DEFAULT.light_energy == 300.0
    assert scene.light_intensity == pytest.approx(300.0 / (4.0 * math.pi))


def test_lightparams_default_matches_canonical_scene_power():
    light = LightParams()
    assert float(light.intensity) == pytest.approx(CanonicalScene().light_intensity)


def test_canonical_scene_default_world_ambient_is_zero():
    scene = CanonicalScene()
    assert scene.world_ambient == 0.0
    assert DEFAULT.world_ambient == 0.0
    assert float(LightParams().ambient) == pytest.approx(0.0)


@pytest.mark.bpy
def test_oracle_default_world_background_is_black_without_light():
    import numpy as np

    from diff_bpy.oracle import make_material, render_material

    def build(nt):
        bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse")
        bsdf.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    mat = make_material(build)
    img = render_material(mat, CanonicalScene(resolution=16, light_energy=0.0))
    assert float(np.abs(img).max()) < 1e-6
