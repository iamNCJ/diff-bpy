import torch

from diff_bpy import values


def test_color_to_float_uses_blender_luminance_weights():
    rgb = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.953, 0.382, 0.173],
        ],
        dtype=torch.float32,
    )

    out = values.convert(rgb, "float", source_type="rgba")

    # 0.953*0.2126 + 0.382*0.7152 + 0.173*0.0722 = 0.4883048 exactly.
    assert out.shape == (4, 1)
    assert torch.allclose(
        out.squeeze(-1),
        torch.tensor([0.2126, 0.7152, 0.0722, 0.4883048], dtype=torch.float32),
        atol=1e-6,
    )


def test_vector_to_float_keeps_blender_average_conversion():
    vec = torch.tensor([[1.0, 0.0, 0.0], [0.953, 0.382, 0.173]], dtype=torch.float32)

    out = values.convert(vec, "float", source_type="vector")

    assert torch.allclose(out.squeeze(-1), torch.tensor([1.0 / 3.0, 0.5027]), atol=5e-4)
