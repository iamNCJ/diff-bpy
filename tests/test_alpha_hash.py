import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.render.eevee_forward import _hashed_alpha_coverage


def test_hashed_alpha_coverage_quantizes_spatial_alpha_but_preserves_mean():
    ctx = make_plane_context(res=32)
    alpha = torch.linspace(0.0, 1.0, 32 * 32, dtype=torch.float32).reshape(32, 32, 1)

    coverage = _hashed_alpha_coverage(alpha, ctx, samples=64)

    assert coverage.shape == alpha.shape
    assert torch.all((coverage >= 0.0) & (coverage <= 1.0))
    assert torch.any((coverage - alpha).abs() > 0.01)
    assert torch.allclose(coverage.mean(), alpha.mean(), atol=0.02)
