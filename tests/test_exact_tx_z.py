"""Exact simulator TX height (organizers' 2026-12-07 correction; rule verified on all train+val rows in E007)."""

import torch

from lunar.physics import LunarPhysicsExtractor, exact_tx_height, trace_rays_gpu


def _terrain(seed=0, n=48):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(1, 1, n, n, generator=g) * 9.0 + torch.linspace(0, 6, n).view(1, 1, n, 1)).float()


def test_exact_tx_height_is_floor_of_terrain_one_row_below_plus_3():
    hm = _terrain()
    tx = torch.tensor([[10, 20]])
    h = exact_tx_height(hm, tx)
    expected = torch.floor(hm[0, 0, 11, 20] + 3.0) - hm[0, 0, 10, 20]
    assert h.shape == (1, 1, 1, 1)
    assert torch.allclose(h.view(()), expected)


def test_exact_tx_height_clamps_last_row():
    hm = _terrain()
    tx = torch.tensor([[47, 5]])
    expected = torch.floor(hm[0, 0, 47, 5] + 3.0) - hm[0, 0, 47, 5]
    assert torch.allclose(exact_tx_height(hm, tx).view(()), expected)


def test_trace_accepts_per_sample_tensor_height():
    hm = torch.cat([_terrain(0), _terrain(1)])
    tx = torch.tensor([[10, 20], [30, 8]])
    a = trace_rays_gpu(hm, tx, n_samples=16, subpixel_steps=4)
    b = trace_rays_gpu(hm, tx, n_samples=16, subpixel_steps=4, tx_h=torch.full((2, 1, 1, 1), 3.0))
    for k in ("clearance_m", "d_3d", "t_at_min"):
        assert torch.allclose(a[k], b[k])


def _bundle(hm, tx, exact):
    pe = LunarPhysicsExtractor(n_ray_samples=16, subpixel_steps=4, bistatic_grid=8, exact_tx_z=exact).eval()
    return pe(hm, tx)


def test_extractor_exact_flag_changes_features_on_real_terrain():
    hm = _terrain()
    tx = torch.tensor([[10, 20]])
    assert not torch.allclose(_bundle(hm, tx, False).feats, _bundle(hm, tx, True).feats)


def test_extractor_exact_flag_is_identity_when_rule_gives_3m():
    # Integer-valued flat terrain: floor(h + 3) - h == 3 everywhere, so both settings must agree.
    hm = torch.full((1, 1, 48, 48), 7.0)
    tx = torch.tensor([[10, 20]])
    a, b = _bundle(hm, tx, False), _bundle(hm, tx, True)
    assert torch.allclose(a.feats, b.feats) and torch.allclose(a.prior, b.prior)
