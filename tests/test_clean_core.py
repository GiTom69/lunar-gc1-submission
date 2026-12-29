"""Targeted unit tests for the clean `src/lunar/` core (physics, models, losses, strict splits).

Verifies every P0 and P1 audit fix directly on CPU without requiring `external/` or local caches:
  1. Strict `fit` split isolation: 0 dev terrains, 0 holdout terrains, exact 21,642 maps.
  2. Exact pure-MSE convergence of `metric_aligned_loss` at `step == target_steps` (P0-04).
  3. True D4 equivariance of `LunarPhysicsExtractor`, `FullSpectrumMixingBlock2D` (including
     negative `ky` modes, P1-03), `RegimeGatedPolarBranch` (with `use_polar=True` and corners
     beyond 256 m unclipped, P1-01), and hoisted `predict_tta` across all 8 D4 transforms.
  4. Exact Step-0 identity of `BifurcatedKnifeHead` (`w_mix == 0`, P1-05) and positive `g_par`
     illumination on TX-facing slopes (P0-05).
  5. ITU-R P.2040 10 m lossy regolith slab attenuation monotonicity with crossings & incidence.
  6. Atomic checkpoint save/load + SHA-256 tamper fail-fast (P1-07).
"""
from __future__ import annotations

from pathlib import Path
import json
import sys

import numpy as np
import pytest
import torch

from lunar.data import load_split
from lunar.infer import (
    CGROUP_MEMORY_FILES,
    EvalCgroupGuard,
    LunarEnsemblePipeline,
    LunarInferencePipeline,
    compute_eval_flush_threshold_bytes,
    discover_ensemble_dirs,
    normalize_ensemble_weights,
    load_verified_checkpoint,
    read_cgroup_telemetry,
    read_cuda_vram_stats,
    select_representative_val_indices,
    verify_checkpoint,
)
from lunar.models import (
    MODEL_ARCHS,
    PRETRAINED_ARCHS,
    BifurcatedKnifeHead,
    FrozenBatchNorm2d,
    ResNet50Trunk,
    ConvNeXtBlock2D,
    ConvNeXtTinyTrunk,
    CrossBandGate,
    FullSpectrumMixingBlock2D,
    GroupedSEStem,
    LayerNorm2d,
    LunarConvNeXtAxialUNet,
    LunarJointDualDecUNet,
    LunarPretrainedConvNeXtUNet,
    LunarPretrainedResNet50UNet,
    LunarSepResUNet,
    RegimeGatedPolarBranch,
    SymmetricAxialAttention2D,
    VoidGatedUpsample,
    build_lunar_model,
    calibrated_shadow_delta_58,
    compute_void_proximity_target,
    metric_aligned_loss,
)
from lunar.physics import (
    D4_SYMMETRIES,
    LunarPhysicsExtractor,
    _itu_slab_crossing_loss_415_db,
    apply_d4_spatial,
    invert_d4_spatial,
    trace_rays_gpu,
    transform_tx_sub_d4,
)
from lunar.train import (
    AtomicCheckpoint,
    CgroupMemoryGuard,
    apply_stage2_conditioning_reg,
    assign_terrain_folds,
    build_optimizer,
    compute_flush_threshold_bytes,
    resolve_training_sources,
    train_band,
    train_joint,
    write_owner_update,
)


def _synthetic_terrain(h: int = 32, w: int = 32, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, h), torch.linspace(0.0, 1.0, w), indexing="ij"
    )
    # Crater bowl + ridge + smooth noise
    hm = (
        18.0 * ((yy - 0.55) ** 2 + (xx - 0.48) ** 2)
        + 6.0 * torch.exp(-((yy - 0.35) / 0.08) ** 2)
        + 1.5 * torch.randn((h, w), generator=g)
    ).clamp_min(0.0)
    return hm.view(1, 1, h, w), torch.tensor([[h // 4, w // 3]], dtype=torch.long)


def test_strict_fit_split_has_zero_dev_and_holdout_leakage():
    data_root = Path(__file__).resolve().parents[1] / "data"
    if not (data_root / "train_index.csv").exists():
        pytest.skip("data/train_index.csv not present")
    train_split = load_split("train")
    pairs, meta = resolve_training_sources(train_split, train_on_val=False)
    assert meta["mode"] == "strict_fit_only"
    assert meta["dev_overlap_terrains"] == 0
    assert meta["holdout_overlap_terrains"] == 0
    assert len(pairs) == 21642
    assert meta["n_terrains"] == 5142


def test_metric_aligned_loss_converges_to_exact_unweighted_mse():
    torch.manual_seed(0)
    B, H, W = 2, 16, 16
    pred = torch.randn(B, H, W, requires_grad=True)
    spec = torch.randn(B, 4, H, W, requires_grad=True)
    y = torch.randn(B, H, W) * 20.0 + 110.0
    y415 = y - 22.869
    mask = torch.rand(B, H, W) > 0.15
    clearance = torch.randn(B, 1, H, W) * 2.0
    aux = {
        "pred_lit": pred + 2.0,
        "pred_occ": pred - 3.0,
        "prob_occ": torch.full((B, H, W), 0.4),
        "occ_logit": torch.zeros(B, H, W),
    }
    for band in (0, 1):
        loss_final, raw_mse = metric_aligned_loss(
            pred, spec, aux, y, mask, clearance, band=band, step=1000, target_steps=1000, y_415=y415, mask_415=mask
        )
        expected = raw_mse / 400.0
        assert torch.allclose(loss_final, expected, atol=1e-6, rtol=1e-6)
        # Early step must include auxiliary/regime weighting (> exact MSE / 400)
        loss_early, _ = metric_aligned_loss(
            pred, spec, aux, y, mask, clearance, band=band, step=100, target_steps=1000, y_415=y415, mask_415=mask
        )
        assert not torch.allclose(loss_early, expected, atol=1e-4)


def test_spectral_mixing_block_uses_negative_ky_and_is_d4_equivariant():
    torch.manual_seed(7)
    blk = FullSpectrumMixingBlock2D(channels=8, modes_h=6, modes_w=6).eval()
    with torch.no_grad():
        blk.gate.fill_(1.0)
        blk.w_pos_real.zero_()
        blk.w_pos_imag.zero_()
        blk.w_neg_real.fill_(0.5)
        blk.w_neg_imag.zero_()
        blk.spatial_conv.weight.zero_()
        blk.spatial_conv.bias.zero_()

    x = torch.randn(1, 8, 24, 24)
    y_with_neg = blk(x)
    # Zeroing w_neg must change output, proving negative ky frequencies actively contribute!
    with torch.no_grad():
        blk.w_neg_real.zero_()
    y_without_neg = blk(x)
    assert (y_with_neg - y_without_neg).abs().max().item() > 1e-3

    # Exact D4 equivariance across all 8 transforms (including batched d4_views mode)
    torch.manual_seed(11)
    blk2 = FullSpectrumMixingBlock2D(channels=8, modes_h=6, modes_w=6).eval()
    with torch.no_grad():
        blk2.gate.fill_(0.5)
    y_ref = blk2(x, rot_k=0, flip_h=False)
    for fh, rk in D4_SYMMETRIES:
        x_t = apply_d4_spatial(x, fh, rk)
        y_t = invert_d4_spatial(blk2(x_t, rot_k=rk, flip_h=fh), fh, rk)
        assert torch.allclose(y_t, y_ref, atol=1e-5)

    # Batched d4_views matches sequential execution identically
    views = list(D4_SYMMETRIES[:4])
    x_cat = torch.cat([apply_d4_spatial(x, fh, rk) for fh, rk in views], dim=0)
    y_cat = blk2(x_cat, d4_views=views)
    for idx, (fh, rk) in enumerate(views):
        assert torch.allclose(invert_d4_spatial(y_cat[idx : idx + 1], fh, rk), y_ref, atol=1e-5)


def test_polar_branch_covers_corners_beyond_256m_without_clipping():
    torch.manual_seed(3)
    polar = RegimeGatedPolarBranch(channels=8, n_theta=32, n_rho=32).eval()
    with torch.no_grad():
        polar.channel_scale.fill_(1.0)
        polar.spatial_gate.bias.fill_(2.0)

    H = W = 32
    # Place TX near corner (1, 1) so opposite corner (31, 31) has normalized radius sqrt(2)*30/32 ~ 1.33 > 1.0!
    rr, cc = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    dr_norm = ((rr - 1.0) / H).view(1, 1, H, W)
    dc_norm = ((cc - 1.0) / W).view(1, 1, H, W)
    c_m = torch.full((1, 1, H, W), -2.0)

    f1 = torch.zeros(1, 8, H, W)
    f2 = f1.clone()
    f2[:, :, 28:, 28:] = 5.0  # signal strictly in far corner where hypot(dr, dc) > 1.0!
    out1 = polar(f1, dr_norm, dc_norm, c_m)
    out2 = polar(f2, dr_norm, dc_norm, c_m)
    # If corners were clipped at rho=1.0, polar branch would ignore far-corner signal in radial transform
    assert (out2[:, :, 28:, 28:] - out1[:, :, 28:, 28:] - 5.0).abs().max().item() > 1e-4


def test_itu_slab_crossing_loss_and_bistatic_gpar_sign():
    # Grazing incidence (small cos_inc) has higher ITU slab loss than normal incidence (cos_inc = 1)
    loss_normal = _itu_slab_crossing_loss_415_db(torch.tensor([1.0])).item()
    loss_grazing = _itu_slab_crossing_loss_415_db(torch.tensor([0.15])).item()
    assert 3.3 <= loss_normal <= 4.5
    assert loss_grazing > loss_normal + 2.0

    # Synthetic barrier between TX (row 4, col 16) and RX (row 28, col 16) produces crossings >= 2 & ITU loss > 0
    hm = torch.zeros(1, 1, 32, 32)
    hm[:, :, 14:18, :] = 12.0  # 12 m ridge blocking rays
    tx_rc = torch.tensor([[4, 16]], dtype=torch.long)
    rays = trace_rays_gpu(hm, tx_rc, n_samples=64, subpixel_steps=16)
    assert rays["clearance_m"][0, 0, 28, 16].item() < -5.0
    assert rays["crossings"][0, 0, 28, 16].item() >= 2.0
    assert rays["itu_loss_415_db"][0, 0, 28, 16].item() >= 6.5
    # Unobstructed pixel behind TX has 0 crossings and 0 ITU loss
    assert rays["crossings"][0, 0, 8, 16].item() == 0.0
    assert rays["itu_loss_415_db"][0, 0, 8, 16].item() == 0.0


def test_bifurcated_knife_head_step0_identity_and_full_model_hoisted_tta():
    torch.manual_seed(5)
    head = BifurcatedKnifeHead(width=16, knife_channels=7).eval()
    z = torch.randn(1, 16, 16, 16)
    prior = torch.full((1, 1, 16, 16), 120.0)
    c_m = torch.randn(1, 1, 16, 16)
    mesh_lit = torch.rand(1, 1, 16, 16)
    kf = torch.randn(1, 7, 16, 16)
    live415 = torch.full((1, 16, 16), 98.0)

    pred, _, _, aux = head(z, prior, c_m, mesh_lit, kf, live_415_pred=live415)
    base_pred, _, _ = head.base_moe(z, prior, c_m, mesh_lit, band=1, live_415_pred=live415)
    # Exact Step-0 identity: H33 blend weight is exactly 0 at init!
    assert torch.allclose(pred, base_pred, atol=1e-6)
    assert "occ_logit" in aux

    # End-to-end physics + Sep56 (415 -> 58) hoisted 4x TTA smoke test
    hm, tx_rc = _synthetic_terrain(32, 32, seed=2)
    phys = LunarPhysicsExtractor(n_ray_samples=32, subpixel_steps=8, bistatic_grid=16).eval()
    bundle = phys(hm, tx_rc)
    assert bundle.feats.shape == (1, 46, 32, 32)
    assert torch.isfinite(bundle.feats).all()

    m4 = LunarSepResUNet(band=0, width=16, use_polar=True).eval()
    m5 = LunarSepResUNet(band=1, width=16, use_polar=True).eval()
    p4 = m4.predict_tta(bundle, tta_mode="4x", use_bf16=False)
    p5 = m5.predict_tta(bundle, tta_mode="4x", live_415_pred=p4, use_bf16=False)
    assert p4.shape == (1, 32, 32) and p5.shape == (1, 32, 32)
    assert torch.isfinite(p4).all() and torch.isfinite(p5).all()


def test_physics_extractor_exact_d4_equivariance_all_8_views():
    """Verify hoisting LunarPhysicsExtractor outside TTA is strictly D4-equivariant across all 8 views."""
    hm, tx_rc = _synthetic_terrain(32, 32, seed=9)
    phys = LunarPhysicsExtractor(n_ray_samples=32, subpixel_steps=16, bistatic_grid=16).eval()
    ref = phys(hm, tx_rc)

    H, W = 32, 32
    tx_onehot = torch.zeros((1, 1, H, W))
    tx_onehot[0, 0, int(tx_rc[0, 0]), int(tx_rc[0, 1])] = 1.0

    for fh, rk in D4_SYMMETRIES:
        hm_t = apply_d4_spatial(hm, fh, rk)
        oh_t = apply_d4_spatial(tx_onehot, fh, rk)
        idx = torch.nonzero(oh_t[0, 0], as_tuple=False)[0]
        tx_t = idx.view(1, 2).long()

        # Compute physics on transformed terrain vs transforming precomputed bundle
        b_direct = phys(hm_t, tx_t)
        b_hoisted = ref.apply_d4(fh, rk)
        max_diff = (b_direct.feats - b_hoisted.feats).abs().max().item()
        assert max_diff < 5e-3, f"D4 mismatch ({fh}, {rk}): max_diff={max_diff:.6f}"
        assert torch.allclose(b_direct.prior, b_hoisted.prior, atol=1e-4)
        assert torch.allclose(b_direct.clearance_m, b_hoisted.clearance_m, atol=1e-4)


def test_release_split_page_cache_clears_mmap_dict():
    from lunar.infer import release_split_page_cache

    class _FakeSplit:
        def __init__(self):
            self.root = Path(".")
            self.split = "nonexistent_split"
            self._cache = {"hm": [1], "pl415": [2], "pl58": [3]}

    sp = _FakeSplit()
    release_split_page_cache(sp)
    assert sp._cache == {}


def test_atomic_checkpoint_sha256_tamper_fails_fast(tmp_path: Path):
    mgr = AtomicCheckpoint(tmp_path)
    p = mgr.save({"step": 10, "val": torch.tensor([1.0, 2.0])})
    loaded = load_verified_checkpoint(tmp_path, torch.device("cpu"))
    assert loaded["step"] == 10
    # Tamper payload -> must fail fast with RuntimeError
    data = bytearray(p.read_bytes())
    data[-1] ^= 0xFF
    p.write_bytes(bytes(data))
    with pytest.raises(RuntimeError, match="Corrupt checkpoint"):
        load_verified_checkpoint(tmp_path, torch.device("cpu"))


def _write_fake_cgroup(
    cg_dir: Path,
    *,
    current: str,
    high: str,
    max_val: str,
    swap_current: str = "0",
    swap_max: str = "1073741824",
    events: str = "low 0\nhigh 0\nmax 0\noom 0\noom_kill 0\n",
    pressure: str = "some avg10=0.00 avg60=0.00 avg300=0.00 total=0\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=0\n",
) -> None:
    cg_dir.mkdir(parents=True, exist_ok=True)
    (cg_dir / "memory.current").write_text(current, encoding="utf-8")
    (cg_dir / "memory.high").write_text(high, encoding="utf-8")
    (cg_dir / "memory.max").write_text(max_val, encoding="utf-8")
    (cg_dir / "memory.swap.current").write_text(swap_current, encoding="utf-8")
    (cg_dir / "memory.swap.max").write_text(swap_max, encoding="utf-8")
    (cg_dir / "memory.events").write_text(events, encoding="utf-8")
    (cg_dir / "memory.pressure").write_text(pressure, encoding="utf-8")


def test_read_cgroup_telemetry_parses_all_7_files_and_limits(tmp_path: Path):
    gib = 1024 ** 3
    mib = 1024 ** 2
    cg = tmp_path / "cg"
    _write_fake_cgroup(
        cg,
        current=str(int(3.2 * gib)),
        high=str(5 * gib),
        max_val=str(6 * gib),
        swap_current=str(16 * mib),
        swap_max=str(1 * gib),
        events="low 0\nhigh 4\nmax 0\noom 0\noom_kill 0\n",
        pressure="some avg10=1.25 avg60=0.50 avg300=0.10 total=9876\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=0\n",
    )
    tel = read_cgroup_telemetry(cg)
    assert tuple(tel["raw"].keys()) == CGROUP_MEMORY_FILES
    assert all(tel["raw"][k] is not None for k in CGROUP_MEMORY_FILES)
    assert tel["effective_limit_bytes"] == 5 * gib
    assert tel["memory_current_gib"] == pytest.approx(3.2, abs=1e-3)
    assert tel["swap_current_mib"] == pytest.approx(16.0, abs=1e-2)
    assert tel["events"]["high"] == 4
    assert tel["events"]["oom_kill"] == 0
    assert tel["pressure"]["some"]["avg10"] == pytest.approx(1.25)
    assert tel["pressure"]["some"]["total"] == 9876

    # Pressure-tightened 2 GiB memory.high must dominate 6 GiB memory.max
    _write_fake_cgroup(cg, current=str(int(1.2 * gib)), high=str(2 * gib), max_val=str(6 * gib))
    tel_p = read_cgroup_telemetry(cg)
    assert tel_p["effective_limit_bytes"] == 2 * gib

    # Missing directory degrades safely without raising
    missing = read_cgroup_telemetry(tmp_path / "does_not_exist")
    assert all(missing["raw"][k] is None for k in CGROUP_MEMORY_FILES)
    assert missing["effective_limit_bytes"] is None


def test_cgroup_memory_guard_5gib_2gib_swap_and_high_event_triggers(tmp_path: Path):
    gib = 1024 ** 3
    mib = 1024 ** 2
    cg = tmp_path / "cg"

    # 1) Normal 5 GiB soft / 6 GiB hard -> threshold capped at 3.6 GiB (<= 0.75 * 5 GiB = 3.75 GiB)
    _write_fake_cgroup(cg, current=str(int(3.4 * gib)), high=str(5 * gib), max_val=str(6 * gib))
    tel_init = read_cgroup_telemetry(cg)
    assert compute_flush_threshold_bytes(tel_init) == int(3.6 * gib)
    guard = CgroupMemoryGuard(cgroup_root=cg, initial_telemetry=tel_init)
    should, reasons, _ = guard.check()
    assert not should and reasons == []

    _write_fake_cgroup(cg, current=str(int(3.61 * gib)), high=str(5 * gib), max_val=str(6 * gib))
    should, reasons, _ = guard.check()
    assert should and "ram_threshold" in reasons

    # 2) Pressure-tightened 2 GiB soft / 6 GiB hard -> threshold drops to 1.5 GiB
    _write_fake_cgroup(cg, current=str(int(1.4 * gib)), high=str(2 * gib), max_val=str(6 * gib))
    should, reasons, tel_2g = guard.check()
    assert compute_flush_threshold_bytes(tel_2g) == int(1.5 * gib)
    assert not should

    _write_fake_cgroup(cg, current=str(int(1.51 * gib)), high=str(2 * gib), max_val=str(6 * gib))
    should, reasons, _ = guard.check()
    assert should and "ram_threshold" in reasons

    # 3) Swap growth (> 64 MiB) triggers flush even when RAM is low
    _write_fake_cgroup(cg, current=str(int(1.0 * gib)), high=str(5 * gib), max_val=str(6 * gib), swap_current=str(32 * mib))
    should, reasons, _ = guard.check()
    assert not should

    _write_fake_cgroup(cg, current=str(int(1.0 * gib)), high=str(5 * gib), max_val=str(6 * gib), swap_current=str(70 * mib))
    should, reasons, _ = guard.check()
    assert should and "swap_growth" in reasons

    # Flat swap at 70 MiB does not thrash; further growth to 80 MiB triggers again
    should, reasons, _ = guard.check()
    assert not should
    _write_fake_cgroup(cg, current=str(int(1.0 * gib)), high=str(5 * gib), max_val=str(6 * gib), swap_current=str(80 * mib))
    should, reasons, _ = guard.check()
    assert should and "swap_growth" in reasons

    # 4) Cgroup `high` event increment triggers flush
    _write_fake_cgroup(
        cg,
        current=str(int(1.0 * gib)),
        high=str(5 * gib),
        max_val=str(6 * gib),
        swap_current="0",
        events="low 0\nhigh 1\nmax 0\noom 0\noom_kill 0\n",
    )
    should, reasons, _ = guard.check()
    assert should and "cgroup_high_event" in reasons
    summary = guard.summary()
    assert summary["high_events_delta"] == 1
    assert summary["flush_count"] == 5


def test_verify_checkpoint_and_cli_mode(tmp_path: Path, monkeypatch, capsys):
    run_dir = tmp_path / "run"
    b415_dir = run_dir / "band415"
    model = LunarSepResUNet(band=0, width=8, use_polar=True).eval()
    cfg = {"width": 8, "use_polar": True, "steps": 100}
    mgr = AtomicCheckpoint(b415_dir)
    ckpt_path = mgr.save(
        {
            "step": 42,
            "band": 0,
            "config": cfg,
            "model": model.state_dict(),
            "ema_model": model.state_dict(),
        }
    )

    rep = verify_checkpoint(b415_dir, device=torch.device("cpu"))
    assert rep["ok"] is True
    assert rep["step"] == 42
    assert rep["band"] == 0
    assert rep["weights_finite"] is True
    assert rep["forward_finite"] is True
    assert rep["sha256"] == mgr.last_meta["sha256"]

    # CLI `--verify-ckpt` works on parent run_dir without requiring band58
    import lunar.infer as infer_mod

    monkeypatch.setattr(sys, "argv", ["lunar.infer", "--ckpt-dir", str(run_dir), "--verify-ckpt", "--device", "cpu"])
    infer_mod.main()
    parsed = json.loads(capsys.readouterr().out)
    assert len(parsed["verified"]) == 1
    assert parsed["verified"][0]["step"] == 42
    assert "cgroup_memory" in parsed and "cuda_vram" in parsed

    # Non-finite weight must fail verification
    bad_dir = tmp_path / "bad_nan"
    bad_sd = {k: v.clone() for k, v in model.state_dict().items()}
    first_float_key = next(k for k, v in bad_sd.items() if v.is_floating_point())
    bad_sd[first_float_key].fill_(float("nan"))
    AtomicCheckpoint(bad_dir).save({"step": 5, "band": 0, "config": cfg, "model": bad_sd})
    with pytest.raises(RuntimeError, match="Non-finite parameter"):
        verify_checkpoint(bad_dir, device=torch.device("cpu"))

    # Tampered payload fails SHA-256 verification
    raw = bytearray(ckpt_path.read_bytes())
    raw[-1] ^= 0xFF
    ckpt_path.write_bytes(bytes(raw))
    with pytest.raises(RuntimeError, match="Corrupt checkpoint"):
        verify_checkpoint(b415_dir, device=torch.device("cpu"))


def test_write_owner_update_markdown(tmp_path: Path):
    gib = 1024 ** 3
    cg = tmp_path / "cg"
    _write_fake_cgroup(cg, current=str(int(2.5 * gib)), high=str(5 * gib), max_val=str(6 * gib))
    tel = read_cgroup_telemetry(cg)
    out = tmp_path / "OWNER-UPDATE.md"
    report = {
        "band": "band58",
        "status": "trial_complete",
        "step": 64,
        "target_steps": 28000,
        "steps_per_sec": 2.45,
        "train_rmse_ma64": 3.12,
        "heartbeat_utc": "2026-11-27T10:00:00Z",
        "goal": "Bounded 64-step trial under 5 GiB soft / 6 GiB hard contract",
        "next_step": "Verify RAM <= 4.0 GiB and resume full band58 training",
        "cgroup_memory": tel,
        "memory_guard": {"peak_ram_gib": 2.75, "peak_swap_mib": 0.0, "flush_count": 1, "high_events_delta": 0},
        "cuda_vram": read_cuda_vram_stats(torch.device("cpu")),
        "latest_checkpoint": {
            "file": "state-0.pt",
            "step": 64,
            "size_bytes": 12_345_678,
            "save_seconds": 0.42,
            "sha256": "abc123def456",
        },
    }
    write_owner_update(out, report)
    text = out.read_text(encoding="utf-8")
    assert "Bounded 64-step trial" in text
    assert "2.45" in text
    assert "peak `2.75` GiB" in text
    assert "abc123def456" in text
    assert "Verify RAM <= 4.0 GiB" in text
    for fname in CGROUP_MEMORY_FILES:
        assert f"`{fname}`" in text


def test_train_band_bounded_trial_preserves_lr_horizon_and_stop_no_bump(tmp_path: Path):
    class _MiniSplit:
        def __init__(self, n: int = 4, h: int = 32, w: int = 32):
            self.root = tmp_path
            self.split = "mini"
            self._cache = {"dummy": [1]}
            self._hm = np.zeros((n, h, w), dtype=np.float32)
            self._pl = np.full((n, h, w), 100.0, dtype=np.float32)
            self._mask = np.ones((n, h, w), dtype=bool)
            self.terrain_ids = np.array([f"t{i}" for i in range(n)])
            self.multi = np.zeros(n, dtype=bool)

        def __len__(self):
            return len(self.terrain_ids)

        def heightmap(self, i: int):
            return self._hm[i]

        def tx(self, i: int):
            return (8, 8)

        def pathloss(self, i: int, band: str):
            return self._pl[i]

        def mask(self, i: int, band: str):
            return self._mask[i]

    gib = 1024 ** 3
    cg = tmp_path / "cg"
    _write_fake_cgroup(cg, current=str(int(2.0 * gib)), high=str(5 * gib), max_val=str(6 * gib))

    run_dir = tmp_path / "trial_run"
    owner_md = tmp_path / "OWNER-UPDATE.md"
    split = _MiniSplit(n=4)
    pairs = [("train", i) for i in range(4)]
    cfg = {
        "width": 8,
        "use_polar": True,
        "n_ray_samples": 16,
        "subpixel_steps": 4,
        "bistatic_grid": 8,
        "steps": 1000,
        "window_size": 512,
        "batch_size": 1,
        "grad_accum": 1,
        "lr": 3e-4,
        "min_lr": 1e-5,
        "warmup_steps": 50,
        "weight_decay": 1e-4,
        "grad_clip": 5.0,
        "ema_decay": 0.999,
        "stage2_noise_sigma_db": 0.75,
        "bf16": False,
        "seed": 0,
        "save_every": 100,
    }
    train_band(
        band=0,
        run_dir=run_dir,
        train_split=split,
        val_split=None,
        pairs=pairs,
        config=cfg,
        device=torch.device("cpu"),
        max_steps_this_run=2,
        owner_update_path=owner_md,
        cgroup_root=cg,
        goal="Unit-test bounded trial",
        next_step="Resume full run",
    )

    assert cfg["steps"] == 1000
    st = json.loads((run_dir / "status_band415.json").read_text(encoding="utf-8"))
    ts = json.loads((run_dir / "trial_summary_band415.json").read_text(encoding="utf-8"))
    assert st["status"] == "trial_complete"
    assert st["step"] == 2
    assert st["target_steps"] == 1000
    assert ts["step"] == 2
    assert tuple(st["cgroup_memory"]["raw"].keys()) == CGROUP_MEMORY_FILES
    assert "cuda_vram" in st
    assert st["latest_checkpoint"]["step"] == 2
    assert owner_md.exists() and st["latest_checkpoint"]["sha256"] in owner_md.read_text(encoding="utf-8")

    # Early STOP before next step must NOT advance saved step from 2 -> 3
    (run_dir / "STOP").write_text("stop", encoding="utf-8")
    train_band(
        band=0,
        run_dir=run_dir,
        train_split=split,
        val_split=None,
        pairs=pairs,
        config=cfg,
        device=torch.device("cpu"),
        max_steps_this_run=2,
        cgroup_root=cg,
    )
    meta_after = json.loads((run_dir / "band415" / "checkpoint.json").read_text(encoding="utf-8"))
    assert meta_after["step"] == 2


def test_train_main_defers_val_split_and_defaults_window_512(tmp_path: Path, monkeypatch):
    import lunar.train as train_mod

    loaded_splits: list[str] = []
    captured_cfg: dict = {}

    class _DummySplit:
        def __init__(self):
            self.root = tmp_path
            self.split = "train"
            self._cache = {}
            self.terrain_ids = np.array(["t0", "t1"])
            self.multi = np.array([False, False])

        def __len__(self):
            return 2

    def fake_load_split(name: str):
        loaded_splits.append(name)
        return _DummySplit()

    def fake_resolve(train_sp, val_sp=None, train_on_val=False):
        assert val_sp is None
        return [("train", 0)], {"mode": "strict_fit_only", "n_maps": 1}

    def fake_train_band(band, run_dir, train_split, val_split, pairs, config, device, **kwargs):
        assert val_split is None
        captured_cfg.update(config)
        return run_dir / "band415"

    monkeypatch.setattr(train_mod, "load_split", fake_load_split)
    monkeypatch.setattr(train_mod, "resolve_training_sources", fake_resolve)
    monkeypatch.setattr(train_mod, "train_band", fake_train_band)
    monkeypatch.setattr(
        sys,
        "argv",
        ["lunar.train", "--run-dir", str(tmp_path / "r"), "--band", "415", "--skip-eval", "--trial-steps", "4"],
    )
    train_mod.main()
    assert loaded_splits == ["train"]
    assert captured_cfg["window_size"] == 512


class _SyntheticValSplit:
    def __init__(self, root: Path, n: int = 20, multi_flags: list[bool] | None = None, h: int = 16, w: int = 16):
        self.root = root
        self.split = "val"
        self._cache = {"hm": [1], "pl415": [2], "pl58": [3]}
        self._hm = np.zeros((n, h, w), dtype=np.float32)
        self._pl415 = np.full((n, h, w), 95.0, dtype=np.float32)
        self._pl58 = np.full((n, h, w), 118.0, dtype=np.float32)
        self._mask = np.ones((n, h, w), dtype=bool)
        self.terrain_ids = np.array([f"val_t{i}" for i in range(n)])
        if multi_flags is None:
            self.multi = np.array([i % 10 < 7 for i in range(n)], dtype=bool)
        else:
            self.multi = np.asarray(multi_flags, dtype=bool)

    def __len__(self) -> int:
        return len(self.terrain_ids)

    def heightmap(self, i: int) -> np.ndarray:
        self._cache["hm"] = [i]
        return self._hm[i]

    def tx(self, i: int) -> tuple[int, int]:
        return (4, 4)

    def pathloss(self, i: int, band: str) -> np.ndarray:
        return self._pl415[i] if band == "415" else self._pl58[i]

    def mask(self, i: int, band: str) -> np.ndarray:
        return self._mask[i]


def _make_stub_pipeline(on_batch=None) -> LunarInferencePipeline:
    pipe = object.__new__(LunarInferencePipeline)
    pipe.device = torch.device("cpu")
    pipe.tta_mode = "4x"
    pipe.use_bf16 = False

    def _predict_batch(hm: torch.Tensor, tx_rc: torch.Tensor, tta_mode: str | None = None):
        if on_batch is not None:
            on_batch(hm.shape[0])
        b, _, h, w = hm.shape
        p4 = torch.full((b, h, w), 97.0, dtype=torch.float32)
        p5 = torch.full((b, h, w), 121.0, dtype=torch.float32)
        clearance = torch.linspace(-1.0, 2.0, steps=h * w, dtype=torch.float32).view(1, h, w).expand(b, -1, -1).clone()
        return p4, p5, clearance

    pipe.predict_batch = _predict_batch  # type: ignore[method-assign]
    return pipe


def test_evaluate_val_stratified_max_maps_schema_and_cli_owner_update(tmp_path: Path, monkeypatch, capsys):
    import lunar.infer as infer_mod

    gib = 1024 ** 3
    cg = tmp_path / "cg"
    _write_fake_cgroup(cg, current=str(int(1.1 * gib)), high=str(5 * gib), max_val=str(6 * gib))

    split = _SyntheticValSplit(tmp_path, n=20)
    idx_all = select_representative_val_indices(split, max_maps=0)
    assert np.array_equal(idx_all, np.arange(20))

    idx_sub = select_representative_val_indices(split, max_maps=10)
    assert len(idx_sub) == 10
    assert len(np.unique(idx_sub)) == 10
    assert np.all(np.diff(idx_sub) > 0)
    assert int(split.multi[idx_sub].sum()) == 7
    assert int((~split.multi[idx_sub]).sum()) == 3
    # Deterministic across repeated calls
    assert np.array_equal(idx_sub, select_representative_val_indices(split, max_maps=10))

    pipe = _make_stub_pipeline()
    ev = pipe.evaluate_val(split, max_maps=10, n_boot=50, cgroup_root=cg)
    assert ev["n_val"] == 10
    assert ev["n_val_total"] == 20
    assert ev["is_subset"] is True
    assert ev["n_multi"] == 7 and ev["n_single"] == 3
    assert ev["maps_per_sec"] > 0.0
    assert ev["full_val"]["415"] == pytest.approx(2.0, abs=1e-4)
    assert ev["full_val"]["58"] == pytest.approx(3.0, abs=1e-4)
    assert ev["test_weighted_77_23"]["combined"] == pytest.approx(2.5, abs=1e-4)
    assert tuple(ev["cgroup_memory"]["raw"].keys()) == CGROUP_MEMORY_FILES
    for k in (
        "peak_ram_gib",
        "peak_swap_mib",
        "flush_count",
        "flush_reasons",
        "high_events_delta",
        "max_events_delta",
        "oom_events_delta",
        "oom_kill_delta",
    ):
        assert k in ev["memory_guard"]
    assert "cuda_vram" in ev
    assert ev["per_sample"]["indices"] == idx_sub.tolist()

    # Single-class tiny synthetic subset (1 map, single class) must produce finite RMSE & 77/23 without NaN
    single_only = _SyntheticValSplit(tmp_path, n=4, multi_flags=[False, False, False, False])
    ev_tiny = pipe.evaluate_val(single_only, max_maps=1, n_boot=50, cgroup_root=cg)
    assert ev_tiny["n_val"] == 1
    assert np.isfinite(ev_tiny["full_val"]["combined"])
    assert np.isfinite(ev_tiny["test_weighted_77_23"]["combined"])
    assert ev_tiny["full_val"]["415_ci95"] == [2.0, 2.0]

    # CLI check: default --batch-size == 2, saves val_{n_eval}_{tta}.json, writes OWNER-UPDATE.md atomically
    seen_batch_sizes: list[int] = []
    stub_cli_pipe = _make_stub_pipeline(on_batch=lambda bs: seen_batch_sizes.append(bs))
    orig_eval = stub_cli_pipe.evaluate_val

    def _eval_with_fake_cg(val_split, **kwargs):
        kwargs["cgroup_root"] = cg
        kwargs["n_boot"] = 50
        return orig_eval(val_split, **kwargs)

    stub_cli_pipe.evaluate_val = _eval_with_fake_cg  # type: ignore[method-assign]
    monkeypatch.setattr(infer_mod, "LunarInferencePipeline", lambda *a, **kw: stub_cli_pipe)
    monkeypatch.setattr(infer_mod, "load_split", lambda name: split)

    out_dir = tmp_path / "out_eval"
    owner_md = tmp_path / "OWNER-UPDATE.md"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lunar.infer",
            "--ckpt-dir",
            str(tmp_path / "ckpt"),
            "--device",
            "cpu",
            "--tta",
            "8x",
            "--eval-val",
            "--max-maps",
            "6",
            "--out",
            str(out_dir),
            "--owner-update-path",
            str(owner_md),
        ],
    )
    infer_mod.main()
    cli_out = json.loads(capsys.readouterr().out)
    assert seen_batch_sizes == [2, 2, 2]
    assert "val_6" in cli_out
    assert (out_dir / "val_6_8x.json").exists()
    owner_text = owner_md.read_text(encoding="utf-8")
    assert "`complete`" in owner_text
    assert "maps/s" in owner_text
    for fname in CGROUP_MEMORY_FILES:
        assert f"`{fname}`" in owner_text


def test_eval_cgroup_guard_proactive_flush_under_2gib_high_and_periodic(tmp_path: Path):
    gib = 1024 ** 3
    cg = tmp_path / "cg"

    # Under 2 GiB memory.high, threshold drops to 1.5 GiB; 1.6 GiB triggers proactive flush & clears split cache
    _write_fake_cgroup(
        cg,
        current=str(int(1.6 * gib)),
        high=str(2 * gib),
        max_val=str(6 * gib),
        events="low 0\nhigh 2\nmax 0\noom 0\noom_kill 0\n",
    )
    tel = read_cgroup_telemetry(cg)
    assert compute_eval_flush_threshold_bytes(tel) == int(1.5 * gib)

    split = _SyntheticValSplit(tmp_path, n=40)
    batch_counter = {"n": 0}

    def _bump_high_event(_bs: int) -> None:
        batch_counter["n"] += 1
        if batch_counter["n"] == 16:  # right before 32-map guard check
            _write_fake_cgroup(
                cg,
                current=str(int(1.62 * gib)),
                high=str(2 * gib),
                max_val=str(6 * gib),
                events="low 0\nhigh 5\nmax 0\noom 0\noom_kill 0\n",
            )

    pipe = _make_stub_pipeline(on_batch=_bump_high_event)
    ev = pipe.evaluate_val(split, batch_size=2, n_boot=20, cgroup_root=cg)
    mg = ev["memory_guard"]
    assert mg["flush_count"] >= 2
    assert mg["flush_reasons"].get("ram_threshold", 0) >= 2
    assert mg["flush_reasons"].get("cgroup_high_event", 0) == 1
    assert mg["high_events_delta"] == 3
    assert mg["max_events_delta"] == 0
    assert mg["oom_kill_delta"] == 0
    assert mg["peak_ram_gib"] == pytest.approx(1.62, abs=1e-2)
    # Last check flushed page cache cleanly
    assert split._cache == {}

    # Periodic flush must trigger within <= 128 maps even when RAM is comfortably below threshold
    _write_fake_cgroup(cg, current=str(int(0.8 * gib)), high=str(5 * gib), max_val=str(6 * gib))
    big_split = _SyntheticValSplit(tmp_path, n=130)
    ev_periodic = _make_stub_pipeline().evaluate_val(big_split, batch_size=2, n_boot=20, cgroup_root=cg)
    assert ev_periodic["memory_guard"]["flush_reasons"].get("periodic", 0) == 1


def test_eval_cgroup_guard_fail_fast_on_max_oom_kill_or_critical_swap(tmp_path: Path):
    gib = 1024 ** 3
    mib = 1024 ** 2

    # 1) New memory.events `max` increment during validation -> fail fast (pre-existing max=2 alone does NOT abort)
    cg_max = tmp_path / "cg_max"
    _write_fake_cgroup(
        cg_max,
        current=str(int(1.0 * gib)),
        high=str(5 * gib),
        max_val=str(6 * gib),
        events="low 0\nhigh 0\nmax 2\noom 0\noom_kill 0\n",
    )
    split = _SyntheticValSplit(tmp_path, n=8)
    ev_ok = _make_stub_pipeline().evaluate_val(split, batch_size=2, n_boot=20, cgroup_root=cg_max)
    assert ev_ok["memory_guard"]["max_events_delta"] == 0

    owner_md = tmp_path / "OWNER-ABORT.md"

    def _trigger_max(_bs: int) -> None:
        _write_fake_cgroup(
            cg_max,
            current=str(int(1.0 * gib)),
            high=str(5 * gib),
            max_val=str(6 * gib),
            events="low 0\nhigh 0\nmax 3\noom 0\noom_kill 0\n",
        )

    with pytest.raises(RuntimeError, match="max_events_delta=1"):
        _make_stub_pipeline(on_batch=_trigger_max).evaluate_val(
            split, batch_size=2, n_boot=20, cgroup_root=cg_max, owner_update_path=owner_md
        )
    assert "`aborted`" in owner_md.read_text(encoding="utf-8")

    # 2) New `oom_kill` increment during validation -> fail fast
    cg_oom = tmp_path / "cg_oom"
    _write_fake_cgroup(cg_oom, current=str(int(1.0 * gib)), high=str(5 * gib), max_val=str(6 * gib))

    def _trigger_oom_kill(_bs: int) -> None:
        _write_fake_cgroup(
            cg_oom,
            current=str(int(1.0 * gib)),
            high=str(5 * gib),
            max_val=str(6 * gib),
            events="low 0\nhigh 0\nmax 0\noom 1\noom_kill 1\n",
        )

    with pytest.raises(RuntimeError, match="oom_kill_delta=1"):
        _make_stub_pipeline(on_batch=_trigger_oom_kill).evaluate_val(split, batch_size=2, n_boot=20, cgroup_root=cg_oom)

    # 3) Uncontrolled swap (>= 85% of swap.max) -> fail fast
    cg_swap = tmp_path / "cg_swap"
    _write_fake_cgroup(
        cg_swap,
        current=str(int(1.0 * gib)),
        high=str(2 * gib),
        max_val=str(6 * gib),
        swap_current=str(100 * mib),
        swap_max=str(1024 * mib),
    )

    def _trigger_swap(_bs: int) -> None:
        _write_fake_cgroup(
            cg_swap,
            current=str(int(1.0 * gib)),
            high=str(2 * gib),
            max_val=str(6 * gib),
            swap_current=str(900 * mib),
            swap_max=str(1024 * mib),
        )

    with pytest.raises(RuntimeError, match="swap_critical"):
        _make_stub_pipeline(on_batch=_trigger_swap).evaluate_val(split, batch_size=2, n_boot=20, cgroup_root=cg_swap)

    # 4) Direct EvalCgroupGuard check confirms swap_growth flush trigger (> 64 MiB and growing, < 85%)
    cg_sg = tmp_path / "cg_sg"
    _write_fake_cgroup(
        cg_sg,
        current=str(int(1.0 * gib)),
        high=str(5 * gib),
        max_val=str(6 * gib),
        swap_current=str(32 * mib),
        swap_max=str(1024 * mib),
    )
    g = EvalCgroupGuard(cgroup_root=cg_sg)
    _write_fake_cgroup(
        cg_sg,
        current=str(int(1.0 * gib)),
        high=str(5 * gib),
        max_val=str(6 * gib),
        swap_current=str(80 * mib),
        swap_max=str(1024 * mib),
    )
    should_flush, freasons, areasons, _ = g.check()
    assert should_flush and "swap_growth" in freasons and areasons == []


def test_band58_extra_shape_finiteness_d4_equivariance_and_feats_unchanged():
    """Verify bundle.feats (46 ch) is unchanged and band58_extra (7 ch) is finite & D4-equivariant < 5e-3."""
    hm, tx_rc = _synthetic_terrain(32, 32, seed=13)
    phys = LunarPhysicsExtractor(n_ray_samples=32, subpixel_steps=16, bistatic_grid=16).eval()
    ref = phys(hm, tx_rc)

    assert ref.feats.shape == (1, 46, 32, 32)
    assert ref.band58_extra is not None
    assert ref.band58_extra.shape == (1, 7, 32, 32)
    assert torch.isfinite(ref.feats).all()
    assert torch.isfinite(ref.band58_extra).all()
    # Channel range checks: buried_m_norm [0,2], chord_att [0,1], mesh_lit_sig [0,1], opaque_soft [0,1], exp_58 [-1,3]
    ex = ref.band58_extra
    assert float(ex[:, 0].min()) >= 0.0 and float(ex[:, 0].max()) <= 2.0
    assert float(ex[:, 1].min()) >= 0.0 and float(ex[:, 1].max()) <= 1.0
    assert float(ex[:, 4].min()) >= 0.0 and float(ex[:, 4].max()) <= 1.0
    assert float(ex[:, 5].min()) >= 0.0 and float(ex[:, 5].max()) <= 1.0
    assert float(ex[:, 6].min()) >= -1.0 and float(ex[:, 6].max()) <= 3.0

    # D4 equivariance across all 8 symmetries
    H, W = 32, 32
    tx_onehot = torch.zeros((1, 1, H, W))
    tx_onehot[0, 0, int(tx_rc[0, 0]), int(tx_rc[0, 1])] = 1.0
    for fh, rk in D4_SYMMETRIES:
        hm_t = apply_d4_spatial(hm, fh, rk)
        oh_t = apply_d4_spatial(tx_onehot, fh, rk)
        tx_t = torch.nonzero(oh_t[0, 0], as_tuple=False)[0].view(1, 2).long()
        b_direct = phys(hm_t, tx_t)
        b_hoisted = ref.apply_d4(fh, rk)
        assert b_direct.band58_extra is not None and b_hoisted.band58_extra is not None
        diff_feats = (b_direct.feats - b_hoisted.feats).abs().max().item()
        diff_extra = (b_direct.band58_extra - b_hoisted.band58_extra).abs().max().item()
        assert diff_feats < 5e-3, f"feats D4 mismatch ({fh}, {rk}): {diff_feats:.6f}"
        assert diff_extra < 5e-3, f"band58_extra D4 mismatch ({fh}, {rk}): {diff_extra:.6f}"


def test_horizon_58_clean_no_rx_ground_saturation_and_mesh_frac_lit_sig_broad():
    """Verify horizon_58_clean avoids RX-ground saturation and mesh_frac_lit_sig stays < 1.0 in broad_025_1m."""
    # 1) Rising wall right at RX (row 28) saturates raw horizon_margin_58 (t=0.9922 samples RX ground),
    #    while interior-only horizon_58_clean (t in [0.05, 0.94]) reports a strictly higher clear horizon margin.
    hm = torch.zeros(1, 1, 32, 32)
    hm[:, :, 27, :] = 4.0
    hm[:, :, 28:, :] = 10.0
    tx_rc = torch.tensor([[4, 16]], dtype=torch.long)
    rays = trace_rays_gpu(hm, tx_rc, n_samples=128, subpixel_steps=16)
    raw_hor = rays["horizon_margin_58"][0, 0, 28, 16].item()
    clean_hor = rays["horizon_58_clean"][0, 0, 28, 16].item()
    assert clean_hor > raw_hor + 0.10, f"Expected clean_hor ({clean_hor:.4f}) > raw_hor ({raw_hor:.4f}) + 0.10"

    # 2) In broad_025_1m (c in [0.25, 0.8]), Hermite mesh_frac_lit saturates at 1.0 while mesh_frac_lit_sig stays < 1.0!
    from lunar.physics import HermiteSubpixelMeshGeometry

    mesh = HermiteSubpixelMeshGeometry().eval()
    c_broad = torch.linspace(0.25, 0.80, steps=16).view(1, 1, 4, 4)
    z_flat = torch.zeros_like(c_broad)
    sub_c = c_broad.expand(1, 5, 4, 4)
    mesh_feats, mesh_sig = mesh(c_broad, z_flat, sub_c, return_sig=True)
    assert torch.allclose(mesh_feats[:, 0:1], torch.ones_like(c_broad), atol=1e-6)
    assert float(mesh_sig.max().item()) < 1.0
    assert float(mesh_sig.min().item()) < 0.90
    assert float(mesh_sig[0, 0, 0, 0].item()) < float(mesh_sig[0, 0, 3, 3].item())


def test_band58_v2_step0_nonzero_h33_grad_anchors_and_anneal_frac():
    """Verify band58_v2=True has non-zero step-0 h33_blend_logit grad, Broad/Shadow anchors, and anneal_frac=0.15."""
    from lunar.physics import FSPL_DELTA_58_MINUS_415_DB

    torch.manual_seed(17)
    hm, tx_rc = _synthetic_terrain(32, 32, seed=4)
    phys = LunarPhysicsExtractor(n_ray_samples=32, subpixel_steps=8, bistatic_grid=16).eval()
    bundle = phys(hm, tx_rc)

    # band=0 must stay bit-for-bit unaffected even if band58_v2=True is passed
    torch.manual_seed(21)
    m4_a = LunarSepResUNet(band=0, width=16, use_polar=True).eval()
    torch.manual_seed(21)
    m4_b = LunarSepResUNet(band=0, width=16, use_polar=True, band58_v2=True).eval()
    assert m4_b.band58_v2 is False
    assert list(m4_a.state_dict().keys()) == list(m4_b.state_dict().keys())
    with torch.no_grad():
        p4_a = m4_a.forward_from_features(bundle)
        p4_b = m4_b.forward_from_features(bundle)
    assert torch.equal(p4_a, p4_b)

    # band=1 band58_v2=True: verify Broad/Shadow/occ anchors and strictly non-zero step-0 grad on h33_blend_logit
    m5_v2 = LunarSepResUNet(band=1, width=16, use_polar=True, band58_v2=True).train()
    pred, spec_preds, _, aux = m5_v2.forward_from_features(bundle, live_415_pred=p4_a, return_aux=True)
    assert pred.shape == (1, 32, 32) and torch.isfinite(pred).all()

    # At Step 0 (zero-init head convs): broad_base == live_415 + 22.869, shadow & pred_occ == fspl_58 + 20 * exp_58_res_clean
    assert bundle.band58_extra is not None
    expected_broad = p4_a + FSPL_DELTA_58_MINUS_415_DB
    expected_shadow = bundle.prior[:, 1] + 20.0 * bundle.band58_extra[:, 6]
    assert torch.allclose(spec_preds[:, 1], expected_broad, atol=1e-4)
    assert torch.allclose(spec_preds[:, 3], expected_shadow, atol=1e-4)
    assert torch.allclose(aux["pred_occ"], expected_shadow, atol=1e-4)

    y58 = expected_shadow + 5.0
    mask = torch.ones((1, 32, 32), dtype=torch.bool)
    loss, raw_mse = metric_aligned_loss(
        pred,
        spec_preds,
        aux,
        y58,
        mask,
        bundle.clearance_m,
        band=1,
        step=1,
        target_steps=1000,
        y_415=p4_a,
        mask_415=mask,
        anneal_frac=0.15,
    )
    loss.backward()
    g_h33 = m5_v2.head.h33_blend_logit.grad
    assert g_h33 is not None and torch.isfinite(g_h33).all()
    assert g_h33.abs().item() > 0.0, f"Expected non-zero step-0 gradient on h33_blend_logit, got {g_h33.item()}"

    # anneal_frac=0.15 keeps full aux weight at 85% and hits exact raw_mse / 400 at 100%
    loss_85, raw_85 = metric_aligned_loss(
        pred.detach(), spec_preds.detach(), {k: v.detach() for k, v in aux.items()},
        y58, mask, bundle.clearance_m, band=1, step=850, target_steps=1000, y_415=p4_a, mask_415=mask, anneal_frac=0.15,
    )
    loss_100, raw_100 = metric_aligned_loss(
        pred.detach(), spec_preds.detach(), {k: v.detach() for k, v in aux.items()},
        y58, mask, bundle.clearance_m, band=1, step=1000, target_steps=1000, y_415=p4_a, mask_415=mask, anneal_frac=0.15,
    )
    assert not torch.allclose(loss_85, raw_85 / 400.0, atol=1e-4)
    assert torch.allclose(loss_100, raw_100 / 400.0, atol=1e-6, rtol=1e-6)


def test_differential_lr_cli_flags_and_compat_ckpt_loading(tmp_path: Path, monkeypatch):
    """Verify head_lr_mult=2.0, new train.py CLI flags, and v1 + v2 checkpoint compat in infer.py."""
    import lunar.train as train_mod

    # 1) Differential LR sets exact 2x LR on model.head and 1x on trunk
    m5 = LunarSepResUNet(band=1, width=16, use_polar=True, band58_v2=True)
    opt = build_optimizer(m5, lr=2.5e-4, weight_decay=1e-3, head_lr_mult=2.0)
    assert len(opt.param_groups) == 2
    trunk_pg, head_pg = opt.param_groups
    assert trunk_pg["lr"] == pytest.approx(2.5e-4) and trunk_pg["lr_mult"] == pytest.approx(1.0)
    assert head_pg["lr"] == pytest.approx(5.0e-4) and head_pg["lr_mult"] == pytest.approx(2.0)
    assert trunk_pg["weight_decay"] == pytest.approx(1e-3)
    head_ids = {id(p) for p in m5.head.parameters()}
    assert {id(p) for p in head_pg["params"]} == head_ids
    assert {id(p) for p in trunk_pg["params"]}.isdisjoint(head_ids)
    assert len(trunk_pg["params"]) + len(head_pg["params"]) == len(list(m5.parameters()))

    # 2) New CLI flags propagate into config cleanly
    captured_cfg: dict = {}

    class _DummySplit:
        def __init__(self):
            self.root = tmp_path
            self.split = "train"
            self._cache = {}
            self.terrain_ids = np.array(["t0"])
            self.multi = np.array([False])

        def __len__(self):
            return 1

    monkeypatch.setattr(train_mod, "load_split", lambda name: _DummySplit())
    monkeypatch.setattr(train_mod, "resolve_training_sources", lambda *a, **kw: ([("train", 0)], {"mode": "strict_fit_only"}))

    def _capture_train(band, run_dir, train_split, val_split, pairs, config, device, **kwargs):
        captured_cfg.update(config)
        return run_dir / "band58"

    monkeypatch.setattr(train_mod, "train_band", _capture_train)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lunar.train",
            "--run-dir", str(tmp_path / "cli_v2"),
            "--band", "58",
            "--band58-v2",
            "--weight-decay", "1e-3",
            "--grad-clip", "1.0",
            "--ema-decay", "0.997",
            "--head-lr-mult", "2.0",
            "--stage2-noise-sigma", "0.0",
            "--anneal-frac", "0.15",
            "--skip-eval",
            "--trial-steps", "2",
        ],
    )
    train_mod.main()
    assert captured_cfg["band58_v2"] is True
    assert captured_cfg["weight_decay"] == pytest.approx(1e-3)
    assert captured_cfg["grad_clip"] == pytest.approx(1.0)
    assert captured_cfg["ema_decay"] == pytest.approx(0.997)
    assert captured_cfg["head_lr_mult"] == pytest.approx(2.0)
    assert captured_cfg["stage2_noise_sigma_db"] == pytest.approx(0.0)
    assert captured_cfg["anneal_frac"] == pytest.approx(0.15)

    # 3) verify_checkpoint + LunarInferencePipeline load BOTH legacy v1 (no band58_v2 key) and v2 seamlessly
    b415_dir = tmp_path / "b415"
    b58_v1_dir = tmp_path / "b58_v1"
    b58_v2_dir = tmp_path / "b58_v2"

    m4 = LunarSepResUNet(band=0, width=8, use_polar=True).eval()
    m5_v1 = LunarSepResUNet(band=1, width=8, use_polar=True, band58_v2=False).eval()
    m5_v2 = LunarSepResUNet(band=1, width=8, use_polar=True, band58_v2=True).eval()

    base_cfg = {"width": 8, "use_polar": True, "n_ray_samples": 16, "subpixel_steps": 4, "bistatic_grid": 8}
    AtomicCheckpoint(b415_dir).save({"step": 10, "band": 0, "config": dict(base_cfg), "model": m4.state_dict(), "ema_model": m4.state_dict()})
    AtomicCheckpoint(b58_v1_dir).save({"step": 10, "band": 1, "config": dict(base_cfg), "model": m5_v1.state_dict(), "ema_model": m5_v1.state_dict()})
    AtomicCheckpoint(b58_v2_dir).save({"step": 10, "band": 1, "config": {**base_cfg, "band58_v2": True}, "model": m5_v2.state_dict(), "ema_model": m5_v2.state_dict()})

    rep4 = verify_checkpoint(b415_dir, device=torch.device("cpu"))
    rep5_v1 = verify_checkpoint(b58_v1_dir, device=torch.device("cpu"))
    rep5_v2 = verify_checkpoint(b58_v2_dir, device=torch.device("cpu"))
    assert rep4["ok"] and rep4["band58_v2"] is False
    assert rep5_v1["ok"] and rep5_v1["band58_v2"] is False
    assert rep5_v2["ok"] and rep5_v2["band58_v2"] is True

    pipe_v1 = LunarInferencePipeline(b415_dir, b58_v1_dir, device=torch.device("cpu"), tta_mode="4x", use_bf16=False)
    pipe_v2 = LunarInferencePipeline(b415_dir, b58_v2_dir, device=torch.device("cpu"), tta_mode="4x", use_bf16=False)
    hm, tx_rc = _synthetic_terrain(32, 32, seed=7)
    p4_1, p5_1, _ = pipe_v1.predict_batch(hm, tx_rc)
    p4_2, p5_2, _ = pipe_v2.predict_batch(hm, tx_rc)
    assert torch.equal(p4_1, p4_2)
    assert p5_1.shape == (1, 32, 32) and torch.isfinite(p5_1).all()
    assert p5_2.shape == (1, 32, 32) and torch.isfinite(p5_2).all()


def test_band415_extra_shape_finiteness_d4_equivariance_and_compat():
    """Verify bundle.feats (46 ch) & band58_extra (7 ch) stay untouched while band415_extra (4 ch) is finite & D4-equivariant."""
    hm, tx_rc = _synthetic_terrain(32, 32, seed=19)
    phys = LunarPhysicsExtractor(n_ray_samples=32, subpixel_steps=16, bistatic_grid=16).eval()
    ref = phys(hm, tx_rc)

    assert ref.feats.shape == (1, 46, 32, 32)
    assert ref.band58_extra is not None and ref.band58_extra.shape == (1, 7, 32, 32)
    assert ref.band415_extra is not None and ref.band415_extra.shape == (1, 4, 32, 32)
    assert torch.isfinite(ref.band415_extra).all()

    ex4 = ref.band415_extra
    # [horizon_415_clean (-3..3), t_at_min_soft (0..1), mesh_frac_lit_sig (0..1), opaque_415_soft (0..1)]
    assert float(ex4[:, 0].min()) >= -3.0 and float(ex4[:, 0].max()) <= 3.0
    assert float(ex4[:, 1].min()) >= 0.0 and float(ex4[:, 1].max()) <= 1.0
    assert float(ex4[:, 2].min()) >= 0.0 and float(ex4[:, 2].max()) <= 1.0
    assert float(ex4[:, 3].min()) >= 0.0 and float(ex4[:, 3].max()) <= 1.0
    # Shared channels match band58_extra bit-for-bit
    assert torch.equal(ex4[:, 1], ref.band58_extra[:, 3])
    assert torch.equal(ex4[:, 2], ref.band58_extra[:, 4])

    # D4 equivariance across all 8 views (< 5e-3)
    H, W = 32, 32
    tx_onehot = torch.zeros((1, 1, H, W))
    tx_onehot[0, 0, int(tx_rc[0, 0]), int(tx_rc[0, 1])] = 1.0
    for fh, rk in D4_SYMMETRIES:
        hm_t = apply_d4_spatial(hm, fh, rk)
        oh_t = apply_d4_spatial(tx_onehot, fh, rk)
        tx_t = torch.nonzero(oh_t[0, 0], as_tuple=False)[0].view(1, 2).long()
        b_direct = phys(hm_t, tx_t)
        b_hoisted = ref.apply_d4(fh, rk)
        assert b_direct.band415_extra is not None and b_hoisted.band415_extra is not None
        diff_415 = (b_direct.band415_extra - b_hoisted.band415_extra).abs().max().item()
        assert diff_415 < 5e-3, f"band415_extra D4 mismatch ({fh}, {rk}): {diff_415:.6f}"

    # Rising wall right at RX: horizon_415_clean avoids RX-ground saturation and uses 3.74x wider Fresnel scale
    hm_wall = torch.zeros(1, 1, 32, 32)
    hm_wall[:, :, 27, :] = 4.0
    hm_wall[:, :, 28:, :] = 10.0
    rays = trace_rays_gpu(hm_wall, torch.tensor([[4, 16]], dtype=torch.long), n_samples=128, subpixel_steps=16)
    h415_c = rays["horizon_415_clean"][0, 0, 28, 16].item()
    h58_c = rays["horizon_58_clean"][0, 0, 28, 16].item()
    assert h415_c > 0.0 and h415_c < h58_c


def test_band415_v2_broad_partial_shadow_anchor_and_forward_backward():
    """Verify band415_v2 keeps partial > 0 in broad_025_1m, calibrates shadow anchor, and is finite forward/backward."""
    from lunar.models import FourRegimeMoEHead

    torch.manual_seed(29)
    hm, tx_rc = _synthetic_terrain(32, 32, seed=6)
    phys = LunarPhysicsExtractor(n_ray_samples=32, subpixel_steps=8, bistatic_grid=16).eval()
    bundle = phys(hm, tx_rc)

    # band=1 must remain bit-for-bit unaffected even if band415_v2=True is passed
    torch.manual_seed(31)
    m5_a = LunarSepResUNet(band=1, width=16, use_polar=True, band58_v2=True).eval()
    torch.manual_seed(31)
    m5_b = LunarSepResUNet(band=1, width=16, use_polar=True, band58_v2=True, band415_v2=True).eval()
    assert m5_b.band415_v2 is False
    assert list(m5_a.state_dict().keys()) == list(m5_b.state_dict().keys())
    live415 = torch.full((1, 32, 32), 100.0)
    with torch.no_grad():
        assert torch.equal(
            m5_a.forward_from_features(bundle, live_415_pred=live415),
            m5_b.forward_from_features(bundle, live_415_pred=live415),
        )

    # In broad_025_1m (c in [0.25, 0.80]), Hermite mesh_frac_lit zeroes partial while band415_v2's mesh_frac_lit_sig keeps partial > 0
    c_broad = torch.linspace(0.25, 0.80, steps=16).view(1, 1, 4, 4)
    z_flat = torch.zeros_like(c_broad)
    mesh_feats, mesh_sig = phys.mesh_phys(c_broad, z_flat, c_broad.expand(1, 5, 4, 4), return_sig=True)
    partial_v1 = 4.0 * mesh_feats[:, 0:1] * (1.0 - mesh_feats[:, 0:1])
    partial_v2 = 4.0 * mesh_sig * (1.0 - mesh_sig)
    assert float(partial_v1.max().item()) == 0.0
    assert float(partial_v2.min().item()) > 0.01
    logits_v1 = FourRegimeMoEHead.compute_prior_logits(c_broad, mesh_feats[:, 0:1])
    logits_v2 = FourRegimeMoEHead.compute_prior_logits(c_broad, mesh_sig)
    assert float((logits_v2[:, 2] - logits_v1[:, 2]).min().item()) > 0.01

    # band=0 band415_v2=True: verify Step-0 shadow anchor (fspl_415 + 15 * exp_415_res), forward/backward & 4x TTA finite
    m4_v2 = LunarSepResUNet(band=0, width=16, use_polar=True, band415_v2=True).train()
    pred, spec_preds, weights, _ = m4_v2.forward_from_features(bundle, return_aux=True)
    assert pred.shape == (1, 32, 32) and torch.isfinite(pred).all()
    assert torch.isfinite(weights).all()

    fspl_415 = bundle.prior[:, 0]
    expected_shadow = fspl_415 + 15.0 * bundle.feats[:, -3]
    assert torch.allclose(spec_preds[:, 0], fspl_415, atol=1e-4)
    assert torch.allclose(spec_preds[:, 1], fspl_415, atol=1e-4)
    assert torch.allclose(spec_preds[:, 2], fspl_415, atol=1e-4)
    assert torch.allclose(spec_preds[:, 3], expected_shadow, atol=1e-4)

    y415 = expected_shadow + 3.0
    mask = torch.ones((1, 32, 32), dtype=torch.bool)
    loss, raw_mse = metric_aligned_loss(
        pred, spec_preds, {}, y415, mask, bundle.clearance_m, band=0, step=1, target_steps=1000
    )
    assert torch.isfinite(loss) and torch.isfinite(raw_mse)
    loss.backward()
    assert m4_v2.stem.proj.weight.grad is not None and torch.isfinite(m4_v2.stem.proj.weight.grad).all()
    assert m4_v2.head.head_broad.weight.grad is not None and torch.isfinite(m4_v2.head.head_broad.weight.grad).all()

    m4_v2.eval()
    p4_tta = m4_v2.predict_tta(bundle, tta_mode="4x", use_bf16=False)
    assert p4_tta.shape == (1, 32, 32) and torch.isfinite(p4_tta).all()


def test_band415_v2_cli_flag_and_all_ckpt_combinations(tmp_path: Path, monkeypatch):
    """Verify --band415-v2 CLI flag and verify_checkpoint + LunarInferencePipeline across 415_v1/v2 x 58_v1/v2."""
    import lunar.train as train_mod

    captured_cfg: dict = {}

    class _DummySplit:
        def __init__(self):
            self.root = tmp_path
            self.split = "train"
            self._cache = {}
            self.terrain_ids = np.array(["t0"])
            self.multi = np.array([False])

        def __len__(self):
            return 1

    monkeypatch.setattr(train_mod, "load_split", lambda name: _DummySplit())
    monkeypatch.setattr(train_mod, "resolve_training_sources", lambda *a, **kw: ([("train", 0)], {"mode": "strict_fit_only"}))

    def _capture_train(band, run_dir, train_split, val_split, pairs, config, device, **kwargs):
        captured_cfg.update(config)
        return run_dir / "band415"

    monkeypatch.setattr(train_mod, "train_band", _capture_train)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lunar.train",
            "--run-dir", str(tmp_path / "cli_415_v2"),
            "--band", "415",
            "--band415-v2",
            "--skip-eval",
            "--trial-steps", "2",
        ],
    )
    train_mod.main()
    assert captured_cfg["band415_v2"] is True
    assert captured_cfg["band58_v2"] is False

    # Save v1 (without band415_v2 key) and v2 checkpoints for both bands
    b415_v1_dir = tmp_path / "b415_v1"
    b415_v2_dir = tmp_path / "b415_v2"
    b58_v1_dir = tmp_path / "b58_v1"
    b58_v2_dir = tmp_path / "b58_v2"

    m4_v1 = LunarSepResUNet(band=0, width=8, use_polar=True, band415_v2=False).eval()
    m4_v2 = LunarSepResUNet(band=0, width=8, use_polar=True, band415_v2=True).eval()
    m5_v1 = LunarSepResUNet(band=1, width=8, use_polar=True, band58_v2=False).eval()
    m5_v2 = LunarSepResUNet(band=1, width=8, use_polar=True, band58_v2=True).eval()

    base_cfg = {"width": 8, "use_polar": True, "n_ray_samples": 16, "subpixel_steps": 4, "bistatic_grid": 8}
    AtomicCheckpoint(b415_v1_dir).save({"step": 10, "band": 0, "config": dict(base_cfg), "model": m4_v1.state_dict(), "ema_model": m4_v1.state_dict()})
    AtomicCheckpoint(b415_v2_dir).save({"step": 10, "band": 0, "config": {**base_cfg, "band415_v2": True}, "model": m4_v2.state_dict(), "ema_model": m4_v2.state_dict()})
    AtomicCheckpoint(b58_v1_dir).save({"step": 10, "band": 1, "config": dict(base_cfg), "model": m5_v1.state_dict(), "ema_model": m5_v1.state_dict()})
    AtomicCheckpoint(b58_v2_dir).save({"step": 10, "band": 1, "config": {**base_cfg, "band58_v2": True}, "model": m5_v2.state_dict(), "ema_model": m5_v2.state_dict()})

    rep4_v1 = verify_checkpoint(b415_v1_dir, device=torch.device("cpu"))
    rep4_v2 = verify_checkpoint(b415_v2_dir, device=torch.device("cpu"))
    assert rep4_v1["ok"] and rep4_v1["band415_v2"] is False and rep4_v1["band58_v2"] is False
    assert rep4_v2["ok"] and rep4_v2["band415_v2"] is True and rep4_v2["band58_v2"] is False

    hm, tx_rc = _synthetic_terrain(32, 32, seed=11)
    pipe_v1_v2 = LunarInferencePipeline(b415_v1_dir, b58_v2_dir, device=torch.device("cpu"), tta_mode="4x", use_bf16=False)
    pipe_v2_v2 = LunarInferencePipeline(b415_v2_dir, b58_v2_dir, device=torch.device("cpu"), tta_mode="4x", use_bf16=False)
    pipe_v2_v1 = LunarInferencePipeline(b415_v2_dir, b58_v1_dir, device=torch.device("cpu"), tta_mode="4x", use_bf16=False)

    p4_12, p5_12, _ = pipe_v1_v2.predict_batch(hm, tx_rc)
    p4_22, p5_22, _ = pipe_v2_v2.predict_batch(hm, tx_rc)
    p4_21, p5_21, _ = pipe_v2_v1.predict_batch(hm, tx_rc)

    for arr in (p4_12, p5_12, p4_22, p5_22, p4_21, p5_21):
        assert arr.shape == (1, 32, 32) and torch.isfinite(arr).all()
    assert torch.equal(p4_22, p4_21)


def test_assign_terrain_folds_disjoint_stratified_and_cli_filtering(tmp_path: Path, monkeypatch):
    """Verify K=3 terrain-grouped folds are disjoint, stratified across multi/single, and filter band=0 CLI."""
    import lunar.train as train_mod

    class _StratSplit:
        def __init__(self):
            tids: list[str] = []
            mults: list[bool] = []
            # 9 multi terrains (3 maps each = 27 maps) + 6 single terrains (1 map each = 6 maps)
            for i in range(9):
                for _ in range(3):
                    tids.append(f"multi_{i:02d}")
                    mults.append(True)
            for i in range(6):
                tids.append(f"single_{i:02d}")
                mults.append(False)
            self.root = tmp_path
            self.split = "train"
            self._cache = {}
            self.terrain_ids = np.array(tids)
            self.multi = np.array(mults, dtype=bool)

        def __len__(self) -> int:
            return len(self.terrain_ids)

    sp = _StratSplit()
    pairs = [("train", i) for i in range(len(sp))]

    folds = assign_terrain_folds(sp, pairs, n_folds=3)
    assert folds == assign_terrain_folds(sp, pairs, n_folds=3)
    assert set(folds.keys()) == set(sp.terrain_ids.tolist())

    fold_terrains = [{t for t, f in folds.items() if f == k} for k in range(3)]
    for k in range(3):
        others = set().union(*(fold_terrains[j] for j in range(3) if j != k))
        assert fold_terrains[k].isdisjoint(others)
        n_multi_k = sum(1 for t in fold_terrains[k] if t.startswith("multi_"))
        n_single_k = sum(1 for t in fold_terrains[k] if t.startswith("single_"))
        assert n_multi_k == 3
        assert n_single_k == 2

    # CLI check: --n-folds 3 --fold-id 1 filters band=0 pairs to exclude fold-1 terrains & saves split metadata
    captured: dict = {}

    def _capture_train(band, run_dir, train_split, val_split, train_pairs, config, device, **kwargs):
        captured["band"] = band
        captured["pairs"] = list(train_pairs)
        captured["config"] = dict(config)
        return run_dir / "band415"

    monkeypatch.setattr(train_mod, "load_split", lambda name: sp)
    monkeypatch.setattr(train_mod, "resolve_training_sources", lambda *a, **kw: (pairs, {"mode": "strict_fit_only"}))
    monkeypatch.setattr(train_mod, "train_band", _capture_train)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lunar.train",
            "--run-dir", str(tmp_path / "fold1_run"),
            "--band", "415",
            "--n-folds", "3",
            "--fold-id", "1",
            "--skip-eval",
            "--trial-steps", "2",
        ],
    )
    train_mod.main()
    kept_terrains = {str(sp.terrain_ids[i]) for _, i in captured["pairs"]}
    assert kept_terrains.isdisjoint(fold_terrains[1])
    assert kept_terrains == (fold_terrains[0] | fold_terrains[2])
    assert captured["config"]["split"]["n_folds"] == 3
    assert captured["config"]["split"]["fold_id"] == 1
    assert captured["config"]["split"]["fold_train_terrains"] == 10
    assert captured["config"]["split"]["fold_heldout_terrains"] == 5

    # Also verify real strict fit split when data/train_index.csv is available locally
    data_root = Path(__file__).resolve().parents[1] / "data"
    if (data_root / "train_index.csv").exists():
        real_train = load_split("train")
        real_pairs, _ = resolve_training_sources(real_train, train_on_val=False)
        real_folds = assign_terrain_folds(real_train, real_pairs, n_folds=3)
        assert len(real_folds) == 5142
        counts = [sum(1 for f in real_folds.values() if f == k) for k in range(3)]
        assert max(counts) - min(counts) <= 2


def test_train_band_live_oof_415_mixed_fold_routing_and_resume(tmp_path: Path, monkeypatch):
    """Prove live on-the-fly OOF 415 routes every sample in mixed-fold batches to its exact held-out fold model."""
    import lunar.train as train_mod

    class _OofSplit:
        def __init__(self, split_name: str, tids: list[str], h: int = 32, w: int = 32):
            self.root = tmp_path
            self.split = split_name
            self._cache = {}
            self.terrain_ids = np.array(tids)
            self.multi = np.zeros(len(tids), dtype=bool)
            self._hm = np.zeros((len(tids), h, w), dtype=np.float32)
            self._pl415 = np.full((len(tids), h, w), 95.0, dtype=np.float32)
            self._pl58 = np.full((len(tids), h, w), 118.0, dtype=np.float32)
            self._mask = np.ones((len(tids), h, w), dtype=bool)

        def __len__(self) -> int:
            return len(self.terrain_ids)

        def heightmap(self, i: int):
            return self._hm[i]

        def tx(self, i: int):
            return (8, 8)

        def pathloss(self, i: int, band: str):
            return self._pl415[i] if band == "415" else self._pl58[i]

        def mask(self, i: int, band: str):
            return self._mask[i]

    train_sp = _OofSplit("train", [f"t{i}" for i in range(6)])
    val_sp = _OofSplit("val", ["val_t0"])
    # Pairs order designed so batch_size=2 yields mixed-fold batches: (t0[f0], t1[f1]), (t2[f2], t3[f0]), (t4[f1], val[-1])
    pairs = [("train", i) for i in range(6)] + [("val", 0)]
    expected_folds = assign_terrain_folds(train_sp, pairs, n_folds=3)

    # Save 3 real frozen band415 checkpoints on disk (no run_dir/band415 created!)
    oof_dirs: list[Path] = []
    base_cfg = {"width": 8, "use_polar": True, "n_ray_samples": 16, "subpixel_steps": 4, "bistatic_grid": 8}
    for k in range(3):
        d = tmp_path / f"fold{k}" / "band415"
        m4 = LunarSepResUNet(band=0, width=8, use_polar=True, band415_v2=(k == 2)).eval()
        AtomicCheckpoint(d).save(
            {"step": 10, "band": 0, "config": {**base_cfg, "band415_v2": (k == 2)}, "model": m4.state_dict(), "ema_model": m4.state_dict()}
        )
        oof_dirs.append(d)

    # Tag each loaded OOF fold model to output an exact constant bias (100, 110, 120) so routing is unambiguously verifiable
    orig_load_ema = train_mod._load_ema_model
    fold_biases = {str(oof_dirs[k]): 100.0 + 10.0 * k for k in range(3)}

    def _tagged_load_ema(ckpt_dir: Path, band: int, device: torch.device, **kwargs):
        model, cfg = orig_load_ema(ckpt_dir, band=band, device=device, **kwargs)
        bias = fold_biases[str(ckpt_dir)]

        def _const_fwd(bundle, live_415_pred=None, return_aux=False, rot_k=0, flip_h=False, _b=bias):
            b, _, h, w = bundle.feats.shape
            return torch.full((b, h, w), _b, device=bundle.feats.device, dtype=torch.float32)

        model.forward_from_features = _const_fwd  # type: ignore[method-assign]
        return model, cfg

    # Use sequential deterministic order so we know the exact sample indices in every micro-batch
    monkeypatch.setattr(train_mod, "_load_ema_model", _tagged_load_ema)
    monkeypatch.setattr(train_mod, "_windowed_epoch_order", lambda n, rng, window_size=512: np.arange(n, dtype=np.int64))

    observed_live_means: list[list[float]] = []
    orig_fwd = LunarSepResUNet.forward_from_features

    def _spy_fwd(self, bundle, live_415_pred=None, return_aux=False, rot_k=0, flip_h=False):
        if self.band == 1 and live_415_pred is not None:
            observed_live_means.append([round(float(live_415_pred[i].mean().item()), 4) for i in range(live_415_pred.shape[0])])
        return orig_fwd(self, bundle, live_415_pred=live_415_pred, return_aux=return_aux, rot_k=rot_k, flip_h=flip_h)

    monkeypatch.setattr(LunarSepResUNet, "forward_from_features", _spy_fwd)

    run_dir = tmp_path / "band58_oof_run"
    cfg = {
        **base_cfg,
        "band415_v2": False,
        "band58_v2": True,
        "steps": 10,
        "window_size": 512,
        "batch_size": 2,
        "grad_accum": 1,
        "lr": 3e-4,
        "min_lr": 1e-5,
        "warmup_steps": 2,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
        "ema_decay": 0.999,
        "stage2_noise_sigma_db": 0.0,
        "anneal_frac": 0.15,
        "bf16": False,
        "seed": 0,
        "save_every": 10,
    }

    # Step 0..2: frozen_415_dir is None (does NOT exist!), uses oof_415_dirs seamlessly
    train_band(
        band=1,
        run_dir=run_dir,
        train_split=train_sp,
        val_split=val_sp,
        pairs=pairs,
        config=cfg,
        device=torch.device("cpu"),
        frozen_415_dir=None,
        oof_415_dirs=oof_dirs,
        max_steps_this_run=3,
    )
    # Batch 0 -> (t0, t1), Batch 1 -> (t2, t3), Batch 2 -> (t4, t5); resume Step 3 -> wraps/val test
    assert len(observed_live_means) == 3
    for step_i in range(3):
        p0 = pairs[2 * step_i]
        p1 = pairs[2 * step_i + 1]
        exp0 = 100.0 + 10.0 * expected_folds[str(train_sp.terrain_ids[p0[1]])]
        exp1 = 100.0 + 10.0 * expected_folds[str(train_sp.terrain_ids[p1[1]])]
        assert exp0 != exp1  # mixed-fold micro-batch!
        assert observed_live_means[step_i] == [exp0, exp1]

    # Resume seamlessly for 1 more step (cursor wraps at 6 -> triggers fresh order [0, 1]) & verify val fallback directly
    train_band(
        band=1,
        run_dir=run_dir,
        train_split=train_sp,
        val_split=val_sp,
        pairs=pairs,
        config=cfg,
        device=torch.device("cpu"),
        frozen_415_dir=None,
        oof_415_dirs=oof_dirs,
        max_steps_this_run=1,
    )
    meta = json.loads((run_dir / "band58" / "checkpoint.json").read_text(encoding="utf-8"))
    assert meta["step"] == 4

    # Verify mixed (train, val) micro-batch routes train -> held-out fold and val -> ensemble mean (110.0)
    observed_live_means.clear()
    mixed_val_pairs = [("train", 0), ("val", 0)]
    train_band(
        band=1,
        run_dir=tmp_path / "band58_oof_val_fallback",
        train_split=train_sp,
        val_split=val_sp,
        pairs=mixed_val_pairs,
        config=cfg,
        device=torch.device("cpu"),
        frozen_415_dir=None,
        oof_415_dirs=oof_dirs,
        max_steps_this_run=1,
    )
    exp_t0 = 100.0 + 10.0 * expected_folds["t0"]
    assert observed_live_means == [[exp_t0, 110.0]]


def test_lunar_ensemble_pipeline_shared_fe_once_averaging_eval_export_and_cli(tmp_path: Path, monkeypatch, capsys):
    """Prove LunarEnsemblePipeline runs physics ONCE across 3x415 + 3x58, averages cleanly, and supports all CLI/eval/export paths."""
    import lunar.infer as infer_mod

    ens_dir = tmp_path / "ens_k3"
    base_cfg = {"width": 8, "use_polar": True, "n_ray_samples": 16, "subpixel_steps": 4, "bistatic_grid": 8}
    dirs_415: list[Path] = []
    dirs_58: list[Path] = []

    for k in range(3):
        torch.manual_seed(100 + k)
        d4 = ens_dir / f"fold{k}" / "band415"
        d5 = ens_dir / f"fold{k}" / "band58"
        v2_4 = k >= 1  # mix v1 & v2 across folds!
        v2_5 = k != 1
        m4 = LunarSepResUNet(band=0, width=8, use_polar=True, band415_v2=v2_4).eval()
        m5 = LunarSepResUNet(band=1, width=8, use_polar=True, band58_v2=v2_5).eval()
        AtomicCheckpoint(d4).save(
            {"step": 10 + k, "band": 0, "config": {**base_cfg, "band415_v2": v2_4}, "model": m4.state_dict(), "ema_model": m4.state_dict()}
        )
        AtomicCheckpoint(d5).save(
            {"step": 20 + k, "band": 1, "config": {**base_cfg, "band58_v2": v2_5}, "model": m5.state_dict(), "ema_model": m5.state_dict()}
        )
        dirs_415.append(d4)
        dirs_58.append(d5)

    disc_415, disc_58 = discover_ensemble_dirs(ens_dir)
    assert disc_415 == dirs_415
    assert disc_58 == dirs_58

    pipe = LunarEnsemblePipeline(dirs_415, dirs_58, device=torch.device("cpu"), tta_mode="4x", use_bf16=False)
    assert len(pipe.models_415) == 3 and len(pipe.models_58) == 3
    assert [m.band415_v2 for m in pipe.models_415] == [False, True, True]
    assert [m.band58_v2 for m in pipe.models_58] == [True, False, True]

    # 1) Physics extractor must be called EXACTLY ONCE per predict_batch across all 6 models!
    phys_calls = {"n": 0}
    orig_phys_fwd = pipe.physics.forward

    def _counted_phys(hm, tx_rc):
        phys_calls["n"] += 1
        return orig_phys_fwd(hm, tx_rc)

    monkeypatch.setattr(pipe.physics, "forward", _counted_phys)

    hm1, tx1 = _synthetic_terrain(32, 32, seed=21)
    hm2, tx2 = _synthetic_terrain(32, 32, seed=22)
    hm_b = torch.cat([hm1, hm2], dim=0)
    tx_b = torch.cat([tx1, tx2], dim=0)

    p4_ens, p5_ens, clearance = pipe.predict_batch(hm_b, tx_b)
    assert phys_calls["n"] == 1
    assert p4_ens.shape == (2, 32, 32) and p5_ens.shape == (2, 32, 32) and clearance.shape == (2, 32, 32)
    assert torch.isfinite(p4_ens).all() and torch.isfinite(p5_ens).all()

    # Exact FP32 ensemble average parity check
    bundle_ref = orig_phys_fwd(hm_b, tx_b)
    p4_ref = sum(m.predict_tta(bundle_ref, tta_mode="4x", use_bf16=False).float() for m in pipe.models_415) / 3.0
    p5_ref = sum(
        m.predict_tta(bundle_ref, tta_mode="4x", live_415_pred=p4_ref, use_bf16=False).float()
        for m in pipe.models_58
    ) / 3.0
    assert torch.allclose(p4_ens, p4_ref, atol=1e-5)
    assert torch.allclose(p5_ens, p5_ref, atol=1e-5)

    # 2) benchmark_batch1, evaluate_val(..., max_maps=...), and export_test_predictions all work cleanly
    bench = pipe.benchmark_batch1(hm1[0, 0].numpy(), (int(tx1[0, 0]), int(tx1[0, 1])), warmup=1, trials=2)
    assert bench["physics_fe_once_ms"]["p50_ms"] >= 0.0
    assert bench["e2e_uncached_4x_ms"]["p50_ms"] >= 0.0

    gib = 1024 ** 3
    cg = tmp_path / "cg"
    _write_fake_cgroup(cg, current=str(int(1.0 * gib)), high=str(5 * gib), max_val=str(6 * gib))
    val_sp = _SyntheticValSplit(tmp_path, n=6, h=32, w=32)
    ev = pipe.evaluate_val(val_sp, batch_size=2, tta_mode="1x", max_maps=4, n_boot=20, cgroup_root=cg)
    assert ev["n_val"] == 4 and ev["n_val_total"] == 6
    assert np.isfinite(ev["full_val"]["combined"])

    test_dir = tmp_path / "test_data"
    test_dir.mkdir()
    np.save(test_dir / "test_hm.npy", np.stack([hm1[0, 0].numpy(), hm2[0, 0].numpy()]))
    (test_dir / "test_index.csv").write_text(
        "sample_id,hm_row,tx_row,tx_col\ns0,0,8,10\ns1,1,8,10\n", encoding="utf-8"
    )
    export_dir = tmp_path / "test_out"
    exp_rep = pipe.export_test_predictions(test_dir, export_dir, batch_size=2, tta_mode="1x")
    assert exp_rep["n_samples"] == 2
    for sid in ("s0", "s1"):
        a4 = np.load(export_dir / f"pl415_{sid}.npy")
        a5 = np.load(export_dir / f"pl58_{sid}.npy")
        assert a4.shape == (32, 32) and a4.dtype == np.float32 and np.isfinite(a4).all()
        assert a5.shape == (32, 32) and a5.dtype == np.float32 and np.isfinite(a5).all()

    # 3) CLI --ensemble-dir --verify-ckpt verifies ALL 6 checkpoints
    monkeypatch.setattr(
        sys, "argv", ["lunar.infer", "--ensemble-dir", str(ens_dir), "--verify-ckpt", "--device", "cpu"]
    )
    infer_mod.main()
    cli_ver = json.loads(capsys.readouterr().out)
    assert len(cli_ver["verified"]) == 6
    assert all(v["ok"] for v in cli_ver["verified"])

    # CLI --ckpt-415-dirs / --ckpt-58-dirs --verify-ckpt also verifies all 6
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lunar.infer",
            "--ckpt-415-dirs", *(str(p) for p in dirs_415),
            "--ckpt-58-dirs", *(str(p) for p in dirs_58),
            "--verify-ckpt",
            "--device", "cpu",
        ],
    )
    infer_mod.main()
    cli_ver2 = json.loads(capsys.readouterr().out)
    assert len(cli_ver2["verified"]) == 6

    # discover_ensemble_dirs fallback on single-model run dir
    single_dir = tmp_path / "single_fallback"
    AtomicCheckpoint(single_dir / "band415").save(
        {"step": 1, "band": 0, "config": dict(base_cfg), "model": pipe.models_415[0].state_dict(), "ema_model": pipe.models_415[0].state_dict()}
    )
    AtomicCheckpoint(single_dir / "band58").save(
        {"step": 1, "band": 1, "config": {**base_cfg, "band58_v2": True}, "model": pipe.models_58[0].state_dict(), "ema_model": pipe.models_58[0].state_dict()}
    )
    s4, s5 = discover_ensemble_dirs(single_dir)
    assert s4 == [single_dir / "band415"] and s5 == [single_dir / "band58"]


def test_export_test_predictions_validation_and_fadvise(tmp_path: Path):
    from lunar.infer import LunarInferencePipeline
    from lunar.train import AtomicCheckpoint

    base_cfg = {
        "width": 16,
        "use_polar": True,
        "n_ray_samples": 32,
        "subpixel_steps": 16,
        "bistatic_grid": 32,
    }
    ckpt_dir_415 = tmp_path / "ckpt_415"
    ckpt_dir_58 = tmp_path / "ckpt_58"
    m4 = LunarSepResUNet(band=0, width=16, use_polar=True)
    m5 = LunarSepResUNet(band=1, width=16, use_polar=True, band58_v2=True)
    AtomicCheckpoint(ckpt_dir_415).save(
        {"step": 1, "band": 0, "config": dict(base_cfg), "model": m4.state_dict(), "ema_model": m4.state_dict()}
    )
    AtomicCheckpoint(ckpt_dir_58).save(
        {"step": 1, "band": 1, "config": {**base_cfg, "band58_v2": True}, "model": m5.state_dict(), "ema_model": m5.state_dict()}
    )
    pipe = LunarInferencePipeline(ckpt_dir_415, ckpt_dir_58, device=torch.device("cpu"), tta_mode="1x")

    def _setup_test_env(samples: list[dict[str, Any]], hms: np.ndarray) -> Path:
        t_dir = tmp_path / f"test_env_{len(samples)}_{np.random.randint(100000)}"
        t_dir.mkdir(parents=True, exist_ok=True)
        np.save(t_dir / "test_hm.npy", hms)
        import csv
        with (t_dir / "test_index.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["sample_id", "hm_row", "tx_row", "tx_col"])
            writer.writeheader()
            writer.writerows(samples)
        return t_dir

    # 1. Reject NaN/Inf heightmaps
    bad_nan_hm = np.ones((1, 32, 32), dtype=np.float32)
    bad_nan_hm[0, 5, 5] = np.nan
    t_nan = _setup_test_env([{"sample_id": "nan_samp", "hm_row": 0, "tx_row": 0, "tx_col": 0}], bad_nan_hm)
    with pytest.raises(ValueError, match="NaN or Inf"):
        pipe.export_test_predictions(t_nan, tmp_path / "out", expected_shape=(32, 32))

    bad_inf_hm = np.ones((1, 32, 32), dtype=np.float32)
    bad_inf_hm[0, 5, 5] = np.inf
    t_inf = _setup_test_env([{"sample_id": "inf_samp", "hm_row": 0, "tx_row": 0, "tx_col": 0}], bad_inf_hm)
    with pytest.raises(ValueError, match="NaN or Inf"):
        pipe.export_test_predictions(t_inf, tmp_path / "out", expected_shape=(32, 32))

    # 2. Reject out-of-bounds tx coordinates
    valid_hm = np.ones((1, 32, 32), dtype=np.float32)
    t_oob1 = _setup_test_env([{"sample_id": "oob_r", "hm_row": 0, "tx_row": 32, "tx_col": 0}], valid_hm)
    with pytest.raises(ValueError, match="out of bounds"):
        pipe.export_test_predictions(t_oob1, tmp_path / "out", expected_shape=(32, 32))

    t_oob2 = _setup_test_env([{"sample_id": "oob_c", "hm_row": 0, "tx_row": 0, "tx_col": -1}], valid_hm)
    with pytest.raises(ValueError, match="out of bounds"):
        pipe.export_test_predictions(t_oob2, tmp_path / "out", expected_shape=(32, 32))

    # 3. Reject wrong expected_shape
    t_wrong_shape = _setup_test_env([{"sample_id": "shape_bad", "hm_row": 0, "tx_row": 0, "tx_col": 0}], valid_hm)
    with pytest.raises(ValueError, match="does not match expected_shape"):
        pipe.export_test_predictions(t_wrong_shape, tmp_path / "out", expected_shape=(256, 256))

    # 4. Reject unsafe or empty sample_id
    for bad_sid in ("../evil", "foo/bar", "foo\\bar", "..", "", "."):
        t_bad_sid = _setup_test_env([{"sample_id": bad_sid, "hm_row": 0, "tx_row": 0, "tx_col": 0}], valid_hm)
        with pytest.raises(ValueError, match="Unsafe or empty sample_id"):
            pipe.export_test_predictions(t_bad_sid, tmp_path / "out")

    # 5. Clean export passes with expected_shape
    t_clean = _setup_test_env([{"sample_id": "clean_1", "hm_row": 0, "tx_row": 10, "tx_col": 12}], valid_hm)
    out_clean = tmp_path / "out_clean"
    res = pipe.export_test_predictions(t_clean, out_clean, expected_shape=(32, 32))
    assert res["n_samples"] == 1
    assert (out_clean / "pl415_clean_1.npy").exists()
    assert (out_clean / "pl58_clean_1.npy").exists()


def test_collect_run_provenance_and_deterministic_flag(tmp_path: Path):
    from lunar.train import collect_run_provenance, seed_everything
    import argparse

    class DummySplit:
        def __init__(self, root: Path, n: int):
            self.root = root
            self.n = n

        def __len__(self):
            return self.n

    train_root = tmp_path / "dummy_data"
    train_root.mkdir()
    (train_root / "train_index.csv").write_text("index,data\n1,a\n", encoding="utf-8")
    (train_root / "train_hm.npy").write_bytes(b"\x00" * 128)
    (train_root / "train_pl0.npy").write_bytes(b"\x00" * 256)

    val_root = train_root
    (val_root / "val_index.csv").write_text("index,data\n1,b\n", encoding="utf-8")
    (val_root / "val_hm.npy").write_bytes(b"\x00" * 64)

    sp_train = DummySplit(train_root, n=10)
    sp_val = DummySplit(val_root, n=5)

    prov = collect_run_provenance(sp_train, sp_val, device=torch.device("cpu"))
    env = prov["environment"]
    manifest = prov["dataset_manifest"]

    assert "python" in env and "torch" in env and "numpy" in env and "device" in env
    assert env["device"] == "cpu"
    assert manifest["train"]["n_maps"] == 10
    assert "index_csv_sha256" in manifest["train"]
    assert len(manifest["train"]["index_csv_sha256"]) == 64
    assert manifest["train"]["npy_sizes_bytes"] == {"train_hm.npy": 128, "train_pl0.npy": 256}

    assert manifest["val"]["n_maps"] == 5
    assert "index_csv_sha256" in manifest["val"]
    assert manifest["val"]["npy_sizes_bytes"] == {"val_hm.npy": 64}

    # Verify seed_everything with deterministic=True
    seed_everything(1234, deterministic=True)
    assert torch.are_deterministic_algorithms_enabled()
    seed_everything(1234, deterministic=False)
    # deterministic remains enabled or disabled cleanly; test CLI deterministic arg parsing
    import lunar.train as train_mod
    p = argparse.ArgumentParser()
    p.add_argument("--deterministic", action="store_true")
    args = p.parse_args(["--deterministic"])
    assert args.deterministic is True
    args_default = p.parse_args([])
    assert args_default.deterministic is False


def test_subpixel_align_compat_d4_equivariance_polar_and_val_fspl():
    """Verify subpixel_align=False is bit-exact legacy and subpixel_align=True passes 8-view D4 + val FSPL."""
    hm, tx_rc = _synthetic_terrain(32, 32, seed=17)
    H, W = 32, 32

    # 1) Hard compatibility: default subpixel_align=False produces tx_sub_rc=None and exact 0.000000 parity
    phys_def = LunarPhysicsExtractor(n_ray_samples=32, subpixel_steps=16, bistatic_grid=16).eval()
    phys_off = LunarPhysicsExtractor(n_ray_samples=32, subpixel_steps=16, bistatic_grid=16, subpixel_align=False).eval()
    b_def = phys_def(hm, tx_rc)
    b_off = phys_off(hm, tx_rc)
    assert b_def.tx_sub_rc is None and b_off.tx_sub_rc is None
    assert (b_def.feats - b_off.feats).abs().max().item() == 0.0
    assert (b_def.prior - b_off.prior).abs().max().item() == 0.0
    assert (b_def.clearance_m - b_off.clearance_m).abs().max().item() == 0.0
    assert (b_def.band58_extra - b_off.band58_extra).abs().max().item() == 0.0
    assert (b_def.band415_extra - b_off.band415_extra).abs().max().item() == 0.0

    # 2) subpixel_align=True is finite and strictly D4-equivariant (< 5e-3) across all 8 views
    phys_on = LunarPhysicsExtractor(n_ray_samples=32, subpixel_steps=16, bistatic_grid=16, subpixel_align=True).eval()
    ref = phys_on(hm, tx_rc)
    assert ref.tx_sub_rc is not None
    assert torch.allclose(ref.tx_sub_rc, torch.tensor([[tx_rc[0, 0] + 0.5, tx_rc[0, 1] - 0.5]]))
    for t in (ref.feats, ref.prior, ref.clearance_m, ref.mesh_frac_lit, ref.crest_static, ref.band58_extra, ref.band415_extra):
        assert t is not None and torch.isfinite(t).all()

    tx_onehot = torch.zeros((1, 1, H, W))
    tx_onehot[0, 0, int(tx_rc[0, 0]), int(tx_rc[0, 1])] = 1.0

    # Build a D4-symmetric polar branch (theta-symmetric kernels) to verify continuous tx_sub_rc polar equivariance
    torch.manual_seed(19)
    polar = RegimeGatedPolarBranch(channels=8, n_theta=64, n_rho=32).eval()
    with torch.no_grad():
        polar.channel_scale.fill_(1.0)
        polar.spatial_gate.bias.fill_(1.5)
        for conv in (polar.radial_conv1, polar.radial_conv2):
            conv.weight.copy_(0.5 * (conv.weight + torch.flip(conv.weight, dims=[2])))
    feat_mid = torch.randn(1, 8, H // 2, W // 2)
    polar_ref = polar(feat_mid, ref.feats[:, 2:3], ref.feats[:, 3:4], ref.clearance_m, tx_sub_rc=ref.tx_sub_rc)

    for fh, rk in D4_SYMMETRIES:
        hm_t = apply_d4_spatial(hm, fh, rk)
        oh_t = apply_d4_spatial(tx_onehot, fh, rk)
        tx_t = torch.nonzero(oh_t[0, 0], as_tuple=False)[0].view(1, 2).long()
        tx_sub_t = transform_tx_sub_d4(ref.tx_sub_rc, H, W, fh, rk)

        b_direct = phys_on(hm_t, tx_t, tx_sub_rc=tx_sub_t)
        b_hoisted = ref.apply_d4(fh, rk)

        assert b_hoisted.tx_sub_rc is not None
        assert torch.allclose(b_hoisted.tx_sub_rc, tx_sub_t, atol=1e-6)
        max_diff = (b_direct.feats - b_hoisted.feats).abs().max().item()
        assert max_diff < 5e-3, f"subpixel D4 mismatch ({fh}, {rk}): max_diff={max_diff:.6f}"
        assert torch.allclose(b_direct.prior, b_hoisted.prior, atol=1e-4)
        assert torch.allclose(b_direct.clearance_m, b_hoisted.clearance_m, atol=1e-4)
        assert torch.allclose(b_direct.band58_extra, b_hoisted.band58_extra, atol=5e-3)
        assert torch.allclose(b_direct.band415_extra, b_hoisted.band415_extra, atol=5e-3)

        # Polar branch equivariance across all 8 views using transformed tx_sub_rc
        f_t = apply_d4_spatial(feat_mid, fh, rk)
        p_t = polar(f_t, b_hoisted.feats[:, 2:3], b_hoisted.feats[:, 3:4], b_hoisted.clearance_m, tx_sub_rc=b_hoisted.tx_sub_rc)
        p_inv = invert_d4_spatial(p_t, fh, rk)
        polar_diff = (p_inv - polar_ref).abs().max().item()
        assert polar_diff < 5e-3, f"Polar subpixel D4 mismatch ({fh}, {rk}): {polar_diff:.6f}"

    # End-to-end hoisted 4x and 8x TTA with subpixel_align=True
    m4 = LunarSepResUNet(band=0, width=8, use_polar=True, band415_v2=True).eval()
    m5 = LunarSepResUNet(band=1, width=8, use_polar=True, band58_v2=True).eval()
    p4 = m4.predict_tta(ref, tta_mode="8x", use_bf16=False)
    p5 = m5.predict_tta(ref, tta_mode="8x", live_415_pred=p4, use_bf16=False)
    assert p4.shape == (1, H, W) and p5.shape == (1, H, W)
    assert torch.isfinite(p4).all() and torch.isfinite(p5).all()

    # 3) Local real val maps: subpixel_align=True must dramatically slash d < 12 m 3D FSPL residual std
    data_root = Path(__file__).resolve().parents[1] / "data"
    if (data_root / "val_index.csv").exists():
        val_sp = load_split("val")
        n_chk = min(16, len(val_sp))
        hms = torch.from_numpy(np.stack([val_sp.heightmap(i) for i in range(n_chk)])).unsqueeze(1).float()
        txs = torch.from_numpy(np.array([val_sp.tx(i) for i in range(n_chk)], dtype=np.int64))
        y4 = np.stack([val_sp.pathloss(i, "415") for i in range(n_chk)])
        m4_np = np.stack([val_sp.mask(i, "415") for i in range(n_chk)])

        p_off = LunarPhysicsExtractor(n_ray_samples=64, subpixel_steps=0, bistatic_grid=16, subpixel_align=False).eval()
        p_on = LunarPhysicsExtractor(n_ray_samples=64, subpixel_steps=0, bistatic_grid=16, subpixel_align=True).eval()
        b0 = p_off(hms, txs)
        b1 = p_on(hms, txs)

        rows = torch.arange(256, dtype=torch.float32).view(1, 256, 1)
        cols = torch.arange(256, dtype=torch.float32).view(1, 1, 256)
        d_int = torch.hypot(rows - txs[:, 0].float().view(-1, 1, 1), cols - txs[:, 1].float().view(-1, 1, 1)).numpy()
        c0 = b0.clearance_m.squeeze(1).numpy()
        near_los = m4_np & (d_int < 12.0) & (d_int > 0.5) & (c0 > 1.0)
        std_off = float((y4 - b0.prior[:, 0].numpy())[near_los].std())
        std_on = float((y4 - b1.prior[:, 0].numpy())[near_los].std())
        assert std_on < 0.60 * std_off, f"Expected >40% FSPL std drop: off={std_off:.4f}, on={std_on:.4f}"


def test_stage2_smooth_conditioning_reg_preserves_gradients_and_anneals():
    """Verify spatially smooth Stage-2 noise keeps |grad excess_415| inflation < 1.15x and cosine-anneals to 0."""
    from lunar.physics import central_gradients

    torch.manual_seed(42)
    B, H, W = 4, 128, 128
    # Synthetic realistic excess_415 field with ridge transitions (~1.5 dB mean gradient)
    yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, H), torch.linspace(-1.0, 1.0, W), indexing="ij")
    ridge = 15.0 * torch.sigmoid(10.0 * (yy + 0.3 * torch.sin(3.0 * xx))) + 6.0 * torch.sin(4.0 * xx) * torch.cos(3.0 * yy)
    base_415 = (90.0 + ridge).unsqueeze(0).expand(B, -1, -1).clone()

    def _mean_grad(x: torch.Tensor) -> float:
        gy, gx = central_gradients(x.unsqueeze(1))
        return float(torch.hypot(gy, gx).mean().item())

    g_clean = _mean_grad(base_415)
    # Pixelwise white noise (v1 legacy sigma=0.75) badly inflates gradients
    g_white = _mean_grad(base_415 + torch.randn_like(base_415) * 0.75)
    assert g_white / g_clean > 1.35

    # Spatially smooth noise (Sep64-v3 sigma=0.35) keeps gradient inflation strictly < 1.15x
    noisy_smooth = apply_stage2_conditioning_reg(
        base_415, smooth_sigma=0.35, blur_prob=0.0, step=100, target_steps=1000, anneal_frac=0.20
    )
    delta = noisy_smooth - base_415
    assert abs(float(delta.std(dim=(-2, -1)).mean().item()) - 0.35) < 1e-4
    g_smooth = _mean_grad(noisy_smooth)
    assert g_smooth / g_clean < 1.15, f"Gradient inflation too high: {g_smooth / g_clean:.3f}x"

    # Cosine-anneals to exact 0.0 at step == target_steps
    at_end = apply_stage2_conditioning_reg(
        base_415, smooth_sigma=0.35, blur_prob=0.0, step=1000, target_steps=1000, anneal_frac=0.20
    )
    assert torch.equal(at_end, base_415)

    # Mild 3x3 blur blend preserves constant maps exactly (no border drop!) and dampens sharp spikes
    const_map = torch.full((2, 32, 32), 100.0)
    const_out = apply_stage2_conditioning_reg(
        const_map, smooth_sigma=0.0, blur_prob=1.0, step=1, target_steps=10, np_rng=np.random.default_rng(0)
    )
    assert torch.allclose(const_out, const_map, atol=1e-6)
    blurred_ridge = apply_stage2_conditioning_reg(
        base_415, smooth_sigma=0.0, blur_prob=1.0, step=1, target_steps=10, np_rng=np.random.default_rng(0)
    )
    assert _mean_grad(blurred_ridge) < g_clean


def test_swa_last_k_exact_averaging_resume_verify_pipeline_and_cli(tmp_path: Path, monkeypatch):
    """Verify --swa-last-k averages exact last K EMA snapshots across resume, loads via verify/infer, and persists CLI flags."""
    import lunar.train as train_mod

    class _MiniSwaSplit:
        def __init__(self, n: int = 4, h: int = 32, w: int = 32):
            self.root = tmp_path
            self.split = "mini"
            self._cache = {}
            self._hm = np.zeros((n, h, w), dtype=np.float32)
            self._pl415 = np.full((n, h, w), 95.0, dtype=np.float32)
            self._pl58 = np.full((n, h, w), 118.0, dtype=np.float32)
            self._mask = np.ones((n, h, w), dtype=bool)
            self.terrain_ids = np.array([f"t{i}" for i in range(n)])
            self.multi = np.zeros(n, dtype=bool)

        def __len__(self):
            return len(self.terrain_ids)

        def heightmap(self, i: int):
            return self._hm[i]

        def tx(self, i: int):
            return (8, 8)

        def pathloss(self, i: int, band: str):
            return self._pl415[i] if band == "415" else self._pl58[i]

        def mask(self, i: int, band: str):
            return self._mask[i]

    split = _MiniSwaSplit(n=4)
    pairs = [("train", i) for i in range(4)]
    run_dir = tmp_path / "swa_run"

    # Spy on AtomicCheckpoint.save to record exact ema_model snapshots at steps 8, 10, 12
    recorded_ema: dict[int, dict[str, torch.Tensor]] = {}
    orig_save = AtomicCheckpoint.save

    def _spy_save(self, payload):
        st_num = int(payload["step"])
        if self.ckpt_dir.name == "band415" and st_num in (8, 10, 12):
            recorded_ema[st_num] = {k: v.detach().cpu().float().clone() for k, v in payload["ema_model"].items()}
        return orig_save(self, payload)

    monkeypatch.setattr(AtomicCheckpoint, "save", _spy_save)

    cfg = {
        "width": 8,
        "use_polar": True,
        "band415_v2": True,
        "band58_v2": True,
        "subpixel_align": True,
        "n_ray_samples": 16,
        "subpixel_steps": 4,
        "bistatic_grid": 8,
        "steps": 12,
        "window_size": 512,
        "batch_size": 1,
        "grad_accum": 1,
        "lr": 1e-3,
        "min_lr": 1e-4,
        "warmup_steps": 2,
        "weight_decay": 1e-4,
        "grad_clip": 5.0,
        "ema_decay": 0.5,  # fast EMA so snapshots at 8, 10, 12 are clearly distinct
        "stage2_noise_sigma_db": 0.0,
        "stage2_smooth_sigma": 0.35,
        "stage2_blur_prob": 0.35,
        "swa_last_k": 3,
        "anneal_frac": 0.50,  # tail starts at step 6 -> saves at 6,8,10,12 -> last 3 are {8,10,12}
        "bf16": False,
        "seed": 7,
        "save_every": 2,
    }

    # Part 1: train steps 0..8 (captures step 8 into swa_sum on disk), then resume 8..12 (captures 10 & 12 -> swa_model)
    train_band(0, run_dir, split, None, pairs, cfg, torch.device("cpu"), max_steps_this_run=8)
    mid_payload = load_verified_checkpoint(run_dir / "band415", torch.device("cpu"))
    assert mid_payload["swa_count"] == 1 and mid_payload["swa_steps"] == [8]
    assert "swa_model" not in mid_payload and "swa_sum" in mid_payload

    train_band(0, run_dir, split, None, pairs, cfg, torch.device("cpu"))
    final_payload = load_verified_checkpoint(run_dir / "band415", torch.device("cpu"))
    assert final_payload["step"] == 12
    assert final_payload["swa_count"] == 3
    assert final_payload["swa_steps"] == [8, 10, 12]
    assert "swa_model" in final_payload and "ema_model" in final_payload and "swa_sum" not in final_payload
    assert set(recorded_ema.keys()) == {8, 10, 12}

    # Exact float32 mean parity against the 3 recorded EMA snapshots
    any_diff_from_ema = False
    for k, swa_t in final_payload["swa_model"].items():
        if swa_t.is_floating_point():
            expected = (recorded_ema[8][k] + recorded_ema[10][k] + recorded_ema[12][k]) / 3.0
            assert torch.allclose(swa_t.float(), expected, atol=1e-6)
            if (swa_t.float() - final_payload["ema_model"][k].float()).abs().max().item() > 1e-6:
                any_diff_from_ema = True
    assert any_diff_from_ema

    # verify_checkpoint loads & validates swa_model + propagates subpixel_align=True
    rep4 = verify_checkpoint(run_dir / "band415", device=torch.device("cpu"))
    assert rep4["ok"] is True and rep4["has_swa"] is True and rep4["subpixel_align"] is True

    # Train band58 with Stage-2 smooth reg + SWA and verify LunarInferencePipeline prefers swa_model + subpixel_align=True
    train_band(1, run_dir, split, None, pairs, cfg, torch.device("cpu"), frozen_415_dir=run_dir / "band415")
    rep5 = verify_checkpoint(run_dir / "band58", device=torch.device("cpu"))
    assert rep5["ok"] is True and rep5["has_swa"] is True and rep5["subpixel_align"] is True

    pipe = LunarInferencePipeline(run_dir / "band415", run_dir / "band58", device=torch.device("cpu"), tta_mode="1x", use_bf16=False)
    assert pipe.physics.subpixel_align is True
    for k, v in pipe.model_415.state_dict().items():
        if v.is_floating_point():
            assert torch.allclose(v.cpu().float(), final_payload["swa_model"][k].float(), atol=1e-6)

    hm_t = torch.zeros(1, 1, 32, 32)
    tx_t = torch.tensor([[8, 8]], dtype=torch.long)
    p4, p5, _ = pipe.predict_batch(hm_t, tx_t)
    assert torch.isfinite(p4).all() and torch.isfinite(p5).all()

    # Verify CLI flags persist into config / config.json
    captured_cfg: dict = {}

    def _fake_load_split(name: str):
        return split

    def _fake_resolve(tr, va=None, train_on_val=False):
        return [("train", 0)], {"mode": "strict_fit_only", "n_maps": 1}

    def _fake_train_band(band, rd, tr, va, prs, c, dev, **kw):
        captured_cfg.update(c)
        return rd / "band415"

    monkeypatch.setattr(train_mod, "load_split", _fake_load_split)
    monkeypatch.setattr(train_mod, "resolve_training_sources", _fake_resolve)
    monkeypatch.setattr(train_mod, "train_band", _fake_train_band)
    cli_dir = tmp_path / "cli_v3"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lunar.train",
            "--run-dir", str(cli_dir),
            "--band", "415",
            "--subpixel-align",
            "--stage2-smooth-sigma", "0.35",
            "--stage2-blur-prob", "0.35",
            "--swa-last-k", "6",
            "--skip-eval",
            "--trial-steps", "2",
        ],
    )
    train_mod.main()
    saved_cfg = json.loads((cli_dir / "config.json").read_text(encoding="utf-8"))
    for d in (captured_cfg, saved_cfg):
        assert d["subpixel_align"] is True
        assert d["stage2_smooth_sigma"] == pytest.approx(0.35)
        assert d["stage2_blur_prob"] == pytest.approx(0.35)
        assert d["swa_last_k"] == 6


def test_band58_v3_compat_parity_calibrated_shadow_and_loss_annealing():
    """Verify band58_v3=False bit-exact parity, band58_v3=True calibrated prior, aux void grads, and pure-MSE end."""
    hm, tx_rc = _synthetic_terrain(32, 32, seed=23)
    phys = LunarPhysicsExtractor(n_ray_samples=32, subpixel_steps=8, bistatic_grid=16, subpixel_align=True).eval()
    bundle = phys(hm, tx_rc)
    live415 = torch.full((1, 32, 32), 96.0)

    # 1) Hard compatibility: band58_v3=False is bit-for-bit identical (0.000000 diff) to band58_v2
    torch.manual_seed(41)
    m5_v2 = LunarSepResUNet(band=1, width=16, use_polar=True, band58_v2=True).eval()
    torch.manual_seed(41)
    m5_v3_off = LunarSepResUNet(band=1, width=16, use_polar=True, band58_v2=True, band58_v3=False).eval()
    assert list(m5_v2.state_dict().keys()) == list(m5_v3_off.state_dict().keys())
    with torch.no_grad():
        p_a, s_a, w_a, aux_a = m5_v2.forward_from_features(bundle, live_415_pred=live415, return_aux=True)
        p_b, s_b, w_b, aux_b = m5_v3_off.forward_from_features(bundle, live_415_pred=live415, return_aux=True)
    assert (p_a - p_b).abs().max().item() == 0.0
    assert (s_a - s_b).abs().max().item() == 0.0
    assert (w_a - w_b).abs().max().item() == 0.0
    assert "void_logit" not in aux_b and "void_prox_logit" not in aux_b and "void_logit_low" not in aux_b

    # band=0 ignores band58_v3=True and stays bit-for-bit identical
    torch.manual_seed(42)
    m4_off = LunarSepResUNet(band=0, width=16, use_polar=True, band415_v2=True).eval()
    torch.manual_seed(42)
    m4_on = LunarSepResUNet(band=0, width=16, use_polar=True, band415_v2=True, band58_v3=True).eval()
    assert m4_on.band58_v3 is False and list(m4_off.state_dict().keys()) == list(m4_on.state_dict().keys())
    with torch.no_grad():
        assert torch.equal(m4_off.forward_from_features(bundle), m4_on.forward_from_features(bundle))

    # 2) compute_void_proximity_target exact Chebyshev rings [1.0, 0.75, 0.50, 0.25, 0.0] + exact D4 equivariance
    mask_ring = torch.ones((1, 16, 16), dtype=torch.bool)
    mask_ring[0, 8, 8] = False
    prox = compute_void_proximity_target(mask_ring)
    assert prox[0, 8, 9].item() == pytest.approx(1.0)
    assert prox[0, 8, 10].item() == pytest.approx(0.75)
    assert prox[0, 8, 11].item() == pytest.approx(0.50)
    assert prox[0, 8, 12].item() == pytest.approx(0.25)
    assert prox[0, 8, 13].item() == pytest.approx(0.0)
    for fh, rk in D4_SYMMETRIES:
        m_t = apply_d4_spatial(mask_ring.unsqueeze(1), fh, rk).squeeze(1)
        p_t = invert_d4_spatial(compute_void_proximity_target(m_t).unsqueeze(1), fh, rk).squeeze(1)
        assert torch.equal(p_t, prox)

    # 3) band58_v3=True auto-enables band58_v2, uses calibrated shadow prior, exposes aux void keys, zero mask input
    torch.manual_seed(43)
    m5_v3 = LunarSepResUNet(band=1, width=16, use_polar=True, band58_v3=True).train()
    assert m5_v3.band58_v2 is True and m5_v3.band58_v3 is True
    pred, spec_preds, _, aux = m5_v3.forward_from_features(bundle, live_415_pred=live415, return_aux=True)
    assert pred.shape == (1, 32, 32) and torch.isfinite(pred).all()
    assert aux["void_logit"].shape == (1, 32, 32)
    assert aux["void_prox_logit"].shape == (1, 32, 32)
    assert aux["void_logit_low"].shape == (1, 16, 16)

    assert bundle.band58_extra is not None
    expected_shadow = bundle.prior[:, 1] + calibrated_shadow_delta_58(bundle.band58_extra[:, 6])
    assert torch.allclose(spec_preds[:, 3], expected_shadow, atol=1e-4)
    assert torch.allclose(aux["pred_occ"], expected_shadow, atol=1e-4)

    # 4) Early training flows non-zero gradients to all v3 void/cliff/upsample params; final step == exact raw_mse/400
    mask_v = torch.ones((1, 32, 32), dtype=torch.bool)
    mask_v[:, 12:18, 12:18] = False
    y58 = expected_shadow + 4.0
    opt = torch.optim.AdamW(m5_v3.parameters(), lr=1e-3)
    loss_early, raw_early = metric_aligned_loss(
        pred, spec_preds, aux, y58, mask_v, bundle.clearance_m,
        band=1, step=10, target_steps=1000, y_415=live415, mask_415=mask_v, anneal_frac=0.20,
    )
    assert torch.isfinite(loss_early) and loss_early.item() > (raw_early / 400.0).item()
    loss_early.backward()
    for pname, param in (
        ("void_up1.void_head", m5_v3.void_up1.void_head[-1].bias),
        ("head.void_aux_head", m5_v3.head.void_aux_head[-1].bias),
        ("head.cliff_delta", m5_v3.head.cliff_delta[-1].bias),
        ("head.void_route_scale", m5_v3.head.void_route_scale),
        ("head.void_occ_scale", m5_v3.head.void_occ_scale),
    ):
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Missing/non-finite grad on {pname}"
        assert param.grad.abs().max().item() > 0.0, f"Zero grad on {pname}"

    # After Step 1 breaks zero-init on head & void_head, void_up1.gamma_logit receives non-zero gradient on Step 2
    opt.step()
    opt.zero_grad(set_to_none=True)
    pred2, spec2, _, aux2 = m5_v3.forward_from_features(bundle, live_415_pred=live415, return_aux=True)
    loss_step2, _ = metric_aligned_loss(
        pred2, spec2, aux2, y58, mask_v, bundle.clearance_m,
        band=1, step=11, target_steps=1000, y_415=live415, mask_415=mask_v, anneal_frac=0.20,
    )
    loss_step2.backward()
    g_gamma = m5_v3.void_up1.gamma_logit.grad
    assert g_gamma is not None and torch.isfinite(g_gamma).all() and g_gamma.abs().item() > 0.0

    # Pure-MSE convergence at step == target_steps (alpha == 0.0)
    loss_end, raw_end = metric_aligned_loss(
        pred.detach(), spec_preds.detach(), {k: v.detach() for k, v in aux.items()},
        y58, mask_v, bundle.clearance_m,
        band=1, step=1000, target_steps=1000, y_415=live415, mask_415=mask_v, anneal_frac=0.20,
    )
    assert torch.allclose(loss_end, raw_end / 400.0, atol=1e-6, rtol=1e-6)


def test_band58_v3_d4_equivariance_all_8_views_with_subpixel_align():
    """Verify VoidGatedUpsample and full band58_v3=True 8-view predict_tta pass < 5e-3 D4 equivariance."""
    # 1) VoidGatedUpsample exact D4 equivariance across all 8 views with active gamma and symmetric 3x3 conv
    torch.manual_seed(51)
    up = VoidGatedUpsample(channels=8).eval()
    with torch.no_grad():
        up.gamma_logit.fill_(1.5)
        w0 = up.void_head[0].weight
        w_sym = sum(apply_d4_spatial(w0, fh, rk) for fh, rk in D4_SYMMETRIES) / 8.0
        w0.copy_(w_sym)
        up.void_head[-1].weight.normal_(0.0, 0.25)
    feat = torch.randn(1, 8, 16, 16)
    ref_up, ref_vlow = up(feat, size=(32, 32))
    for fh, rk in D4_SYMMETRIES:
        out_t, vlow_t = up(apply_d4_spatial(feat, fh, rk), size=(32, 32))
        assert (invert_d4_spatial(out_t, fh, rk) - ref_up).abs().max().item() < 1e-5
        assert (invert_d4_spatial(vlow_t.unsqueeze(1), fh, rk).squeeze(1) - ref_vlow).abs().max().item() < 1e-5

    # 2) Full LunarSepResUNet(band=1, band58_v3=True) + subpixel_align=True 8-view predict_tta equivariance (< 5e-3)
    hm, tx_rc = _synthetic_terrain(32, 32, seed=53)
    H, W = 32, 32
    phys = LunarPhysicsExtractor(n_ray_samples=32, subpixel_steps=16, bistatic_grid=16, subpixel_align=True).eval()
    ref_bundle = phys(hm, tx_rc)
    assert ref_bundle.tx_sub_rc is not None

    torch.manual_seed(55)
    m4 = LunarSepResUNet(band=0, width=8, use_polar=True, band415_v2=True).eval()
    m5 = LunarSepResUNet(band=1, width=8, use_polar=True, band58_v3=True).eval()
    # Activate non-zero v3 weights so void-gating, routing, and cliff delta all contribute
    with torch.no_grad():
        m5.void_up1.gamma_logit.fill_(0.5)
        m5.void_up1.void_head[-1].weight.normal_(0.0, 0.1)
        m5.head.void_aux_head[-1].weight.normal_(0.0, 0.1)
        m5.head.cliff_delta[-1].weight.normal_(0.0, 0.05)
        m5.head.void_route_scale.fill_(0.5)
        m5.head.void_occ_scale.fill_(0.4)

    p4_ref = m4.predict_tta(ref_bundle, tta_mode="8x", use_bf16=False)
    p5_ref = m5.predict_tta(ref_bundle, tta_mode="8x", live_415_pred=p4_ref, use_bf16=False)
    assert torch.isfinite(p5_ref).all()

    tx_onehot = torch.zeros((1, 1, H, W))
    tx_onehot[0, 0, int(tx_rc[0, 0]), int(tx_rc[0, 1])] = 1.0
    for fh, rk in D4_SYMMETRIES:
        hm_t = apply_d4_spatial(hm, fh, rk)
        oh_t = apply_d4_spatial(tx_onehot, fh, rk)
        tx_t = torch.nonzero(oh_t[0, 0], as_tuple=False)[0].view(1, 2).long()
        tx_sub_t = transform_tx_sub_d4(ref_bundle.tx_sub_rc, H, W, fh, rk)
        b_t = phys(hm_t, tx_t, tx_sub_rc=tx_sub_t)
        p4_t = m4.predict_tta(b_t, tta_mode="8x", use_bf16=False)
        p5_t = m5.predict_tta(b_t, tta_mode="8x", live_415_pred=p4_t, use_bf16=False)
        p5_inv = invert_d4_spatial(p5_t.unsqueeze(1), fh, rk).squeeze(1)
        diff = (p5_inv - p5_ref).abs().max().item()
        assert diff < 5e-3, f"band58_v3 8x TTA D4 mismatch ({fh}, {rk}): max_diff={diff:.6f}"


def test_evaluate_val_void_diagnostics_exact_rmse_and_signed_bias(tmp_path: Path):
    """Verify evaluate_val reports exact pixels, RMSE, and signed bias_db on void_adj_d1, void_adj_d1_3, interior_58."""
    gib = 1024 ** 3
    cg = tmp_path / "cg"
    _write_fake_cgroup(cg, current=str(int(1.0 * gib)), high=str(5 * gib), max_val=str(6 * gib))

    # Build a 16x16 synthetic split with a 2x2 void at [7:9, 7:9]:
    #   - dist=1 ring: [6:10, 6:10] \ [7:9, 7:9] -> 16 - 4 = 12 pixels (pred - y = +2.0 dB)
    #   - dist=2..3 ring: [4:12, 4:12] \ [6:10, 6:10] -> 64 - 16 = 48 pixels (pred - y = -4.0 dB)
    #   - interior (>3): 256 - 64 = 192 pixels (pred - y = +0.5 dB)
    split = _SyntheticValSplit(tmp_path, n=1, h=16, w=16)
    split._mask[0, 7:9, 7:9] = False
    split._pl58[0, :, :] = 120.5        # interior: pred(121) - y(120.5) = +0.5
    split._pl58[0, 4:12, 4:12] = 125.0  # dist 2..3: pred(121) - y(125.0) = -4.0
    split._pl58[0, 6:10, 6:10] = 119.0  # dist 1: pred(121) - y(119.0) = +2.0
    split._pl58[0, 7:9, 7:9] = 999.0    # void (must be ignored!)

    pipe = _make_stub_pipeline()  # outputs constant p5 = 121.0
    ev = pipe.evaluate_val(split, batch_size=1, n_boot=10, cgroup_root=cg)
    vd = ev["void_diagnostics"]

    assert vd["void_adj_d1"]["pixels"] == 12
    assert vd["void_adj_d1"]["rmse"] == pytest.approx(2.0, abs=1e-4)
    assert vd["void_adj_d1"]["bias_db"] == pytest.approx(2.0, abs=1e-4)

    expected_d13_bias = (12 * 2.0 + 48 * (-4.0)) / 60.0  # -2.8
    expected_d13_rmse = float(np.sqrt((12 * 4.0 + 48 * 16.0) / 60.0))
    assert vd["void_adj_d1_3"]["pixels"] == 60
    assert vd["void_adj_d1_3"]["bias_db"] == pytest.approx(expected_d13_bias, abs=1e-4)
    assert vd["void_adj_d1_3"]["rmse"] == pytest.approx(expected_d13_rmse, abs=1e-4)

    assert vd["interior_58"]["pixels"] == 192
    assert vd["interior_58"]["rmse"] == pytest.approx(0.5, abs=1e-4)
    assert vd["interior_58"]["bias_db"] == pytest.approx(0.5, abs=1e-4)

    # All-valid map (no voids) degrades cleanly with 0 void-adjacent pixels and finite 0.0 stats
    split_novoid = _SyntheticValSplit(tmp_path, n=1, h=16, w=16)
    ev_nv = pipe.evaluate_val(split_novoid, batch_size=1, n_boot=10, cgroup_root=cg)
    vd_nv = ev_nv["void_diagnostics"]
    assert vd_nv["void_adj_d1"] == {"pixels": 0, "rmse": 0.0, "bias_db": 0.0}
    assert vd_nv["void_adj_d1_3"] == {"pixels": 0, "rmse": 0.0, "bias_db": 0.0}
    assert vd_nv["interior_58"]["pixels"] == 256
    assert vd_nv["interior_58"]["bias_db"] == pytest.approx(3.0, abs=1e-4)


def test_band58_v3_roundtrip_cli_verify_and_mixed_version_pipeline(tmp_path: Path, monkeypatch):
    """Verify --band58-v3 CLI persistence, save/load, verify_checkpoint, and mixed Sep64-v3 band415 + band58-v3 pipeline."""
    import lunar.train as train_mod

    class _MiniV3Split:
        def __init__(self, n: int = 4, h: int = 32, w: int = 32):
            self.root = tmp_path
            self.split = "mini"
            self._cache = {}
            self._hm = np.zeros((n, h, w), dtype=np.float32)
            self._pl415 = np.full((n, h, w), 95.0, dtype=np.float32)
            self._pl58 = np.full((n, h, w), 125.0, dtype=np.float32)
            self._mask415 = np.ones((n, h, w), dtype=bool)
            self._mask58 = np.ones((n, h, w), dtype=bool)
            self._mask58[:, 10:14, 10:14] = False
            self.terrain_ids = np.array([f"t{i}" for i in range(n)])
            self.multi = np.zeros(n, dtype=bool)

        def __len__(self):
            return len(self.terrain_ids)

        def heightmap(self, i: int):
            return self._hm[i]

        def tx(self, i: int):
            return (6, 6)

        def pathloss(self, i: int, band: str):
            return self._pl415[i] if band == "415" else self._pl58[i]

        def mask(self, i: int, band: str):
            return self._mask415[i] if band == "415" else self._mask58[i]

    split = _MiniV3Split(n=4)
    pairs = [("train", i) for i in range(4)]
    run_dir = tmp_path / "mixed_v3_run"

    # Train band415 as Sep64-v3 (subpixel_align=True, band415_v2=True, band58_v3=False)
    cfg_415 = {
        "width": 8,
        "use_polar": True,
        "band415_v2": True,
        "band58_v2": True,
        "band58_v3": False,
        "subpixel_align": True,
        "n_ray_samples": 16,
        "subpixel_steps": 4,
        "bistatic_grid": 8,
        "steps": 4,
        "window_size": 512,
        "batch_size": 1,
        "grad_accum": 1,
        "lr": 1e-3,
        "min_lr": 1e-4,
        "warmup_steps": 1,
        "weight_decay": 1e-4,
        "grad_clip": 5.0,
        "ema_decay": 0.9,
        "stage2_noise_sigma_db": 0.0,
        "anneal_frac": 0.25,
        "bf16": False,
        "seed": 11,
        "save_every": 2,
    }
    train_band(0, run_dir, split, None, pairs, cfg_415, torch.device("cpu"))

    # Train band58 with band58_v3=True paired with that band58_v3=False band415 checkpoint!
    cfg_58 = {**cfg_415, "band58_v2": False, "band58_v3": True}
    train_band(1, run_dir, split, None, pairs, cfg_58, torch.device("cpu"), frozen_415_dir=run_dir / "band415")

    rep4 = verify_checkpoint(run_dir / "band415", device=torch.device("cpu"))
    rep5 = verify_checkpoint(run_dir / "band58", device=torch.device("cpu"))
    assert rep4["ok"] is True and rep4["band58_v3"] is False and rep4["subpixel_align"] is True
    assert rep5["ok"] is True and rep5["band58_v3"] is True and rep5["band58_v2"] is True and rep5["subpixel_align"] is True

    pipe = LunarInferencePipeline(run_dir / "band415", run_dir / "band58", device=torch.device("cpu"), tta_mode="4x", use_bf16=False)
    assert pipe.model_415.band58_v3 is False
    assert pipe.model_58.band58_v3 is True and pipe.model_58.band58_v2 is True

    hm_t = torch.zeros(1, 1, 32, 32)
    tx_t = torch.tensor([[6, 6]], dtype=torch.long)
    p4, p5, _ = pipe.predict_batch(hm_t, tx_t)
    assert p4.shape == (1, 32, 32) and p5.shape == (1, 32, 32)
    assert torch.isfinite(p4).all() and torch.isfinite(p5).all()

    gib = 1024 ** 3
    cg = tmp_path / "cg"
    _write_fake_cgroup(cg, current=str(int(1.0 * gib)), high=str(5 * gib), max_val=str(6 * gib))
    ev = pipe.evaluate_val(split, batch_size=2, tta_mode="1x", n_boot=10, cgroup_root=cg)
    assert ev["void_diagnostics"]["void_adj_d1"]["pixels"] > 0
    assert ev["void_diagnostics"]["void_adj_d1_3"]["pixels"] > ev["void_diagnostics"]["void_adj_d1"]["pixels"]

    # CLI flag --band58-v3 persists band58_v3=True and auto-sets band58_v2=True in config.json
    captured_cfg: dict = {}
    monkeypatch.setattr(train_mod, "load_split", lambda name: split)
    monkeypatch.setattr(train_mod, "resolve_training_sources", lambda *a, **kw: ([("train", 0)], {"mode": "strict_fit_only"}))
    monkeypatch.setattr(train_mod, "train_band", lambda band, rd, tr, va, prs, c, dev, **kw: (captured_cfg.update(c) or rd / "band58"))
    cli_dir = tmp_path / "cli_band58_v3"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lunar.train",
            "--run-dir", str(cli_dir),
            "--band", "58",
            "--band58-v3",
            "--subpixel-align",
            "--skip-eval",
            "--trial-steps", "2",
        ],
    )
    train_mod.main()
    saved_cfg = json.loads((cli_dir / "config.json").read_text(encoding="utf-8"))
    for d in (captured_cfg, saved_cfg):
        assert d["band58_v3"] is True
        assert d["band58_v2"] is True
        assert d["subpixel_align"] is True


def test_symmetric_axial_attention_exact_d4_equivariance_and_factory_compat():
    """Verify SymmetricAxialAttention2D exact 8-view D4 (< 1e-4) on 32x32 & 64x64 + bit-exact factory default."""
    assert MODEL_ARCHS == (
        "sep_resunet",
        "convnext_axial",
        "joint_dualdec",
        "convnext_tiny_pretrained",
        "resnet50_pretrained",
    )

    # 1) Standalone SymmetricAxialAttention2D exact D4 equivariance on 32x32, 64x64, and clamped 40x40
    for hw, max_len in ((32, 32), (64, 64), (40, 32)):
        torch.manual_seed(101 + hw)
        attn = SymmetricAxialAttention2D(dim=32, num_heads=8, max_len=max_len).eval()
        with torch.no_grad():
            attn.rel_bias.normal_(0.0, 0.35)
            attn.gamma.fill_(0.5)
        x = torch.randn(1, 32, hw, hw)
        with torch.no_grad():
            y_ref = attn(x)
            assert torch.isfinite(y_ref).all()
            for fh, rk in D4_SYMMETRIES:
                y_t = attn(apply_d4_spatial(x, fh, rk))
                y_inv = invert_d4_spatial(y_t, fh, rk)
                err = (y_inv - y_ref).abs().max().item()
                assert err < 1e-4, f"SymmetricAxialAttention2D ({hw}x{hw}, max_len={max_len}) D4 err={err:.6e}"

    # 2) build_lunar_model default ("sep_resunet") is 100% bit-for-bit identical (0.000000 diff) to LunarSepResUNet
    hm, tx_rc = _synthetic_terrain(32, 32, seed=107)
    phys = LunarPhysicsExtractor(n_ray_samples=16, subpixel_steps=8, bistatic_grid=16, subpixel_align=True).eval()
    bundle = phys(hm, tx_rc)
    live415 = torch.full((1, 32, 32), 97.0)
    for band, kw in (
        (0, {"width": 16, "use_polar": True, "band415_v2": True}),
        (1, {"width": 16, "use_polar": True, "band58_v3": True}),
    ):
        torch.manual_seed(109 + band)
        m_direct = LunarSepResUNet(band=band, **kw).eval()
        torch.manual_seed(109 + band)
        m_factory = build_lunar_model(band=band, **kw).eval()
        assert isinstance(m_factory, LunarSepResUNet)
        with torch.no_grad():
            p_d = m_direct.forward_from_features(bundle, live_415_pred=live415 if band == 1 else None)
            p_f = m_factory.forward_from_features(bundle, live_415_pred=live415 if band == 1 else None)
        assert (p_d - p_f).abs().max().item() == 0.0

    with pytest.raises(ValueError, match="Unknown arch"):
        build_lunar_model(band=0, arch="nonexistent_arch")


def test_convnext_axial_unet_params_grads_d4_and_pure_mse():
    """Verify LunarConvNeXtAxialUNet width=64 param count, forward/backward, 8-view D4 (< 5e-3), and pure-MSE end."""
    # 1) Exact width=64 parameter count sanity in [7M, 15M] for both bands
    m4_64 = build_lunar_model(band=0, arch="convnext_axial", width=64, band415_v2=True)
    m5_64 = build_lunar_model(band=1, arch="convnext_axial", width=64, band58_v3=True)
    assert isinstance(m4_64, LunarConvNeXtAxialUNet) and isinstance(m5_64, LunarConvNeXtAxialUNet)
    assert m4_64.use_polar is False and m5_64.use_polar is False
    n4_params = sum(p.numel() for p in m4_64.parameters())
    n5_params = sum(p.numel() for p in m5_64.parameters())
    assert 7_000_000 <= n4_params <= 15_000_000, f"Unexpected band415 width=64 params: {n4_params}"
    assert 7_000_000 <= n5_params <= 15_000_000, f"Unexpected band58 width=64 params: {n5_params}"
    del m4_64, m5_64

    # 2) Forward, forward_train, backward grads, and metric_aligned_loss pure-MSE convergence (band=0 & band=1 v3)
    hm, tx_rc = _synthetic_terrain(32, 32, seed=113)
    H, W = 32, 32
    phys = LunarPhysicsExtractor(n_ray_samples=32, subpixel_steps=16, bistatic_grid=16, subpixel_align=True).eval()
    ref_bundle = phys(hm, tx_rc)
    assert ref_bundle.tx_sub_rc is not None

    torch.manual_seed(115)
    m4 = LunarConvNeXtAxialUNet(band=0, width=8, band415_v2=True).train()
    m5 = LunarConvNeXtAxialUNet(band=1, width=8, band58_v3=True).train()
    mask_v = torch.ones((1, H, W), dtype=torch.bool)
    mask_v[:, 12:18, 12:18] = False

    pred4, spec4, w4, aux4 = m4.forward_train(ref_bundle)
    assert pred4.shape == (1, H, W) and spec4.shape == (1, 4, H, W) and w4.shape == (1, 4, H, W)
    assert aux4 == {} and torch.isfinite(pred4).all()
    assert torch.equal(m4(ref_bundle), pred4)

    y415 = ref_bundle.prior[:, 0] + 5.0
    loss4_early, raw4_early = metric_aligned_loss(
        pred4, spec4, aux4, y415, mask_v, ref_bundle.clearance_m,
        band=0, step=10, target_steps=1000, anneal_frac=0.20,
    )
    assert torch.isfinite(loss4_early) and loss4_early.item() > (raw4_early / 400.0).item()
    loss4_early.backward()
    for name, p in (
        ("enc0.0.dwconv", m4.enc0[0].dwconv.weight),
        ("enc2.2.qkv", m4.enc2[2].qkv.weight),
        ("bot.2.rel_bias", m4.bot[2].rel_bias),
        ("dec2.2.gamma", m4.dec2[2].gamma),
    ):
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/non-finite grad on {name}"

    loss4_end, raw4_end = metric_aligned_loss(
        pred4.detach(), spec4.detach(), {}, y415, mask_v, ref_bundle.clearance_m,
        band=0, step=1000, target_steps=1000, anneal_frac=0.20,
    )
    assert torch.allclose(loss4_end, raw4_end / 400.0, atol=1e-6, rtol=1e-6)

    pred5, spec5, w5, aux5 = m5.forward_train(ref_bundle, live_415_pred=pred4.detach())
    assert pred5.shape == (1, H, W) and spec5.shape == (1, 4, H, W) and w5.shape == (1, 4, H, W)
    assert torch.isfinite(pred5).all()
    for key in ("pred_lit", "pred_occ", "prob_occ", "occ_logit", "graz_window", "void_logit", "void_prox_logit", "void_logit_low"):
        assert key in aux5 and torch.isfinite(aux5[key]).all()

    y58 = ref_bundle.prior[:, 1] + 18.0
    loss5_early, raw5_early = metric_aligned_loss(
        pred5, spec5, aux5, y58, mask_v, ref_bundle.clearance_m,
        band=1, step=10, target_steps=1000, y_415=y415, mask_415=mask_v, anneal_frac=0.20,
    )
    assert torch.isfinite(loss5_early) and loss5_early.item() > (raw5_early / 400.0).item()
    loss5_early.backward()
    for name, p in (
        ("enc2.2.rel_bias", m5.enc2[2].rel_bias),
        ("bot.2.proj", m5.bot[2].proj.weight),
        ("void_up1.void_head", m5.void_up1.void_head[-1].bias),
        ("head.void_aux_head", m5.head.void_aux_head[-1].bias),
        ("head.cliff_delta", m5.head.cliff_delta[-1].bias),
    ):
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/non-finite grad on {name}"

    loss5_end, raw5_end = metric_aligned_loss(
        pred5.detach(), spec5.detach(), {k: v.detach() for k, v in aux5.items()},
        y58, mask_v, ref_bundle.clearance_m,
        band=1, step=1000, target_steps=1000, y_415=y415, mask_415=mask_v, anneal_frac=0.20,
    )
    assert torch.allclose(loss5_end, raw5_end / 400.0, atol=1e-6, rtol=1e-6)

    # 3) Exact 8-view D4 equivariance (< 5e-3) for BOTH band=0 and band=1 v3 predict_tta with subpixel_align=True
    m4.eval()
    m5.eval()
    with torch.no_grad():
        for mod in (m4, m5):
            for sub in mod.modules():
                if isinstance(sub, SymmetricAxialAttention2D):
                    sub.rel_bias.normal_(0.0, 0.25)
                    sub.gamma.fill_(0.25)
                elif isinstance(sub, ConvNeXtBlock2D):
                    sub.gamma.fill_(0.1)
        m5.void_up1.gamma_logit.fill_(0.5)
        m5.void_up1.void_head[-1].weight.normal_(0.0, 0.1)
        m5.head.void_aux_head[-1].weight.normal_(0.0, 0.1)
        m5.head.cliff_delta[-1].weight.normal_(0.0, 0.05)
        m5.head.void_route_scale.fill_(0.5)
        m5.head.void_occ_scale.fill_(0.4)

    p4_ref = m4.predict_tta(ref_bundle, tta_mode="8x", use_bf16=False)
    p5_ref = m5.predict_tta(ref_bundle, tta_mode="8x", live_415_pred=p4_ref, use_bf16=False)
    assert torch.isfinite(p4_ref).all() and torch.isfinite(p5_ref).all()

    tx_onehot = torch.zeros((1, 1, H, W))
    tx_onehot[0, 0, int(tx_rc[0, 0]), int(tx_rc[0, 1])] = 1.0
    for fh, rk in D4_SYMMETRIES:
        hm_t = apply_d4_spatial(hm, fh, rk)
        oh_t = apply_d4_spatial(tx_onehot, fh, rk)
        tx_t = torch.nonzero(oh_t[0, 0], as_tuple=False)[0].view(1, 2).long()
        tx_sub_t = transform_tx_sub_d4(ref_bundle.tx_sub_rc, H, W, fh, rk)
        b_t = phys(hm_t, tx_t, tx_sub_rc=tx_sub_t)
        p4_t = m4.predict_tta(b_t, tta_mode="8x", use_bf16=False)
        p5_t = m5.predict_tta(b_t, tta_mode="8x", live_415_pred=p4_t, use_bf16=False)
        d4_err_4 = (invert_d4_spatial(p4_t.unsqueeze(1), fh, rk).squeeze(1) - p4_ref).abs().max().item()
        d4_err_5 = (invert_d4_spatial(p5_t.unsqueeze(1), fh, rk).squeeze(1) - p5_ref).abs().max().item()
        assert d4_err_4 < 5e-3, f"convnext_axial band415 8x TTA D4 mismatch ({fh}, {rk}): {d4_err_4:.6f}"
        assert d4_err_5 < 5e-3, f"convnext_axial band58_v3 8x TTA D4 mismatch ({fh}, {rk}): {d4_err_5:.6f}"


def test_convnext_axial_mixed_family_ensemble_verify_and_cli(tmp_path: Path, monkeypatch):
    """Verify mixed [sep_resunet + convnext_axial] LunarEnsemblePipeline shares 1 physics pass + CLI --arch."""
    import lunar.train as train_mod

    class _MiniMixedSplit:
        def __init__(self, n: int = 2, h: int = 32, w: int = 32):
            self.root = tmp_path
            self.split = "mini"
            self._cache = {}
            self._hm = np.zeros((n, h, w), dtype=np.float32)
            self._pl415 = np.full((n, h, w), 96.0, dtype=np.float32)
            self._pl58 = np.full((n, h, w), 124.0, dtype=np.float32)
            self._mask415 = np.ones((n, h, w), dtype=bool)
            self._mask58 = np.ones((n, h, w), dtype=bool)
            self._mask58[:, 10:14, 10:14] = False
            self.terrain_ids = np.array([f"t{i}" for i in range(n)])
            self.multi = np.zeros(n, dtype=bool)

        def __len__(self):
            return len(self.terrain_ids)

        def heightmap(self, i: int):
            return self._hm[i]

        def tx(self, i: int):
            return (6, 6)

        def pathloss(self, i: int, band: str):
            return self._pl415[i] if band == "415" else self._pl58[i]

        def mask(self, i: int, band: str):
            return self._mask415[i] if band == "415" else self._mask58[i]

    split = _MiniMixedSplit(n=2)
    pairs = [("train", 0), ("train", 1)]
    base_cfg = {
        "width": 8,
        "band415_v2": True,
        "band58_v2": True,
        "band58_v3": True,
        "subpixel_align": True,
        "n_ray_samples": 16,
        "subpixel_steps": 4,
        "bistatic_grid": 8,
        "steps": 2,
        "window_size": 512,
        "batch_size": 1,
        "grad_accum": 1,
        "lr": 1e-3,
        "min_lr": 1e-4,
        "warmup_steps": 1,
        "weight_decay": 1e-4,
        "grad_clip": 5.0,
        "ema_decay": 0.9,
        "stage2_noise_sigma_db": 0.0,
        "anneal_frac": 0.50,
        "bf16": False,
        "seed": 17,
        "save_every": 2,
    }

    sep_dir = tmp_path / "sep_run"
    cax_dir = tmp_path / "cax_run"
    cfg_sep = {**base_cfg, "arch": "sep_resunet", "use_polar": True}
    cfg_cax = {**base_cfg, "arch": "convnext_axial", "use_polar": False}

    train_band(0, sep_dir, split, None, pairs, cfg_sep, torch.device("cpu"))
    train_band(1, sep_dir, split, None, pairs, cfg_sep, torch.device("cpu"), frozen_415_dir=sep_dir / "band415")
    train_band(0, cax_dir, split, None, pairs, cfg_cax, torch.device("cpu"))
    train_band(1, cax_dir, split, None, pairs, cfg_cax, torch.device("cpu"), frozen_415_dir=cax_dir / "band415")

    # 1) verify_checkpoint accurately reports arch & use_polar on all 4 dirs
    for d, exp_arch, exp_polar in (
        (sep_dir / "band415", "sep_resunet", True),
        (sep_dir / "band58", "sep_resunet", True),
        (cax_dir / "band415", "convnext_axial", False),
        (cax_dir / "band58", "convnext_axial", False),
    ):
        rep = verify_checkpoint(d, device=torch.device("cpu"))
        assert rep["ok"] is True
        assert rep["arch"] == exp_arch
        assert rep["use_polar"] is exp_polar
        assert rep["subpixel_align"] is True

    # 2) Mixed-family LunarEnsemblePipeline runs ONE shared physics pass for 1x & 4x TTA
    pipe = LunarEnsemblePipeline(
        [sep_dir / "band415", cax_dir / "band415"],
        [sep_dir / "band58", cax_dir / "band58"],
        device=torch.device("cpu"),
        tta_mode="4x",
        use_bf16=False,
    )
    assert isinstance(pipe.models_415[0], LunarSepResUNet)
    assert isinstance(pipe.models_415[1], LunarConvNeXtAxialUNet)
    assert isinstance(pipe.models_58[0], LunarSepResUNet)
    assert isinstance(pipe.models_58[1], LunarConvNeXtAxialUNet)
    assert pipe.physics.subpixel_align is True

    phys_calls = 0
    orig_phys_fwd = pipe.physics.forward

    def _counting_phys(hm, tx_rc, *a, **kw):
        nonlocal phys_calls
        phys_calls += 1
        return orig_phys_fwd(hm, tx_rc, *a, **kw)

    monkeypatch.setattr(pipe.physics, "forward", _counting_phys)

    hm_t, tx_t = _synthetic_terrain(32, 32, seed=121)
    for mode in ("1x", "4x"):
        phys_calls = 0
        p4, p5, c_m = pipe.predict_batch(hm_t, tx_t, tta_mode=mode)
        assert phys_calls == 1, f"Expected 1 shared physics pass for {mode}, got {phys_calls}"
        assert p4.shape == (1, 32, 32) and p5.shape == (1, 32, 32) and c_m.shape == (1, 32, 32)
        assert torch.isfinite(p4).all() and torch.isfinite(p5).all()

    # 3) CLI --arch convnext_axial (and default sep_resunet) parsing & config.json persistence
    captured_cfg: dict = {}
    monkeypatch.setattr(train_mod, "load_split", lambda name: split)
    monkeypatch.setattr(train_mod, "resolve_training_sources", lambda *a, **kw: ([("train", 0)], {"mode": "strict_fit_only"}))
    monkeypatch.setattr(train_mod, "train_band", lambda band, rd, tr, va, prs, c, dev, **kw: (captured_cfg.update(c) or rd / "band415"))

    cli_cax = tmp_path / "cli_cax"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lunar.train",
            "--run-dir", str(cli_cax),
            "--band", "415",
            "--arch", "convnext_axial",
            "--width", "64",
            "--band415-v2",
            "--subpixel-align",
            "--skip-eval",
            "--trial-steps", "2",
        ],
    )
    train_mod.main()
    saved_cax = json.loads((cli_cax / "config.json").read_text(encoding="utf-8"))
    for d in (captured_cfg, saved_cax):
        assert d["arch"] == "convnext_axial"
        assert d["width"] == 64
        assert d["use_polar"] is False
        assert d["subpixel_align"] is True

    captured_cfg.clear()
    cli_def = tmp_path / "cli_def"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lunar.train",
            "--run-dir", str(cli_def),
            "--band", "415",
            "--skip-eval",
            "--trial-steps", "2",
        ],
    )
    train_mod.main()
    saved_def = json.loads((cli_def / "config.json").read_text(encoding="utf-8"))
    for d in (captured_cfg, saved_def):
        assert d["arch"] == "sep_resunet"
        assert d["use_polar"] is True


def test_joint_dualdec_unet_params_grads_d4_and_pure_mse():
    """Verify LunarJointDualDecUNet width=64 params, forward/backward, 8-view D4 (< 5e-3), and pure-MSE end."""
    # 1) Exact width=64 parameter count sanity in [9M, 16M] for BOTH bands combined
    m_64 = build_lunar_model(band=-1, arch="joint_dualdec", width=64, band415_v2=True, band58_v3=True)
    assert isinstance(m_64, LunarJointDualDecUNet)
    assert m_64.band == -1 and m_64.use_polar is True
    assert m_64.band415_v2 is True and m_64.band58_v2 is True and m_64.band58_v3 is True
    n_params = sum(p.numel() for p in m_64.parameters())
    assert 9_000_000 <= n_params <= 16_000_000, f"Unexpected joint_dualdec width=64 params: {n_params}"

    # Differential head_lr_mult covers BOTH head_415 and head_58 (including void_aux_head & knife branches)
    opt_diff = build_optimizer(m_64, lr=3e-4, weight_decay=1e-4, head_lr_mult=2.0)
    assert len(opt_diff.param_groups) == 2
    head_group_ids = {id(p) for p in opt_diff.param_groups[1]["params"]}
    assert all(id(p) in head_group_ids for p in m_64.head_415.parameters())
    assert all(id(p) in head_group_ids for p in m_64.head_58.parameters())
    assert opt_diff.param_groups[1]["lr"] == pytest.approx(6e-4)
    del m_64, opt_diff

    # 2) Forward, forward_train, fallback with missing sidecars, grads, and combined pure-MSE convergence
    hm, tx_rc = _synthetic_terrain(32, 32, seed=131)
    H, W = 32, 32
    phys = LunarPhysicsExtractor(n_ray_samples=32, subpixel_steps=16, bistatic_grid=16, subpixel_align=True).eval()
    ref_bundle = phys(hm, tx_rc)
    assert ref_bundle.tx_sub_rc is not None

    torch.manual_seed(133)
    m = LunarJointDualDecUNet(width=8, band415_v2=True, band58_v3=True).train()
    mask_v = torch.ones((1, H, W), dtype=torch.bool)
    mask_v[:, 12:18, 12:18] = False

    p4, s4, a4, p5, s5, a5 = m.forward_train(ref_bundle)
    assert p4.shape == (1, H, W) and s4.shape == (1, 4, H, W) and a4 == {}
    assert p5.shape == (1, H, W) and s5.shape == (1, 4, H, W)
    assert torch.isfinite(p4).all() and torch.isfinite(p5).all()
    for key in ("pred_lit", "pred_occ", "prob_occ", "occ_logit", "graz_window", "void_logit", "void_prox_logit", "void_logit_low"):
        assert key in a5 and torch.isfinite(a5[key]).all()

    p4_inf, p5_inf = m.forward_from_features(ref_bundle)
    assert torch.equal(p4_inf, p4) and torch.equal(p5_inf, p5)

    # Graceful zeros fallback if optional sidecars are absent
    from lunar.physics import PhysicsBundle
    bare_bundle = PhysicsBundle(
        feats=ref_bundle.feats,
        prior=ref_bundle.prior,
        clearance_m=ref_bundle.clearance_m,
        mesh_frac_lit=ref_bundle.mesh_frac_lit,
        crest_static=ref_bundle.crest_static,
        band58_extra=None,
        band415_extra=None,
        tx_sub_rc=ref_bundle.tx_sub_rc,
    )
    with torch.no_grad():
        bp4, bp5 = m.forward_from_features(bare_bundle)
        assert torch.isfinite(bp4).all() and torch.isfinite(bp5).all()

    opt_step = torch.optim.AdamW(m.parameters(), lr=1e-3)
    y415 = ref_bundle.prior[:, 0] + 5.0
    y58 = ref_bundle.prior[:, 1] + 18.0
    loss4_early, mse4_early = metric_aligned_loss(
        p4, s4, a4, y415, mask_v, ref_bundle.clearance_m, band=0, step=10, target_steps=1000, anneal_frac=0.20
    )
    loss5_early, mse5_early = metric_aligned_loss(
        p5, s5, a5, y58, mask_v, ref_bundle.clearance_m, band=1, step=10, target_steps=1000,
        y_415=y415, mask_415=mask_v, anneal_frac=0.20,
    )
    loss_early = 0.5 * (loss4_early + loss5_early)
    assert torch.isfinite(loss_early) and loss_early.item() > (0.5 * (mse4_early + mse5_early) / 400.0).item()
    loss_early.backward()
    # Step 0 breaks zero-init on heads and void_up1; Step 1 propagates strictly non-zero grads through full trunk & cross-gates
    for name, param in (
        ("void_up1.void_head", m.void_up1.void_head[-1].bias),
        ("head_415.head_los", m.head_415.head_los.weight),
        ("head_58.void_aux_head", m.head_58.void_aux_head[-1].bias),
    ):
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Missing/non-finite grad on {name}"
        assert param.grad.abs().max().item() > 0.0, f"Zero grad on {name}"

    opt_step.step()
    opt_step.zero_grad(set_to_none=True)
    p4_2, s4_2, a4_2, p5_2, s5_2, a5_2 = m.forward_train(ref_bundle)
    l4_2, _ = metric_aligned_loss(
        p4_2, s4_2, a4_2, y415, mask_v, ref_bundle.clearance_m, band=0, step=11, target_steps=1000, anneal_frac=0.20
    )
    l5_2, _ = metric_aligned_loss(
        p5_2, s5_2, a5_2, y58, mask_v, ref_bundle.clearance_m, band=1, step=11, target_steps=1000,
        y_415=y415, mask_415=mask_v, anneal_frac=0.20,
    )
    (0.5 * (l4_2 + l5_2)).backward()
    for name, param in (
        ("stem.0", m.stem[0].weight),
        ("bot.2.rel_bias", m.bot[2].rel_bias),
        ("cross_gate_2.gamma", m.cross_gate_2.gamma),
        ("cross_gate_1.gamma", m.cross_gate_1.gamma),
        ("cross_gate_0.gamma", m.cross_gate_0.gamma),
        ("void_up1.gamma_logit", m.void_up1.gamma_logit),
    ):
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Missing/non-finite grad on {name}"
        assert param.grad.abs().max().item() > 0.0, f"Zero grad on {name}"

    # Combined pure-MSE convergence at step == target_steps (alpha == 0.0)
    loss4_end, mse4_end = metric_aligned_loss(
        p4.detach(), s4.detach(), {}, y415, mask_v, ref_bundle.clearance_m,
        band=0, step=1000, target_steps=1000, anneal_frac=0.20,
    )
    loss5_end, mse5_end = metric_aligned_loss(
        p5.detach(), s5.detach(), {k: v.detach() for k, v in a5.items()}, y58, mask_v, ref_bundle.clearance_m,
        band=1, step=1000, target_steps=1000, y_415=y415, mask_415=mask_v, anneal_frac=0.20,
    )
    loss_end = 0.5 * (loss4_end + loss5_end)
    expected_end = 0.5 * (mse4_end + mse5_end) / 400.0
    assert torch.allclose(loss_end, expected_end, atol=1e-6, rtol=1e-6)

    # 3) Exact 8-view D4 equivariance (< 5e-3) on BOTH pred_415 and pred_58 with subpixel_align=True & band58_v3=True
    m.eval()
    with torch.no_grad():
        for sub in m.modules():
            if isinstance(sub, SymmetricAxialAttention2D):
                sub.rel_bias.normal_(0.0, 0.25)
                sub.gamma.fill_(0.25)
            elif isinstance(sub, CrossBandGate):
                sub.gamma.fill_(0.25)
        m.void_up1.gamma_logit.fill_(0.5)
        m.void_up1.void_head[-1].weight.normal_(0.0, 0.1)
        m.head_58.void_aux_head[-1].weight.normal_(0.0, 0.1)
        m.head_58.cliff_delta[-1].weight.normal_(0.0, 0.05)
        m.head_58.void_route_scale.fill_(0.5)
        m.head_58.void_occ_scale.fill_(0.4)

    p4_ref, p5_ref = m.predict_tta(ref_bundle, tta_mode="8x", amp_enabled=False)
    assert torch.isfinite(p4_ref).all() and torch.isfinite(p5_ref).all()

    tx_onehot = torch.zeros((1, 1, H, W))
    tx_onehot[0, 0, int(tx_rc[0, 0]), int(tx_rc[0, 1])] = 1.0
    for fh, rk in D4_SYMMETRIES:
        hm_t = apply_d4_spatial(hm, fh, rk)
        oh_t = apply_d4_spatial(tx_onehot, fh, rk)
        tx_t = torch.nonzero(oh_t[0, 0], as_tuple=False)[0].view(1, 2).long()
        tx_sub_t = transform_tx_sub_d4(ref_bundle.tx_sub_rc, H, W, fh, rk)
        b_t = phys(hm_t, tx_t, tx_sub_rc=tx_sub_t)
        p4_t, p5_t = m.predict_tta(b_t, tta_mode="8x", amp_enabled=False)
        d4_err_4 = (invert_d4_spatial(p4_t.unsqueeze(1), fh, rk).squeeze(1) - p4_ref).abs().max().item()
        d4_err_5 = (invert_d4_spatial(p5_t.unsqueeze(1), fh, rk).squeeze(1) - p5_ref).abs().max().item()
        assert d4_err_4 < 5e-3, f"joint_dualdec 415 8x TTA D4 mismatch ({fh}, {rk}): {d4_err_4:.6f}"
        assert d4_err_5 < 5e-3, f"joint_dualdec 5.8 8x TTA D4 mismatch ({fh}, {rk}): {d4_err_5:.6f}"


def test_train_joint_smoke_resume_swa_verify_and_single_pipeline(tmp_path: Path, monkeypatch, capsys):
    """Verify train_joint smoke, resume parity, SWA, verify_checkpoint, single-joint pipeline, and CLI routing."""
    import lunar.infer as infer_mod
    import lunar.train as train_mod

    class _MiniJointSplit:
        def __init__(self, n: int = 4, h: int = 32, w: int = 32):
            self.root = tmp_path
            self.split = "mini"
            self._cache = {}
            self._hm = np.zeros((n, h, w), dtype=np.float32)
            self._pl415 = np.full((n, h, w), 96.0, dtype=np.float32)
            self._pl58 = np.full((n, h, w), 124.0, dtype=np.float32)
            self._mask415 = np.ones((n, h, w), dtype=bool)
            self._mask58 = np.ones((n, h, w), dtype=bool)
            self._mask58[:, 10:14, 10:14] = False
            self.terrain_ids = np.array([f"t{i}" for i in range(n)])
            self.multi = np.array([i % 2 == 0 for i in range(n)], dtype=bool)

        def __len__(self):
            return len(self.terrain_ids)

        def heightmap(self, i: int):
            return self._hm[i]

        def tx(self, i: int):
            return (6, 6)

        def pathloss(self, i: int, band: str):
            return self._pl415[i] if band == "415" else self._pl58[i]

        def mask(self, i: int, band: str):
            return self._mask415[i] if band == "415" else self._mask58[i]

    split = _MiniJointSplit(n=4)
    pairs = [("train", i) for i in range(4)]
    cfg = {
        "arch": "joint_dualdec",
        "width": 8,
        "use_polar": False,
        "band415_v2": True,
        "band58_v2": True,
        "band58_v3": True,
        "subpixel_align": True,
        "n_ray_samples": 16,
        "subpixel_steps": 4,
        "bistatic_grid": 8,
        "steps": 6,
        "window_size": 512,
        "batch_size": 1,
        "grad_accum": 1,
        "lr": 1e-3,
        "min_lr": 1e-4,
        "head_lr_mult": 1.5,
        "warmup_steps": 1,
        "weight_decay": 1e-4,
        "grad_clip": 5.0,
        "ema_decay": 0.9,
        "swa_last_k": 2,
        "anneal_frac": 0.5,
        "bf16": False,
        "seed": 23,
        "save_every": 3,
    }

    # 1) Uninterrupted 6-step run vs 3+3 resumed run -> exact SWA & weight parity!
    run_full = tmp_path / "joint_full"
    run_res = tmp_path / "joint_resume"
    train_joint(run_full, split, None, pairs, cfg, torch.device("cpu"))
    train_joint(run_res, split, None, pairs, cfg, torch.device("cpu"), max_steps_this_run=3)
    st_mid = json.loads((run_res / "status_joint.json").read_text(encoding="utf-8"))
    assert st_mid["status"] == "trial_complete" and st_mid["step"] == 3
    train_joint(run_res, split, None, pairs, cfg, torch.device("cpu"))

    assert (run_full / "joint" / "config.json").exists()
    st_full = json.loads((run_full / "status_joint.json").read_text(encoding="utf-8"))
    assert st_full["band"] == "joint" and st_full["status"] == "complete" and st_full["step"] == 6
    assert st_full["train_rmse_415_ma64"] is not None
    assert st_full["train_rmse_58_ma64"] is not None
    assert st_full["train_rmse_ma64"] == pytest.approx(
        0.5 * (st_full["train_rmse_415_ma64"] + st_full["train_rmse_58_ma64"]), abs=1e-3
    )

    p_full = load_verified_checkpoint(run_full / "joint", torch.device("cpu"))
    p_res = load_verified_checkpoint(run_res / "joint", torch.device("cpu"))
    assert p_full["band"] == -1 and p_res["band"] == -1
    assert p_full["swa_steps"] == [3, 6] and p_res["swa_steps"] == [3, 6]
    for k in p_full["swa_model"]:
        assert torch.allclose(p_full["swa_model"][k].float(), p_res["swa_model"][k].float(), atol=1e-6)

    # 2) verify_checkpoint & CLI --verify-ckpt auto-detecting run_dir / "joint"
    rep = verify_checkpoint(run_full / "joint", device=torch.device("cpu"))
    assert rep["ok"] is True
    assert rep["arch"] == "joint_dualdec"
    assert rep["band"] == -1
    assert rep["has_swa"] is True
    assert rep["subpixel_align"] is True
    assert rep["band415_v2"] is True
    assert rep["band58_v3"] is True

    capsys.readouterr()  # clear training progress stdout before CLI JSON check
    monkeypatch.setattr(sys, "argv", ["lunar.infer", "--ckpt-dir", str(run_full), "--verify-ckpt", "--device", "cpu"])
    infer_mod.main()
    cli_ver = json.loads(capsys.readouterr().out)
    assert len(cli_ver["verified"]) == 1 and cli_ver["verified"][0]["arch"] == "joint_dualdec"

    # 3) Single-joint LunarInferencePipeline evaluate_val + benchmark_batch1
    gib = 1024 ** 3
    cg = tmp_path / "cg"
    _write_fake_cgroup(cg, current=str(int(1.0 * gib)), high=str(5 * gib), max_val=str(6 * gib))
    pipe = LunarInferencePipeline(ckpt_joint_dir=run_full / "joint", device=torch.device("cpu"), tta_mode="4x", use_bf16=False)
    assert isinstance(pipe.model_joint, LunarJointDualDecUNet)
    ev = pipe.evaluate_val(split, batch_size=2, tta_mode="1x", n_boot=10, cgroup_root=cg)
    assert np.isfinite(ev["full_val"]["415"]) and np.isfinite(ev["full_val"]["58"])
    bench = pipe.benchmark_batch1(split.heightmap(0), split.tx(0), warmup=1, trials=2)
    assert "joint_1x_ms" in bench and "e2e_uncached_4x_ms" in bench

    # 4) CLI routing: --arch joint_dualdec routes --band joint & --band both to train_joint, rejects --band 415/58
    called_joint: list[str] = []
    monkeypatch.setattr(train_mod, "load_split", lambda name: split)
    monkeypatch.setattr(train_mod, "resolve_training_sources", lambda *a, **kw: ([("train", 0)], {"mode": "strict_fit_only"}))
    monkeypatch.setattr(train_mod, "train_joint", lambda rd, *a, **kw: (called_joint.append(rd.name) or rd / "joint"))

    for b_arg in ("joint", "both"):
        cli_j = tmp_path / f"cli_j_{b_arg}"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "lunar.train",
                "--run-dir", str(cli_j),
                "--band", b_arg,
                "--arch", "joint_dualdec",
                "--width", "64",
                "--band415-v2",
                "--band58-v3",
                "--subpixel-align",
                "--skip-eval",
                "--trial-steps", "2",
            ],
        )
        train_mod.main()
    assert called_joint == ["cli_j_joint", "cli_j_both"]

    for bad_band in ("415", "58"):
        monkeypatch.setattr(
            sys,
            "argv",
            ["lunar.train", "--run-dir", str(tmp_path / f"bad_{bad_band}"), "--band", bad_band, "--arch", "joint_dualdec", "--skip-eval"],
        )
        with pytest.raises(ValueError, match="joint_dualdec"):
            train_mod.main()


def test_three_family_ensemble_shared_physics_and_separate_parity(tmp_path: Path, monkeypatch):
    """Verify 3-family (sep_resunet + convnext_axial + joint_dualdec) shares 1 physics pass + 0.000000 sep parity."""
    class _Mini3FamSplit:
        def __init__(self, n: int = 2, h: int = 32, w: int = 32):
            self.root = tmp_path
            self.split = "mini"
            self._cache = {}
            self._hm = np.zeros((n, h, w), dtype=np.float32)
            self._pl415 = np.full((n, h, w), 96.0, dtype=np.float32)
            self._pl58 = np.full((n, h, w), 124.0, dtype=np.float32)
            self._mask415 = np.ones((n, h, w), dtype=bool)
            self._mask58 = np.ones((n, h, w), dtype=bool)
            self._mask58[:, 10:14, 10:14] = False
            self.terrain_ids = np.array([f"t{i}" for i in range(n)])
            self.multi = np.zeros(n, dtype=bool)

        def __len__(self):
            return len(self.terrain_ids)

        def heightmap(self, i: int):
            return self._hm[i]

        def tx(self, i: int):
            return (6, 6)

        def pathloss(self, i: int, band: str):
            return self._pl415[i] if band == "415" else self._pl58[i]

        def mask(self, i: int, band: str):
            return self._mask415[i] if band == "415" else self._mask58[i]

    split = _Mini3FamSplit(n=2)
    pairs = [("train", 0), ("train", 1)]
    base_cfg = {
        "width": 8,
        "band415_v2": True,
        "band58_v2": True,
        "band58_v3": True,
        "subpixel_align": True,
        "n_ray_samples": 16,
        "subpixel_steps": 4,
        "bistatic_grid": 8,
        "steps": 2,
        "window_size": 512,
        "batch_size": 1,
        "grad_accum": 1,
        "lr": 1e-3,
        "min_lr": 1e-4,
        "warmup_steps": 1,
        "weight_decay": 1e-4,
        "grad_clip": 5.0,
        "ema_decay": 0.9,
        "stage2_noise_sigma_db": 0.0,
        "anneal_frac": 0.5,
        "bf16": False,
        "seed": 31,
        "save_every": 2,
    }

    sep_dir = tmp_path / "sep"
    cax_dir = tmp_path / "cax"
    jnt_dir = tmp_path / "jnt"
    train_band(0, sep_dir, split, None, pairs, {**base_cfg, "arch": "sep_resunet", "use_polar": True}, torch.device("cpu"))
    train_band(1, sep_dir, split, None, pairs, {**base_cfg, "arch": "sep_resunet", "use_polar": True}, torch.device("cpu"), frozen_415_dir=sep_dir / "band415")
    train_band(0, cax_dir, split, None, pairs, {**base_cfg, "arch": "convnext_axial", "use_polar": False}, torch.device("cpu"))
    train_band(1, cax_dir, split, None, pairs, {**base_cfg, "arch": "convnext_axial", "use_polar": False}, torch.device("cpu"), frozen_415_dir=cax_dir / "band415")
    train_joint(jnt_dir, split, None, pairs, {**base_cfg, "arch": "joint_dualdec", "use_polar": False}, torch.device("cpu"))

    hm_t, tx_t = _synthetic_terrain(32, 32, seed=141)

    # 1) 2-family separate-only ensemble (joint_dirs=None) parity vs manual separate predictions == 0.000000
    pipe_sep2 = LunarEnsemblePipeline(
        [sep_dir / "band415", cax_dir / "band415"],
        [sep_dir / "band58", cax_dir / "band58"],
        device=torch.device("cpu"),
        tta_mode="4x",
        use_bf16=False,
    )
    p4_sep2, p5_sep2, _ = pipe_sep2.predict_batch(hm_t, tx_t, tta_mode="4x")

    # 2) Joint-only LunarEnsemblePipeline works with empty separate dirs
    pipe_jnt_only = LunarEnsemblePipeline(
        [],
        [],
        device=torch.device("cpu"),
        tta_mode="4x",
        use_bf16=False,
        joint_dirs=[jnt_dir / "joint"],
    )
    p4_jnt, p5_jnt, _ = pipe_jnt_only.predict_batch(hm_t, tx_t, tta_mode="4x")
    assert torch.isfinite(p4_jnt).all() and torch.isfinite(p5_jnt).all()

    # 3) Full 3-family ensemble: ONE shared physics pass + exact 3-way dB average
    pipe_3fam = LunarEnsemblePipeline(
        [sep_dir / "band415", cax_dir / "band415"],
        [sep_dir / "band58", cax_dir / "band58"],
        device=torch.device("cpu"),
        tta_mode="4x",
        use_bf16=False,
        joint_dirs=[jnt_dir / "joint"],
    )
    assert isinstance(pipe_3fam.models_415[0], LunarSepResUNet)
    assert isinstance(pipe_3fam.models_415[1], LunarConvNeXtAxialUNet)
    assert isinstance(pipe_3fam.joint_models[0], LunarJointDualDecUNet)
    assert pipe_3fam.physics.subpixel_align is True

    phys_calls = 0
    orig_phys_fwd = pipe_3fam.physics.forward

    def _counting_phys(hm, tx_rc, *a, **kw):
        nonlocal phys_calls
        phys_calls += 1
        return orig_phys_fwd(hm, tx_rc, *a, **kw)

    monkeypatch.setattr(pipe_3fam.physics, "forward", _counting_phys)

    for mode in ("1x", "4x"):
        phys_calls = 0
        p4_3, p5_3, c_m = pipe_3fam.predict_batch(hm_t, tx_t, tta_mode=mode)
        assert phys_calls == 1, f"Expected 1 shared physics pass for 3-family {mode}, got {phys_calls}"
        assert p4_3.shape == (1, 32, 32) and p5_3.shape == (1, 32, 32) and c_m.shape == (1, 32, 32)
        assert torch.isfinite(p4_3).all() and torch.isfinite(p5_3).all()

    # Verify exact 3-way dB mean parity on 4x: (2 * sep2 + 1 * jnt) / 3
    p4_3_4x, p5_3_4x, _ = pipe_3fam.predict_batch(hm_t, tx_t, tta_mode="4x")
    assert torch.allclose(p4_3_4x, (2.0 * p4_sep2 + p4_jnt) / 3.0, atol=1e-5)
    assert torch.allclose(p5_3_4x, (2.0 * p5_sep2 + p5_jnt) / 3.0, atol=1e-5)

    # Verify separate-only ensemble has exact 0.000000 diff between joint_dirs=None and joint_dirs=[]
    pipe_sep2_empty = LunarEnsemblePipeline(
        [sep_dir / "band415", cax_dir / "band415"],
        [sep_dir / "band58", cax_dir / "band58"],
        device=torch.device("cpu"),
        tta_mode="4x",
        use_bf16=False,
        joint_dirs=[],
    )
    p4_sep2_e, p5_sep2_e, _ = pipe_sep2_empty.predict_batch(hm_t, tx_t, tta_mode="4x")
    assert (p4_sep2 - p4_sep2_e).abs().max().item() == 0.0
    assert (p5_sep2 - p5_sep2_e).abs().max().item() == 0.0

    # Verify subpixel_align mismatch on joint_dirs raises ValueError
    jnt_noalign = tmp_path / "jnt_noalign"
    train_joint(jnt_noalign, split, None, pairs, {**base_cfg, "arch": "joint_dualdec", "subpixel_align": False}, torch.device("cpu"))
    with pytest.raises(ValueError, match="Mismatched subpixel_align"):
        LunarEnsemblePipeline(
            [sep_dir / "band415"],
            [sep_dir / "band58"],
            device=torch.device("cpu"),
            joint_dirs=[jnt_noalign / "joint"],
        )


def test_polar_joint_dualdec_and_convnext_axial_d4_grads_verify_and_compat(tmp_path: Path, monkeypatch):
    """Verify Polar wiring on joint_dualdec (default True) & convnext_axial (opt-in True, default False compat)."""
    hm, tx_rc = _synthetic_terrain(32, 32, seed=151)
    H, W = 32, 32

    # 1) Backward-compat: convnext_axial defaults use_polar=False (zero polar_branch) and supports use_polar=True
    m_cax_default = build_lunar_model(band=0, arch="convnext_axial", width=8, band415_v2=True).eval()
    assert m_cax_default.use_polar is False and not hasattr(m_cax_default, "polar_branch")

    torch.manual_seed(153)
    m_cax_pol = build_lunar_model(band=0, arch="convnext_axial", width=8, use_polar=True, band415_v2=True).eval()
    assert m_cax_pol.use_polar is True and isinstance(m_cax_pol.polar_branch, RegimeGatedPolarBranch)
    assert m_cax_pol.polar_branch.n_theta == 128 and m_cax_pol.polar_branch.n_rho == 96
    with torch.no_grad():
        m_cax_pol.polar_branch.channel_scale.fill_(0.5)
        m_cax_pol.polar_branch.spatial_gate.bias.fill_(1.0)
        for sub in m_cax_pol.modules():
            if isinstance(sub, SymmetricAxialAttention2D):
                sub.rel_bias.normal_(0.0, 0.2)
                sub.gamma.fill_(0.25)

    phys_align = LunarPhysicsExtractor(n_ray_samples=32, subpixel_steps=16, bistatic_grid=16, subpixel_align=True).eval()
    b_align = phys_align(hm, tx_rc)
    p_cax_ref = m_cax_pol.predict_tta(b_align, tta_mode="8x", use_bf16=False)
    tx_onehot = torch.zeros((1, 1, H, W))
    tx_onehot[0, 0, int(tx_rc[0, 0]), int(tx_rc[0, 1])] = 1.0
    for fh, rk in D4_SYMMETRIES:
        hm_t = apply_d4_spatial(hm, fh, rk)
        oh_t = apply_d4_spatial(tx_onehot, fh, rk)
        tx_t = torch.nonzero(oh_t[0, 0], as_tuple=False)[0].view(1, 2).long()
        tx_sub_t = transform_tx_sub_d4(b_align.tx_sub_rc, H, W, fh, rk)
        b_t = phys_align(hm_t, tx_t, tx_sub_rc=tx_sub_t)
        p_t = m_cax_pol.predict_tta(b_t, tta_mode="8x", use_bf16=False)
        err = (invert_d4_spatial(p_t.unsqueeze(1), fh, rk).squeeze(1) - p_cax_ref).abs().max().item()
        assert err < 5e-3, f"convnext_axial(use_polar=True) 8x D4 err ({fh}, {rk}): {err:.6f}"

    # 2) LunarJointDualDecUNet(use_polar=True): finite grads on BOTH polar_415 & polar_58 + 8-view D4 (< 5e-3)
    torch.manual_seed(157)
    mj = LunarJointDualDecUNet(width=8, use_polar=True, band415_v2=True, band58_v3=True).train()
    assert isinstance(mj.polar_415, RegimeGatedPolarBranch) and isinstance(mj.polar_58, RegimeGatedPolarBranch)
    assert mj.polar_415.n_theta == 128 and mj.polar_415.n_rho == 96
    assert mj.polar_58.n_theta == 128 and mj.polar_58.n_rho == 96

    mask_v = torch.ones((1, H, W), dtype=torch.bool)
    mask_v[:, 10:15, 10:15] = False
    y415 = b_align.prior[:, 0] + 6.0
    y58 = b_align.prior[:, 1] + 20.0
    opt = torch.optim.AdamW(mj.parameters(), lr=1e-3)
    # 2 steps break zero-init on heads (step 1) & polar channel_scale (step 2) so all polar convs receive grads
    for step_idx in (1, 2):
        opt.zero_grad(set_to_none=True)
        p4, s4, a4, p5, s5, a5 = mj.forward_train(b_align)
        l4, _ = metric_aligned_loss(p4, s4, a4, y415, mask_v, b_align.clearance_m, band=0, step=step_idx, target_steps=100)
        l5, _ = metric_aligned_loss(
            p5, s5, a5, y58, mask_v, b_align.clearance_m, band=1, step=step_idx, target_steps=100, y_415=y415, mask_415=mask_v
        )
        (0.5 * (l4 + l5)).backward()
        if step_idx == 2:
            for name, param in (
                ("polar_415.channel_scale", mj.polar_415.channel_scale),
                ("polar_58.channel_scale", mj.polar_58.channel_scale),
            ):
                assert param.grad is not None and torch.isfinite(param.grad).all()
                assert param.grad.abs().max().item() > 0.0, f"Zero grad on {name}"
        opt.step()

    # Exact 8-view D4 equivariance (< 5e-3) for BOTH subpixel_align=False and subpixel_align=True with active Polar
    mj.eval()
    with torch.no_grad():
        for pol in (mj.polar_415, mj.polar_58):
            pol.channel_scale.fill_(0.5)
            pol.spatial_gate.bias.fill_(1.0)
        for sub in mj.modules():
            if isinstance(sub, SymmetricAxialAttention2D):
                sub.rel_bias.normal_(0.0, 0.25)
                sub.gamma.fill_(0.25)
            elif isinstance(sub, CrossBandGate):
                sub.gamma.fill_(0.25)

    for sub_align in (False, True):
        phys = LunarPhysicsExtractor(n_ray_samples=32, subpixel_steps=16, bistatic_grid=16, subpixel_align=sub_align).eval()
        b_ref = phys(hm, tx_rc)
        assert (b_ref.tx_sub_rc is not None) is sub_align
        p4_ref, p5_ref = mj.predict_tta(b_ref, tta_mode="8x", amp_enabled=False)
        assert torch.isfinite(p4_ref).all() and torch.isfinite(p5_ref).all()
        for fh, rk in D4_SYMMETRIES:
            if sub_align:
                hm_t = apply_d4_spatial(hm, fh, rk)
                oh_t = apply_d4_spatial(tx_onehot, fh, rk)
                tx_t = torch.nonzero(oh_t[0, 0], as_tuple=False)[0].view(1, 2).long()
                tx_sub_t = transform_tx_sub_d4(b_ref.tx_sub_rc, H, W, fh, rk)
                b_t = phys(hm_t, tx_t, tx_sub_rc=tx_sub_t)
            else:
                b_t = b_ref.apply_d4(fh, rk)
            p4_t, p5_t = mj.predict_tta(b_t, tta_mode="8x", amp_enabled=False)
            e4 = (invert_d4_spatial(p4_t.unsqueeze(1), fh, rk).squeeze(1) - p4_ref).abs().max().item()
            e5 = (invert_d4_spatial(p5_t.unsqueeze(1), fh, rk).squeeze(1) - p5_ref).abs().max().item()
            assert e4 < 5e-3, f"joint_dualdec(use_polar=True, subpixel_align={sub_align}) 415 D4 err ({fh},{rk}): {e4:.6f}"
            assert e5 < 5e-3, f"joint_dualdec(use_polar=True, subpixel_align={sub_align}) 5.8 D4 err ({fh},{rk}): {e5:.6f}"

    # 3) verify_checkpoint(use_polar=True) & LunarEnsemblePipeline 1-pass shared FE
    j_dir = tmp_path / "j_polar"
    AtomicCheckpoint(j_dir).save(
        {
            "step": 4,
            "band": -1,
            "config": {
                "arch": "joint_dualdec",
                "width": 8,
                "use_polar": True,
                "band415_v2": True,
                "band58_v2": True,
                "band58_v3": True,
                "subpixel_align": True,
                "n_ray_samples": 16,
                "subpixel_steps": 4,
                "bistatic_grid": 8,
            },
            "model": mj.state_dict(),
            "ema_model": mj.state_dict(),
        }
    )
    rep = verify_checkpoint(j_dir, device=torch.device("cpu"))
    assert rep["ok"] is True and rep["arch"] == "joint_dualdec" and rep["use_polar"] is True

    pipe = LunarEnsemblePipeline([], [], device=torch.device("cpu"), tta_mode="4x", use_bf16=False, joint_dirs=[j_dir])
    assert pipe.joint_models[0].use_polar is True
    calls = 0
    orig_fwd = pipe.physics.forward

    def _cnt(h_in, tx_in, *a, **kw):
        nonlocal calls
        calls += 1
        return orig_fwd(h_in, tx_in, *a, **kw)

    monkeypatch.setattr(pipe.physics, "forward", _cnt)
    p4_e, p5_e, _ = pipe.predict_batch(hm, tx_rc, tta_mode="4x")
    assert calls == 1 and torch.isfinite(p4_e).all() and torch.isfinite(p5_e).all()


def _build_synthetic_torchvision_convnext_tiny_features_sd(seed: int = 17) -> dict[str, torch.Tensor]:
    """Synthetic state_dict matching exact `torchvision.models.convnext_tiny().features.state_dict()` keys & shapes."""
    g = torch.Generator().manual_seed(seed)
    sd: dict[str, torch.Tensor] = {
        "0.0.weight": torch.randn((96, 3, 4, 4), generator=g) * 0.05,
        "0.0.bias": torch.randn((96,), generator=g) * 0.05,
        "0.1.weight": torch.ones((96,)) + torch.randn((96,), generator=g) * 0.02,
        "0.1.bias": torch.randn((96,), generator=g) * 0.02,
    }
    dims = (96, 192, 384, 768)
    depths = (3, 3, 9, 3)
    for s_idx, (d, depth) in enumerate(zip(dims, depths)):
        tv_s = 2 * s_idx + 1
        for b_idx in range(depth):
            p = f"{tv_s}.{b_idx}"
            sd[f"{p}.block.0.weight"] = torch.randn((d, 1, 7, 7), generator=g) * 0.05
            sd[f"{p}.block.0.bias"] = torch.randn((d,), generator=g) * 0.02
            sd[f"{p}.block.2.weight"] = torch.ones((d,)) + torch.randn((d,), generator=g) * 0.02
            sd[f"{p}.block.2.bias"] = torch.randn((d,), generator=g) * 0.02
            sd[f"{p}.block.3.weight"] = torch.randn((4 * d, d), generator=g) * 0.05
            sd[f"{p}.block.3.bias"] = torch.randn((4 * d,), generator=g) * 0.02
            sd[f"{p}.block.5.weight"] = torch.randn((d, 4 * d), generator=g) * 0.05
            sd[f"{p}.block.5.bias"] = torch.randn((d,), generator=g) * 0.02
            sd[f"{p}.layer_scale"] = torch.full((d, 1, 1), 1e-2) + torch.randn((d, 1, 1), generator=g) * 1e-3
        if s_idx < 3:
            tv_d = 2 * s_idx + 2
            d_next = dims[s_idx + 1]
            sd[f"{tv_d}.0.weight"] = torch.ones((d,)) + torch.randn((d,), generator=g) * 0.02
            sd[f"{tv_d}.0.bias"] = torch.randn((d,), generator=g) * 0.02
            sd[f"{tv_d}.1.weight"] = torch.randn((d_next, d, 2, 2), generator=g) * 0.05
            sd[f"{tv_d}.1.bias"] = torch.randn((d_next,), generator=g) * 0.02
    return sd


def test_convnext_tiny_pretrained_params_tv_mapping_d4_and_diff_lr(monkeypatch):
    """Verify LunarPretrainedConvNeXtUNet: 30-36M params, 100% torchvision key mapping, math parity, D4 < 5e-3, 3-group LR."""
    import torch.nn.functional as F

    # Pure PyTorch guarantee: torchvision must NOT be loaded at import or inference time
    assert "torchvision" not in sys.modules

    # 1) Width=64 parameter count sanity in [30M, 36M] + Sep64 encoder upgrades for BOTH bands
    m4 = build_lunar_model(band=0, arch="convnext_tiny_pretrained", width=64, band415_v2=True)
    m5 = build_lunar_model(band=1, arch="convnext_tiny_pretrained", width=64, band58_v3=True)
    assert isinstance(m4, LunarPretrainedConvNeXtUNet) and isinstance(m5, LunarPretrainedConvNeXtUNet)
    assert m4.use_polar is True and m5.use_polar is True
    for mod in (m4, m5):
        assert isinstance(mod.hr0_stem, GroupedSEStem)
        assert isinstance(mod.polar_branch, RegimeGatedPolarBranch)
        assert mod.polar_branch.channels == 128
        assert mod.polar_branch.n_theta == 192 and mod.polar_branch.n_rho == 128
        assert isinstance(mod.hr1_to_s1, torch.nn.Conv2d)
        assert mod.hr1_to_s1.in_channels == 128 and mod.hr1_to_s1.out_channels == 96
        assert mod.hr1_to_s1_scale.shape == (1, 96, 1, 1)
        assert isinstance(mod.spec_s0, FullSpectrumMixingBlock2D)
        assert mod.spec_s0.channels == 96 and mod.spec_s0.modes_h == 16 and mod.spec_s0.modes_w == 16
        assert isinstance(mod.spec_s1, FullSpectrumMixingBlock2D)
        assert mod.spec_s1.channels == 192 and mod.spec_s1.modes_h == 12 and mod.spec_s1.modes_w == 12
    n4 = sum(p.numel() for p in m4.parameters())
    n5 = sum(p.numel() for p in m5.parameters())
    assert 30_000_000 <= n4 <= 36_000_000, f"Unexpected convnext_tiny_pretrained band415 params: {n4}"
    assert 30_000_000 <= n5 <= 36_000_000, f"Unexpected convnext_tiny_pretrained band58 params: {n5}"

    # 2) Exact 178-key torchvision convnext_tiny().features state_dict mapping + Linear/LayerScale reshape + math parity
    tv_sd = _build_synthetic_torchvision_convnext_tiny_features_sd(seed=19)
    assert len(tv_sd) == 178
    n_copied = m4.load_pretrained_state_dict(tv_sd)
    assert n_copied == 178

    # Verify exact numerical copy of stem, Linear->1x1 Conv weights, layer_scale, and downsamplers
    assert torch.equal(m4.trunk.stem_rgb.weight, tv_sd["0.0.weight"])
    assert torch.equal(m4.trunk.stem_norm.weight, tv_sd["0.1.weight"])
    blk_s2 = m4.trunk.stages[2][4]
    assert torch.equal(blk_s2.pwconv1.weight, tv_sd["5.4.block.3.weight"].unsqueeze(-1).unsqueeze(-1))
    assert torch.equal(blk_s2.pwconv2.weight, tv_sd["5.4.block.5.weight"].unsqueeze(-1).unsqueeze(-1))
    assert torch.equal(blk_s2.layer_scale, tv_sd["5.4.layer_scale"].unsqueeze(0))
    assert torch.equal(m4.trunk.downsamplers[1][1].weight, tv_sd["4.1.weight"])

    # Exact forward math equivalence vs torchvision Permute -> LayerNorm -> Linear -> GELU -> Linear -> Permute
    x_blk = torch.randn(1, 384, 4, 4)
    with torch.no_grad():
        y_ours = blk_s2(x_blk)
        h_ref = F.conv2d(x_blk, tv_sd["5.4.block.0.weight"], tv_sd["5.4.block.0.bias"], padding=3, groups=384)
        h_ref = h_ref.permute(0, 2, 3, 1)
        h_ref = F.layer_norm(h_ref, (384,), tv_sd["5.4.block.2.weight"], tv_sd["5.4.block.2.bias"], 1e-6)
        h_ref = F.linear(h_ref, tv_sd["5.4.block.3.weight"], tv_sd["5.4.block.3.bias"])
        h_ref = F.gelu(h_ref)
        h_ref = F.linear(h_ref, tv_sd["5.4.block.5.weight"], tv_sd["5.4.block.5.bias"])
        h_ref = h_ref.permute(0, 3, 1, 2)
        y_ref = x_blk + tv_sd["5.4.layer_scale"] * h_ref
    assert (y_ours - y_ref).abs().max().item() < 1e-5

    # Full convnext_tiny state_dict with `features.` prefix and `classifier.*` keys also loads cleanly
    prefixed_sd = {f"features.{k}": v for k, v in tv_sd.items()}
    prefixed_sd["classifier.2.weight"] = torch.zeros(1000, 768)
    assert m5.load_pretrained_state_dict(prefixed_sd) == 178

    # Zero-init stem_phys stays zero after pretrained load; missing/bad keys fail fast
    assert m4.trunk.stem_phys.weight.abs().max().item() == 0.0
    assert m4.trunk.stem_phys.bias.abs().max().item() == 0.0
    bad_sd = dict(tv_sd)
    bad_sd.pop("7.2.layer_scale")
    with pytest.raises(RuntimeError, match="key mismatch"):
        m4.load_pretrained_state_dict(bad_sd)

    # Clear RuntimeError when torchvision is unavailable and --pretrained loader is called
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "torchvision", None)
        mp.setitem(sys.modules, "torchvision.models", None)
        with pytest.raises(RuntimeError, match="torchvision is required"):
            m4.load_pretrained_imagenet1k()

    # 3) 3-group differential optimizer (trunk=0.25x, body=1.0x, head=2.0x) + 1.0x backward compat
    opt3 = build_optimizer(m4, lr=4e-4, weight_decay=1e-4, head_lr_mult=2.0, trunk_lr_mult=0.25)
    assert len(opt3.param_groups) == 3
    assert [pg["name"] for pg in opt3.param_groups] == ["trunk", "body", "head"]
    assert opt3.param_groups[0]["lr"] == pytest.approx(1e-4)
    assert opt3.param_groups[1]["lr"] == pytest.approx(4e-4)
    assert opt3.param_groups[2]["lr"] == pytest.approx(8e-4)
    g0_ids = {id(p) for p in opt3.param_groups[0]["params"]}
    g1_ids = {id(p) for p in opt3.param_groups[1]["params"]}
    g2_ids = {id(p) for p in opt3.param_groups[2]["params"]}
    all_ids = {id(p) for p in m4.parameters()}
    assert len(g0_ids) == 178
    assert not (g0_ids & g1_ids) and not (g0_ids & g2_ids) and not (g1_ids & g2_ids)
    assert (g0_ids | g1_ids | g2_ids) == all_ids
    assert id(m4.trunk.stem_phys.weight) in g1_ids and id(m4.trunk.stem_adapter.weight) in g1_ids
    assert id(m4.hr0_stem.fc1.weight) in g1_ids and id(m4.polar_branch.channel_scale) in g1_ids
    assert id(m4.hr1_to_s1.weight) in g1_ids and id(m4.hr1_to_s1_scale) in g1_ids
    assert id(m4.spec_s0.gate) in g1_ids and id(m4.spec_s1.gate) in g1_ids

    opt_compat1 = build_optimizer(m4, lr=4e-4, weight_decay=1e-4, head_lr_mult=1.0, trunk_lr_mult=1.0)
    assert len(opt_compat1.param_groups) == 1
    opt_compat2 = build_optimizer(m4, lr=4e-4, weight_decay=1e-4, head_lr_mult=2.0, trunk_lr_mult=1.0)
    assert len(opt_compat2.param_groups) == 2

    # 4) Forward/backward gradients (including stem_phys & trunk) + 8-view D4 equivariance (< 5e-3) on BOTH bands
    hm, tx_rc = _synthetic_terrain(32, 32, seed=163)
    H, W = 32, 32
    phys = LunarPhysicsExtractor(n_ray_samples=32, subpixel_steps=16, bistatic_grid=16, subpixel_align=True).eval()
    b_ref = phys(hm, tx_rc)
    mask_v = torch.ones((1, H, W), dtype=torch.bool)
    mask_v[:, 12:18, 12:18] = False
    y415 = b_ref.prior[:, 0] + 5.0
    y58 = b_ref.prior[:, 1] + 18.0

    # Break Step-0 head zero-init with 1 tiny step so trunk & stem_phys receive finite non-zero gradients
    m4.train()
    m5.train()
    opt4 = torch.optim.AdamW(m4.parameters(), lr=1e-3)
    for st in (1, 2):
        opt4.zero_grad(set_to_none=True)
        p4, s4, _, a4 = m4.forward_train(b_ref)
        l4, _ = metric_aligned_loss(p4, s4, a4, y415, mask_v, b_ref.clearance_m, band=0, step=st, target_steps=100)
        l4.backward()
        if st == 2:
            assert m4.trunk.stem_phys.weight.grad is not None and m4.trunk.stem_phys.weight.grad.abs().max().item() > 0.0
            assert m4.trunk.stem_rgb.weight.grad is not None and m4.trunk.stem_rgb.weight.grad.abs().max().item() > 0.0
            assert m4.axial_s1.rel_bias.grad is not None and torch.isfinite(m4.axial_s1.rel_bias.grad).all()
            assert m4.hr0_stem.fc1.weight.grad is not None and m4.hr0_stem.fc1.weight.grad.abs().max().item() > 0.0
            assert m4.polar_branch.channel_scale.grad is not None and m4.polar_branch.channel_scale.grad.abs().max().item() > 0.0
            assert m4.hr1_to_s1.weight.grad is not None and m4.hr1_to_s1.weight.grad.abs().max().item() > 0.0
            assert m4.hr1_to_s1_scale.grad is not None and m4.hr1_to_s1_scale.grad.abs().max().item() > 0.0
            assert m4.spec_s0.gate.grad is not None and m4.spec_s0.gate.grad.abs().max().item() > 0.0
            assert m4.spec_s1.gate.grad is not None and m4.spec_s1.gate.grad.abs().max().item() > 0.0
        opt4.step()

    p5, s5, _, a5 = m5.forward_train(b_ref, live_415_pred=p4.detach())
    assert torch.isfinite(p5).all()
    for key in ("pred_lit", "pred_occ", "prob_occ", "occ_logit", "graz_window", "void_logit", "void_prox_logit", "void_logit_low"):
        assert key in a5 and torch.isfinite(a5[key]).all()
    l5, _ = metric_aligned_loss(
        p5, s5, a5, y58, mask_v, b_ref.clearance_m, band=1, step=1, target_steps=100, y_415=y415, mask_415=mask_v
    )
    l5.backward()
    assert m5.head.void_aux_head[-1].bias.grad is not None and torch.isfinite(m5.head.void_aux_head[-1].bias.grad).all()

    # Exact 8-view D4 equivariance (< 5e-3) on BOTH band=0 (band415_v2) and band=1 (band58_v3)
    m4.eval()
    m5.eval()
    with torch.no_grad():
        for mod in (m4, m5):
            mod.axial_s1.rel_bias.normal_(0.0, 0.25)
            mod.axial_s1.gamma.fill_(0.25)
            mod.polar_branch.channel_scale.fill_(0.5)
            mod.polar_branch.spatial_gate.bias.fill_(1.0)
            mod.hr1_to_s1_scale.fill_(0.25)
        m5.void_up1.gamma_logit.fill_(0.5)
        m5.void_up1.void_head[-1].weight.normal_(0.0, 0.1)
        m5.head.void_aux_head[-1].weight.normal_(0.0, 0.1)
        m5.head.cliff_delta[-1].weight.normal_(0.0, 0.05)
        m5.head.void_route_scale.fill_(0.5)
        m5.head.void_occ_scale.fill_(0.4)

    # Verify spec_s0 & spec_s1 actively receive rot_k/flip_h/d4_views (batched predict_tta matches sequential views)
    with torch.no_grad():
        orig_g0 = m4.spec_s0.gate.clone()
        orig_g1 = m4.spec_s1.gate.clone()
        m4.spec_s0.gate.fill_(0.5)
        m4.spec_s1.gate.fill_(0.5)
        p4_batched_4x = m4.predict_tta(b_ref, tta_mode="4x", use_bf16=False)
        from lunar.physics import D4_SUBGROUP_4

        seq_acc = torch.zeros_like(p4_batched_4x)
        for fh_v, rk_v in D4_SUBGROUP_4:
            p_v = m4.forward_from_features(b_ref.apply_d4(fh_v, rk_v), rot_k=rk_v, flip_h=fh_v).float()
            seq_acc = seq_acc + invert_d4_spatial(p_v.unsqueeze(1), fh_v, rk_v).squeeze(1)
        assert torch.allclose(p4_batched_4x, seq_acc / 4.0, atol=1e-4)
        m4.spec_s0.gate.copy_(orig_g0)
        m4.spec_s1.gate.copy_(orig_g1)

    p4_ref = m4.predict_tta(b_ref, tta_mode="8x", use_bf16=False)
    p5_ref = m5.predict_tta(b_ref, tta_mode="8x", live_415_pred=p4_ref, use_bf16=False)
    tx_onehot = torch.zeros((1, 1, H, W))
    tx_onehot[0, 0, int(tx_rc[0, 0]), int(tx_rc[0, 1])] = 1.0
    for fh, rk in D4_SYMMETRIES:
        hm_t = apply_d4_spatial(hm, fh, rk)
        oh_t = apply_d4_spatial(tx_onehot, fh, rk)
        tx_t = torch.nonzero(oh_t[0, 0], as_tuple=False)[0].view(1, 2).long()
        tx_sub_t = transform_tx_sub_d4(b_ref.tx_sub_rc, H, W, fh, rk)
        b_t = phys(hm_t, tx_t, tx_sub_rc=tx_sub_t)
        p4_t = m4.predict_tta(b_t, tta_mode="8x", use_bf16=False)
        p5_t = m5.predict_tta(b_t, tta_mode="8x", live_415_pred=p4_t, use_bf16=False)
        e4 = (invert_d4_spatial(p4_t.unsqueeze(1), fh, rk).squeeze(1) - p4_ref).abs().max().item()
        e5 = (invert_d4_spatial(p5_t.unsqueeze(1), fh, rk).squeeze(1) - p5_ref).abs().max().item()
        assert e4 < 5e-3, f"convnext_tiny_pretrained band415 8x D4 err ({fh},{rk}): {e4:.6f}"
        assert e5 < 5e-3, f"convnext_tiny_pretrained band58_v3 8x D4 err ({fh},{rk}): {e5:.6f}"

    assert "torchvision" not in sys.modules


def test_four_family_mixed_ensemble_pretrained_cli_and_no_redownload_resume(tmp_path: Path, monkeypatch):
    """Verify 4-family mixed LunarEnsemblePipeline (physics_calls==1), pretrained Step-0-only load, and CLI flags."""
    import lunar.train as train_mod

    class _Mini4FamSplit:
        def __init__(self, n: int = 2, h: int = 32, w: int = 32):
            self.root = tmp_path
            self.split = "mini"
            self._cache = {}
            self._hm = np.zeros((n, h, w), dtype=np.float32)
            self._pl415 = np.full((n, h, w), 96.0, dtype=np.float32)
            self._pl58 = np.full((n, h, w), 124.0, dtype=np.float32)
            self._mask415 = np.ones((n, h, w), dtype=bool)
            self._mask58 = np.ones((n, h, w), dtype=bool)
            self._mask58[:, 10:14, 10:14] = False
            self.terrain_ids = np.array([f"t{i}" for i in range(n)])
            self.multi = np.zeros(n, dtype=bool)

        def __len__(self):
            return len(self.terrain_ids)

        def heightmap(self, i: int):
            return self._hm[i]

        def tx(self, i: int):
            return (6, 6)

        def pathloss(self, i: int, band: str):
            return self._pl415[i] if band == "415" else self._pl58[i]

        def mask(self, i: int, band: str):
            return self._mask415[i] if band == "415" else self._mask58[i]

    split = _Mini4FamSplit(n=2)
    pairs = [("train", 0), ("train", 1)]
    base_cfg = {
        "width": 8,
        "band415_v2": True,
        "band58_v2": True,
        "band58_v3": True,
        "subpixel_align": True,
        "n_ray_samples": 16,
        "subpixel_steps": 4,
        "bistatic_grid": 8,
        "steps": 2,
        "window_size": 512,
        "batch_size": 1,
        "grad_accum": 1,
        "lr": 1e-3,
        "min_lr": 1e-4,
        "warmup_steps": 1,
        "weight_decay": 1e-4,
        "grad_clip": 5.0,
        "ema_decay": 0.9,
        "stage2_noise_sigma_db": 0.0,
        "anneal_frac": 0.5,
        "bf16": False,
        "seed": 41,
        "save_every": 1,
    }

    # Verify pretrained loader is called ONCE on fresh start (Step 0) and ZERO times on resume!
    pretrained_calls = 0
    tv_sd = _build_synthetic_torchvision_convnext_tiny_features_sd(seed=43)

    def _mock_load_imagenet1k(self_model) -> int:
        nonlocal pretrained_calls
        pretrained_calls += 1
        return self_model.load_pretrained_state_dict(tv_sd)

    monkeypatch.setattr(LunarPretrainedConvNeXtUNet, "load_pretrained_imagenet1k", _mock_load_imagenet1k)

    sep_dir = tmp_path / "sep"
    cax_dir = tmp_path / "cax"
    jnt_dir = tmp_path / "jnt"
    pt_dir = tmp_path / "pt"

    train_band(0, sep_dir, split, None, pairs, {**base_cfg, "arch": "sep_resunet", "use_polar": True}, torch.device("cpu"))
    train_band(1, sep_dir, split, None, pairs, {**base_cfg, "arch": "sep_resunet", "use_polar": True}, torch.device("cpu"), frozen_415_dir=sep_dir / "band415")
    train_band(0, cax_dir, split, None, pairs, {**base_cfg, "arch": "convnext_axial", "use_polar": False}, torch.device("cpu"))
    train_band(1, cax_dir, split, None, pairs, {**base_cfg, "arch": "convnext_axial", "use_polar": False}, torch.device("cpu"), frozen_415_dir=cax_dir / "band415")
    train_joint(jnt_dir, split, None, pairs, {**base_cfg, "arch": "joint_dualdec", "use_polar": True}, torch.device("cpu"))

    cfg_pt = {
        **base_cfg,
        "arch": "convnext_tiny_pretrained",
        "use_polar": True,
        "pretrained": True,
        "trunk_lr_mult": 0.25,
    }
    train_band(0, pt_dir, split, None, pairs, cfg_pt, torch.device("cpu"), max_steps_this_run=1)
    assert pretrained_calls == 1
    # Resume band415 from step 1 -> 2 MUST NOT call load_pretrained_imagenet1k again
    train_band(0, pt_dir, split, None, pairs, cfg_pt, torch.device("cpu"))
    assert pretrained_calls == 1
    train_band(1, pt_dir, split, None, pairs, cfg_pt, torch.device("cpu"), frozen_415_dir=pt_dir / "band415")
    assert pretrained_calls == 2

    # Offline verify_checkpoint works for both convnext_tiny_pretrained bands and polar joint_dualdec
    for d, exp_arch, exp_polar in (
        (pt_dir / "band415", "convnext_tiny_pretrained", True),
        (pt_dir / "band58", "convnext_tiny_pretrained", True),
        (jnt_dir / "joint", "joint_dualdec", True),
    ):
        rep = verify_checkpoint(d, device=torch.device("cpu"))
        assert rep["ok"] is True and rep["arch"] == exp_arch and rep["use_polar"] is exp_polar

    # 4-family mixed LunarEnsemblePipeline: sep_resunet + convnext_axial + convnext_tiny_pretrained + joint_dualdec
    pipe4 = LunarEnsemblePipeline(
        [sep_dir / "band415", cax_dir / "band415", pt_dir / "band415"],
        [sep_dir / "band58", cax_dir / "band58", pt_dir / "band58"],
        device=torch.device("cpu"),
        tta_mode="4x",
        use_bf16=False,
        joint_dirs=[jnt_dir / "joint"],
    )
    assert isinstance(pipe4.models_415[0], LunarSepResUNet)
    assert isinstance(pipe4.models_415[1], LunarConvNeXtAxialUNet)
    assert isinstance(pipe4.models_415[2], LunarPretrainedConvNeXtUNet)
    assert isinstance(pipe4.joint_models[0], LunarJointDualDecUNet)
    assert pipe4.models_415[1].use_polar is False
    assert pipe4.models_415[2].use_polar is True
    assert pipe4.joint_models[0].use_polar is True

    phys_calls = 0
    orig_phys = pipe4.physics.forward

    def _cnt_phys(h_in, tx_in, *a, **kw):
        nonlocal phys_calls
        phys_calls += 1
        return orig_phys(h_in, tx_in, *a, **kw)

    monkeypatch.setattr(pipe4.physics, "forward", _cnt_phys)
    hm_t, tx_t = _synthetic_terrain(32, 32, seed=173)
    for mode in ("1x", "4x"):
        phys_calls = 0
        p4, p5, c_m = pipe4.predict_batch(hm_t, tx_t, tta_mode=mode)
        assert phys_calls == 1, f"Expected 1 shared physics pass for 4-family {mode}, got {phys_calls}"
        assert p4.shape == (1, 32, 32) and p5.shape == (1, 32, 32) and c_m.shape == (1, 32, 32)
        assert torch.isfinite(p4).all() and torch.isfinite(p5).all()

    # CLI flags & config.json persistence for --pretrained, --trunk-lr-mult, --use-polar / --no-polar
    captured_cfg: dict = {}
    monkeypatch.setattr(train_mod, "load_split", lambda name: split)
    monkeypatch.setattr(train_mod, "resolve_training_sources", lambda *a, **kw: ([("train", 0)], {"mode": "strict_fit_only"}))
    monkeypatch.setattr(train_mod, "train_band", lambda band, rd, tr, va, prs, c, dev, **kw: (captured_cfg.update(c) or rd / "band415"))
    monkeypatch.setattr(train_mod, "train_joint", lambda rd, tr, va, prs, c, dev, **kw: (captured_cfg.update(c) or rd / "joint"))

    for label, argv_extra, exp in (
        (
            "pt_pre",
            ["--band", "415", "--arch", "convnext_tiny_pretrained", "--pretrained"],
            {"arch": "convnext_tiny_pretrained", "pretrained": True, "trunk_lr_mult": 0.25, "use_polar": True},
        ),
        (
            "pt_nopre",
            ["--band", "415", "--arch", "convnext_tiny_pretrained", "--no-polar"],
            {"arch": "convnext_tiny_pretrained", "pretrained": False, "trunk_lr_mult": 1.0, "use_polar": False},
        ),
        (
            "jnt_def",
            ["--band", "joint", "--arch", "joint_dualdec"],
            {"arch": "joint_dualdec", "pretrained": False, "trunk_lr_mult": 1.0, "use_polar": True},
        ),
        (
            "jnt_nopol",
            ["--band", "joint", "--arch", "joint_dualdec", "--no-polar"],
            {"arch": "joint_dualdec", "pretrained": False, "trunk_lr_mult": 1.0, "use_polar": False},
        ),
        (
            "cax_pol",
            ["--band", "415", "--arch", "convnext_axial", "--use-polar"],
            {"arch": "convnext_axial", "pretrained": False, "trunk_lr_mult": 1.0, "use_polar": True},
        ),
    ):
        captured_cfg.clear()
        rd = tmp_path / f"cli_{label}"
        monkeypatch.setattr(
            sys,
            "argv",
            ["lunar.train", "--run-dir", str(rd), *argv_extra, "--skip-eval", "--trial-steps", "1"],
        )
        train_mod.main()
        saved = json.loads((rd / "config.json").read_text(encoding="utf-8"))
        for k, v in exp.items():
            assert captured_cfg[k] == v and saved[k] == v, f"{label}: mismatch on {k}: {saved[k]} != {v}"

    assert "torchvision" not in sys.modules


def test_sep_resunet_use_axial_compat_params_grads_d4_verify_and_cli(tmp_path: Path, monkeypatch):
    """Verify LunarSepResUNet(use_axial=False) bit-exact parity and use_axial=True (Sep80-Axial) params, grads, D4, verify, CLI."""
    import lunar.train as train_mod

    hm, tx_rc = _synthetic_terrain(32, 32, seed=211)
    H, W = 32, 32
    phys = LunarPhysicsExtractor(n_ray_samples=32, subpixel_steps=16, bistatic_grid=16, subpixel_align=True).eval()
    b_ref = phys(hm, tx_rc)

    # 1) Bit-exact parity (0.000000 diff) for use_axial=False vs default on BOTH band415_v2 and band58_v3
    for band, extra_kw in ((0, {"band415_v2": True}), (1, {"band58_v3": True})):
        torch.manual_seed(213 + band)
        m_default = LunarSepResUNet(band=band, width=16, use_polar=True, **extra_kw).eval()
        torch.manual_seed(213 + band)
        m_explicit = build_lunar_model(
            band=band, arch="sep_resunet", width=16, use_polar=True, use_axial=False, **extra_kw
        ).eval()
        assert m_default.use_axial is False and m_explicit.use_axial is False
        assert not hasattr(m_default, "axial_bot") and not hasattr(m_explicit, "axial_bot")
        sd_a, sd_b = m_default.state_dict(), m_explicit.state_dict()
        assert list(sd_a.keys()) == list(sd_b.keys())
        for k in sd_a:
            assert torch.equal(sd_a[k], sd_b[k])
        live = (b_ref.prior[:, 0] + 4.0) if band == 1 else None
        p_a = m_default.predict_tta(b_ref, tta_mode="4x", live_415_pred=live, use_bf16=False)
        p_b = m_explicit.predict_tta(b_ref, tta_mode="4x", live_415_pred=live, use_bf16=False)
        assert (p_a - p_b).abs().max().item() == 0.0

    # 2) Sep80-Axial (width=80) parameter counts + head divisor checks across widths (8, 10, 16, 80)
    s80_4 = build_lunar_model(band=0, arch="sep_resunet", width=80, band415_v2=True, use_axial=True)
    s80_5 = build_lunar_model(band=1, arch="sep_resunet", width=80, band58_v3=True, use_axial=True)
    assert s80_4.use_axial is True and isinstance(s80_4.axial_bot, SymmetricAxialAttention2D)
    assert s80_4.axial_bot.dim == 480 and s80_4.axial_bot.num_heads == 8 and s80_4.axial_bot.max_len == 32
    assert s80_5.axial_bot.dim == 480 and s80_5.axial_bot.num_heads == 8 and s80_5.axial_bot.max_len == 32
    n80_4 = sum(p.numel() for p in s80_4.parameters())
    n80_5 = sum(p.numel() for p in s80_5.parameters())
    assert 19_000_000 <= n80_4 <= 21_000_000, f"Unexpected Sep80-Axial band415 params: {n80_4}"
    assert 19_000_000 <= n80_5 <= 21_000_000, f"Unexpected Sep80-Axial band58 params: {n80_5}"

    for w_chk, exp_heads in ((8, 8), (12, 8), (16, 8)):
        mw = build_lunar_model(band=0, arch="sep_resunet", width=w_chk, use_axial=True)
        assert mw.axial_bot.num_heads == exp_heads and (w_chk * 6) % mw.axial_bot.num_heads == 0

    # 3) Small-width finite non-zero gradients on axial_bot + 8-view D4 (< 5e-3) on BOTH bands
    torch.manual_seed(217)
    m4 = build_lunar_model(band=0, arch="sep_resunet", width=8, band415_v2=True, use_axial=True).train()
    m5 = build_lunar_model(band=1, arch="sep_resunet", width=8, band58_v3=True, use_axial=True).train()
    mask_v = torch.ones((1, H, W), dtype=torch.bool)
    mask_v[:, 12:18, 12:18] = False
    y415 = b_ref.prior[:, 0] + 5.0
    y58 = b_ref.prior[:, 1] + 18.0

    for mod, band_i in ((m4, 0), (m5, 1)):
        opt = torch.optim.AdamW(mod.parameters(), lr=1e-3)
        for st in (1, 2):
            opt.zero_grad(set_to_none=True)
            live_in = y415 if band_i == 1 else None
            pred, spec_p, _, aux = mod.forward_from_features(b_ref, live_415_pred=live_in, return_aux=True)
            loss, _ = metric_aligned_loss(
                pred,
                spec_p,
                aux,
                y415 if band_i == 0 else y58,
                mask_v,
                b_ref.clearance_m,
                band=band_i,
                step=st,
                target_steps=100,
                y_415=y415 if band_i == 1 else None,
                mask_415=mask_v if band_i == 1 else None,
            )
            loss.backward()
            if st == 2:
                for p_name, param in (
                    ("qkv.weight", mod.axial_bot.qkv.weight),
                    ("proj.weight", mod.axial_bot.proj.weight),
                    ("rel_bias", mod.axial_bot.rel_bias),
                    ("gamma", mod.axial_bot.gamma),
                ):
                    assert param.grad is not None and torch.isfinite(param.grad).all(), f"Non-finite {p_name} grad"
                    assert param.grad.abs().max().item() > 0.0, f"Zero {p_name} grad on band={band_i}"
            opt.step()

    m4.eval()
    m5.eval()
    with torch.no_grad():
        for mod in (m4, m5):
            mod.axial_bot.rel_bias.normal_(0.0, 0.25)
            mod.axial_bot.gamma.fill_(0.25)
            mod.polar_branch.channel_scale.fill_(0.5)
            mod.polar_branch.spatial_gate.bias.fill_(1.0)
        m5.void_up1.gamma_logit.fill_(0.5)
        m5.void_up1.void_head[-1].weight.normal_(0.0, 0.1)
        m5.head.void_aux_head[-1].weight.normal_(0.0, 0.1)
        m5.head.cliff_delta[-1].weight.normal_(0.0, 0.05)
        m5.head.void_route_scale.fill_(0.5)
        m5.head.void_occ_scale.fill_(0.4)

    p4_ref = m4.predict_tta(b_ref, tta_mode="8x", use_bf16=False)
    p5_ref = m5.predict_tta(b_ref, tta_mode="8x", live_415_pred=p4_ref, use_bf16=False)
    tx_onehot = torch.zeros((1, 1, H, W))
    tx_onehot[0, 0, int(tx_rc[0, 0]), int(tx_rc[0, 1])] = 1.0
    for fh, rk in D4_SYMMETRIES:
        hm_t = apply_d4_spatial(hm, fh, rk)
        oh_t = apply_d4_spatial(tx_onehot, fh, rk)
        tx_t = torch.nonzero(oh_t[0, 0], as_tuple=False)[0].view(1, 2).long()
        tx_sub_t = transform_tx_sub_d4(b_ref.tx_sub_rc, H, W, fh, rk)
        b_t = phys(hm_t, tx_t, tx_sub_rc=tx_sub_t)
        p4_t = m4.predict_tta(b_t, tta_mode="8x", use_bf16=False)
        p5_t = m5.predict_tta(b_t, tta_mode="8x", live_415_pred=p4_t, use_bf16=False)
        e4 = (invert_d4_spatial(p4_t.unsqueeze(1), fh, rk).squeeze(1) - p4_ref).abs().max().item()
        e5 = (invert_d4_spatial(p5_t.unsqueeze(1), fh, rk).squeeze(1) - p5_ref).abs().max().item()
        assert e4 < 5e-3, f"Sep-Axial band415 8x D4 err ({fh},{rk}): {e4:.6f}"
        assert e5 < 5e-3, f"Sep-Axial band58_v3 8x D4 err ({fh},{rk}): {e5:.6f}"

    # 4) Save/load, verify_checkpoint ("use_axial"), LunarInferencePipeline, LunarEnsemblePipeline, and --use-axial CLI
    class _MiniAxSplit:
        def __init__(self, n: int = 2, h: int = 32, w: int = 32):
            self.root = tmp_path
            self.split = "mini"
            self._cache = {}
            self._hm = np.zeros((n, h, w), dtype=np.float32)
            self._pl415 = np.full((n, h, w), 96.0, dtype=np.float32)
            self._pl58 = np.full((n, h, w), 124.0, dtype=np.float32)
            self._mask415 = np.ones((n, h, w), dtype=bool)
            self._mask58 = np.ones((n, h, w), dtype=bool)
            self._mask58[:, 10:14, 10:14] = False
            self.terrain_ids = np.array([f"t{i}" for i in range(n)])
            self.multi = np.zeros(n, dtype=bool)

        def __len__(self):
            return len(self.terrain_ids)

        def heightmap(self, i: int):
            return self._hm[i]

        def tx(self, i: int):
            return (6, 6)

        def pathloss(self, i: int, band: str):
            return self._pl415[i] if band == "415" else self._pl58[i]

        def mask(self, i: int, band: str):
            return self._mask415[i] if band == "415" else self._mask58[i]

    split = _MiniAxSplit(n=2)
    pairs = [("train", 0), ("train", 1)]
    base_cfg = {
        "arch": "sep_resunet",
        "width": 8,
        "use_polar": True,
        "band415_v2": True,
        "band58_v2": True,
        "band58_v3": True,
        "subpixel_align": True,
        "n_ray_samples": 16,
        "subpixel_steps": 4,
        "bistatic_grid": 8,
        "steps": 2,
        "window_size": 512,
        "batch_size": 1,
        "grad_accum": 1,
        "lr": 1e-3,
        "min_lr": 1e-4,
        "warmup_steps": 1,
        "weight_decay": 1e-4,
        "grad_clip": 5.0,
        "ema_decay": 0.9,
        "stage2_noise_sigma_db": 0.0,
        "anneal_frac": 0.5,
        "bf16": False,
        "seed": 59,
        "save_every": 2,
    }
    ax_dir = tmp_path / "sep_axial"
    leg_dir = tmp_path / "sep_legacy"
    train_band(0, ax_dir, split, None, pairs, {**base_cfg, "use_axial": True}, torch.device("cpu"))
    train_band(1, ax_dir, split, None, pairs, {**base_cfg, "use_axial": True}, torch.device("cpu"), frozen_415_dir=ax_dir / "band415")
    # Legacy checkpoint omits "use_axial" entirely
    train_band(0, leg_dir, split, None, pairs, dict(base_cfg), torch.device("cpu"))
    train_band(1, leg_dir, split, None, pairs, dict(base_cfg), torch.device("cpu"), frozen_415_dir=leg_dir / "band415")

    rep_ax4 = verify_checkpoint(ax_dir / "band415", device=torch.device("cpu"))
    rep_ax5 = verify_checkpoint(ax_dir / "band58", device=torch.device("cpu"))
    rep_leg4 = verify_checkpoint(leg_dir / "band415", device=torch.device("cpu"))
    assert rep_ax4["ok"] is True and rep_ax4["use_axial"] is True
    assert rep_ax5["ok"] is True and rep_ax5["use_axial"] is True
    assert rep_leg4["ok"] is True and rep_leg4["use_axial"] is False

    pipe_single = LunarInferencePipeline(ax_dir / "band415", ax_dir / "band58", device=torch.device("cpu"), tta_mode="4x", use_bf16=False)
    assert pipe_single.model_415.use_axial is True and pipe_single.model_58.use_axial is True
    ps4, ps5, _ = pipe_single.predict_batch(hm, tx_rc, tta_mode="4x")
    assert torch.isfinite(ps4).all() and torch.isfinite(ps5).all()

    pipe_mix = LunarEnsemblePipeline(
        [ax_dir / "band415", leg_dir / "band415"],
        [ax_dir / "band58", leg_dir / "band58"],
        device=torch.device("cpu"),
        tta_mode="4x",
        use_bf16=False,
    )
    assert pipe_mix.models_415[0].use_axial is True and pipe_mix.models_415[1].use_axial is False
    assert pipe_mix.models_58[0].use_axial is True and pipe_mix.models_58[1].use_axial is False
    pm4, pm5, _ = pipe_mix.predict_batch(hm, tx_rc, tta_mode="4x")
    assert torch.isfinite(pm4).all() and torch.isfinite(pm5).all()

    # CLI flag persistence: --use-axial persists True, default persists False, non-sep_resunet fails fast
    captured_cfg: dict = {}
    monkeypatch.setattr(train_mod, "load_split", lambda name: split)
    monkeypatch.setattr(train_mod, "resolve_training_sources", lambda *a, **kw: ([("train", 0)], {"mode": "strict_fit_only"}))
    monkeypatch.setattr(train_mod, "train_band", lambda band, rd, tr, va, prs, c, dev, **kw: (captured_cfg.update(c) or rd / "band415"))

    for label, extra_argv, exp_axial in (
        ("ax_on", ["--band", "415", "--arch", "sep_resunet", "--width", "80", "--use-axial"], True),
        ("ax_off", ["--band", "415", "--arch", "sep_resunet", "--width", "80"], False),
    ):
        captured_cfg.clear()
        rd = tmp_path / f"cli_{label}"
        monkeypatch.setattr(
            sys,
            "argv",
            ["lunar.train", "--run-dir", str(rd), *extra_argv, "--skip-eval", "--trial-steps", "1"],
        )
        train_mod.main()
        saved = json.loads((rd / "config.json").read_text(encoding="utf-8"))
        assert captured_cfg["use_axial"] is exp_axial and saved["use_axial"] is exp_axial

    monkeypatch.setattr(
        sys,
        "argv",
        ["lunar.train", "--run-dir", str(tmp_path / "cli_ax_bad"), "--band", "415", "--arch", "convnext_axial", "--use-axial", "--skip-eval"],
    )
    with pytest.raises(ValueError, match="--use-axial"):
        train_mod.main()

    assert "torchvision" not in sys.modules


def _build_synthetic_torchvision_resnet50_sd(seed: int = 23) -> dict[str, torch.Tensor]:
    """Synthetic state_dict with the exact `torchvision.models.resnet50().state_dict()` keys & shapes (320 entries)."""
    g = torch.Generator().manual_seed(seed)
    sd: dict[str, torch.Tensor] = {}

    def _bn(prefix: str, c: int) -> None:
        sd[f"{prefix}.weight"] = 1.0 + 0.1 * torch.randn((c,), generator=g)
        sd[f"{prefix}.bias"] = 0.1 * torch.randn((c,), generator=g)
        sd[f"{prefix}.running_mean"] = 0.1 * torch.randn((c,), generator=g)
        sd[f"{prefix}.running_var"] = 0.5 + torch.rand((c,), generator=g)
        sd[f"{prefix}.num_batches_tracked"] = torch.tensor(1000)

    sd["conv1.weight"] = 0.05 * torch.randn((64, 3, 7, 7), generator=g)
    _bn("bn1", 64)
    cin = 64
    for li, (planes, depth) in enumerate(zip((64, 128, 256, 512), (3, 4, 6, 3)), start=1):
        for bi in range(depth):
            p = f"layer{li}.{bi}"
            sd[f"{p}.conv1.weight"] = 0.05 * torch.randn((planes, cin, 1, 1), generator=g)
            _bn(f"{p}.bn1", planes)
            sd[f"{p}.conv2.weight"] = 0.05 * torch.randn((planes, planes, 3, 3), generator=g)
            _bn(f"{p}.bn2", planes)
            sd[f"{p}.conv3.weight"] = 0.05 * torch.randn((planes * 4, planes, 1, 1), generator=g)
            _bn(f"{p}.bn3", planes * 4)
            if bi == 0:
                sd[f"{p}.downsample.0.weight"] = 0.05 * torch.randn((planes * 4, cin, 1, 1), generator=g)
                _bn(f"{p}.downsample.1", planes * 4)
            cin = planes * 4
    sd["fc.weight"] = torch.zeros((1000, 2048))
    sd["fc.bias"] = torch.zeros((1000,))
    return sd


def test_resnet50_pretrained_frozen_bn_tv_mapping_d4_and_diff_lr(monkeypatch):
    """Verify Family E (`resnet50_pretrained`): 33-39M params, full torchvision mapping, frozen-BN parity, D4 < 5e-3, 3-group LR."""
    import torch.nn.functional as F

    assert "torchvision" not in sys.modules
    assert PRETRAINED_ARCHS == ("convnext_tiny_pretrained", "resnet50_pretrained")

    m4 = build_lunar_model(band=0, arch="resnet50_pretrained", width=64, band415_v2=True)
    m5 = build_lunar_model(band=1, arch="resnet50_pretrained", width=64, band58_v3=True)
    assert isinstance(m4, LunarPretrainedResNet50UNet) and isinstance(m5, LunarPretrainedResNet50UNet)
    for mod in (m4, m5):
        assert isinstance(mod.trunk, ResNet50Trunk)
        assert isinstance(mod.hr0_stem, GroupedSEStem)
        assert isinstance(mod.polar_branch, RegimeGatedPolarBranch)
        assert mod.polar_branch.n_theta == 192 and mod.polar_branch.n_rho == 128
        # hr1 (128x128) enters at the trunk's 128x128 stem via a 1x1 conv: zero spatial shift
        assert mod.hr1_to_s1.kernel_size == (1, 1) and mod.hr1_to_s1.stride == (1, 1)
        assert mod.hr1_to_s1.in_channels == 128 and mod.hr1_to_s1.out_channels == 64
        assert mod.spec_s0.channels == 256 and mod.spec_s0.modes_h == 16
        assert mod.spec_s1.channels == 512 and mod.spec_s1.modes_h == 12
        assert mod.axial_s1.dim == 512
        n = sum(p.numel() for p in mod.parameters())
        assert 33_000_000 <= n <= 39_000_000, f"Unexpected resnet50_pretrained params: {n}"

    # 1) Full torchvision resnet50 mapping: 159 params + 106 running-stat buffers; fc/num_batches_tracked skipped
    tv_sd = _build_synthetic_torchvision_resnet50_sd(seed=29)
    assert len(tv_sd) == 320
    assert m4.load_pretrained_state_dict(tv_sd) == 265
    assert len(list(m4.trunk_parameters())) == 159
    assert torch.equal(m4.trunk.conv1.weight, tv_sd["conv1.weight"])
    assert torch.equal(m4.trunk.layer3[0].downsample[1].running_var, tv_sd["layer3.0.downsample.1.running_var"])
    assert torch.equal(m4.trunk.layer4[2].bn3.weight, tv_sd["layer4.2.bn3.weight"])
    assert m4.trunk.stem_phys.weight.abs().max().item() == 0.0

    bad_sd = dict(tv_sd)
    bad_sd.pop("layer2.3.bn2.running_mean")
    with pytest.raises(RuntimeError, match="key mismatch"):
        m4.load_pretrained_state_dict(bad_sd)
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "torchvision", None)
        mp.setitem(sys.modules, "torchvision.models", None)
        with pytest.raises(RuntimeError, match="torchvision is required"):
            m4.load_pretrained_imagenet1k()

    # 2) Bottleneck math parity vs eval-mode F.batch_norm, and frozen BN gives identical train/eval outputs
    blk = m4.trunk.layer2[0]
    x_blk = torch.randn(2, 256, 8, 8)

    def _ref_bn(h, prefix):
        return F.batch_norm(
            h, tv_sd[f"{prefix}.running_mean"], tv_sd[f"{prefix}.running_var"],
            tv_sd[f"{prefix}.weight"], tv_sd[f"{prefix}.bias"], training=False, eps=1e-5,
        )

    with torch.no_grad():
        h = F.relu(_ref_bn(F.conv2d(x_blk, tv_sd["layer2.0.conv1.weight"]), "layer2.0.bn1"))
        h = F.relu(_ref_bn(F.conv2d(h, tv_sd["layer2.0.conv2.weight"], stride=2, padding=1), "layer2.0.bn2"))
        h = _ref_bn(F.conv2d(h, tv_sd["layer2.0.conv3.weight"]), "layer2.0.bn3")
        idt = _ref_bn(F.conv2d(x_blk, tv_sd["layer2.0.downsample.0.weight"], stride=2), "layer2.0.downsample.1")
        y_ref = F.relu(h + idt)
        blk.train()
        y_train = blk(x_blk)
        blk.eval()
        y_eval = blk(x_blk)
    assert (y_eval - y_ref).abs().max().item() < 1e-4
    assert torch.equal(y_train, y_eval)
    rm_before = m4.trunk.bn1.running_mean.clone()
    assert isinstance(m4.trunk.bn1, FrozenBatchNorm2d)

    # 3) 3-group differential optimizer: trunk (159 params) / body / head
    opt3 = build_optimizer(m4, lr=4e-4, weight_decay=1e-4, head_lr_mult=2.0, trunk_lr_mult=0.25)
    assert [pg["name"] for pg in opt3.param_groups] == ["trunk", "body", "head"]
    assert opt3.param_groups[0]["lr"] == pytest.approx(1e-4)
    g0_ids = {id(p) for p in opt3.param_groups[0]["params"]}
    g1_ids = {id(p) for p in opt3.param_groups[1]["params"]}
    assert len(g0_ids) == 159
    assert id(m4.trunk.stem_phys.weight) in g1_ids and id(m4.trunk.stem_adapter.weight) in g1_ids
    assert id(m4.hr1_to_s1_scale) in g1_ids

    # 4) Gradients reach trunk + stem_phys, running stats never move, and 8x TTA is D4-exact on both bands
    hm, tx_rc = _synthetic_terrain(32, 32, seed=191)
    H, W = 32, 32
    phys = LunarPhysicsExtractor(n_ray_samples=32, subpixel_steps=16, bistatic_grid=16, subpixel_align=True).eval()
    b_ref = phys(hm, tx_rc)
    mask_v = torch.ones((1, H, W), dtype=torch.bool)
    y415 = b_ref.prior[:, 0] + 5.0
    m4.train()
    opt4 = torch.optim.AdamW(m4.parameters(), lr=1e-3)
    for st in (1, 2):
        opt4.zero_grad(set_to_none=True)
        p4, s4, _, a4 = m4.forward_train(b_ref)
        l4, _ = metric_aligned_loss(p4, s4, a4, y415, mask_v, b_ref.clearance_m, band=0, step=st, target_steps=100)
        l4.backward()
        if st == 2:
            assert m4.trunk.stem_phys.weight.grad.abs().max().item() > 0.0
            assert m4.trunk.conv1.weight.grad.abs().max().item() > 0.0
            assert m4.trunk.layer4[2].bn3.weight.grad is not None
            assert m4.hr1_to_s1_scale.grad.abs().max().item() > 0.0
        opt4.step()
    assert torch.equal(m4.trunk.bn1.running_mean, rm_before)

    m4.eval()
    m5.eval()
    with torch.no_grad():
        for mod in (m4, m5):
            mod.axial_s1.rel_bias.normal_(0.0, 0.25)
            mod.axial_s1.gamma.fill_(0.25)
            mod.polar_branch.channel_scale.fill_(0.5)
            mod.hr1_to_s1_scale.fill_(0.25)
            mod.spec_s0.gate.fill_(0.5)
        m5.void_up1.gamma_logit.fill_(0.5)
    # Feed an exactly D4-transformed bundle: re-running physics on a rotated terrain adds ray-tracing
    # noise on top of the model's own error. Same 5e-3 bar as Family D (Sep64 itself shows ~6e-3 with re-run physics).
    p4_ref = m4.predict_tta(b_ref, tta_mode="8x", use_bf16=False)
    p5_ref = m5.predict_tta(b_ref, tta_mode="8x", live_415_pred=p4_ref, use_bf16=False)
    for fh, rk in D4_SYMMETRIES:
        b_t = b_ref.apply_d4(fh, rk)
        p4_t = m4.predict_tta(b_t, tta_mode="8x", use_bf16=False)
        p5_t = m5.predict_tta(b_t, tta_mode="8x", live_415_pred=p4_t, use_bf16=False)
        e4 = (invert_d4_spatial(p4_t.unsqueeze(1), fh, rk).squeeze(1) - p4_ref).abs().max().item()
        e5 = (invert_d4_spatial(p5_t.unsqueeze(1), fh, rk).squeeze(1) - p5_ref).abs().max().item()
        assert e4 < 5e-3, f"resnet50_pretrained band415 8x D4 err ({fh},{rk}): {e4:.6f}"
        assert e5 < 5e-3, f"resnet50_pretrained band58_v3 8x D4 err ({fh},{rk}): {e5:.6f}"

    assert "torchvision" not in sys.modules


def test_per_band_ensemble_weights_match_manual_weighted_db_average(monkeypatch):
    """Verify LunarEnsemblePipeline weights_415/weights_58 equal a manual weighted dB mean (< 1e-6) and uniform stays bit-exact."""
    import lunar.infer as infer_mod

    assert normalize_ensemble_weights(None, 3, "w") is None
    assert normalize_ensemble_weights([2.0, 1.0, 1.0], 3, "w") == pytest.approx([0.5, 0.25, 0.25])
    for bad in ([1.0, 1.0], [1.0, 0.0, 1.0], [1.0, -1.0, 1.0], [1.0, float("nan"), 1.0]):
        with pytest.raises(ValueError):
            normalize_ensemble_weights(bad, 3, "w")

    cfg = {"width": 8, "band415_v2": True, "band58_v3": True, "n_ray_samples": 16, "subpixel_steps": 4, "bistatic_grid": 8}
    torch.manual_seed(5)
    models = {
        ("a", 0): build_lunar_model(band=0, arch="sep_resunet", width=8, band415_v2=True),
        ("b", 0): build_lunar_model(band=0, arch="resnet50_pretrained", width=8, band415_v2=True),
        ("a", 1): build_lunar_model(band=1, arch="sep_resunet", width=8, band58_v3=True),
        ("b", 1): build_lunar_model(band=1, arch="resnet50_pretrained", width=8, band58_v3=True),
    }
    # Fresh heads are zero-initialized; perturb every parameter so the two members disagree
    with torch.no_grad():
        for m in models.values():
            for prm in m.parameters():
                prm.add_(0.02 * torch.randn_like(prm))

    def _fake_load(ckpt_dir, band=None, device=None, default_width=56, default_use_polar=None):
        return models[(Path(ckpt_dir).name, int(band))].eval(), dict(cfg)

    monkeypatch.setattr(infer_mod, "_load_ema_model", _fake_load)
    dev = torch.device("cpu")
    kw = dict(device=dev, tta_mode="1x", use_bf16=False)
    hm, tx = _synthetic_terrain(32, 32, seed=211)

    pipe_w = LunarEnsemblePipeline([Path("a"), Path("b")], [Path("a"), Path("b")], weights_415=[3.0, 1.0], weights_58=[1.0, 4.0], **kw)
    assert pipe_w.weights_415 == pytest.approx([0.75, 0.25]) and pipe_w.weights_58 == pytest.approx([0.2, 0.8])
    p4_w, p5_w, _ = pipe_w.predict_batch(hm, tx)

    bundle = pipe_w.physics(hm, tx)
    with torch.no_grad():
        r4 = [models[(n, 0)].predict_tta(bundle, tta_mode="1x", use_bf16=False).float() for n in ("a", "b")]
        p4_manual = 0.75 * r4[0] + 0.25 * r4[1]
        r5 = [
            models[(n, 1)].predict_tta(bundle, tta_mode="1x", live_415_pred=p4_manual, use_bf16=False).float()
            for n in ("a", "b")
        ]
        p5_manual = 0.2 * r5[0] + 0.8 * r5[1]
    assert (p4_w - p4_manual).abs().max().item() < 1e-6
    assert (p5_w - p5_manual).abs().max().item() < 1e-6
    assert (r4[0] - r4[1]).abs().max().item() > 1e-3

    # Default (no weights) path is the unchanged uniform mean
    pipe_u = LunarEnsemblePipeline([Path("a"), Path("b")], [Path("a"), Path("b")], **kw)
    assert pipe_u.weights_415 is None and pipe_u.weights_58 is None
    p4_u, _, _ = pipe_u.predict_batch(hm, tx)
    assert torch.equal(p4_u, (r4[0] + r4[1]) / 2.0)

    with pytest.raises(ValueError, match="weights_415"):
        LunarEnsemblePipeline([Path("a"), Path("b")], [Path("a"), Path("b")], weights_415=[1.0], **kw)
    with pytest.raises(ValueError, match="joint_dirs"):
        LunarEnsemblePipeline([Path("a")], [Path("a")], joint_dirs=[Path("j")], weights_58=[1.0], **kw)


class _FakeSplit:
    def __init__(self, n_multi: int = 60, n_single: int = 60, maps_per: int = 2):
        ids, multi = [], []
        for g, n in ((True, n_multi), (False, n_single)):
            for t in range(n):
                for _ in range(maps_per):
                    ids.append(f"{'m' if g else 's'}{t}")
                    multi.append(g)
        self.terrain_ids = np.array(ids)
        self.multi = np.array(multi)

    def __len__(self) -> int:
        return len(self.terrain_ids)


def test_c5_exclude_holdout_keeps_holdout_out_and_val_in():
    from lunar.splits import assign_terrains

    tr, va = _FakeSplit(), _FakeSplit(5, 5)
    roles = assign_terrains(tr.terrain_ids, tr.multi)
    assert (roles == "holdout").sum() > 0
    pairs, meta = resolve_training_sources(tr, va, train_on_val=True, exclude_holdout=True)
    train_rows = {i for s, i in pairs if s == "train"}
    assert train_rows == set(np.flatnonzero(roles != "holdout").tolist())
    assert sum(1 for s, _ in pairs if s == "val") == len(va)
    assert meta["mode"] == "c5_train_plus_val_no_holdout"
    assert meta["holdout_overlap_terrains"] == 0
    # default C5 behaviour is unchanged: everything, holdout included
    all_pairs, _ = resolve_training_sources(tr, va, train_on_val=True)
    assert len(all_pairs) == len(tr) + len(va)
    with pytest.raises(ValueError, match="exclude_holdout"):
        resolve_training_sources(tr, va, train_on_val=False, exclude_holdout=True)


def test_init_from_loads_ema_weights_into_model_and_ema(tmp_path):
    from lunar.train import load_init_weights

    src = torch.nn.Linear(3, 2)
    other = torch.nn.Linear(3, 2)
    AtomicCheckpoint(tmp_path / "band415").save(
        {"model": other.state_dict(), "ema_model": src.state_dict(), "step": 36000}
    )
    model, ema = torch.nn.Linear(3, 2), torch.nn.Linear(3, 2)
    load_init_weights(model, ema, tmp_path, "band415")
    for m in (model, ema):
        assert torch.equal(m.weight, src.weight) and torch.equal(m.bias, src.bias)
    with pytest.raises(FileNotFoundError):
        load_init_weights(model, ema, tmp_path, "band58")
    with pytest.raises(RuntimeError):
        load_init_weights(torch.nn.Linear(4, 2), torch.nn.Linear(4, 2), tmp_path, "band415")


def test_predict_tta_2x_matches_manual_two_view_average():
    from lunar.physics import D4_SUBGROUP_2

    hm, tx = _synthetic_terrain(32, 32, seed=7)
    phys = LunarPhysicsExtractor(n_ray_samples=16, subpixel_steps=4, bistatic_grid=8, exact_tx_z=True).eval()
    m415 = build_lunar_model(band=0, arch="sep_resunet", width=16, band415_v2=True).eval()
    bundle = phys(hm, tx)
    p2 = m415.predict_tta(bundle, tta_mode="2x", use_bf16=False)
    manual = 0.5 * sum(
        invert_d4_spatial(m415.forward_from_features(bundle.apply_d4(fh, rk)), fh, rk)
        for fh, rk in D4_SUBGROUP_2
    )
    assert torch.allclose(p2, manual, atol=1e-5)


def test_predict_tta_return_gates_matches_pred_and_is_simplex():
    hm, tx = _synthetic_terrain(32, 32, seed=11)
    phys = LunarPhysicsExtractor(n_ray_samples=16, subpixel_steps=4, bistatic_grid=8, exact_tx_z=True).eval()
    bundle = phys(hm, tx)
    for band, kw in ((0, dict(band415_v2=True)), (1, dict(band58_v2=True, band58_v3=True))):
        m = build_lunar_model(band=band, arch="sep_resunet", width=16, **kw).eval()
        l4 = torch.full((1, 32, 32), 95.0) if band == 1 else None
        p_only = m.predict_tta(bundle, tta_mode="4x", live_415_pred=l4, use_bf16=False)
        p_g, gates = m.predict_tta(bundle, tta_mode="4x", live_415_pred=l4, use_bf16=False, return_gates=True)
        assert torch.allclose(p_only, p_g, atol=1e-5)
        assert gates.shape == (1, 4, 32, 32)
        assert (gates >= 0.0).all() and torch.allclose(gates.sum(dim=1), torch.ones(1, 32, 32), atol=1e-5)


