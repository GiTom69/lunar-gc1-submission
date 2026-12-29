"""Smoke tests for the organizers' run_submission.py Predictor entry point (`code/predictor.py`)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from lunar.models import LunarSepResUNet


def _load_predictor_module():
    pred_path = Path(__file__).resolve().parents[1] / "code" / "predictor.py"
    spec = importlib.util.spec_from_file_location("submission_predictor_under_test", pred_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _save_tiny_ckpt(band_dir: Path, band: int) -> None:
    band_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "arch": "sep_resunet",
        "width": 8,
        "use_polar": True,
        "use_axial": False,
        "band415_v2": band == 0,
        "band58_v2": band == 1,
        "band58_v3": band == 1,
        "subpixel_align": False,
        "exact_tx_z": True,
        "n_ray_samples": 16,
        "subpixel_steps": 4,
        "bistatic_grid": 8,
    }
    model = LunarSepResUNet(
        band=band,
        width=8,
        use_polar=True,
        band415_v2=(band == 0),
        band58_v2=(band == 1),
        band58_v3=(band == 1),
    ).eval()
    weights_path = band_dir / "weights.pt"
    torch.save({"config": cfg, "band": band, "model": model.state_dict()}, weights_path)
    sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    (band_dir / "checkpoint.json").write_text(
        json.dumps({"file": "weights.pt", "sha256": sha, "step": 1}, indent=1),
        encoding="utf-8",
    )


def test_predictor_loads_relative_weights_and_checks_tx_z(tmp_path: Path, monkeypatch):
    mod = _load_predictor_module()
    _save_tiny_ckpt(tmp_path / "weights" / "tiny-m0" / "band415", band=0)
    _save_tiny_ckpt(tmp_path / "weights" / "tiny-m0" / "band58", band=1)

    ens_path = tmp_path / "code" / "ensemble.json"
    ens_path.parent.mkdir(parents=True, exist_ok=True)
    ens_path.write_text(
        json.dumps(
            {
                "members_415": ["tiny-m0"],
                "members_58": ["tiny-m0"],
                "weights_415": [1.0],
                "weights_58": [1.0],
                "tta": "1x",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(mod, "HERE", str(ens_path.parent))
    monkeypatch.setattr(mod, "PKG", str(tmp_path))

    predictor = mod.Predictor(metadata={}, device="cpu", bf16="0")

    hm = np.linspace(0.0, 12.0, 256 * 256, dtype=np.float32).reshape(256, 256)
    r, c = 64, 96
    exact_tx_z = float(np.floor(hm[r + 1, c] + 3.0))
    sample = {
        "sample_id": "00001_00",
        "terrain_id": "00001",
        "heightmap": hm,
        "tx_row": r,
        "tx_col": c,
        "tx_z_m": exact_tx_z,
        "tx_agl_m": exact_tx_z - float(hm[r, c]),
    }

    out_415 = predictor.predict(sample, "415")
    out_58 = predictor.predict(sample, "58")
    assert out_415.shape == (256, 256) and out_415.dtype == torch.float32
    assert out_58.shape == (256, 256) and out_58.dtype == torch.float32
    assert torch.isfinite(out_415).all() and torch.isfinite(out_58).all()
    assert predictor.tx_z_mismatches == 0

    bad_sample = dict(sample, tx_z_m=exact_tx_z + 1.5)
    with pytest.warns(UserWarning, match="differs from the exact-TX-z rule"):
        predictor.predict(bad_sample, "415")
    assert predictor.tx_z_mismatches == 1
