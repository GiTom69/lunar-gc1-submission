"""Uncertainty for the official metric: pooled masked RMSE with terrain-level bootstrap.

The test score pools squared error over all valid pixels (score_submission.py), and maps that
share a terrain have correlated errors, so resampling must draw whole terrains, not maps.
Inputs are per-map sums: se = sum of squared dB error over valid pixels, n = valid-pixel count.
"""

import numpy as np


def pooled_rmse(se, n) -> float:
    return float(np.sqrt(np.sum(se) / np.sum(n)))


def _terrain_sums(terrain_ids, *per_map):
    _, inv = np.unique(np.asarray(terrain_ids), return_inverse=True)
    k = inv.max() + 1
    return [np.bincount(inv, weights=np.asarray(a, dtype=np.float64), minlength=k) for a in per_map]


def _draws(k, n_boot, seed):
    rng = np.random.default_rng(seed)
    # counts[b, t] = how many times terrain t is drawn in replicate b
    return np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(n_boot)])


def terrain_bootstrap(se, n, terrain_ids, n_boot=2000, seed=0, alpha=0.05):
    """Pooled RMSE and its (1 - alpha) percentile CI, resampling terrains."""
    se_t, n_t = _terrain_sums(terrain_ids, se, n)
    w = _draws(len(se_t), n_boot, seed)
    boot = np.sqrt((w @ se_t) / (w @ n_t))
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return pooled_rmse(se, n), float(lo), float(hi)


def paired_bootstrap(se_a, se_b, n, terrain_ids, n_boot=2000, seed=0, alpha=0.05):
    """RMSE(A) - RMSE(B) with a paired terrain-bootstrap CI; positive means B is better."""
    se_a_t, se_b_t, n_t = _terrain_sums(terrain_ids, se_a, se_b, n)
    w = _draws(len(n_t), n_boot, seed)
    boot = np.sqrt((w @ se_a_t) / (w @ n_t)) - np.sqrt((w @ se_b_t) / (w @ n_t))
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return pooled_rmse(se_a, n) - pooled_rmse(se_b, n), float(lo), float(hi)
