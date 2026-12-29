"""Scoring that mirrors the organizers' stated metric: RMSE in dB over valid (ray-traced) pixels.

The official script isn't released yet, and it's unspecified whether RMSE is pooled over all
valid test pixels or averaged per map, so both are provided. Replace this module with the
official script, or test it against that script, once it's available.
"""

import numpy as np

# 5.8 GHz gap-fill value where the ray tracer failed: a placeholder, not physics.
PLACEHOLDER_DB = 145.0


def _validate(pred, target, mask):
    pred, target, mask = (np.asarray(a) for a in (pred, target, mask))
    if not (pred.shape == target.shape == mask.shape):
        raise ValueError(f"shape mismatch: pred {pred.shape}, target {target.shape}, mask {mask.shape}")
    valid = mask.astype(bool)
    if not valid.any():
        raise ValueError("mask has no valid pixels")
    return pred.astype(np.float64), target.astype(np.float64), valid


def masked_rmse(pred, target, mask) -> float:
    """RMSE pooled over every valid pixel in the input (one map or a batch)."""
    pred, target, valid = _validate(pred, target, mask)
    err = pred[valid] - target[valid]
    return float(np.sqrt(np.mean(err**2)))


def per_map_rmse(pred, target, mask) -> np.ndarray:
    """RMSE for each map in a (N, H, W) batch, over that map's valid pixels."""
    pred, target, valid = _validate(pred, target, mask)
    if pred.ndim != 3:
        raise ValueError(f"expected (N, H, W), got {pred.shape}")
    sq = np.where(valid, (pred - target) ** 2, 0.0)
    counts = valid.sum(axis=(1, 2))
    if (counts == 0).any():
        raise ValueError("a map has no valid pixels")
    return np.sqrt(sq.sum(axis=(1, 2)) / counts)


def combined_score(rmse_415: float, rmse_5800: float) -> float:
    """Local 50/50 proxy for the official ranking, which normalizes across teams."""
    return 0.5 * (rmse_415 + rmse_5800)
