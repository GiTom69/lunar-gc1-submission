"""Terrain-level roles inside the official train split: fit / dev / holdout.

- dev (8% of terrains): what we tune and early-stop on.
- holdout (8%, locked): touched only at milestone reviews and for final ensemble selection.
- val (the organizers' split): reported on every run, never tuned on.
Roles come from a salted hash of terrain_id, stratified by Tx group, so every teammate gets
the same split without sharing a file, and the split can't drift as code changes.
"""

import hashlib

import numpy as np

SALT = "lunar-gc1/2026-10-20"
DEV_FRAC = 0.08
HOLDOUT_FRAC = 0.08


def _rank_key(terrain_id: str) -> str:
    return hashlib.sha1(f"{SALT}:{terrain_id}".encode()).hexdigest()


def assign_terrains(terrain_ids, multi) -> np.ndarray:
    """Role ('fit', 'dev' or 'holdout') for every row, constant within a terrain."""
    terrain_ids = np.asarray(terrain_ids).astype(str)
    multi = np.asarray(multi, bool)
    roles = {}
    for group in (True, False):
        uniq = sorted(set(terrain_ids[multi == group]), key=_rank_key)
        k_dev = round(DEV_FRAC * len(uniq))
        k_hold = round(HOLDOUT_FRAC * len(uniq))
        for j, t in enumerate(uniq):
            roles[t] = "dev" if j < k_dev else "holdout" if j < k_dev + k_hold else "fit"
    return np.array([roles[t] for t in terrain_ids])
