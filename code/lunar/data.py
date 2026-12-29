"""Read the Kaggle consolidated layout (<split>_index.csv, <split>_<field>.npy) without a framework.

Arrays are memory-mapped; train targets are 3.4 GB per band.
"""

import csv
import os
from pathlib import Path

import numpy as np

GRID = (256, 256)


def data_root() -> Path:
    return Path(os.environ.get("LUNAR_DATA", "./data"))


class Split:
    def __init__(self, split, root=None):
        self.root = Path(root) if root is not None else data_root()
        self.split = split
        with open(self.root / f"{split}_index.csv", newline="") as f:
            self.rows = list(csv.DictReader(f))
        self.terrain_ids = np.array([r["terrain_id"] for r in self.rows])
        self.multi = np.array([r["group"] == "multi" for r in self.rows])
        self._cache = {}

    def __len__(self):
        return len(self.rows)

    def _arr(self, field):
        if field not in self._cache:
            self._cache[field] = np.load(self.root / f"{self.split}_{field}.npy", mmap_mode="r")
        return self._cache[field]

    def heightmap(self, i):
        return np.asarray(self._arr("hm")[int(self.rows[i]["hm_row"])], dtype=np.float32)

    def tx(self, i):
        return int(self.rows[i]["tx_row"]), int(self.rows[i]["tx_col"])

    def pathloss(self, i, band):
        return np.asarray(self._arr(f"pl{band}")[i], dtype=np.float32)

    def mask(self, i, band):
        return np.unpackbits(np.asarray(self._arr(f"mask{band}")[i])).reshape(GRID).astype(bool)

    def sample(self, i, band):
        return self.heightmap(i), self.tx(i), self.pathloss(i, band), self.mask(i, band)


def load_split(split, root=None) -> Split:
    return Split(split, root)
