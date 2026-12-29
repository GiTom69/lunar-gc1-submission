"""GC-1 final submission predictor for the organizers' run_submission.py (final_submission/ in their repo).

Shipped as <Team>_code/code/predictor.py next to the lunar/ package; weights live in <Team>_code/weights/ and the
ensemble (members, per-band weights, TTA) in ensemble.json next to this file.

    python run_submission.py --split val --data-root <data dir> --predictor code/predictor.py --out outputs/val
        [--opt tta=4x] [--opt bf16=1]

predict() keeps no state between calls: every call recomputes the physics features from the heightmap, and a
5.8 GHz call recomputes the 415 MHz prediction it conditions on.
"""

import json
import os
import sys
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lunar.infer import LunarEnsemblePipeline  # noqa: E402

PKG = os.path.dirname(HERE)


class Predictor:
    def __init__(self, metadata, device, ensemble="ensemble.json", tta=None, bf16="1", **options):
        cfg = json.load(open(os.path.join(HERE, ensemble)))
        self.device = torch.device(device)
        self.tta = tta or cfg["tta"]
        band_dirs = {
            b: [os.path.join(PKG, "weights", m, f"band{b}") for m in cfg.get(f"members_{b}", cfg.get("members", []))]
            for b in ("415", "58")
        }
        self.pipe = LunarEnsemblePipeline(
            ckpt_415_dirs=band_dirs["415"], ckpt_58_dirs=band_dirs["58"], device=self.device, tta_mode=self.tta,
            use_bf16=bf16 not in ("0", "false", "False"),
            weights_415=cfg["weights_415"], weights_58=cfg["weights_58"])
        self.tx_z_mismatches = 0

    @torch.inference_mode()
    def predict(self, sample, band):
        hm = torch.from_numpy(sample["heightmap"]).to(self.device)[None, None]
        r, c = sample["tx_row"], sample["tx_col"]
        # The physics features place the TX at the simulator's rule floor(hm[row + 1, col] + 3), which reproduces
        # the organizers' tx_z_m on every train and val row; flag it if a test row ever disagrees.
        if abs(np.floor(sample["heightmap"][min(r + 1, 255), c] + 3.0) - sample["tx_z_m"]) > 1e-3:
            self.tx_z_mismatches += 1
            if self.tx_z_mismatches == 1:
                warnings.warn(f"{sample['sample_id']}: tx_z_m {sample['tx_z_m']} differs from the exact-TX-z rule")
        tx_rc = torch.tensor([[r, c]], dtype=torch.long, device=self.device)
        bundle = self.pipe.physics(hm, tx_rc)
        p415 = self.pipe._predict_415_from_bundle(bundle, self.tta)
        out = p415 if band == "415" else self.pipe._predict_58_from_bundle(bundle, self.tta, p415)
        return out.float().squeeze()
