# GiTom69: Simulator-Physics Cascade Ensemble (Sep64-Polar + Pretrained ConvNeXt-Tiny)

Final submission repository for the [ICASSP 2027 SP Grand Challenge GC-1: First Lunar Pathloss Radio Map Prediction](https://lunarradiomapchallenge.github.io/).

## Method

We model lunar radio pathloss at 415 MHz and 5.775 GHz ("5.8 GHz") with a stateless, two-stage physics-feature neural cascade (`415 MHz -> 5.8 GHz`) computed on-the-fly on GPU inside `Predictor.predict`. From the raw 256×256 heightmap and transmitter pixel `(tx_row, tx_col)`, `LunarPhysicsExtractor` derives the simulator-exact transmitter elevation `tx_z = floor(hm[tx_row + 1, tx_col] + 3)` (verified across all 28,050 train+val maps and cross-checked against `sample["tx_z_m"]`), free-space pathloss (FSPL) priors, 128-step uniform ray clearance, ITU-R P.2040 10 m lossy regolith slab transmission loss at 415 MHz, subpixel dual-triangle grazing lit fractions, 3D ground-bounce specular features, and two-bounce crater-wall radiosity proxies.

Two complementary architecture families consume these hoisted physics features:
1. **`Sep64-Polar` (`LunarSepResUNet`, width 64):** a residual SE-UNet with full-spectrum 2D Fourier mixing, a TX-centric polar radial-scan branch (`RegimeGatedPolarBranch`), and a 4-regime mixture-of-experts head (`FourRegimeMoEHead`: LOS, broad grazing, knife grazing, deep shadow).
2. **`ConvNeXt-Tiny-PT` (`LunarPretrainedConvNeXtUNet`):** an ImageNet-1K pretrained ConvNeXt-Tiny trunk coupled to a grouped SE physics stem, polar branch, stride-8 D4-symmetric axial attention + FFT context, and void-gated decoder upsampling (`BifurcatedKnifeHead` on 5.8 GHz anchored on `pred_415 + 22.87 dB`).

All models are trained purely with masked pooled dB MSE (with auxiliary regime/void supervision cosine-annealed to zero over the final 15% of training) and evaluated with 4-view dihedral test-time augmentation (`4x` D4 TTA) in bfloat16 autocast. For 415 MHz we blend two seeds of `Sep64-Polar` and two seeds of `ConvNeXt-Tiny-PT` with weights `[0.20, 0.20, 0.30, 0.30]`; for 5.8 GHz we recompute the 415 MHz ensemble prediction from scratch (zero cross-call state) and blend two seeds of `ConvNeXt-Tiny-PT` with weights `[0.50, 0.50]`.

**References:** Torrado et al., *RadioLunaDiff*, ICASSP 2026; Levie et al., *RadioUNet*, IEEE TWC 2021; Hoydis et al., *Sionna*, 2022; Liu et al., *A ConvNet for the 2020s*, CVPR 2022; ITU-R P.2040-3.

## Repository layout

| Path | Contents |
| --- | --- |
| `code/predictor.py` | Organizers' `run_submission.py` entry point (`Predictor` class, zero `--opt` flags needed) |
| `code/lunar/` | Pure-PyTorch inference & training library (physics, models, TTA ensemble, trainer, splits, metrics) |
| `code/ensemble.json` | Frozen ensemble member list, per-band blend weights, TTA mode, and checkpoint SHA-256 hashes |
| `code/train.sh` | End-to-end training script reproducing all 6 shipped checkpoints from scratch |
| `weights/` | SHA-256 manifests (`checkpoint.json`) for the 6 EMA checkpoints (`*.pt` binaries hosted via GitHub Releases) |
| `outputs/{val,test}/` | Certified `runtime.json` and `run_info.json` from unmodified `run_submission.py` |
| `tests/` | CPU unit tests covering physics features, models, losses, splits, metrics, and `Predictor` |

## Pretrained submission weights

The six shipped EMA checkpoints total `628.76 MiB` (`582.86 MiB` zipped; four `ConvNeXt-Tiny-PT` files are `133.47–134.05 MiB` each, exceeding GitHub's `100 MiB` per-file Git limit). Download the weights archive from the [`v1.0` GitHub Release](https://github.com/GiTom69/lunar-gc1-submission/releases/tag/v1.0) and extract it from the repository root so each `weights.pt` sits next to its tracked `checkpoint.json`:

```bash
curl -LO https://github.com/GiTom69/lunar-gc1-submission/releases/download/v1.0/lunar-gc1-weights-v1.0.zip
unzip lunar-gc1-weights-v1.0.zip
```

Expected layout after extraction:

```text
weights/
├── x1-band58-v3-s42/band415/weights.pt
├── x1-band58-v3-s43/band415/weights.pt
├── x1-cnx-tiny-pt-v2-s42/band415/weights.pt
├── x1-cnx-tiny-pt-v2-s42/band58/weights.pt
├── x1-cnx-tiny-pt-v2-s43/band415/weights.pt
└── x1-cnx-tiny-pt-v2-s43/band58/weights.pt
```

Verify all six checkpoint SHA-256 hashes against the committed manifests:

```bash
python -c "
import hashlib, json, pathlib
for mf in sorted(pathlib.Path('weights').rglob('checkpoint.json')):
    meta = json.loads(mf.read_text())
    pt = mf.parent / meta['file']
    assert pt.exists(), f'missing {pt}'
    got = hashlib.sha256(pt.read_bytes()).hexdigest()
    assert got == meta['sha256'], f'hash mismatch for {pt}: {got} != {meta[\"sha256\"]}'
print('All 6 weights verified OK')
"
```

## Training recipe

- **Data:** `train + val` (with an internal 8% terrain-level holdout — 489 terrains / 2,039 maps — kept strictly unseen for model selection). Stage 1 (`x0-*`) trains 36,000 steps on `fit`-only (`21,642` maps); Stage 2 (`x1-*`) warm-starts from Stage 1 EMA weights for 18,000 steps on `train + val` minus holdout (`26,011` maps), totaling 54,000 updates per seed across seeds `42` and `43`.
- **Pretrained weights:** `torchvision` public ImageNet-1K `ConvNeXt_Tiny_Weights.IMAGENET1K_V1` for the `ConvNeXt-Tiny` trunk (`Sep64-Polar` is trained from random initialization). No external or synthetic radio propagation data is used.
- **Optimization:** AdamW (`batch_size=2`, `grad_accum=2` -> effective batch 4; `weight_decay=1e-3`, `grad_clip=1.0`, `trunk_lr_mult=0.25`, `head_lr_mult=2.0`), cosine learning rate (`2.5e-4 -> 1e-5` in Stage 1; `1e-4 -> 1e-5` in Stage 2), EMA decay `0.997`, random 8-fold D4 dihedral augmentation, bfloat16 autocast.
- **Hardware & training time:** `1x NVIDIA GeForce RTX 5070 Ti (16 GB)`, ~34.5 GPU-hours total across all 6 shipped band checkpoints.
- **Reproduce training from scratch:**

```bash
pip install -r code/requirements-train.txt
LUNAR_DATA=/path/to/data RUNS=runs bash code/train.sh
```

## Environment

- **Python:** `3.12.3`
- **CUDA & PyTorch:** CUDA `13.2` (`torch==2.15.0` from `https://download.pytorch.org/whl/cu132`)
- **GPU:** `1x NVIDIA GeForce RTX 5070 Ti (16 GB)`
- **Extra install steps / build tools:** None (pure Python + official PyTorch wheels; no custom C++/CUDA extensions, compilers, or build tools required. If installing on a GPU host with an older CUDA driver such as CUDA 12.x, replace `cu132` in `code/requirements.txt` with the matching official PyTorch wheel index such as `cu128` or `cu126`).
- Inference installation (no internet required at run time once installed):

```bash
pip install -r code/requirements.txt
```

## Inference

Using the organizers' unmodified `run_submission.py` from [lunar-radiomap-challenge](https://github.com/anderspearson206/lunar-radiomap-challenge):

```bash
python run_submission.py --split test --data-root <data dir> \
    --predictor code/predictor.py --out outputs/test
```

- **Hardware used for reported runtime:** `1x NVIDIA GeForce RTX 5070 Ti (16 GB)` (peak VRAM `< 2.5 GB`).
- **Reported runtime on `test` (`outputs/test/runtime.json`):** `seconds_per_map = 0.1915` (**`191.5 ms` mean** over 9,890 timed maps after 10 warm-up calls; `215.2 ms` median, `within_500ms_limit = true` — 2.6× below the `500 ms` limit).
- **Reported runtime on `val` (`outputs/val/runtime.json`):** `seconds_per_map = 0.2102` (**`210.2 ms` mean** over 4,650 timed maps after 10 warm-up calls; `240.3 ms` median, `476.4 ms` max).

## Validation result

Masked RMSE per band on `val` (`2,330` samples / `4,660` maps) from `run_submission.py --split val`, using the shipped final model trained on **`train + val`** (8% internal train holdout excluded):

| band | rmse_db_masked (`train+val` final) | out-of-sample `val` (`train`-only Stage 1) | out-of-sample locked holdout (`2,039` maps, final) |
| --- | --- | --- | --- |
| 415 MHz | **2.4051 dB** | 2.4565 dB | 2.3789 dB |
| 5.8 GHz | **2.6166 dB** | 2.6801 dB | 2.6034 dB |

## Running tests

Run the synthetic CPU test suite without requiring challenge data or pretrained weights:

```bash
pip install -r code/requirements.txt pytest
pytest tests/ -q
```
