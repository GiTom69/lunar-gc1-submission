"""Standalone, leak-free, cgroup-safe trainer for clean `Sep56` (`src/lunar/`).

Key guarantees (from 2026-11-26 Grand Audit):
  - Default mode strictly trains ONLY on `roles == "fit"` (21,642 maps / 5,142 terrains),
    enforced by hard runtime terrain-disjointness assertions against BOTH `dev` and `holdout`.
  - Legal final refit (`--train-on-val`, 28,050 maps) is opt-in only for post-freeze C5.
  - Zero dependency on `external/`, width-8 S1 checkpoints, or precomputed disk ray caches:
    all FP32 GPU rays + ITU crossing-angle slab + subpixel mesh + 2-bounce radiosity run on-the-fly.
  - Dual-slot atomic rotating checkpoints (`state-0.pt` / `state-1.pt` + SHA-256 `checkpoint.json`
    + `os.fsync`) persisting full optimizer/scheduler/EMA/RNG state with CPU-safe serialization.
  - Dynamic 7-file cgroup v2 telemetry & pressure-aware `os.posix_fadvise(..., POSIX_FADV_DONTNEED)`
    page-cache eviction (respecting `min(memory.max, memory.high)`, swap growth, and `high` events).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from lunar.data import load_split
from lunar.infer import (
    CGROUP_MEMORY_FILES,
    LunarInferencePipeline,
    _load_ema_model,
    evict_file_page_cache,
    load_verified_checkpoint,
    read_cgroup_telemetry,
    read_cuda_vram_stats,
    release_split_page_cache,
    sha256_file,
)
from lunar.models import MODEL_ARCHS, PRETRAINED_ARCHS, build_lunar_model, cosine_anneal_alpha, metric_aligned_loss
from lunar.physics import D4_SYMMETRIES, LunarPhysicsExtractor, apply_d4_spatial
from lunar.splits import assign_terrains

_MIB = 1024 ** 2
_GIB = 1024 ** 3


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def collect_run_provenance(
    train_split: Any, val_split: Any | None = None, device: torch.device | None = None
) -> dict[str, Any]:
    dev_str = (
        torch.cuda.get_device_name(device)
        if (device is not None and device.type == "cuda" and torch.cuda.is_available())
        else (str(device) if device is not None else "cpu")
    )
    env = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": getattr(torch.version, "cuda", None),
        "numpy": np.__version__,
        "device": dev_str,
    }

    manifest: dict[str, Any] = {}
    splits_to_check = [("train", train_split)]
    if val_split is not None:
        splits_to_check.append(("val", val_split))

    for name, sp in splits_to_check:
        if sp is None:
            continue
        sp_meta: dict[str, Any] = {"n_maps": len(sp)}
        root = Path(getattr(sp, "root", "."))
        idx_path = root / f"{name}_index.csv"
        if not idx_path.exists():
            idx_path = root / "index.csv"
        if idx_path.exists():
            sp_meta["index_csv_sha256"] = sha256_file(idx_path)

        npy_sizes: dict[str, int] = {}
        if root.exists():
            for p in sorted(root.glob(f"{name}_*.npy")):
                try:
                    npy_sizes[p.name] = p.stat().st_size
                except OSError:
                    pass
        sp_meta["npy_sizes_bytes"] = npy_sizes
        manifest[name] = sp_meta

    return {
        "environment": env,
        "dataset_manifest": manifest,
    }


def resolve_training_sources(
    train_split: Any,
    val_split: Any | None = None,
    train_on_val: bool = False,
    exclude_holdout: bool = False,
) -> tuple[list[tuple[str, int]], dict[str, Any]]:
    """Return strictly isolated training (split_name, idx) pairs and audit summary.

    When `train_on_val=False` (default): strictly `roles == "fit"` (21,642 maps, 5,142 terrains)
    with hard assertion that ZERO `dev` or `holdout` terrains enter training.
    When `train_on_val=True` (post-freeze C5 only): all train + val maps (28,050 maps).
    `exclude_holdout=True` (only with `train_on_val`) keeps the locked holdout terrains out so the
    refit can still be checked on them.
    """
    if exclude_holdout and not train_on_val:
        raise ValueError("exclude_holdout requires train_on_val=True (the default split already excludes holdout)")
    roles = assign_terrains(train_split.terrain_ids, train_split.multi)
    if not train_on_val:
        fit_idx = np.flatnonzero(roles == "fit")
        dev_t = set(train_split.terrain_ids[roles == "dev"].tolist())
        hold_t = set(train_split.terrain_ids[roles == "holdout"].tolist())
        fit_t = set(train_split.terrain_ids[fit_idx].tolist())
        if fit_t & dev_t:
            raise AssertionError(f"LEAKAGE DETECTED: {len(fit_t & dev_t)} dev terrains in fit split!")
        if fit_t & hold_t:
            raise AssertionError(f"LEAKAGE DETECTED: {len(fit_t & hold_t)} holdout terrains in fit split!")
        pairs = [("train", int(i)) for i in fit_idx]
        meta = {
            "mode": "strict_fit_only",
            "n_maps": len(pairs),
            "n_terrains": len(fit_t),
            "dev_overlap_terrains": 0,
            "holdout_overlap_terrains": 0,
        }
        return pairs, meta

    if val_split is None:
        raise ValueError("val_split is required when train_on_val=True")
    if exclude_holdout:
        keep = np.flatnonzero(roles != "holdout")
        pairs = [("train", int(i)) for i in keep] + [("val", i) for i in range(len(val_split))]
        hold_t = set(train_split.terrain_ids[roles == "holdout"].tolist())
        used_t = set(train_split.terrain_ids[keep].tolist())
        if used_t & hold_t:
            raise AssertionError(f"LEAKAGE DETECTED: {len(used_t & hold_t)} holdout terrains in C5 refit!")
        return pairs, {
            "mode": "c5_train_plus_val_no_holdout",
            "n_maps": len(pairs),
            "n_train_maps": len(keep),
            "n_val_maps": len(val_split),
            "holdout_overlap_terrains": 0,
        }
    pairs = [("train", i) for i in range(len(train_split))] + [("val", i) for i in range(len(val_split))]
    meta = {
        "mode": "legal_train_plus_val_c5",
        "n_maps": len(pairs),
        "n_train_maps": len(train_split),
        "n_val_maps": len(val_split),
    }
    return pairs, meta


def assign_terrain_folds(
    train_split: Any, pairs: list[tuple[str, int]], n_folds: int
) -> dict[str, int]:
    """Deterministically assign unique terrains in `pairs` to `n_folds` stratified by multi/single.

    Returns `{terrain_id: fold_idx}` with balanced multi/single counts and hard-asserted zero overlap.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    multi_terrains: set[str] = set()
    single_terrains: set[str] = set()
    for sp_name, row_i in pairs:
        if sp_name != "train":
            continue
        tid = str(train_split.terrain_ids[row_i])
        if bool(train_split.multi[row_i]):
            multi_terrains.add(tid)
        else:
            single_terrains.add(tid)

    if multi_terrains & single_terrains:
        raise AssertionError(
            f"Terrain(s) appear in both multi and single strata: {len(multi_terrains & single_terrains)}"
        )

    terrain_folds: dict[str, int] = {}
    fold_sets: list[set[str]] = [set() for _ in range(n_folds)]
    for stratum in (sorted(multi_terrains), sorted(single_terrains)):
        for idx, tid in enumerate(stratum):
            f = idx % n_folds
            terrain_folds[tid] = f
            fold_sets[f].add(tid)

    for f in range(n_folds):
        others = set().union(*(fold_sets[j] for j in range(n_folds) if j != f))
        if fold_sets[f] & others:
            raise AssertionError(f"LEAKAGE DETECTED: terrain overlap in fold {f}!")

    return terrain_folds


def _to_cpu_detached(obj: Any) -> Any:
    """Move non-CPU tensors to detached CPU copies without duplicating tensors already on CPU."""
    if isinstance(obj, torch.Tensor):
        t = obj.detach()
        return t if t.device.type == "cpu" else t.to("cpu")
    if isinstance(obj, dict):
        return {k: _to_cpu_detached(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_detached(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_detached(v) for v in obj)
    return obj


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp"
    tmp_path.write_text(text, encoding="utf-8")
    with tmp_path.open("rb+") as f:
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


class AtomicCheckpoint:
    """Dual-slot atomic checkpoint manager with SHA-256 verification and `os.fsync`."""

    def __init__(self, ckpt_dir: Path):
        self.ckpt_dir = ckpt_dir
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = ckpt_dir / "checkpoint.json"
        self.slot = 0
        self.last_meta: dict[str, Any] | None = None
        self.last_save_bytes: int | None = None
        self.last_save_seconds: float | None = None
        if self.meta_path.exists():
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.slot = 1 - int(meta.get("slot", 0))
            self.last_meta = meta

    def save(self, payload: dict[str, Any]) -> Path:
        t0 = time.perf_counter()
        fname = f"state-{self.slot}.pt"
        tmp_path = self.ckpt_dir / f".{fname}.tmp"
        dst_path = self.ckpt_dir / fname

        # Incrementally stage non-CPU tensors onto CPU so GPU VRAM does not spike during serialization.
        cpu_payload = _to_cpu_detached(payload)
        try:
            torch.save(cpu_payload, tmp_path)
        finally:
            del cpu_payload
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        with tmp_path.open("rb+") as f:
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, dst_path)

        digest = sha256_file(dst_path)
        size_bytes = dst_path.stat().st_size
        evict_file_page_cache(dst_path)
        save_seconds = round(time.perf_counter() - t0, 3)
        meta = {
            "slot": self.slot,
            "file": fname,
            "sha256": digest,
            "step": int(payload["step"]),
            "size_bytes": size_bytes,
            "save_seconds": save_seconds,
        }
        _atomic_write_text(self.meta_path, json.dumps(meta, indent=2))
        self.last_meta = meta
        self.last_save_bytes = size_bytes
        self.last_save_seconds = save_seconds
        self.slot = 1 - self.slot
        return dst_path

    def load_if_exists(self, device: torch.device) -> dict[str, Any] | None:
        if not self.meta_path.exists():
            return None
        return load_verified_checkpoint(self.ckpt_dir, device)


def _cgroup_ram_gib(cgroup_root: str | Path = "/sys/fs/cgroup") -> float | None:
    return read_cgroup_telemetry(cgroup_root).get("memory_current_gib")


def compute_flush_threshold_bytes(telemetry: dict[str, Any]) -> int | None:
    """Compute proactive page-cache flush ceiling from `min(memory.max, memory.high)`.

    Targets <= 0.75 * effective_limit, capped at <= 3.6 GiB in normal 5 GiB mode
    and <= 1.5 GiB under 2 GiB host-pressure tightening.
    """
    eff = telemetry.get("effective_limit_bytes")
    if eff is None or eff <= 0:
        return None
    proactive = int(eff * 0.75)
    cap = int(1.5 * _GIB) if eff <= int(2.0 * _GIB) else int(3.6 * _GIB)
    return min(proactive, cap)


class CgroupMemoryGuard:
    """Pressure-aware cgroup v2 guard tracking RAM/swap peaks and triggering page-cache flushes."""

    def __init__(
        self,
        cgroup_root: str | Path = "/sys/fs/cgroup",
        swap_trigger_bytes: int = 64 * _MIB,
        initial_telemetry: dict[str, Any] | None = None,
    ):
        self.cgroup_root = Path(cgroup_root)
        self.swap_trigger_bytes = int(swap_trigger_bytes)
        self.peak_ram_bytes: int = 0
        self.peak_swap_bytes: int = 0
        self.flush_count: int = 0
        self.flush_reasons: dict[str, int] = {}
        self.last_telemetry: dict[str, Any] = {}
        self.last_threshold_bytes: int | None = None
        self.initial_high_events: int = 0
        self._last_high_events: int = 0
        self._last_swap_bytes: int = 0

        if initial_telemetry is not None:
            self.last_telemetry = initial_telemetry
            mem_cur = initial_telemetry.get("memory_current_bytes")
            swap_cur = initial_telemetry.get("swap_current_bytes")
            if mem_cur is not None:
                self.peak_ram_bytes = max(self.peak_ram_bytes, int(mem_cur))
            if swap_cur is not None:
                self.peak_swap_bytes = max(self.peak_swap_bytes, int(swap_cur))
                self._last_swap_bytes = int(swap_cur)
            high_ev = int(initial_telemetry.get("events", {}).get("high", 0))
            self.initial_high_events = high_ev
            self._last_high_events = high_ev
            self.last_threshold_bytes = compute_flush_threshold_bytes(initial_telemetry)

    def check(self, telemetry: dict[str, Any] | None = None) -> tuple[bool, list[str], dict[str, Any]]:
        tel = read_cgroup_telemetry(self.cgroup_root) if telemetry is None else telemetry
        self.last_telemetry = tel
        reasons: list[str] = []

        mem_cur = tel.get("memory_current_bytes")
        swap_cur = tel.get("swap_current_bytes")
        events = tel.get("events") or {}

        if mem_cur is not None:
            self.peak_ram_bytes = max(self.peak_ram_bytes, int(mem_cur))
        if swap_cur is not None:
            self.peak_swap_bytes = max(self.peak_swap_bytes, int(swap_cur))

        threshold = compute_flush_threshold_bytes(tel)
        self.last_threshold_bytes = threshold
        if mem_cur is not None and threshold is not None and int(mem_cur) >= threshold:
            reasons.append("ram_threshold")

        if swap_cur is not None:
            sc = int(swap_cur)
            if sc > self.swap_trigger_bytes and (
                sc > self._last_swap_bytes or self._last_swap_bytes <= self.swap_trigger_bytes
            ):
                reasons.append("swap_growth")
            self._last_swap_bytes = sc

        if "high" in events:
            high_ev = int(events["high"])
            if high_ev > self._last_high_events:
                reasons.append("cgroup_high_event")
            self._last_high_events = high_ev

        if reasons:
            self.flush_count += 1
            for r in reasons:
                self.flush_reasons[r] = self.flush_reasons.get(r, 0) + 1

        return bool(reasons), reasons, tel

    def summary(self) -> dict[str, Any]:
        events = self.last_telemetry.get("events") or {}
        cur_high = int(events.get("high", self._last_high_events))
        return {
            "peak_ram_gib": round(self.peak_ram_bytes / float(_GIB), 4) if self.peak_ram_bytes else None,
            "peak_swap_mib": round(self.peak_swap_bytes / float(_MIB), 2) if self.peak_swap_bytes else 0.0,
            "flush_threshold_gib": (
                round(self.last_threshold_bytes / float(_GIB), 4)
                if self.last_threshold_bytes is not None
                else None
            ),
            "flush_count": self.flush_count,
            "flush_reasons": dict(self.flush_reasons),
            "high_events_delta": max(0, cur_high - self.initial_high_events),
            "oom_kills": int(events.get("oom_kill", 0)),
        }


def write_owner_update(path: Path, report: dict[str, Any]) -> Path:
    """Atomically write a concise `/workspace/OWNER-UPDATE.md` status snapshot for the owner Progress tab."""
    cg = report.get("cgroup_memory") or {}
    raw_cg = cg.get("raw") or {}
    guard = report.get("memory_guard") or {}
    vram = report.get("cuda_vram") or {}
    ckpt = report.get("latest_checkpoint") or {}

    updated_utc = report.get("heartbeat_utc") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    goal = report.get("goal") or f"Train {report.get('band', 'lunar-gc1')} within <= 4.0-4.5 GiB container RAM contract"
    next_step = report.get("next_step") or "Review telemetry and verify checkpoint before resuming full run."

    ram_cur = cg.get("memory_current_gib")
    ram_peak = guard.get("peak_ram_gib")
    eff_lim = cg.get("effective_limit_gib")
    swap_cur = cg.get("swap_current_mib")
    swap_peak = guard.get("peak_swap_mib")

    if vram.get("available"):
        vram_line = (
            f"{vram.get('device')} — alloc {vram.get('allocated_mib')} MiB "
            f"(peak {vram.get('max_allocated_mib')} MiB), reserved {vram.get('reserved_mib')} MiB, "
            f"free {vram.get('free_gib')} / {vram.get('total_gib')} GiB"
        )
    else:
        vram_line = f"Unavailable ({vram.get('device', 'cpu')})"

    if ckpt:
        size_mib = round(float(ckpt["size_bytes"]) / float(_MIB), 2) if ckpt.get("size_bytes") is not None else "n/a"
        ckpt_lines = [
            f"- **File:** `{ckpt.get('file', 'n/a')}` (step `{ckpt.get('step', 'n/a')}`, size `{size_mib}` MiB, save `{ckpt.get('save_seconds', 'n/a')}s`)",
            f"- **SHA-256:** `{ckpt.get('sha256', 'n/a')}`",
        ]
    else:
        ckpt_lines = ["- No checkpoint saved yet."]

    cg_rows = []
    for fname in CGROUP_MEMORY_FILES:
        val = raw_cg.get(fname)
        formatted = "unavailable" if val is None else val.replace("\n", "; ")
        cg_rows.append(f"| `{fname}` | `{formatted}` |")

    lines = [
        "# Lunar-GC1 Owner Update",
        "",
        f"- **Updated (UTC):** {updated_utc}",
        f"- **Goal:** {goal}",
        f"- **Band / Status:** `{report.get('band', 'n/a')}` — `{report.get('status', 'unknown')}` (step `{report.get('step', 0)}` / `{report.get('target_steps', 0)}`)",
        f"- **Throughput:** `{report.get('steps_per_sec', 0.0)}` step/s (RMSE MA64: `{report.get('train_rmse_ma64', 'n/a')}`)",
        f"- **Container RAM:** current `{ram_cur}` GiB, peak `{ram_peak}` GiB, effective limit `{eff_lim}` GiB (flushes: `{guard.get('flush_count', 0)}`, high-event delta: `{guard.get('high_events_delta', 0)}`)",
        f"- **Container Swap:** current `{swap_cur}` MiB, peak `{swap_peak}` MiB",
        f"- **CUDA VRAM:** {vram_line}",
        "",
        "## Latest Verified Checkpoint",
        *ckpt_lines,
        "",
        "## Cgroup v2 Telemetry (All 7 Files)",
        "| File | Raw Value |",
        "|---|---|",
        *cg_rows,
        "",
        "## Immediate Next Step",
        f"- {next_step}",
        "",
    ]
    _atomic_write_text(path, "\n".join(lines))
    return path


def _is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _windowed_epoch_order(n: int, rng: np.random.Generator, window_size: int = 512) -> np.ndarray:
    """Shuffle indices in contiguous windows of `window_size` (random window order, random within window).

    Default `window_size=512` keeps working-set .npy mmap footprint to ~175 MiB per window instead of
    8.3 GiB, staying comfortably below the 5 GiB soft / 2 GiB pressure-tightened cgroup limits.
    """
    windows = [np.arange(s, min(n, s + window_size), dtype=np.int64) for s in range(0, n, window_size)]
    w_perm = rng.permutation(len(windows))
    parts = [rng.permutation(windows[int(w)]) for w in w_perm]
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)


def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, step: int, base_decay: float = 0.999) -> None:
    decay = min(base_decay, (1.0 + step) / (10.0 + step))
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p, alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


def _lr_for_step(step: int, total_steps: int, base_lr: float, min_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def apply_stage2_conditioning_reg(
    live_415: torch.Tensor,
    *,
    smooth_sigma: float = 0.0,
    blur_prob: float = 0.0,
    step: int = 0,
    target_steps: int = 1,
    anneal_frac: float = 0.20,
    np_rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """Spatially smooth Stage-2 noise (cosine-annealed to 0) + optional mild 3x3 low-pass blend."""
    if smooth_sigma <= 0.0 and blur_prob <= 0.0:
        return live_415
    squeeze_ch = live_415.ndim == 3
    x = live_415.unsqueeze(1).float() if squeeze_ch else live_415.float()

    if blur_prob > 0.0:
        u = float(np_rng.random()) if np_rng is not None else random.random()
        if u < float(blur_prob):
            blurred = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1, count_include_pad=False)
            x = 0.25 * blurred + 0.75 * x

    if smooth_sigma > 0.0:
        eff_start_frac = max(0.0, min(1.0, 1.0 - float(anneal_frac)))
        alpha = cosine_anneal_alpha(step, target_steps, anneal_start_frac=eff_start_frac)
        eff_sigma = float(smooth_sigma) * alpha
        if eff_sigma > 0.0:
            eps = torch.randn_like(x)
            eps_s = F.avg_pool2d(eps, kernel_size=7, stride=1, padding=3, count_include_pad=False)
            std = eps_s.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
            x = x + (eps_s / std) * eff_sigma

    out = x.squeeze(1) if squeeze_ch else x
    return out.to(live_415.dtype)


def build_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
    head_lr_mult: float = 1.0,
    trunk_lr_mult: float = 1.0,
) -> torch.optim.AdamW:
    """Build AdamW with optional differential LR multipliers on trunk and head parameters."""
    h_mult = float(head_lr_mult)
    t_mult = float(trunk_lr_mult)
    if t_mult != 1.0:
        head_params: list[torch.nn.Parameter] = []
        head_ids: set[int] = set()
        for attr in ("head", "head_415", "head_58", "knife_head", "void_aux_head"):
            sub = getattr(model, attr, None)
            if isinstance(sub, torch.nn.Module):
                for p in sub.parameters():
                    pid = id(p)
                    if pid not in head_ids:
                        head_ids.add(pid)
                        head_params.append(p)
        trunk_params: list[torch.nn.Parameter] = []
        trunk_ids: set[int] = set()
        trunk_fn = getattr(model, "trunk_parameters", None)
        if callable(trunk_fn):
            for p in trunk_fn():
                pid = id(p)
                if pid not in head_ids and pid not in trunk_ids:
                    trunk_ids.add(pid)
                    trunk_params.append(p)
        if trunk_params:
            body_params = [p for p in model.parameters() if id(p) not in trunk_ids and id(p) not in head_ids]
            groups: list[dict[str, Any]] = [
                {"params": trunk_params, "lr": float(lr) * t_mult, "lr_mult": t_mult, "name": "trunk"}
            ]
            if body_params:
                groups.append({"params": body_params, "lr": float(lr), "lr_mult": 1.0, "name": "body"})
            if head_params:
                groups.append({"params": head_params, "lr": float(lr) * h_mult, "lr_mult": h_mult, "name": "head"})
            return torch.optim.AdamW(groups, weight_decay=float(weight_decay))

    if h_mult != 1.0:
        head_params = []
        head_ids = set()
        for attr in ("head", "head_415", "head_58", "knife_head", "void_aux_head"):
            sub = getattr(model, attr, None)
            if isinstance(sub, torch.nn.Module):
                for p in sub.parameters():
                    pid = id(p)
                    if pid not in head_ids:
                        head_ids.add(pid)
                        head_params.append(p)
        if head_params:
            trunk_params = [p for p in model.parameters() if id(p) not in head_ids]
            return torch.optim.AdamW(
                [
                    {"params": trunk_params, "lr": float(lr), "lr_mult": 1.0},
                    {"params": head_params, "lr": float(lr) * h_mult, "lr_mult": h_mult},
                ],
                weight_decay=float(weight_decay),
            )
    return torch.optim.AdamW(
        [{"params": list(model.parameters()), "lr": float(lr), "lr_mult": 1.0}],
        weight_decay=float(weight_decay),
    )


def _capture_rng(np_rng: np.random.Generator, device: torch.device) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "np_legacy": np.random.get_state(),
        "np_gen": np_rng.bit_generator.state,
        "torch_cpu": torch.get_rng_state(),
    }
    if device.type == "cuda":
        state["torch_cuda"] = torch.cuda.get_rng_state(device)
    return state


def _restore_rng(state: dict[str, Any], np_rng: np.random.Generator, device: torch.device) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "np_legacy" in state:
        np.random.set_state(state["np_legacy"])
    if "np_gen" in state:
        np_rng.bit_generator.state = state["np_gen"]
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].cpu())
    if device.type == "cuda" and "torch_cuda" in state:
        torch.cuda.set_rng_state(state["torch_cuda"].cpu(), device)


def load_init_weights(model: torch.nn.Module, ema_model: torch.nn.Module, init_dir: Path, band_name: str) -> None:
    """Warm start: copy a finished run's final EMA weights into both model and EMA (fresh optimizer)."""
    ckpt_dir = Path(init_dir) / band_name
    if not (ckpt_dir / "checkpoint.json").exists():
        raise FileNotFoundError(f"--init-from: no checkpoint at {ckpt_dir}")
    st = load_verified_checkpoint(ckpt_dir, torch.device("cpu"))
    weights = st.get("swa_model", st.get("ema_model", st["model"]))
    model.load_state_dict(weights)
    ema_model.load_state_dict(weights)
    del st
    gc.collect()


def train_band(
    band: int,
    run_dir: Path,
    train_split: Any,
    val_split: Any | None,
    pairs: list[tuple[str, int]],
    config: dict[str, Any],
    device: torch.device,
    frozen_415_dir: Path | None = None,
    oof_415_dirs: list[Path] | None = None,
    deadline_ts: float | None = None,
    max_steps_this_run: int | None = None,
    owner_update_path: Path | None = None,
    cgroup_root: str | Path = "/sys/fs/cgroup",
    goal: str = "",
    next_step: str = "",
) -> Path:
    """Train one dedicated `LunarSepResUNet` band (`0` = 415 MHz, `1` = 5.8 GHz)."""
    band_name = "band415" if band == 0 else "band58"
    b_str = "415" if band == 0 else "58"
    ckpt_dir = run_dir / band_name
    ckpt_mgr = AtomicCheckpoint(ckpt_dir)
    status_path = run_dir / f"status_{band_name}.json"
    trial_summary_path = run_dir / f"trial_summary_{band_name}.json"
    stop_file = run_dir / "STOP"

    seed = int(config["seed"]) + band * 1000
    deterministic = bool(config.get("deterministic", False))
    seed_everything(seed, deterministic=deterministic)
    np_rng = np.random.default_rng(seed)

    initial_cg = read_cgroup_telemetry(cgroup_root)
    mem_guard = CgroupMemoryGuard(cgroup_root=cgroup_root, initial_telemetry=initial_cg)

    physics = LunarPhysicsExtractor(
        n_ray_samples=int(config["n_ray_samples"]),
        subpixel_steps=int(config["subpixel_steps"]),
        bistatic_grid=int(config["bistatic_grid"]),
        subpixel_align=bool(config.get("subpixel_align", False)),
        exact_tx_z=bool(config.get("exact_tx_z", False)),
    ).to(device).eval()

    arch = str(config.get("arch", "sep_resunet"))
    use_axial = bool(config.get("use_axial", False)) if arch == "sep_resunet" else False
    band415_v2 = bool(config.get("band415_v2", False)) if band == 0 else False
    band58_v3 = bool(config.get("band58_v3", False)) if band == 1 else False
    band58_v2 = bool(config.get("band58_v2", False) or band58_v3) if band == 1 else False
    model = build_lunar_model(
        band=band,
        arch=arch,
        width=int(config["width"]),
        use_polar=bool(config.get("use_polar", arch != "convnext_axial")),
        use_axial=use_axial,
        band58_v2=band58_v2,
        band415_v2=band415_v2,
        band58_v3=band58_v3,
    ).to(device)
    init_from = config.get("init_from")
    if bool(config.get("pretrained", False)) and not ckpt_mgr.meta_path.exists() and not init_from:
        loader = getattr(model, "load_pretrained_imagenet1k", None)
        if not callable(loader):
            raise ValueError(f"pretrained=True is not supported by arch={arch!r}")
        n_loaded = loader()
        gc.collect()
        torch_hub_dir = Path(torch.hub.get_dir()) / "checkpoints"
        if torch_hub_dir.is_dir():
            for pth_file in torch_hub_dir.glob("*.pth"):
                evict_file_page_cache(pth_file)
        print(f"[{band_name}] Loaded {n_loaded} ImageNet-1K pretrained trunk tensors", flush=True)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)

    model_415_frozen = None
    oof_models_415: list[torch.nn.Module] = []
    terrain_folds: dict[str, int] | None = None
    if band == 1:
        if oof_415_dirs is not None:
            if len(oof_415_dirs) < 2:
                raise ValueError("oof_415_dirs requires at least 2 fold checkpoint directories")
            terrain_folds = assign_terrain_folds(train_split, pairs, n_folds=len(oof_415_dirs))
            # Load each fold model sequentially onto CPU first so VRAM stays ~K*37MB and CPU RAM never spikes.
            for oof_dir in oof_415_dirs:
                m4, _ = _load_ema_model(
                    Path(oof_dir),
                    band=0,
                    device=device,
                    default_width=int(config["width"]),
                )
                oof_models_415.append(m4)
        else:
            if frozen_415_dir is None:
                raise ValueError("frozen_415_dir or oof_415_dirs is required for training band=1 (5.8 GHz)")
            model_415_frozen, _ = _load_ema_model(
                frozen_415_dir,
                band=0,
                device=device,
                default_width=int(config["width"]),
            )

    opt = build_optimizer(
        model,
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
        head_lr_mult=float(config.get("head_lr_mult", 1.0)),
        trunk_lr_mult=float(config.get("trunk_lr_mult", 1.0)),
    )

    start_step = 0
    window_size = int(config.get("window_size", 512))
    order = _windowed_epoch_order(len(pairs), np_rng, window_size=window_size)
    cursor = 0
    swa_last_k = max(0, int(config.get("swa_last_k", 0)))
    swa_sum: dict[str, torch.Tensor] | None = None
    swa_count = 0
    swa_steps: list[int] = []
    resumed = ckpt_mgr.load_if_exists(torch.device("cpu"))
    if resumed is not None:
        model.load_state_dict(resumed["model"])
        ema_model.load_state_dict(resumed["ema_model"])
        opt.load_state_dict(resumed["optimizer"])
        start_step = int(resumed["step"])
        if "rng_state" in resumed:
            _restore_rng(resumed["rng_state"], np_rng, device)
        order = np.asarray(resumed.get("order", order), dtype=np.int64)
        cursor = int(resumed.get("cursor", 0))
        if swa_last_k > 0 and isinstance(resumed.get("swa_sum"), dict):
            swa_sum = {
                k: (
                    v.detach().to("cpu", dtype=torch.float32).clone()
                    if v.is_floating_point()
                    else v.detach().to("cpu").clone()
                )
                for k, v in resumed["swa_sum"].items()
            }
            swa_count = int(resumed.get("swa_count", 0))
            swa_steps = [int(s) for s in resumed.get("swa_steps", [])]
        del resumed
        gc.collect()
        print(f"[{band_name}] Resumed cleanly at step {start_step}/{config['steps']}", flush=True)
    elif init_from:
        load_init_weights(model, ema_model, Path(init_from), band_name)
        print(f"[{band_name}] Warm start from {init_from}/{band_name} (fresh optimizer, {config['steps']} steps)", flush=True)

    target_steps = int(config["steps"])
    bounded_trial = max_steps_this_run is not None and max_steps_this_run > 0
    run_end_step = min(target_steps, start_step + int(max_steps_this_run)) if bounded_trial else target_steps
    bs = int(config["batch_size"])
    grad_accum = max(1, int(config.get("grad_accum", 1)))
    warmup_steps = min(int(config["warmup_steps"]), max(1, target_steps // 10))
    amp_enabled = bool(config["bf16"]) and device.type in ("cuda", "xpu")
    save_every = int(config["save_every"])
    noise_sigma_415 = float(config.get("stage2_noise_sigma_db", 0.75))
    smooth_sigma_415 = float(config.get("stage2_smooth_sigma", 0.0))
    blur_prob_415 = float(config.get("stage2_blur_prob", 0.0))
    anneal_frac = float(config.get("anneal_frac", 0.20))

    swa_target_steps: set[int] = set()
    if swa_last_k > 0:
        anneal_start_step = int((1.0 - anneal_frac) * target_steps)
        tail_saves = [
            s for s in range(save_every, target_steps + 1, save_every) if s >= anneal_start_step
        ]
        if target_steps >= anneal_start_step and (not tail_saves or tail_saves[-1] != target_steps):
            tail_saves.append(target_steps)
        swa_target_steps = set(tail_saves[-swa_last_k:])

    splits = {"train": train_split}
    if val_split is not None:
        splits["val"] = val_split

    def _flush_splits() -> None:
        for sp in splits.values():
            release_split_page_cache(sp)
        gc.collect()

    def _build_status(
        status_str: str,
        cur_step: int,
        cur_lr: float,
        cg_tel: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        elapsed = time.perf_counter() - t_start
        done_steps = max(0, cur_step - start_step)
        sps = done_steps / max(1e-3, elapsed) if done_steps > 0 else 0.0
        eta_min = (target_steps - cur_step) / max(1e-3, sps) / 60.0 if sps > 0 else 0.0
        tel = mem_guard.last_telemetry if cg_tel is None else cg_tel
        if not tel:
            _, _, tel = mem_guard.check()
        st: dict[str, Any] = {
            "band": band_name,
            "status": status_str,
            "step": cur_step,
            "start_step": start_step,
            "run_end_step": run_end_step,
            "target_steps": target_steps,
            "lr": round(cur_lr, 7),
            "train_rmse_ma64": round(float(np.mean(running_rmse)), 4) if running_rmse else None,
            "steps_per_sec": round(sps, 2),
            "eta_minutes": round(eta_min, 1),
            "heartbeat_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "cgroup_memory": tel,
            "memory_guard": mem_guard.summary(),
            "cuda_vram": read_cuda_vram_stats(device),
            "latest_checkpoint": ckpt_mgr.last_meta,
            "goal": goal,
            "next_step": next_step,
        }
        if extra:
            st.update(extra)
        return st

    def _save_state(step_num: int) -> Path:
        nonlocal swa_sum, swa_count
        if swa_last_k > 0 and step_num in swa_target_steps and step_num not in swa_steps:
            ema_sd = ema_model.state_dict()
            if swa_sum is None:
                swa_sum = {
                    k: (
                        v.detach().to("cpu", dtype=torch.float32).clone()
                        if v.is_floating_point()
                        else v.detach().to("cpu").clone()
                    )
                    for k, v in ema_sd.items()
                }
            else:
                for k, v in ema_sd.items():
                    if v.is_floating_point():
                        swa_sum[k].add_(v.detach().to("cpu", dtype=torch.float32))
                    else:
                        swa_sum[k].copy_(v.detach().to("cpu"))
            swa_count += 1
            swa_steps.append(int(step_num))

        payload: dict[str, Any] = {
            "step": step_num,
            "band": band,
            "config": config,
            "model": model.state_dict(),
            "ema_model": ema_model.state_dict(),
            "optimizer": opt.state_dict(),
            "rng_state": _capture_rng(np_rng, device),
            "order": order,
            "cursor": cursor,
        }
        if swa_last_k > 0 and swa_sum is not None and swa_count > 0:
            if step_num >= target_steps and swa_count >= 2:
                ema_sd = ema_model.state_dict()
                payload["swa_model"] = {
                    k: (
                        (swa_sum[k] / float(swa_count)).to(dtype=ema_sd[k].dtype)
                        if ema_sd[k].is_floating_point()
                        else swa_sum[k].clone()
                    )
                    for k in ema_sd
                }
                payload["swa_count"] = swa_count
                payload["swa_steps"] = list(swa_steps)
            elif step_num < target_steps:
                payload["swa_sum"] = swa_sum
                payload["swa_count"] = swa_count
                payload["swa_steps"] = list(swa_steps)
        _flush_splits()
        return ckpt_mgr.save(payload)

    t_start = time.perf_counter()
    running_rmse: list[float] = []
    maps_read = 0
    maps_since_check = 0
    check_every_maps = max(bs, min(64, window_size))
    last_completed_step = start_step
    last_saved_step = start_step if ckpt_mgr.last_meta is not None else -1
    last_lr = _lr_for_step(start_step, target_steps, float(config["lr"]), float(config["min_lr"]), warmup_steps)
    stop_reason: str | None = None

    try:
        for step in range(start_step, run_end_step):
            if stop_file.exists():
                stop_reason = "stop_file"
                print(f"[{band_name}] STOP file detected at step {step}; saving and exiting.", flush=True)
                break
            if deadline_ts is not None and time.time() >= deadline_ts:
                stop_reason = "deadline"
                print(f"[{band_name}] Time budget reached at step {step}; saving and exiting.", flush=True)
                break

            lr = _lr_for_step(step, target_steps, float(config["lr"]), float(config["min_lr"]), warmup_steps)
            last_lr = lr
            for pg in opt.param_groups:
                pg["lr"] = lr * float(pg.get("lr_mult", 1.0))

            opt.zero_grad(set_to_none=True)
            step_mse_sum = 0.0

            for _acc in range(grad_accum):
                if cursor + bs > len(order):
                    order = _windowed_epoch_order(len(pairs), np_rng, window_size=window_size)
                    cursor = 0
                    _flush_splits()
                batch_indices = order[cursor : cursor + bs]
                cursor += bs

                batch_pairs: list[tuple[str, int]] = []
                hms, txs, ys, masks, y4s, m4s = [], [], [], [], [], []
                for idx in batch_indices:
                    sp_name, row_i = pairs[int(idx)]
                    batch_pairs.append((sp_name, row_i))
                    sp = splits[sp_name]
                    hms.append(sp.heightmap(row_i))
                    txs.append(sp.tx(row_i))
                    ys.append(sp.pathloss(row_i, b_str))
                    masks.append(sp.mask(row_i, b_str))
                    if band == 1:
                        y4s.append(sp.pathloss(row_i, "415"))
                        m4s.append(sp.mask(row_i, "415"))
                maps_read += bs
                maps_since_check += bs

                hm_t = torch.from_numpy(np.stack(hms)).unsqueeze(1).to(device, non_blocking=True)
                tx_t = torch.from_numpy(np.asarray(txs, dtype=np.int64)).to(device, non_blocking=True)
                y_t = torch.from_numpy(np.stack(ys).astype(np.float32)).to(device, non_blocking=True)
                m_t = torch.from_numpy(np.stack(masks)).to(device, non_blocking=True)
                y4_t = torch.from_numpy(np.stack(y4s).astype(np.float32)).to(device, non_blocking=True) if band == 1 else None
                m4_t = torch.from_numpy(np.stack(m4s)).to(device, non_blocking=True) if band == 1 else None

                # Compute FP32 physics ONCE on GPU, apply random D4, immediately free unrotated bundle
                bundle = physics(hm_t, tx_t)
                fh, rk = D4_SYMMETRIES[int(np_rng.integers(0, len(D4_SYMMETRIES)))]
                bundle_aug = bundle.apply_d4(fh, rk)
                del bundle, hm_t, tx_t
                y_aug = apply_d4_spatial(y_t.unsqueeze(1), fh, rk).squeeze(1)
                m_aug = apply_d4_spatial(m_t.unsqueeze(1), fh, rk).squeeze(1)
                y4_aug = apply_d4_spatial(y4_t.unsqueeze(1), fh, rk).squeeze(1) if y4_t is not None else None
                m4_aug = apply_d4_spatial(m4_t.unsqueeze(1), fh, rk).squeeze(1) if m4_t is not None else None
                del y_t, m_t, y4_t, m4_t

                live_415 = None
                if band == 1 and oof_models_415:
                    assert terrain_folds is not None
                    sample_folds = [
                        terrain_folds[str(train_split.terrain_ids[row_i])] if sp_name == "train" else -1
                        for sp_name, row_i in batch_pairs
                    ]
                    with torch.no_grad():
                        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                            unique_folds = list(dict.fromkeys(sample_folds))
                            if len(unique_folds) == 1:
                                f0 = unique_folds[0]
                                if f0 >= 0:
                                    live_415 = oof_models_415[f0].forward_from_features(
                                        bundle_aug, rot_k=rk, flip_h=fh
                                    ).float()
                                else:
                                    acc_415 = None
                                    for m4 in oof_models_415:
                                        p4 = m4.forward_from_features(bundle_aug, rot_k=rk, flip_h=fh).float()
                                        acc_415 = p4 if acc_415 is None else (acc_415 + p4)
                                    assert acc_415 is not None
                                    live_415 = acc_415 / float(len(oof_models_415))
                            else:
                                B_cur, _, H_cur, W_cur = bundle_aug.feats.shape
                                live_415 = torch.empty((B_cur, H_cur, W_cur), device=device, dtype=torch.float32)
                                for f_val in unique_folds:
                                    pos = [i for i, fv in enumerate(sample_folds) if fv == f_val]
                                    idx_arg: slice | list[int] = slice(pos[0], pos[0] + 1) if len(pos) == 1 else pos
                                    sub_bundle = bundle_aug.slice_batch(idx_arg)
                                    if f_val >= 0:
                                        sub_pred = oof_models_415[f_val].forward_from_features(
                                            sub_bundle, rot_k=rk, flip_h=fh
                                        ).float()
                                    else:
                                        acc_sub = None
                                        for m4 in oof_models_415:
                                            p4 = m4.forward_from_features(sub_bundle, rot_k=rk, flip_h=fh).float()
                                            acc_sub = p4 if acc_sub is None else (acc_sub + p4)
                                        assert acc_sub is not None
                                        sub_pred = acc_sub / float(len(oof_models_415))
                                    live_415[pos] = sub_pred
                elif band == 1 and model_415_frozen is not None:
                    with torch.no_grad():
                        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                            live_415 = model_415_frozen.forward_from_features(
                                bundle_aug, rot_k=rk, flip_h=fh
                            ).float()
                if live_415 is not None:
                    with torch.no_grad():
                        if noise_sigma_415 > 0.0 and float(np_rng.random()) < 0.5:
                            live_415 = live_415 + torch.randn_like(live_415) * noise_sigma_415
                        if smooth_sigma_415 > 0.0 or blur_prob_415 > 0.0:
                            live_415 = apply_stage2_conditioning_reg(
                                live_415,
                                smooth_sigma=smooth_sigma_415,
                                blur_prob=blur_prob_415,
                                step=step + 1,
                                target_steps=target_steps,
                                anneal_frac=anneal_frac,
                                np_rng=np_rng,
                            )

                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    pred, spec_preds, _, aux = model.forward_from_features(
                        bundle_aug, live_415_pred=live_415, return_aux=True, rot_k=rk, flip_h=fh
                    )
                    loss, raw_mse = metric_aligned_loss(
                        pred=pred,
                        spec_preds=spec_preds,
                        aux=aux,
                        y=y_aug,
                        mask=m_aug,
                        clearance_m=bundle_aug.clearance_m,
                        band=band,
                        step=step + 1,
                        target_steps=target_steps,
                        y_415=y4_aug,
                        mask_415=m4_aug,
                        anneal_frac=anneal_frac,
                    )

                if not torch.isfinite(loss):
                    raise RuntimeError(f"[{band_name}] Non-finite loss at step {step + 1}: {loss.item()}")

                (loss / float(grad_accum)).backward()
                step_mse_sum += float(raw_mse.detach().cpu()) / float(grad_accum)
                del bundle_aug, y_aug, m_aug, y4_aug, m4_aug, live_415, pred, spec_preds, aux, loss, raw_mse

            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["grad_clip"]))
            opt.step()
            opt.zero_grad(set_to_none=True)
            _update_ema(ema_model, model, step + 1, base_decay=float(config["ema_decay"]))
            last_completed_step = step + 1

            running_rmse.append(math.sqrt(max(0.0, step_mse_sum)))
            if len(running_rmse) > 64:
                running_rmse.pop(0)

            if maps_read >= window_size:
                _flush_splits()
                maps_read = 0
                maps_since_check = 0
                mem_guard.check()
            elif maps_since_check >= check_every_maps:
                maps_since_check = 0
                should_flush, reasons, _ = mem_guard.check()
                if should_flush:
                    _flush_splits()
                    print(
                        f"[{band_name}] Proactive page-cache flush at step {last_completed_step} "
                        f"reasons={reasons} ram={mem_guard.last_telemetry.get('memory_current_gib')}GiB "
                        f"swap={mem_guard.last_telemetry.get('swap_current_mib')}MiB",
                        flush=True,
                    )

            next_step_num = last_completed_step
            is_end_of_run = next_step_num == run_end_step
            if next_step_num % save_every == 0 or is_end_of_run:
                _save_state(next_step_num)
                last_saved_step = next_step_num

            if next_step_num % 32 == 0 or is_end_of_run or next_step_num == last_saved_step:
                _, _, cg_now = mem_guard.check()
                st_label = (
                    "complete"
                    if next_step_num == target_steps
                    else ("trial_complete" if bounded_trial and is_end_of_run else "running")
                )
                st = _build_status(st_label, next_step_num, lr, cg_tel=cg_now)
                _atomic_write_text(status_path, json.dumps(st, indent=2))
                if owner_update_path is not None and (next_step_num == last_saved_step or is_end_of_run):
                    write_owner_update(owner_update_path, st)
                if next_step_num % 128 == 0 or is_end_of_run or target_steps <= 64 or bounded_trial:
                    print(
                        f"[{band_name}] step {next_step_num}/{target_steps} | rmse64={st['train_rmse_ma64']:.4f} "
                        f"| lr={lr:.2e} | {st['steps_per_sec']:.2f} step/s | ram={cg_now.get('memory_current_gib')}GiB",
                        flush=True,
                    )
    except Exception as exc:
        if not _is_cuda_oom(exc):
            raise
        opt.zero_grad(set_to_none=True)
        _flush_splits()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if last_completed_step > last_saved_step and last_completed_step > 0:
            _save_state(last_completed_step)
            last_saved_step = last_completed_step
        _, _, cg_oom = mem_guard.check()
        vram_oom = read_cuda_vram_stats(device)
        st_oom = _build_status(
            "cuda_oom",
            last_completed_step,
            last_lr,
            cg_tel=cg_oom,
            extra={"error": str(exc), "stop_reason": "cuda_oom"},
        )
        _atomic_write_text(status_path, json.dumps(st_oom, indent=2))
        if owner_update_path is not None:
            write_owner_update(owner_update_path, st_oom)
        raise RuntimeError(
            f"[{band_name}] Shared-GPU CUDA OOM at step {last_completed_step} "
            f"(saved checkpoint step={last_saved_step}, vram={vram_oom}): {exc}"
        ) from exc

    # Save final state cleanly if stopped early after completing at least one unsaved step (or no ckpt yet).
    if last_saved_step < last_completed_step:
        _save_state(last_completed_step)
        last_saved_step = last_completed_step

    _, _, cg_final = mem_guard.check()
    final_status = (
        "complete"
        if last_completed_step >= target_steps
        else ("trial_complete" if bounded_trial and stop_reason is None else f"stopped_{stop_reason or 'early'}")
    )
    final_report = _build_status(
        final_status,
        last_completed_step,
        last_lr,
        cg_tel=cg_final,
        extra={"stop_reason": stop_reason or ("max_steps" if bounded_trial and last_completed_step < target_steps else None)},
    )
    _atomic_write_text(status_path, json.dumps(final_report, indent=2))
    if bounded_trial:
        _atomic_write_text(trial_summary_path, json.dumps(final_report, indent=2))
    if owner_update_path is not None:
        write_owner_update(owner_update_path, final_report)

    del model, ema_model, model_415_frozen, oof_models_415, opt, swa_sum
    _flush_splits()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ckpt_dir


def train_joint(
    run_dir: Path,
    train_split: Any,
    val_split: Any | None,
    pairs: list[tuple[str, int]],
    config: dict[str, Any],
    device: torch.device,
    deadline_ts: float | None = None,
    max_steps_this_run: int | None = None,
    owner_update_path: Path | None = None,
    cgroup_root: str | Path = "/sys/fs/cgroup",
    goal: str = "",
    next_step: str = "",
) -> Path:
    """Train joint dual-decoder `LunarJointDualDecUNet` end-to-end on BOTH 415 MHz & 5.8 GHz."""
    band_name = "joint"
    ckpt_dir = run_dir / band_name
    ckpt_mgr = AtomicCheckpoint(ckpt_dir)
    status_path = run_dir / "status_joint.json"
    trial_summary_path = run_dir / "trial_summary_joint.json"
    stop_file = run_dir / "STOP"

    _atomic_write_text(ckpt_dir / "config.json", json.dumps(config, indent=2))

    seed = int(config["seed"])
    deterministic = bool(config.get("deterministic", False))
    seed_everything(seed, deterministic=deterministic)
    np_rng = np.random.default_rng(seed)

    initial_cg = read_cgroup_telemetry(cgroup_root)
    mem_guard = CgroupMemoryGuard(cgroup_root=cgroup_root, initial_telemetry=initial_cg)

    physics = LunarPhysicsExtractor(
        n_ray_samples=int(config["n_ray_samples"]),
        subpixel_steps=int(config["subpixel_steps"]),
        bistatic_grid=int(config["bistatic_grid"]),
        subpixel_align=bool(config.get("subpixel_align", False)),
        exact_tx_z=bool(config.get("exact_tx_z", False)),
    ).to(device).eval()

    arch = str(config.get("arch", "joint_dualdec"))
    if arch != "joint_dualdec":
        raise ValueError(f"train_joint requires arch='joint_dualdec', got {arch!r}")
    band415_v2 = bool(config.get("band415_v2", False))
    band58_v3 = bool(config.get("band58_v3", False))
    band58_v2 = bool(config.get("band58_v2", False) or band58_v3)
    model = build_lunar_model(
        band=-1,
        arch=arch,
        width=int(config["width"]),
        use_polar=bool(config.get("use_polar", True)),
        band58_v2=band58_v2,
        band415_v2=band415_v2,
        band58_v3=band58_v3,
    ).to(device)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)

    opt = build_optimizer(
        model,
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
        head_lr_mult=float(config.get("head_lr_mult", 1.0)),
        trunk_lr_mult=float(config.get("trunk_lr_mult", 1.0)),
    )

    start_step = 0
    window_size = int(config.get("window_size", 512))
    order = _windowed_epoch_order(len(pairs), np_rng, window_size=window_size)
    cursor = 0
    swa_last_k = max(0, int(config.get("swa_last_k", 0)))
    swa_sum: dict[str, torch.Tensor] | None = None
    swa_count = 0
    swa_steps: list[int] = []
    resumed = ckpt_mgr.load_if_exists(torch.device("cpu"))
    if resumed is not None:
        model.load_state_dict(resumed["model"])
        ema_model.load_state_dict(resumed["ema_model"])
        opt.load_state_dict(resumed["optimizer"])
        start_step = int(resumed["step"])
        if "rng_state" in resumed:
            _restore_rng(resumed["rng_state"], np_rng, device)
        order = np.asarray(resumed.get("order", order), dtype=np.int64)
        cursor = int(resumed.get("cursor", 0))
        if swa_last_k > 0 and isinstance(resumed.get("swa_sum"), dict):
            swa_sum = {
                k: (
                    v.detach().to("cpu", dtype=torch.float32).clone()
                    if v.is_floating_point()
                    else v.detach().to("cpu").clone()
                )
                for k, v in resumed["swa_sum"].items()
            }
            swa_count = int(resumed.get("swa_count", 0))
            swa_steps = [int(s) for s in resumed.get("swa_steps", [])]
        del resumed
        gc.collect()
        print(f"[{band_name}] Resumed cleanly at step {start_step}/{config['steps']}", flush=True)

    target_steps = int(config["steps"])
    bounded_trial = max_steps_this_run is not None and max_steps_this_run > 0
    run_end_step = min(target_steps, start_step + int(max_steps_this_run)) if bounded_trial else target_steps
    bs = int(config["batch_size"])
    grad_accum = max(1, int(config.get("grad_accum", 1)))
    warmup_steps = min(int(config["warmup_steps"]), max(1, target_steps // 10))
    amp_enabled = bool(config["bf16"]) and device.type in ("cuda", "xpu")
    save_every = int(config["save_every"])
    anneal_frac = float(config.get("anneal_frac", 0.20))

    swa_target_steps: set[int] = set()
    if swa_last_k > 0:
        anneal_start_step = int((1.0 - anneal_frac) * target_steps)
        tail_saves = [
            s for s in range(save_every, target_steps + 1, save_every) if s >= anneal_start_step
        ]
        if target_steps >= anneal_start_step and (not tail_saves or tail_saves[-1] != target_steps):
            tail_saves.append(target_steps)
        swa_target_steps = set(tail_saves[-swa_last_k:])

    splits = {"train": train_split}
    if val_split is not None:
        splits["val"] = val_split

    def _flush_splits() -> None:
        for sp in splits.values():
            release_split_page_cache(sp)
        gc.collect()

    def _build_status(
        status_str: str,
        cur_step: int,
        cur_lr: float,
        cg_tel: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        elapsed = time.perf_counter() - t_start
        done_steps = max(0, cur_step - start_step)
        sps = done_steps / max(1e-3, elapsed) if done_steps > 0 else 0.0
        eta_min = (target_steps - cur_step) / max(1e-3, sps) / 60.0 if sps > 0 else 0.0
        tel = mem_guard.last_telemetry if cg_tel is None else cg_tel
        if not tel:
            _, _, tel = mem_guard.check()
        r4_ma = round(float(np.mean(running_rmse_415)), 4) if running_rmse_415 else None
        r5_ma = round(float(np.mean(running_rmse_58)), 4) if running_rmse_58 else None
        r_comb = round(0.5 * (r4_ma + r5_ma), 4) if (r4_ma is not None and r5_ma is not None) else None
        st: dict[str, Any] = {
            "band": band_name,
            "status": status_str,
            "step": cur_step,
            "start_step": start_step,
            "run_end_step": run_end_step,
            "target_steps": target_steps,
            "lr": round(cur_lr, 7),
            "train_rmse_415_ma64": r4_ma,
            "train_rmse_58_ma64": r5_ma,
            "train_rmse_ma64": r_comb,
            "steps_per_sec": round(sps, 2),
            "eta_minutes": round(eta_min, 1),
            "heartbeat_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "cgroup_memory": tel,
            "memory_guard": mem_guard.summary(),
            "cuda_vram": read_cuda_vram_stats(device),
            "latest_checkpoint": ckpt_mgr.last_meta,
            "goal": goal,
            "next_step": next_step,
        }
        if extra:
            st.update(extra)
        return st

    def _save_state(step_num: int) -> Path:
        nonlocal swa_sum, swa_count
        if swa_last_k > 0 and step_num in swa_target_steps and step_num not in swa_steps:
            ema_sd = ema_model.state_dict()
            if swa_sum is None:
                swa_sum = {
                    k: (
                        v.detach().to("cpu", dtype=torch.float32).clone()
                        if v.is_floating_point()
                        else v.detach().to("cpu").clone()
                    )
                    for k, v in ema_sd.items()
                }
            else:
                for k, v in ema_sd.items():
                    if v.is_floating_point():
                        swa_sum[k].add_(v.detach().to("cpu", dtype=torch.float32))
                    else:
                        swa_sum[k].copy_(v.detach().to("cpu"))
            swa_count += 1
            swa_steps.append(int(step_num))

        payload: dict[str, Any] = {
            "step": step_num,
            "band": -1,
            "config": config,
            "model": model.state_dict(),
            "ema_model": ema_model.state_dict(),
            "optimizer": opt.state_dict(),
            "rng_state": _capture_rng(np_rng, device),
            "order": order,
            "cursor": cursor,
        }
        if swa_last_k > 0 and swa_sum is not None and swa_count > 0:
            if step_num >= target_steps and swa_count >= 2:
                ema_sd = ema_model.state_dict()
                payload["swa_model"] = {
                    k: (
                        (swa_sum[k] / float(swa_count)).to(dtype=ema_sd[k].dtype)
                        if ema_sd[k].is_floating_point()
                        else swa_sum[k].clone()
                    )
                    for k in ema_sd
                }
                payload["swa_count"] = swa_count
                payload["swa_steps"] = list(swa_steps)
            elif step_num < target_steps:
                payload["swa_sum"] = swa_sum
                payload["swa_count"] = swa_count
                payload["swa_steps"] = list(swa_steps)
        _flush_splits()
        return ckpt_mgr.save(payload)

    t_start = time.perf_counter()
    running_rmse_415: list[float] = []
    running_rmse_58: list[float] = []
    maps_read = 0
    maps_since_check = 0
    check_every_maps = max(bs, min(64, window_size))
    last_completed_step = start_step
    last_saved_step = start_step if ckpt_mgr.last_meta is not None else -1
    last_lr = _lr_for_step(start_step, target_steps, float(config["lr"]), float(config["min_lr"]), warmup_steps)
    stop_reason: str | None = None

    try:
        for step in range(start_step, run_end_step):
            if stop_file.exists():
                stop_reason = "stop_file"
                print(f"[{band_name}] STOP file detected at step {step}; saving and exiting.", flush=True)
                break
            if deadline_ts is not None and time.time() >= deadline_ts:
                stop_reason = "deadline"
                print(f"[{band_name}] Time budget reached at step {step}; saving and exiting.", flush=True)
                break

            lr = _lr_for_step(step, target_steps, float(config["lr"]), float(config["min_lr"]), warmup_steps)
            last_lr = lr
            for pg in opt.param_groups:
                pg["lr"] = lr * float(pg.get("lr_mult", 1.0))

            opt.zero_grad(set_to_none=True)
            step_mse4_sum = 0.0
            step_mse5_sum = 0.0

            for _acc in range(grad_accum):
                if cursor + bs > len(order):
                    order = _windowed_epoch_order(len(pairs), np_rng, window_size=window_size)
                    cursor = 0
                    _flush_splits()
                batch_indices = order[cursor : cursor + bs]
                cursor += bs

                hms, txs, y4s, m4s, y5s, m5s = [], [], [], [], [], []
                for idx in batch_indices:
                    sp_name, row_i = pairs[int(idx)]
                    sp = splits[sp_name]
                    hms.append(sp.heightmap(row_i))
                    txs.append(sp.tx(row_i))
                    y4s.append(sp.pathloss(row_i, "415"))
                    m4s.append(sp.mask(row_i, "415"))
                    y5s.append(sp.pathloss(row_i, "58"))
                    m5s.append(sp.mask(row_i, "58"))
                maps_read += bs
                maps_since_check += bs

                hm_t = torch.from_numpy(np.stack(hms)).unsqueeze(1).to(device, non_blocking=True)
                tx_t = torch.from_numpy(np.asarray(txs, dtype=np.int64)).to(device, non_blocking=True)
                y4_t = torch.from_numpy(np.stack(y4s).astype(np.float32)).to(device, non_blocking=True)
                m4_t = torch.from_numpy(np.stack(m4s)).to(device, non_blocking=True)
                y5_t = torch.from_numpy(np.stack(y5s).astype(np.float32)).to(device, non_blocking=True)
                m5_t = torch.from_numpy(np.stack(m5s)).to(device, non_blocking=True)

                bundle = physics(hm_t, tx_t)
                fh, rk = D4_SYMMETRIES[int(np_rng.integers(0, len(D4_SYMMETRIES)))]
                bundle_aug = bundle.apply_d4(fh, rk)
                del bundle, hm_t, tx_t
                y4_aug = apply_d4_spatial(y4_t.unsqueeze(1), fh, rk).squeeze(1)
                m4_aug = apply_d4_spatial(m4_t.unsqueeze(1), fh, rk).squeeze(1)
                y5_aug = apply_d4_spatial(y5_t.unsqueeze(1), fh, rk).squeeze(1)
                m5_aug = apply_d4_spatial(m5_t.unsqueeze(1), fh, rk).squeeze(1)
                del y4_t, m4_t, y5_t, m5_t

                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    p4, s4, a4, p5, s5, a5 = model.forward_train(bundle_aug, rot_k=rk, flip_h=fh)
                    loss_415, mse_415 = metric_aligned_loss(
                        pred=p4,
                        spec_preds=s4,
                        aux=a4,
                        y=y4_aug,
                        mask=m4_aug,
                        clearance_m=bundle_aug.clearance_m,
                        band=0,
                        step=step + 1,
                        target_steps=target_steps,
                        anneal_frac=anneal_frac,
                    )
                    loss_58, mse_58 = metric_aligned_loss(
                        pred=p5,
                        spec_preds=s5,
                        aux=a5,
                        y=y5_aug,
                        mask=m5_aug,
                        clearance_m=bundle_aug.clearance_m,
                        band=1,
                        step=step + 1,
                        target_steps=target_steps,
                        y_415=y4_aug,
                        mask_415=m4_aug,
                        anneal_frac=anneal_frac,
                    )
                    loss = 0.5 * (loss_415 + loss_58)

                if not torch.isfinite(loss):
                    raise RuntimeError(f"[{band_name}] Non-finite loss at step {step + 1}: {loss.item()}")

                (loss / float(grad_accum)).backward()
                step_mse4_sum += float(mse_415.detach().cpu()) / float(grad_accum)
                step_mse5_sum += float(mse_58.detach().cpu()) / float(grad_accum)
                del bundle_aug, y4_aug, m4_aug, y5_aug, m5_aug, p4, s4, a4, p5, s5, a5, loss_415, loss_58, mse_415, mse_58, loss

            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["grad_clip"]))
            opt.step()
            opt.zero_grad(set_to_none=True)
            _update_ema(ema_model, model, step + 1, base_decay=float(config["ema_decay"]))
            last_completed_step = step + 1

            running_rmse_415.append(math.sqrt(max(0.0, step_mse4_sum)))
            running_rmse_58.append(math.sqrt(max(0.0, step_mse5_sum)))
            if len(running_rmse_415) > 64:
                running_rmse_415.pop(0)
            if len(running_rmse_58) > 64:
                running_rmse_58.pop(0)

            if maps_read >= window_size:
                _flush_splits()
                maps_read = 0
                maps_since_check = 0
                mem_guard.check()
            elif maps_since_check >= check_every_maps:
                maps_since_check = 0
                should_flush, reasons, _ = mem_guard.check()
                if should_flush:
                    _flush_splits()
                    print(
                        f"[{band_name}] Proactive page-cache flush at step {last_completed_step} "
                        f"reasons={reasons} ram={mem_guard.last_telemetry.get('memory_current_gib')}GiB "
                        f"swap={mem_guard.last_telemetry.get('swap_current_mib')}MiB",
                        flush=True,
                    )

            next_step_num = last_completed_step
            is_end_of_run = next_step_num == run_end_step
            if next_step_num % save_every == 0 or is_end_of_run:
                _save_state(next_step_num)
                last_saved_step = next_step_num

            if next_step_num % 32 == 0 or is_end_of_run or next_step_num == last_saved_step:
                _, _, cg_now = mem_guard.check()
                st_label = (
                    "complete"
                    if next_step_num == target_steps
                    else ("trial_complete" if bounded_trial and is_end_of_run else "running")
                )
                st = _build_status(st_label, next_step_num, lr, cg_tel=cg_now)
                _atomic_write_text(status_path, json.dumps(st, indent=2))
                if owner_update_path is not None and (next_step_num == last_saved_step or is_end_of_run):
                    write_owner_update(owner_update_path, st)
                if next_step_num % 128 == 0 or is_end_of_run or target_steps <= 64 or bounded_trial:
                    print(
                        f"[{band_name}] step {next_step_num}/{target_steps} "
                        f"| rmse64={st['train_rmse_ma64']:.4f} "
                        f"(415={st['train_rmse_415_ma64']:.4f}, 58={st['train_rmse_58_ma64']:.4f}) "
                        f"| lr={lr:.2e} | {st['steps_per_sec']:.2f} step/s | ram={cg_now.get('memory_current_gib')}GiB",
                        flush=True,
                    )
    except Exception as exc:
        if not _is_cuda_oom(exc):
            raise
        opt.zero_grad(set_to_none=True)
        _flush_splits()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if last_completed_step > last_saved_step and last_completed_step > 0:
            _save_state(last_completed_step)
            last_saved_step = last_completed_step
        _, _, cg_oom = mem_guard.check()
        vram_oom = read_cuda_vram_stats(device)
        st_oom = _build_status(
            "cuda_oom",
            last_completed_step,
            last_lr,
            cg_tel=cg_oom,
            extra={"error": str(exc), "stop_reason": "cuda_oom"},
        )
        _atomic_write_text(status_path, json.dumps(st_oom, indent=2))
        if owner_update_path is not None:
            write_owner_update(owner_update_path, st_oom)
        raise RuntimeError(
            f"[{band_name}] Shared-GPU CUDA OOM at step {last_completed_step} "
            f"(saved checkpoint step={last_saved_step}, vram={vram_oom}): {exc}"
        ) from exc

    if last_saved_step < last_completed_step:
        _save_state(last_completed_step)
        last_saved_step = last_completed_step

    _, _, cg_final = mem_guard.check()
    final_status = (
        "complete"
        if last_completed_step >= target_steps
        else ("trial_complete" if bounded_trial and stop_reason is None else f"stopped_{stop_reason or 'early'}")
    )
    final_report = _build_status(
        final_status,
        last_completed_step,
        last_lr,
        cg_tel=cg_final,
        extra={"stop_reason": stop_reason or ("max_steps" if bounded_trial and last_completed_step < target_steps else None)},
    )
    _atomic_write_text(status_path, json.dumps(final_report, indent=2))
    if bounded_trial:
        _atomic_write_text(trial_summary_path, json.dumps(final_report, indent=2))
    if owner_update_path is not None:
        write_owner_update(owner_update_path, final_report)

    del model, ema_model, opt, swa_sum
    _flush_splits()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ckpt_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean leak-free Sep56 trainer for lunar-gc1")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--band", choices=("both", "415", "58", "joint"), default="both")
    parser.add_argument("--steps", type=int, default=28000)
    parser.add_argument("--max-steps", type=int, default=0, help="Bound steps executed in this run without changing cosine LR horizon")
    parser.add_argument("--trial-steps", type=int, default=0, help="Alias for --max-steps for bounded validation trials")
    parser.add_argument("--window-size", type=int, default=512, help="Windowed shuffle size in maps (512 ~= 175 MiB working set)")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--arch", choices=MODEL_ARCHS, default="sep_resunet", help="Model architecture family")
    parser.add_argument("--width", type=int, default=56)
    parser.add_argument("--pretrained", action="store_true", help=f"Load ImageNet-1K pretrained trunk weights at Step 0 ({', '.join(PRETRAINED_ARCHS)})")
    parser.add_argument("--trunk-lr-mult", type=float, default=None, help="Differential LR multiplier on pretrained trunk params (default 0.25 with --pretrained else 1.0)")
    polar_group = parser.add_mutually_exclusive_group()
    polar_group.add_argument("--use-polar", dest="use_polar", action="store_true", default=None, help="Enable RegimeGatedPolarBranch")
    polar_group.add_argument("--no-polar", dest="use_polar", action="store_false", help="Disable RegimeGatedPolarBranch")
    parser.add_argument("--use-axial", action="store_true", help="Enable 32x32 SymmetricAxialAttention2D bottleneck in LunarSepResUNet")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--head-lr-mult", type=float, default=1.0, help="Differential LR multiplier on model.head parameters")
    parser.add_argument("--stage2-noise-sigma", type=float, default=0.75, help="Gaussian dB noise sigma on frozen 415 pred during band58 training (0 disables)")
    parser.add_argument("--stage2-smooth-sigma", type=float, default=0.0, help="Spatially smoothed Stage-2 noise sigma on live 415 pred, cosine-annealed to 0 over anneal_frac (0 disables)")
    parser.add_argument("--stage2-blur-prob", type=float, default=0.0, help="Probability of mild 3x3 low-pass blend on live 415 pred during band58 training (0 disables)")
    parser.add_argument("--swa-last-k", type=int, default=0, help="Average last K EMA checkpoints inside the final anneal_frac tail on CPU into swa_model (0 disables)")
    parser.add_argument("--subpixel-align", action="store_true", help="Enable exact (+0.5, -0.5) TX-to-grid subpixel alignment, D4-continuous tx_sub_rc, and fractional obstacle mesh scaling")
    parser.add_argument("--exact-tx-z", action="store_true", help="Physics features use the simulator's exact TX z, floor(hm[r+1,c]+3) (organizers' 2026-12-07 correction; E007)")
    parser.add_argument("--anneal-frac", type=float, default=0.20, help="Final fraction of steps over which aux/regime weights cosine-anneal to 0.0")
    parser.add_argument("--band415-v2", action="store_true", help="Enable band415-v2 clean sidecar features, non-saturating grazing MoE, and shadow anchor (band=0 only)")
    parser.add_argument("--band58-v2", action="store_true", help="Enable band58-v2 clean sidecar features, smooth H33 blend, and Broad/Shadow anchors (band=1 only)")
    parser.add_argument("--band58-v3", action="store_true", help="Enable band58-v3 zero-leak void-cliff head, calibrated shadow prior, and void-gated upsampling (band=1 only; implies band58-v2)")
    parser.add_argument("--n-folds", type=int, default=0, help="Number of terrain-grouped K-fold splits for band415 (0 = disabled / full fit)")
    parser.add_argument("--fold-id", type=int, default=-1, help="Held-out fold index in [0, n_folds-1] excluded during band415 training")
    parser.add_argument("--oof-415-dirs", nargs="+", type=Path, default=None, help="K frozen band415 fold checkpoint dirs for zero-disk live OOF band58 conditioning")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subpixel-steps", type=int, default=48)
    parser.add_argument("--bistatic-grid", type=int, default=96)
    parser.add_argument("--save-every", type=int, default=512)
    parser.add_argument("--deterministic", action="store_true", help="Enable PyTorch deterministic algorithms (warn_only=True)")
    parser.add_argument("--hours", type=float, default=0.0, help="Optional soft wall-clock budget in hours")
    parser.add_argument("--train-on-val", action="store_true", help="Legal C5 post-freeze refit on train+val (28,050 maps)")
    parser.add_argument("--exclude-holdout", action="store_true", help="With --train-on-val: keep the locked holdout terrains out of the refit")
    parser.add_argument("--init-from", type=Path, default=None, help="Warm start each band from this finished run's final EMA weights (fresh optimizer)")
    parser.add_argument("--smoke", action="store_true", help="Quick 16-step verification run")
    parser.add_argument("--eval-tta", choices=("1x", "2x", "4x", "8x"), default="4x")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--owner-update-path", type=Path, default=None, help="Optional markdown path (e.g. /workspace/OWNER-UPDATE.md)")
    parser.add_argument("--goal", type=str, default="", help="Goal text written to OWNER-UPDATE.md")
    parser.add_argument("--next-step", type=str, default="", help="Next-step text written to OWNER-UPDATE.md")
    args = parser.parse_args()

    if args.n_folds < 0 or args.n_folds == 1:
        raise ValueError(f"--n-folds must be 0 (disabled) or >= 2, got {args.n_folds}")
    if args.n_folds >= 2:
        if not (0 <= args.fold_id < args.n_folds):
            raise ValueError(f"--fold-id must be in [0, {args.n_folds - 1}] when --n-folds={args.n_folds}, got {args.fold_id}")
    elif args.fold_id >= 0:
        raise ValueError("--fold-id requires --n-folds >= 2")
    if args.oof_415_dirs is not None and len(args.oof_415_dirs) < 2:
        raise ValueError("--oof-415-dirs requires at least 2 fold checkpoint directories")
    if args.stage2_smooth_sigma < 0.0:
        raise ValueError(f"--stage2-smooth-sigma must be >= 0, got {args.stage2_smooth_sigma}")
    if not (0.0 <= args.stage2_blur_prob <= 1.0):
        raise ValueError(f"--stage2-blur-prob must be in [0, 1], got {args.stage2_blur_prob}")
    if args.swa_last_k < 0:
        raise ValueError(f"--swa-last-k must be >= 0, got {args.swa_last_k}")
    if args.arch == "joint_dualdec" and args.band in ("415", "58"):
        raise ValueError(
            f"--arch joint_dualdec trains both bands jointly; pass --band joint (or --band both), got --band {args.band}"
        )
    if args.band == "joint" and args.arch != "joint_dualdec":
        raise ValueError(f"--band joint requires --arch joint_dualdec, got --arch {args.arch}")
    if args.pretrained and args.arch not in PRETRAINED_ARCHS:
        raise ValueError(f"--pretrained is only supported with --arch in {PRETRAINED_ARCHS}, got --arch {args.arch}")
    if args.use_axial and args.arch != "sep_resunet":
        raise ValueError(f"--use-axial is only supported with --arch sep_resunet, got --arch {args.arch}")

    default_use_polar = args.arch != "convnext_axial"
    use_polar = default_use_polar if args.use_polar is None else bool(args.use_polar)
    trunk_lr_mult = (
        float(args.trunk_lr_mult)
        if args.trunk_lr_mult is not None
        else (0.25 if args.pretrained else 1.0)
    )
    if trunk_lr_mult <= 0.0:
        raise ValueError(f"--trunk-lr-mult must be > 0, got {trunk_lr_mult}")

    if args.smoke:
        args.steps = 16
        args.save_every = 8

    step_caps = [v for v in (args.max_steps, args.trial_steps) if v > 0]
    max_steps_this_run = min(step_caps) if step_caps else None

    device = torch.device("cuda" if torch.cuda.is_available() else ("xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"))

    args.run_dir.mkdir(parents=True, exist_ok=True)
    train_split = load_split("train")
    # Defer loading val_split during strict fit-only training to avoid unnecessary RAM/mmap retention.
    val_split = load_split("val") if args.train_on_val else None
    if args.exclude_holdout and not args.train_on_val:
        raise ValueError("--exclude-holdout requires --train-on-val")
    src_kw = {"exclude_holdout": True} if args.exclude_holdout else {}
    pairs, split_meta = resolve_training_sources(train_split, val_split, train_on_val=args.train_on_val, **src_kw)

    pairs_415 = pairs
    if args.n_folds >= 2 and 0 <= args.fold_id < args.n_folds:
        terrain_folds = assign_terrain_folds(train_split, pairs, n_folds=args.n_folds)
        pairs_415 = [
            (sp, row_i)
            for sp, row_i in pairs
            if sp != "train" or terrain_folds[str(train_split.terrain_ids[row_i])] != args.fold_id
        ]
        heldout_t = {t for t, f in terrain_folds.items() if f == args.fold_id}
        kept_t = {str(train_split.terrain_ids[row_i]) for sp, row_i in pairs_415 if sp == "train"}
        if kept_t & heldout_t:
            raise AssertionError(f"LEAKAGE DETECTED: fold {args.fold_id} terrain overlap!")
        split_meta = {
            **split_meta,
            "n_folds": int(args.n_folds),
            "fold_id": int(args.fold_id),
            "fold_train_maps": len(pairs_415),
            "fold_train_terrains": len(kept_t),
            "fold_heldout_terrains": len(heldout_t),
        }

    config = {
        "arch": str(args.arch),
        "width": args.width,
        "use_polar": use_polar,
        "use_axial": bool(args.use_axial),
        "pretrained": bool(args.pretrained),
        "trunk_lr_mult": trunk_lr_mult,
        "band415_v2": bool(args.band415_v2),
        "band58_v2": bool(args.band58_v2 or args.band58_v3),
        "band58_v3": bool(args.band58_v3),
        "subpixel_align": bool(args.subpixel_align),
        "exact_tx_z": bool(args.exact_tx_z),
        "n_ray_samples": 128,
        "subpixel_steps": args.subpixel_steps,
        "bistatic_grid": args.bistatic_grid,
        "steps": args.steps,
        "window_size": args.window_size,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "head_lr_mult": args.head_lr_mult,
        "warmup_steps": 500,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "ema_decay": args.ema_decay,
        "stage2_noise_sigma_db": args.stage2_noise_sigma,
        "stage2_smooth_sigma": args.stage2_smooth_sigma,
        "stage2_blur_prob": args.stage2_blur_prob,
        "swa_last_k": args.swa_last_k,
        "anneal_frac": args.anneal_frac,
        "bf16": True,
        "seed": args.seed,
        "deterministic": bool(args.deterministic),
        "save_every": args.save_every,
        "split": split_meta,
        "provenance": collect_run_provenance(train_split, val_split, device=device),
    }
    if args.init_from is not None:
        config["init_from"] = str(args.init_from)
    if args.oof_415_dirs is not None:
        config["oof_415_dirs"] = [str(p) for p in args.oof_415_dirs]
    _atomic_write_text(args.run_dir / "config.json", json.dumps(config, indent=2))
    print(f"[lunar.train] device={device} | split={split_meta} | window_size={args.window_size}", flush=True)

    deadline = (time.time() + args.hours * 3600.0) if args.hours > 0 else None

    if args.arch == "joint_dualdec":
        train_joint(
            args.run_dir,
            train_split,
            val_split,
            pairs_415,
            config,
            device,
            deadline_ts=deadline,
            max_steps_this_run=max_steps_this_run,
            owner_update_path=args.owner_update_path,
            goal=args.goal,
            next_step=args.next_step,
        )
    else:
        if args.band in ("both", "415"):
            train_band(
                0,
                args.run_dir,
                train_split,
                val_split,
                pairs_415,
                config,
                device,
                deadline_ts=deadline,
                max_steps_this_run=max_steps_this_run,
                owner_update_path=args.owner_update_path,
                goal=args.goal,
                next_step=args.next_step,
            )
        if args.band in ("both", "58"):
            train_band(
                1,
                args.run_dir,
                train_split,
                val_split,
                pairs,
                config,
                device,
                frozen_415_dir=None if args.oof_415_dirs else (args.run_dir / "band415"),
                oof_415_dirs=args.oof_415_dirs,
                deadline_ts=deadline,
                max_steps_this_run=max_steps_this_run,
                owner_update_path=args.owner_update_path,
                goal=args.goal,
                next_step=args.next_step,
            )

    # Release train_split before optional post-training eval to keep peak RAM bounded.
    release_split_page_cache(train_split)
    del train_split
    gc.collect()

    if not args.skip_eval and args.band in ("both", "joint") and not args.train_on_val and max_steps_this_run is None:
        val_split = load_split("val")
        if args.arch == "joint_dualdec":
            pipe = LunarInferencePipeline(ckpt_joint_dir=args.run_dir / "joint", device=device, tta_mode=args.eval_tta)
        else:
            pipe = LunarInferencePipeline(args.run_dir / "band415", args.run_dir / "band58", device=device, tta_mode=args.eval_tta)
        bench = pipe.benchmark_batch1(val_split.heightmap(0), val_split.tx(0))
        _atomic_write_text(args.run_dir / "runtime_benchmark.json", json.dumps(bench, indent=2))
        print(f"[lunar.train] Live batch-1 latency: {json.dumps(bench)}", flush=True)

        if not args.smoke:
            ev_1x = pipe.evaluate_val(val_split, batch_size=args.batch_size, tta_mode="1x")
            ev_tta = pipe.evaluate_val(val_split, batch_size=args.batch_size, tta_mode=args.eval_tta)
            _atomic_write_text(args.run_dir / "val_2330_1x.json", json.dumps(ev_1x, indent=2))
            _atomic_write_text(args.run_dir / f"val_2330_{args.eval_tta}.json", json.dumps(ev_tta, indent=2))
            summary = {
                "val_2330_1x": ev_1x["full_val"],
                f"val_2330_{args.eval_tta}": ev_tta["full_val"],
                "test_weighted_77_23": ev_tta["test_weighted_77_23"],
                "strata": ev_tta["strata"],
                "latency_batch1": bench,
                "cgroup_memory": read_cgroup_telemetry(),
                "cuda_vram": read_cuda_vram_stats(device),
            }
            _atomic_write_text(args.run_dir / "certification_summary.json", json.dumps(summary, indent=2))
            print(f"[lunar.train] FULL 2,330 VAL CERTIFIED:\n{json.dumps(summary, indent=2)}", flush=True)
        release_split_page_cache(val_split)
        del val_split
        gc.collect()


if __name__ == "__main__":
    main()
