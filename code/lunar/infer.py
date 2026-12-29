"""Standalone <500 ms/map inference, official 2,330-val certifier, checkpoint verifier, and test exporter.

Usage:
  python -m lunar.infer --ckpt-dir runs/clean-sep56-v1 --verify-ckpt
  python -m lunar.infer --ckpt-dir runs/clean-sep56-v1 --eval-val --benchmark --tta 4x
  python -m lunar.infer --ckpt-dir runs/clean-sep56-v1 --predict-test data/test --out submissions/final
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lunar.data import load_split
from lunar.models import build_lunar_model
from lunar.physics import LunarPhysicsExtractor
from lunar.stats import pooled_rmse, terrain_bootstrap

_MIB = float(1024 ** 2)
_GIB = float(1024 ** 3)

CGROUP_MEMORY_FILES: tuple[str, ...] = (
    "memory.current",
    "memory.high",
    "memory.max",
    "memory.swap.current",
    "memory.swap.max",
    "memory.events",
    "memory.pressure",
)


def _parse_cgroup_int(raw: str | None) -> int | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text or text == "max":
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _parse_cgroup_events(raw: str | None) -> dict[str, int]:
    events: dict[str, int] = {}
    if not raw:
        return events
    for line in raw.splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            try:
                events[parts[0]] = int(parts[1])
            except ValueError:
                pass
    return events


def _parse_cgroup_pressure(raw: str | None) -> dict[str, dict[str, float | int]]:
    pressure: dict[str, dict[str, float | int]] = {}
    if not raw:
        return pressure
    for line in raw.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        scope = parts[0]
        entry: dict[str, float | int] = {}
        for token in parts[1:]:
            if "=" not in token:
                continue
            k, v = token.split("=", 1)
            try:
                entry[k] = int(v) if k == "total" else float(v)
            except ValueError:
                pass
        if entry:
            pressure[scope] = entry
    return pressure


def read_cgroup_telemetry(cgroup_root: str | Path = "/sys/fs/cgroup") -> dict[str, Any]:
    """Read all 7 cgroup v2 memory/swap/events/pressure files without modifying controls."""
    base = Path(cgroup_root)
    raw: dict[str, str | None] = {}
    for name in CGROUP_MEMORY_FILES:
        try:
            raw[name] = (base / name).read_text(encoding="utf-8").strip()
        except OSError:
            raw[name] = None

    mem_cur = _parse_cgroup_int(raw["memory.current"])
    mem_high = _parse_cgroup_int(raw["memory.high"])
    mem_max = _parse_cgroup_int(raw["memory.max"])
    swap_cur = _parse_cgroup_int(raw["memory.swap.current"])
    swap_max = _parse_cgroup_int(raw["memory.swap.max"])
    finite_limits = [v for v in (mem_max, mem_high) if v is not None and v > 0]
    eff_limit = min(finite_limits) if finite_limits else None

    return {
        "raw": raw,
        "memory_current_bytes": mem_cur,
        "memory_high_bytes": mem_high,
        "memory_max_bytes": mem_max,
        "effective_limit_bytes": eff_limit,
        "swap_current_bytes": swap_cur,
        "swap_max_bytes": swap_max,
        "memory_current_gib": round(mem_cur / _GIB, 4) if mem_cur is not None else None,
        "memory_high_gib": round(mem_high / _GIB, 4) if mem_high is not None else None,
        "memory_max_gib": round(mem_max / _GIB, 4) if mem_max is not None else None,
        "effective_limit_gib": round(eff_limit / _GIB, 4) if eff_limit is not None else None,
        "swap_current_mib": round(swap_cur / _MIB, 2) if swap_cur is not None else None,
        "swap_max_mib": round(swap_max / _MIB, 2) if swap_max is not None else None,
        "events": _parse_cgroup_events(raw["memory.events"]),
        "pressure": _parse_cgroup_pressure(raw["memory.pressure"]),
    }


def read_cuda_vram_stats(device: torch.device) -> dict[str, Any]:
    """Read live CUDA VRAM allocation, reservation, and free/total device headroom."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return {"available": False, "device": str(device)}
    try:
        free_b, total_b = torch.cuda.mem_get_info(device)
        alloc_b = int(torch.cuda.memory_allocated(device))
        res_b = int(torch.cuda.memory_reserved(device))
        max_alloc_b = int(torch.cuda.max_memory_allocated(device))
        max_res_b = int(torch.cuda.max_memory_reserved(device))
        return {
            "available": True,
            "device": torch.cuda.get_device_name(device),
            "free_bytes": int(free_b),
            "total_bytes": int(total_b),
            "allocated_bytes": alloc_b,
            "reserved_bytes": res_b,
            "max_allocated_bytes": max_alloc_b,
            "max_reserved_bytes": max_res_b,
            "free_gib": round(free_b / _GIB, 4),
            "total_gib": round(total_b / _GIB, 4),
            "allocated_mib": round(alloc_b / _MIB, 2),
            "reserved_mib": round(res_b / _MIB, 2),
            "max_allocated_mib": round(max_alloc_b / _MIB, 2),
            "max_reserved_mib": round(max_res_b / _MIB, 2),
        }
    except RuntimeError as exc:
        return {"available": False, "device": str(device), "error": str(exc)}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def evict_file_page_cache(path: Path) -> None:
    """Best-effort Linux POSIX_FADV_DONTNEED eviction for a single file (no-op on Windows)."""
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def release_split_page_cache(split: Any) -> None:
    """Close mmap handles and drop Linux OS page cache so .npy mmaps never bloat cgroup/WSL2 RAM."""
    cache = getattr(split, "_cache", None)
    if isinstance(cache, dict):
        cache.clear()
    gc.collect()
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        root = getattr(split, "root", None)
        sp_name = getattr(split, "split", None)
        if root is not None and sp_name is not None:
            for npy_file in Path(root).glob(f"{sp_name}_*.npy"):
                evict_file_page_cache(npy_file)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp"
    tmp_path.write_text(text, encoding="utf-8")
    with tmp_path.open("rb+") as f:
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def compute_eval_flush_threshold_bytes(telemetry: dict[str, Any]) -> int | None:
    """Compute proactive page-cache flush ceiling from `min(memory.max, memory.high)`.

    Targets <= 0.75 * effective_limit, capped at <= 1.5 GiB under <= 2 GiB pressure
    and <= 3.6 GiB otherwise.
    """
    eff = telemetry.get("effective_limit_bytes")
    if eff is None or eff <= 0:
        return None
    proactive = int(eff * 0.75)
    cap = int(1.5 * _GIB) if eff <= int(2.0 * _GIB) else int(3.6 * _GIB)
    return min(proactive, cap)


class EvalCgroupGuard:
    """Lightweight cgroup v2 guard for streamed validation with proactive flushes & fail-fast aborts."""

    def __init__(
        self,
        cgroup_root: str | Path = "/sys/fs/cgroup",
        swap_trigger_bytes: int = int(64 * _MIB),
        swap_abort_ratio: float = 0.85,
        initial_telemetry: dict[str, Any] | None = None,
    ):
        self.cgroup_root = Path(cgroup_root)
        self.swap_trigger_bytes = int(swap_trigger_bytes)
        self.swap_abort_ratio = float(swap_abort_ratio)
        self.peak_ram_bytes: int = 0
        self.peak_swap_bytes: int = 0
        self.flush_count: int = 0
        self.flush_reasons: dict[str, int] = {}
        self.last_telemetry: dict[str, Any] = {}
        self.last_threshold_bytes: int | None = None

        tel = read_cgroup_telemetry(self.cgroup_root) if initial_telemetry is None else initial_telemetry
        self.last_telemetry = tel
        events = tel.get("events") or {}
        self.initial_high_events: int = int(events.get("high", 0))
        self.initial_max_events: int = int(events.get("max", 0))
        self.initial_oom_events: int = int(events.get("oom", 0))
        self.initial_oom_kill_events: int = int(events.get("oom_kill", 0))
        self._last_high_events: int = self.initial_high_events
        self._last_swap_bytes: int = 0

        mem_cur = tel.get("memory_current_bytes")
        swap_cur = tel.get("swap_current_bytes")
        if mem_cur is not None:
            self.peak_ram_bytes = max(self.peak_ram_bytes, int(mem_cur))
        if swap_cur is not None:
            self.peak_swap_bytes = max(self.peak_swap_bytes, int(swap_cur))
            self._last_swap_bytes = int(swap_cur)
        self.last_threshold_bytes = compute_eval_flush_threshold_bytes(tel)

    def check(
        self,
        *,
        periodic: bool = False,
        telemetry: dict[str, Any] | None = None,
    ) -> tuple[bool, list[str], list[str], dict[str, Any]]:
        """Read telemetry, update peaks/deltas, and return (should_flush, flush_reasons, abort_reasons, telemetry)."""
        tel = read_cgroup_telemetry(self.cgroup_root) if telemetry is None else telemetry
        self.last_telemetry = tel
        flush_reasons: list[str] = []
        abort_reasons: list[str] = []

        mem_cur = tel.get("memory_current_bytes")
        swap_cur = tel.get("swap_current_bytes")
        swap_max = tel.get("swap_max_bytes")
        events = tel.get("events") or {}

        if mem_cur is not None:
            self.peak_ram_bytes = max(self.peak_ram_bytes, int(mem_cur))
        if swap_cur is not None:
            self.peak_swap_bytes = max(self.peak_swap_bytes, int(swap_cur))

        max_delta = max(0, int(events.get("max", self.initial_max_events)) - self.initial_max_events)
        oom_delta = max(0, int(events.get("oom", self.initial_oom_events)) - self.initial_oom_events)
        oom_kill_delta = max(0, int(events.get("oom_kill", self.initial_oom_kill_events)) - self.initial_oom_kill_events)
        if max_delta > 0:
            abort_reasons.append(f"max_events_delta={max_delta}")
        if oom_delta > 0:
            abort_reasons.append(f"oom_events_delta={oom_delta}")
        if oom_kill_delta > 0:
            abort_reasons.append(f"oom_kill_delta={oom_kill_delta}")
        if (
            swap_cur is not None
            and swap_max is not None
            and int(swap_max) > 0
            and int(swap_cur) >= self.swap_abort_ratio * int(swap_max)
        ):
            pct = 100.0 * int(swap_cur) / float(swap_max)
            abort_reasons.append(
                f"swap_critical={int(swap_cur) / _MIB:.1f}/{int(swap_max) / _MIB:.1f}MiB ({pct:.1f}%)"
            )

        threshold = compute_eval_flush_threshold_bytes(tel)
        self.last_threshold_bytes = threshold
        if mem_cur is not None and threshold is not None and int(mem_cur) >= threshold:
            flush_reasons.append("ram_threshold")

        if swap_cur is not None:
            sc = int(swap_cur)
            if sc > self.swap_trigger_bytes and (
                sc > self._last_swap_bytes or self._last_swap_bytes <= self.swap_trigger_bytes
            ):
                flush_reasons.append("swap_growth")
            self._last_swap_bytes = sc

        if "high" in events:
            high_ev = int(events["high"])
            if high_ev > self._last_high_events:
                flush_reasons.append("cgroup_high_event")
            self._last_high_events = high_ev

        if periodic:
            flush_reasons.append("periodic")

        if flush_reasons and not abort_reasons:
            self.flush_count += 1
            for r in flush_reasons:
                self.flush_reasons[r] = self.flush_reasons.get(r, 0) + 1

        return bool(flush_reasons), flush_reasons, abort_reasons, tel

    def summary(self) -> dict[str, Any]:
        events = self.last_telemetry.get("events") or {}
        cur_high = int(events.get("high", self._last_high_events))
        cur_max = int(events.get("max", self.initial_max_events))
        cur_oom = int(events.get("oom", self.initial_oom_events))
        cur_oom_kill = int(events.get("oom_kill", self.initial_oom_kill_events))
        return {
            "peak_ram_gib": round(self.peak_ram_bytes / _GIB, 4) if self.peak_ram_bytes else None,
            "peak_swap_mib": round(self.peak_swap_bytes / _MIB, 2) if self.peak_swap_bytes else 0.0,
            "flush_threshold_gib": (
                round(self.last_threshold_bytes / _GIB, 4)
                if self.last_threshold_bytes is not None
                else None
            ),
            "flush_count": self.flush_count,
            "flush_reasons": dict(self.flush_reasons),
            "high_events_delta": max(0, cur_high - self.initial_high_events),
            "max_events_delta": max(0, cur_max - self.initial_max_events),
            "oom_events_delta": max(0, cur_oom - self.initial_oom_events),
            "oom_kill_delta": max(0, cur_oom_kill - self.initial_oom_kill_events),
        }


def select_representative_val_indices(val_split: Any, max_maps: int = 0) -> np.ndarray:
    """Return deterministic indices for full val (`max_maps <= 0`) or a stratified multi/single subset."""
    n_total = len(val_split)
    if max_maps <= 0 or max_maps >= n_total:
        return np.arange(n_total, dtype=np.int64)

    def _evenly_spaced(arr: np.ndarray, k: int) -> np.ndarray:
        if k <= 0:
            return np.empty(0, dtype=np.int64)
        if k >= len(arr):
            return arr.astype(np.int64)
        pos = np.floor(np.linspace(0.0, len(arr) - 1, num=k) + 0.5).astype(np.int64)
        return arr[pos].astype(np.int64)

    multi = np.asarray(val_split.multi, dtype=bool)
    multi_idx = np.flatnonzero(multi)
    single_idx = np.flatnonzero(~multi)

    if len(multi_idx) == 0 or len(single_idx) == 0:
        return _evenly_spaced(np.arange(n_total, dtype=np.int64), max_maps)

    if max_maps == 1:
        pool = multi_idx if len(multi_idx) >= len(single_idx) else single_idx
        return _evenly_spaced(pool, 1)

    n_multi = int(round(max_maps * (len(multi_idx) / float(n_total))))
    n_multi = max(1, min(len(multi_idx), max_maps - 1, n_multi))
    n_single = max_maps - n_multi
    if n_single > len(single_idx):
        n_single = len(single_idx)
        n_multi = max_maps - n_single

    sel = np.concatenate([_evenly_spaced(multi_idx, n_multi), _evenly_spaced(single_idx, n_single)])
    return np.sort(sel)


def write_eval_owner_update(path: Path, report: dict[str, Any]) -> Path:
    """Atomically write validation status, throughput, 7-file cgroup telemetry, swap peak, and VRAM."""
    cg = report.get("cgroup_memory") or {}
    raw_cg = cg.get("raw") or {}
    guard = report.get("memory_guard") or {}
    vram = report.get("cuda_vram") or {}
    full_val = report.get("full_val") or {}
    w77 = report.get("test_weighted_77_23") or {}

    updated_utc = report.get("heartbeat_utc") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    n_done = report.get("maps_evaluated", report.get("n_val", 0))
    n_target = report.get("n_val", n_done)
    n_total = report.get("n_val_total", n_target)
    tta = report.get("tta_mode", "n/a")
    status = report.get("status", "unknown")
    goal = report.get("goal") or (
        f"Bounded validation ({n_target}/{n_total} maps, {tta} TTA) under 6/5/2/1 GiB cgroup contract"
    )
    next_step = report.get("next_step") or (
        "Review validation telemetry & metrics before launching full 2,330-map certification."
        if n_target < n_total
        else "Archive full 2,330-map certification results and telemetry."
    )

    if vram.get("available"):
        vram_line = (
            f"{vram.get('device')} — alloc {vram.get('allocated_mib')} MiB "
            f"(peak {vram.get('max_allocated_mib')} MiB), reserved {vram.get('reserved_mib')} MiB, "
            f"free {vram.get('free_gib')} / {vram.get('total_gib')} GiB"
        )
    else:
        vram_line = f"Unavailable ({vram.get('device', 'cpu')})"

    cg_rows = []
    for fname in CGROUP_MEMORY_FILES:
        val = raw_cg.get(fname)
        formatted = "unavailable" if val is None else val.replace("\n", "; ")
        cg_rows.append(f"| `{fname}` | `{formatted}` |")

    metric_lines: list[str] = []
    if full_val:
        metric_lines.append(
            f"- **Val RMSE ({tta}):** 415=`{full_val.get('415')}` dB, 5.8=`{full_val.get('58')}` dB, "
            f"combined=`{full_val.get('combined')}` dB | 77/23 combined=`{w77.get('combined', 'n/a')}` dB"
        )
    if report.get("abort_reason"):
        metric_lines.append(f"- **Abort Reason:** `{report['abort_reason']}`")

    lines = [
        "# Lunar-GC1 Owner Update",
        "",
        f"- **Updated (UTC):** {updated_utc}",
        f"- **Goal:** {goal}",
        f"- **Eval Status:** `{status}` — `{n_done}` / `{n_target}` maps (split total `{n_total}`, TTA `{tta}`)",
        f"- **Throughput:** `{report.get('maps_per_sec', 0.0)}` maps/s (elapsed `{report.get('eval_seconds', 0.0)}s`)",
        f"- **Container RAM:** current `{cg.get('memory_current_gib')}` GiB, peak `{guard.get('peak_ram_gib')}` GiB, "
        f"effective limit `{cg.get('effective_limit_gib')}` GiB (flushes: `{guard.get('flush_count', 0)}`, "
        f"deltas high/max/oom/oom_kill: `{guard.get('high_events_delta', 0)}/{guard.get('max_events_delta', 0)}/"
        f"{guard.get('oom_events_delta', 0)}/{guard.get('oom_kill_delta', 0)}`)",
        f"- **Container Swap:** current `{cg.get('swap_current_mib')}` MiB, peak `{guard.get('peak_swap_mib')}` MiB, "
        f"limit `{cg.get('swap_max_mib')}` MiB",
        f"- **CUDA VRAM:** {vram_line}",
        *metric_lines,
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


def load_verified_checkpoint(ckpt_dir: Path, device: torch.device) -> dict[str, Any]:
    """Load latest atomic checkpoint, strictly verifying SHA-256 (fails fast on corruption)."""
    meta_path = ckpt_dir / "checkpoint.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing checkpoint metadata: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    state_path = ckpt_dir / meta["file"]
    if not state_path.exists():
        raise FileNotFoundError(f"Missing checkpoint payload: {state_path}")
    actual_sha = sha256_file(state_path)
    if actual_sha != meta["sha256"]:
        raise RuntimeError(
            f"Corrupt checkpoint {state_path}: expected sha256={meta['sha256']}, got {actual_sha}"
        )
    try:
        return torch.load(state_path, map_location=device, weights_only=False)
    finally:
        evict_file_page_cache(state_path)


def verify_checkpoint(
    ckpt_dir: Path,
    device: torch.device | None = None,
    grid_size: int = 32,
) -> dict[str, Any]:
    """Independently validate checkpoint SHA-256, step, state_dict keys, finiteness, and forward output."""
    target_device = torch.device("cpu") if device is None else device
    meta_path = ckpt_dir / "checkpoint.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing checkpoint metadata: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    state_path = ckpt_dir / meta["file"]
    payload = load_verified_checkpoint(ckpt_dir, torch.device("cpu"))

    if "step" not in payload:
        raise RuntimeError(f"Checkpoint {state_path} missing required 'step' field")
    step = int(payload["step"])
    if "step" in meta and int(meta["step"]) != step:
        raise RuntimeError(
            f"Checkpoint step mismatch in {ckpt_dir}: meta step={meta['step']} != payload step={step}"
        )
    if "model" not in payload or not isinstance(payload["model"], dict):
        raise RuntimeError(f"Checkpoint {state_path} missing valid 'model' state_dict")

    cfg = payload.get("config", {})
    arch = str(cfg.get("arch", "sep_resunet"))
    is_joint = arch == "joint_dualdec"
    band = int(payload.get("band", -1 if is_joint else (0 if "415" in ckpt_dir.name else 1)))
    width = int(cfg.get("width", 56))
    use_polar = bool(cfg.get("use_polar", arch != "convnext_axial"))
    use_axial = bool(cfg.get("use_axial", False)) if arch == "sep_resunet" else False
    band415_v2 = bool(cfg.get("band415_v2", False)) if (is_joint or band == 0) else False
    band58_v3 = bool(cfg.get("band58_v3", False)) if (is_joint or band == 1) else False
    band58_v2 = bool(cfg.get("band58_v2", False) or band58_v3) if (is_joint or band == 1) else False
    subpixel_align = bool(cfg.get("subpixel_align", False))

    model = build_lunar_model(
        band=band,
        arch=arch,
        width=width,
        use_polar=use_polar,
        use_axial=use_axial,
        band58_v2=band58_v2,
        band415_v2=band415_v2,
        band58_v3=band58_v3,
    )
    model_use_polar = bool(getattr(model, "use_polar", use_polar))
    model_use_axial = bool(getattr(model, "use_axial", use_axial))
    model.load_state_dict(payload["model"], strict=True)
    has_ema = "ema_model" in payload and isinstance(payload["ema_model"], dict)
    if has_ema:
        model.load_state_dict(payload["ema_model"], strict=True)
    has_swa = "swa_model" in payload and isinstance(payload["swa_model"], dict)
    if has_swa:
        model.load_state_dict(payload["swa_model"], strict=True)

    active_state = payload["swa_model"] if has_swa else (payload["ema_model"] if has_ema else payload["model"])
    for key, tensor in active_state.items():
        if isinstance(tensor, torch.Tensor) and tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise RuntimeError(f"Non-finite parameter tensor '{key}' in {state_path}")

    n_state_keys = len(active_state)
    has_optimizer = "optimizer" in payload
    size_bytes = state_path.stat().st_size
    del payload, active_state
    gc.collect()

    model = model.to(target_device).eval().requires_grad_(False)
    physics = LunarPhysicsExtractor(
        n_ray_samples=16, subpixel_steps=4, bistatic_grid=8, subpixel_align=subpixel_align,
        exact_tx_z=bool(cfg.get("exact_tx_z", False)),
    ).to(target_device).eval()

    with torch.inference_mode():
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, grid_size, device=target_device),
            torch.linspace(0.0, 1.0, grid_size, device=target_device),
            indexing="ij",
        )
        hm = (12.0 * ((yy - 0.5) ** 2 + (xx - 0.5) ** 2)).view(1, 1, grid_size, grid_size)
        tx_rc = torch.tensor([[grid_size // 4, grid_size // 3]], device=target_device, dtype=torch.long)
        bundle = physics(hm, tx_rc)
        live_415 = None
        if is_joint:
            p4, p5 = model.forward_from_features(bundle)
            if p4.shape != (1, grid_size, grid_size) or p5.shape != (1, grid_size, grid_size):
                raise RuntimeError(
                    f"Unexpected joint forward shapes {tuple(p4.shape)}, {tuple(p5.shape)} != (1, {grid_size}, {grid_size})"
                )
            if not (torch.isfinite(p4).all() and torch.isfinite(p5).all()):
                raise RuntimeError(f"Non-finite joint forward output for checkpoint {state_path}")
            fwd_min = round(float(min(p4.min().item(), p5.min().item())), 4)
            fwd_max = round(float(max(p4.max().item(), p5.max().item())), 4)
            pred = (p4, p5)
        else:
            live_415 = torch.full((1, grid_size, grid_size), 100.0, device=target_device) if band == 1 else None
            pred = model.forward_from_features(bundle, live_415_pred=live_415)
            if pred.shape != (1, grid_size, grid_size):
                raise RuntimeError(f"Unexpected forward shape {tuple(pred.shape)} != (1, {grid_size}, {grid_size})")
            if not torch.isfinite(pred).all():
                raise RuntimeError(f"Non-finite forward output for checkpoint {state_path}")
            fwd_min = round(float(pred.min().item()), 4)
            fwd_max = round(float(pred.max().item()), 4)

    del model, physics, bundle, pred, hm, tx_rc, live_415
    gc.collect()
    if target_device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "ok": True,
        "ckpt_dir": str(ckpt_dir),
        "file": meta["file"],
        "size_bytes": size_bytes,
        "sha256": meta["sha256"],
        "step": step,
        "band": band,
        "arch": arch,
        "width": width,
        "use_polar": model_use_polar,
        "use_axial": model_use_axial,
        "band415_v2": band415_v2,
        "band58_v2": band58_v2,
        "band58_v3": band58_v3,
        "subpixel_align": subpixel_align,
        "has_ema": has_ema,
        "has_swa": has_swa,
        "has_optimizer": has_optimizer,
        "n_state_keys": n_state_keys,
        "weights_finite": True,
        "forward_finite": True,
        "forward_min": fwd_min,
        "forward_max": fwd_max,
        "device": str(target_device),
    }


def _load_ema_model(
    ckpt_dir: Path,
    band: int | None,
    device: torch.device,
    default_width: int = 56,
    default_use_polar: bool | None = None,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load one verified EMA model sequentially on CPU first so optimizer states never spike GPU VRAM."""
    st = load_verified_checkpoint(ckpt_dir, torch.device("cpu"))
    cfg = dict(st.get("config", {}))
    arch = str(cfg.get("arch", "sep_resunet"))
    is_joint = arch == "joint_dualdec"
    if is_joint:
        if band is not None and band != -1:
            raise ValueError(f"Checkpoint {ckpt_dir} is joint_dualdec (band=-1), cannot load as band={band}")
        eff_band = -1
    else:
        eff_band = int(st.get("band", 0)) if band is None else int(band)
    width = int(cfg.get("width", default_width))
    eff_default_polar = (arch != "convnext_axial") if default_use_polar is None else bool(default_use_polar)
    use_polar = bool(cfg.get("use_polar", eff_default_polar))
    use_axial = bool(cfg.get("use_axial", False)) if arch == "sep_resunet" else False
    band415_v2 = bool(cfg.get("band415_v2", False)) if (is_joint or eff_band == 0) else False
    band58_v3 = bool(cfg.get("band58_v3", False)) if (is_joint or eff_band == 1) else False
    band58_v2 = bool(cfg.get("band58_v2", False) or band58_v3) if (is_joint or eff_band == 1) else False
    model = build_lunar_model(
        band=eff_band,
        arch=arch,
        width=width,
        use_polar=use_polar,
        use_axial=use_axial,
        band58_v2=band58_v2,
        band415_v2=band415_v2,
        band58_v3=band58_v3,
    )
    model.load_state_dict(st.get("swa_model", st.get("ema_model", st["model"])))
    del st
    gc.collect()
    model = model.to(device).eval().requires_grad_(False)
    return model, cfg


def _dilate_bool_3x3(arr: np.ndarray, steps: int = 1) -> np.ndarray:
    """Pure-NumPy Chebyshev L_inf binary dilation (3x3 footprint repeated `steps` times)."""
    out = arr
    for _ in range(steps):
        p = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:]
            | p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
            | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
        )
    return out


def discover_ensemble_dirs(ensemble_dir: Path) -> tuple[list[Path], list[Path]]:
    """Auto-discover sorted `fold*/band415` and `fold*/band58` dirs (or single `band415`/`band58` fallback)."""
    dirs_415 = sorted(p for p in ensemble_dir.glob("fold*/band415") if (p / "checkpoint.json").exists())
    dirs_58 = sorted(p for p in ensemble_dir.glob("fold*/band58") if (p / "checkpoint.json").exists())
    if not dirs_415 and (ensemble_dir / "band415" / "checkpoint.json").exists():
        dirs_415 = [ensemble_dir / "band415"]
    if not dirs_58 and (ensemble_dir / "band58" / "checkpoint.json").exists():
        dirs_58 = [ensemble_dir / "band58"]
    return dirs_415, dirs_58


class _LunarPipelineBase:
    """Shared hoisted-FE inference, latency benchmarking, validation certification, and test export base."""

    device: torch.device
    tta_mode: str
    use_bf16: bool
    physics: LunarPhysicsExtractor

    def _predict_415_from_bundle(self, bundle: Any, mode: str) -> torch.Tensor:
        raise NotImplementedError

    def _predict_58_from_bundle(self, bundle: Any, mode: str, live_415_pred: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _predict_both_from_bundle(self, bundle: Any, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
        p415 = self._predict_415_from_bundle(bundle, mode)
        p58 = self._predict_58_from_bundle(bundle, mode, p415)
        return p415, p58

    @torch.inference_mode()
    def predict_batch(
        self, hm: torch.Tensor, tx_rc: torch.Tensor, tta_mode: str | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict both bands from raw heightmap (B, 1, H, W) and tx_rc (B, 2).

        Returns (pred_415, pred_58, clearance_m) in FP32 dB / metres.
        """
        mode = self.tta_mode if tta_mode is None else tta_mode
        bundle = self.physics(hm, tx_rc)
        p415, p58 = self._predict_both_from_bundle(bundle, mode)
        return p415, p58, bundle.clearance_m.squeeze(1)

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "xpu":
            torch.xpu.synchronize()

    @torch.inference_mode()
    def benchmark_batch1(
        self, hm_np: np.ndarray, tx_rc_tuple: tuple[int, int], warmup: int = 5, trials: int = 20
    ) -> dict[str, Any]:
        """Measure uncached batch-1 p50 / p95 / max ms breakdown across 1x, 4x, and 8x hoisted TTA."""
        hm_t = torch.from_numpy(np.array(hm_np, dtype=np.float32, copy=True)).view(1, 1, *hm_np.shape).to(self.device)
        tx_t = torch.tensor([[int(tx_rc_tuple[0]), int(tx_rc_tuple[1])]], device=self.device, dtype=torch.long)

        def bench(fn, w=warmup, n=trials):
            for _ in range(w):
                fn()
            self._sync()
            ts = []
            for _ in range(n):
                self._sync()
                t0 = time.perf_counter()
                fn()
                self._sync()
                ts.append((time.perf_counter() - t0) * 1000.0)
            arr = np.asarray(ts, dtype=np.float64)
            return {
                "p50_ms": round(float(np.median(arr)), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "max_ms": round(float(arr.max()), 2),
            }

        bundle = self.physics(hm_t, tx_t)
        dev_name = torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else str(self.device)
        has_separate = bool(getattr(self, "model_415", None) is not None or getattr(self, "models_415", None))
        has_joint = bool(getattr(self, "model_joint", None) is not None or getattr(self, "joint_models", None))

        out: dict[str, Any] = {
            "device": dev_name,
            "physics_fe_once_ms": bench(lambda: self.physics(hm_t, tx_t)),
        }
        if has_separate:
            p4_1 = self._predict_415_from_bundle(bundle, "1x")
            out["sep415_1x_ms"] = bench(lambda: self._predict_415_from_bundle(bundle, "1x"))
            out["sep58_1x_ms"] = bench(lambda: self._predict_58_from_bundle(bundle, "1x", p4_1))
        if has_joint:
            out["joint_1x_ms"] = bench(lambda: self._predict_both_from_bundle(bundle, "1x"))
        out["e2e_uncached_1x_ms"] = bench(lambda: self.predict_batch(hm_t, tx_t, tta_mode="1x"))
        out["e2e_uncached_4x_ms"] = bench(lambda: self.predict_batch(hm_t, tx_t, tta_mode="4x"), w=3, n=15)
        out["e2e_uncached_8x_ms"] = bench(lambda: self.predict_batch(hm_t, tx_t, tta_mode="8x"), w=3, n=12)
        return out

    @torch.inference_mode()
    def evaluate_val(
        self,
        val_split: Any,
        batch_size: int = 2,
        tta_mode: str | None = None,
        n_boot: int = 2000,
        max_maps: int = 0,
        cgroup_root: str | Path = "/sys/fs/cgroup",
        owner_update_path: Path | None = None,
        goal: str = "",
        next_step: str = "",
    ) -> dict[str, Any]:
        """Certify pooled masked RMSE + 4-regime strata + 77/23 proxy over full val or stratified subset."""
        if batch_size <= 0:
            raise ValueError("batch_size must be >= 1")

        mode = self.tta_mode if tta_mode is None else tta_mode
        n_total = len(val_split)
        indices = select_representative_val_indices(val_split, max_maps=max_maps)
        n_eval = len(indices)

        se4 = np.zeros(n_eval, dtype=np.float64)
        n4 = np.zeros(n_eval, dtype=np.float64)
        se5 = np.zeros(n_eval, dtype=np.float64)
        n5 = np.zeros(n_eval, dtype=np.float64)

        strata_keys = ("los_ge_1m", "broad_025_1m", "knife_0_025m", "shadow_lt_0m")
        st_se4 = {k: 0.0 for k in strata_keys}
        st_n4 = {k: 0.0 for k in strata_keys}
        st_se5 = {k: 0.0 for k in strata_keys}
        st_n5 = {k: 0.0 for k in strata_keys}

        void_keys = ("void_adj_d1", "void_adj_d1_3", "interior_58")
        vd_se5 = {k: 0.0 for k in void_keys}
        vd_err5 = {k: 0.0 for k in void_keys}
        vd_n5 = {k: 0 for k in void_keys}

        guard = EvalCgroupGuard(cgroup_root=cgroup_root)
        maps_since_check = 0
        maps_since_flush = 0
        t0 = time.perf_counter()

        def _guard_step(processed: int, periodic_due: bool) -> None:
            nonlocal maps_since_flush
            should_flush, _, abort_reasons, tel = guard.check(periodic=periodic_due)
            elapsed_now = max(1e-6, time.perf_counter() - t0)
            if abort_reasons:
                release_split_page_cache(val_split)
                gc.collect()
                summary = guard.summary()
                reason_str = ", ".join(abort_reasons)
                if owner_update_path is not None:
                    write_eval_owner_update(
                        owner_update_path,
                        {
                            "status": "aborted",
                            "abort_reason": reason_str,
                            "maps_evaluated": processed,
                            "n_val": n_eval,
                            "n_val_total": n_total,
                            "tta_mode": mode,
                            "eval_seconds": round(elapsed_now, 1),
                            "maps_per_sec": round(processed / elapsed_now, 2),
                            "cgroup_memory": tel,
                            "memory_guard": summary,
                            "cuda_vram": read_cuda_vram_stats(self.device),
                            "goal": goal,
                            "next_step": next_step or "Stop and inspect cgroup telemetry before retrying validation.",
                        },
                    )
                raise RuntimeError(
                    f"Validation cgroup guard fail-fast ({reason_str}) at {processed}/{n_eval} maps: "
                    f"{json.dumps({'cgroup_memory': tel, 'memory_guard': summary})}"
                )
            if should_flush:
                release_split_page_cache(val_split)
                gc.collect()
                maps_since_flush = 0
                if owner_update_path is not None and processed < n_eval:
                    write_eval_owner_update(
                        owner_update_path,
                        {
                            "status": "running",
                            "maps_evaluated": processed,
                            "n_val": n_eval,
                            "n_val_total": n_total,
                            "tta_mode": mode,
                            "eval_seconds": round(elapsed_now, 1),
                            "maps_per_sec": round(processed / elapsed_now, 2),
                            "cgroup_memory": tel,
                            "memory_guard": guard.summary(),
                            "cuda_vram": read_cuda_vram_stats(self.device),
                            "goal": goal,
                            "next_step": next_step,
                        },
                    )

        for start in range(0, n_eval, batch_size):
            end = min(n_eval, start + batch_size)
            batch_indices = indices[start:end]
            hms = np.stack([val_split.heightmap(int(i)) for i in batch_indices])
            txs = np.array([val_split.tx(int(i)) for i in batch_indices], dtype=np.int64)
            hm_t = torch.from_numpy(hms).unsqueeze(1).to(self.device)
            tx_t = torch.from_numpy(txs).to(self.device)

            p4, p5, c_m = self.predict_batch(hm_t, tx_t, tta_mode=mode)
            if not (torch.isfinite(p4).all() and torch.isfinite(p5).all()):
                raise RuntimeError(f"Non-finite prediction encountered in val batch {start}:{end}")
            p4_np = p4.cpu().numpy().astype(np.float64)
            p5_np = p5.cpu().numpy().astype(np.float64)
            c_np = c_m.cpu().numpy()
            del hm_t, tx_t, p4, p5, c_m

            for k, raw_idx in enumerate(batch_indices):
                pos = start + k
                idx = int(raw_idx)
                y4 = val_split.pathloss(idx, "415").astype(np.float64)
                m4 = val_split.mask(idx, "415").astype(bool)
                y5 = val_split.pathloss(idx, "58").astype(np.float64)
                m5 = val_split.mask(idx, "58").astype(bool)

                sq4 = (p4_np[k] - y4) ** 2
                err5 = p5_np[k] - y5
                sq5 = err5 ** 2
                se4[pos] = float(np.where(m4, sq4, 0.0).sum())
                n4[pos] = float(m4.sum())
                se5[pos] = float(np.where(m5, sq5, 0.0).sum())
                n5[pos] = float(m5.sum())

                void5 = ~m5
                if bool(void5.any()):
                    d1_mask = _dilate_bool_3x3(void5, 1)
                    d3_mask = _dilate_bool_3x3(d1_mask, 2)
                    m_d1 = m5 & d1_mask
                    m_d1_3 = m5 & d3_mask
                    m_int = m5 & (~d3_mask)
                else:
                    m_d1 = np.zeros_like(m5)
                    m_d1_3 = np.zeros_like(m5)
                    m_int = m5
                for vk, vm in (
                    ("void_adj_d1", m_d1),
                    ("void_adj_d1_3", m_d1_3),
                    ("interior_58", m_int),
                ):
                    cnt = int(vm.sum())
                    if cnt > 0:
                        vd_se5[vk] += float(np.where(vm, sq5, 0.0).sum())
                        vd_err5[vk] += float(np.where(vm, err5, 0.0).sum())
                        vd_n5[vk] += cnt

                ck = c_np[k]
                for sk, cond in (
                    ("los_ge_1m", ck >= 1.0),
                    ("broad_025_1m", (ck >= 0.25) & (ck < 1.0)),
                    ("knife_0_025m", (ck >= 0.0) & (ck < 0.25)),
                    ("shadow_lt_0m", ck < 0.0),
                ):
                    sm4 = m4 & cond
                    sm5 = m5 & cond
                    st_se4[sk] += float(np.where(sm4, sq4, 0.0).sum())
                    st_n4[sk] += float(sm4.sum())
                    st_se5[sk] += float(np.where(sm5, sq5, 0.0).sum())
                    st_n5[sk] += float(sm5.sum())

            batch_len = end - start
            maps_since_check += batch_len
            maps_since_flush += batch_len
            if maps_since_check >= 32 or maps_since_check + batch_size > 32 or end == n_eval:
                maps_since_check = 0
                periodic_due = maps_since_flush >= 128 or (
                    maps_since_flush > 0 and maps_since_flush + batch_size > 128
                )
                _guard_step(end, periodic_due)

        if n_eval == 0:
            _guard_step(0, False)

        elapsed_raw = max(1e-6, time.perf_counter() - t0)
        elapsed = round(elapsed_raw, 1)
        maps_per_sec = round(n_eval / elapsed_raw, 2)
        tids = np.asarray(val_split.terrain_ids)[indices]
        multi = np.asarray(val_split.multi, dtype=bool)[indices]

        def _safe_boot(se_arr: np.ndarray, n_arr: np.ndarray) -> tuple[float, float, float]:
            if len(se_arr) == 0 or float(n_arr.sum()) <= 0.0:
                return 0.0, 0.0, 0.0
            if len(np.unique(tids)) < 2 or n_boot <= 0:
                r = pooled_rmse(se_arr, n_arr)
                return r, r, r
            return terrain_bootstrap(se_arr, n_arr, tids, n_boot=n_boot, seed=0)

        def _weighted_77_23(se_arr: np.ndarray, n_arr: np.ndarray, fallback: float) -> float:
            m_n = float(n_arr[multi].sum()) if np.any(multi) else 0.0
            s_n = float(n_arr[~multi].sum()) if np.any(~multi) else 0.0
            if m_n > 0.0 and s_n > 0.0:
                return 0.77 * pooled_rmse(se_arr[multi], n_arr[multi]) + 0.23 * pooled_rmse(
                    se_arr[~multi], n_arr[~multi]
                )
            if m_n > 0.0:
                return pooled_rmse(se_arr[multi], n_arr[multi])
            if s_n > 0.0:
                return pooled_rmse(se_arr[~multi], n_arr[~multi])
            return fallback

        r4, lo4, hi4 = _safe_boot(se4, n4)
        r5, lo5, hi5 = _safe_boot(se5, n5)

        def fmt_strata(sse_d, n_d, tot_se, tot_n):
            return {
                sk: {
                    "rmse": round(float(np.sqrt(sse_d[sk] / max(1.0, n_d[sk]))), 4),
                    "pix_share_pct": round(100.0 * n_d[sk] / max(1.0, tot_n), 2),
                    "sse_share_pct": round(100.0 * sse_d[sk] / max(1.0, tot_se), 2),
                }
                for sk in strata_keys
            }

        w4 = _weighted_77_23(se4, n4, r4)
        w5 = _weighted_77_23(se5, n5, r5)

        result = {
            "n_val": n_eval,
            "n_val_total": n_total,
            "is_subset": n_eval < n_total,
            "n_multi": int(np.sum(multi)),
            "n_single": int(np.sum(~multi)),
            "tta_mode": mode,
            "eval_seconds": elapsed,
            "maps_per_sec": maps_per_sec,
            "full_val": {
                "415": round(r4, 4),
                "415_ci95": [round(lo4, 4), round(hi4, 4)],
                "58": round(r5, 4),
                "58_ci95": [round(lo5, 4), round(hi5, 4)],
                "combined": round(0.5 * (r4 + r5), 4),
            },
            "test_weighted_77_23": {
                "415": round(w4, 4),
                "58": round(w5, 4),
                "combined": round(0.5 * (w4 + w5), 4),
            },
            "strata": {
                "415": fmt_strata(st_se4, st_n4, float(se4.sum()), float(n4.sum())),
                "58": fmt_strata(st_se5, st_n5, float(se5.sum()), float(n5.sum())),
            },
            "void_diagnostics": {
                vk: {
                    "pixels": int(vd_n5[vk]),
                    "rmse": round(float(np.sqrt(vd_se5[vk] / vd_n5[vk])), 4) if vd_n5[vk] > 0 else 0.0,
                    "bias_db": round(float(vd_err5[vk] / vd_n5[vk]), 4) if vd_n5[vk] > 0 else 0.0,
                }
                for vk in void_keys
            },
            "cgroup_memory": guard.last_telemetry,
            "memory_guard": guard.summary(),
            "cuda_vram": read_cuda_vram_stats(self.device),
            "per_sample": {
                "indices": indices.tolist(),
                "se4": se4.tolist(),
                "n4": n4.tolist(),
                "se5": se5.tolist(),
                "n5": n5.tolist(),
            },
        }
        if owner_update_path is not None:
            write_eval_owner_update(
                owner_update_path,
                {
                    **result,
                    "status": "complete",
                    "maps_evaluated": n_eval,
                    "goal": goal,
                    "next_step": next_step,
                },
            )
        return result

    @torch.inference_mode()
    def export_test_predictions(
        self,
        test_dir: Path,
        out_dir: Path,
        batch_size: int = 4,
        tta_mode: str | None = None,
        expected_shape: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        """Export finite float32 pl415_<id>.npy and pl58_<id>.npy files for Dec 20 submission."""
        index_path = test_dir / "test_index.csv"
        if not index_path.exists():
            index_path = test_dir / "index.csv"
        hm_path = test_dir / "test_hm.npy"
        if not index_path.exists() or not hm_path.exists():
            raise FileNotFoundError(f"Expected test index & test_hm.npy under {test_dir}")

        with index_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        hm_all = np.load(hm_path, mmap_mode="r")
        out_dir.mkdir(parents=True, exist_ok=True)

        samples_since_fadvise = 0
        t0 = time.perf_counter()
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start : start + batch_size]
            batch_hms = []
            batch_txs = []
            for r in batch_rows:
                sid = r.get("sample_id", "")
                if (
                    not sid
                    or "/" in sid
                    or "\\" in sid
                    or ".." in sid
                    or Path(sid).name != sid
                ):
                    raise ValueError(f"Unsafe or empty sample_id: {sid!r}")

                hm_idx = int(r["hm_row"])
                hm = np.asarray(hm_all[hm_idx], dtype=np.float32)
                if hm.ndim != 2:
                    raise ValueError(
                        f"Sample '{sid}' heightmap must be 2D, got shape {hm.shape}"
                    )
                if expected_shape is not None and hm.shape != expected_shape:
                    raise ValueError(
                        f"Sample '{sid}' heightmap shape {hm.shape} does not match expected_shape {expected_shape}"
                    )
                if not np.isfinite(hm).all():
                    raise ValueError(
                        f"Sample '{sid}' heightmap contains NaN or Inf values"
                    )

                tx_r = int(r["tx_row"])
                tx_c = int(r["tx_col"])
                if not (0 <= tx_r < hm.shape[0] and 0 <= tx_c < hm.shape[1]):
                    raise ValueError(
                        f"Sample '{sid}' tx coordinates ({tx_r}, {tx_c}) out of bounds for shape {hm.shape}"
                    )

                batch_hms.append(hm)
                batch_txs.append([tx_r, tx_c])

            hms = np.stack(batch_hms)
            txs = np.array(batch_txs, dtype=np.int64)
            p4, p5, _ = self.predict_batch(
                torch.from_numpy(hms).unsqueeze(1).to(self.device),
                torch.from_numpy(txs).to(self.device),
                tta_mode=tta_mode,
            )
            p4_np = p4.cpu().numpy().astype(np.float32)
            p5_np = p5.cpu().numpy().astype(np.float32)
            if not (np.isfinite(p4_np).all() and np.isfinite(p5_np).all()):
                raise RuntimeError(f"Non-finite test prediction in batch {start}")
            for k, r in enumerate(batch_rows):
                sid = r["sample_id"]
                np.save(out_dir / f"pl415_{sid}.npy", p4_np[k])
                np.save(out_dir / f"pl58_{sid}.npy", p5_np[k])

            samples_since_fadvise += len(batch_rows)
            if samples_since_fadvise >= 128:
                samples_since_fadvise = 0
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                    try:
                        with hm_path.open("rb") as f_adv:
                            os.posix_fadvise(f_adv.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass

        elapsed = time.perf_counter() - t0
        return {
            "n_samples": len(rows),
            "tta_mode": self.tta_mode if tta_mode is None else tta_mode,
            "total_seconds": round(elapsed, 2),
            "ms_per_map_amortized": round(1000.0 * elapsed / max(1, len(rows)), 2),
        }


class LunarInferencePipeline(_LunarPipelineBase):
    """Self-contained dual-band (415 -> 5.8 GHz or single joint checkpoint) hoisted-FE inference pipeline."""

    def __init__(
        self,
        ckpt_415_dir: Path | None = None,
        ckpt_58_dir: Path | None = None,
        device: torch.device | None = None,
        tta_mode: str = "4x",
        use_bf16: bool = True,
        ckpt_joint_dir: Path | None = None,
    ):
        if device is None:
            raise ValueError("device is required")
        self.device = device
        self.tta_mode = tta_mode
        self.use_bf16 = use_bf16
        self.model_415: torch.nn.Module | None = None
        self.model_58: torch.nn.Module | None = None
        self.model_joint: torch.nn.Module | None = None

        if ckpt_joint_dir is not None:
            if ckpt_415_dir is not None or ckpt_58_dir is not None:
                raise ValueError("Specify either ckpt_joint_dir or (ckpt_415_dir, ckpt_58_dir), not both")
            self.model_joint, cfg = _load_ema_model(Path(ckpt_joint_dir), band=-1, device=device)
            subpixel_align = bool(cfg.get("subpixel_align", False))
            self.physics = LunarPhysicsExtractor(
                n_ray_samples=int(cfg.get("n_ray_samples", 128)),
                subpixel_steps=int(cfg.get("subpixel_steps", 48)),
                bistatic_grid=int(cfg.get("bistatic_grid", 96)),
                subpixel_align=subpixel_align,
                exact_tx_z=bool(cfg.get("exact_tx_z", False)),
            ).to(device).eval()
            return

        if ckpt_415_dir is None or ckpt_58_dir is None:
            raise ValueError("LunarInferencePipeline requires either ckpt_joint_dir or both ckpt_415_dir and ckpt_58_dir")

        self.model_415, cfg = _load_ema_model(Path(ckpt_415_dir), band=0, device=device)
        width = int(cfg.get("width", 56))
        subpixel_align = bool(cfg.get("subpixel_align", False))
        self.physics = LunarPhysicsExtractor(
            n_ray_samples=int(cfg.get("n_ray_samples", 128)),
            subpixel_steps=int(cfg.get("subpixel_steps", 48)),
            bistatic_grid=int(cfg.get("bistatic_grid", 96)),
            subpixel_align=subpixel_align,
            exact_tx_z=bool(cfg.get("exact_tx_z", False)),
        ).to(device).eval()

        self.model_58, cfg58 = _load_ema_model(
            Path(ckpt_58_dir), band=1, device=device, default_width=width
        )
        if bool(cfg58.get("exact_tx_z", False)) != bool(cfg.get("exact_tx_z", False)):
            raise ValueError("Mismatched exact_tx_z between band415 and band58 checkpoints")
        if bool(cfg58.get("subpixel_align", False)) != subpixel_align:
            raise ValueError(
                f"Mismatched subpixel_align between band415 ({subpixel_align}) and band58 "
                f"({bool(cfg58.get('subpixel_align', False))})"
            )

    def _predict_415_from_bundle(self, bundle: Any, mode: str) -> torch.Tensor:
        if self.model_415 is None:
            raise RuntimeError("Separate 415 model not loaded (pipeline is in joint mode)")
        return self.model_415.predict_tta(bundle, tta_mode=mode, use_bf16=self.use_bf16)

    def _predict_58_from_bundle(self, bundle: Any, mode: str, live_415_pred: torch.Tensor) -> torch.Tensor:
        if self.model_58 is None:
            raise RuntimeError("Separate 58 model not loaded (pipeline is in joint mode)")
        return self.model_58.predict_tta(bundle, tta_mode=mode, live_415_pred=live_415_pred, use_bf16=self.use_bf16)

    def _predict_both_from_bundle(self, bundle: Any, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
        if self.model_joint is not None:
            p4, p5 = self.model_joint.predict_tta(bundle, tta_mode=mode, use_bf16=self.use_bf16)
            return p4.float(), p5.float()
        return super()._predict_both_from_bundle(bundle, mode)


def normalize_ensemble_weights(weights: Sequence[float] | None, n_models: int, label: str) -> list[float] | None:
    """Return positive per-model weights normalized to sum to 1, or None for the uniform mean."""
    if weights is None:
        return None
    w = [float(x) for x in weights]
    if len(w) != n_models:
        raise ValueError(f"{label} has {len(w)} weights for {n_models} models")
    if not all(math.isfinite(x) and x > 0.0 for x in w):
        raise ValueError(f"{label} weights must be finite and > 0, got {w}")
    total = sum(w)
    return [x / total for x in w]


class LunarEnsemblePipeline(_LunarPipelineBase):
    """Shared-FE multi-model dual-band ensemble pipeline computing physics ONCE per batch."""

    def __init__(
        self,
        ckpt_415_dirs: Sequence[Path] | None = None,
        ckpt_58_dirs: Sequence[Path] | None = None,
        device: torch.device | None = None,
        tta_mode: str = "4x",
        use_bf16: bool = True,
        joint_dirs: Sequence[Path] | None = None,
        weights_415: Sequence[float] | None = None,
        weights_58: Sequence[float] | None = None,
    ):
        dirs_415 = list(ckpt_415_dirs or [])
        dirs_58 = list(ckpt_58_dirs or [])
        dirs_joint = list(joint_dirs or [])
        if bool(dirs_415) != bool(dirs_58):
            raise ValueError("LunarEnsemblePipeline requires ckpt_415_dirs and ckpt_58_dirs to both be non-empty or both empty")
        if not dirs_415 and not dirs_joint:
            raise ValueError("LunarEnsemblePipeline requires non-empty ckpt_415_dirs/ckpt_58_dirs or joint_dirs")
        if device is None:
            raise ValueError("device is required")
        if dirs_joint and (weights_415 is not None or weights_58 is not None):
            raise ValueError("Per-band ensemble weights are not supported together with joint_dirs")
        self.weights_415 = normalize_ensemble_weights(weights_415, len(dirs_415), "weights_415")
        self.weights_58 = normalize_ensemble_weights(weights_58, len(dirs_58), "weights_58")

        self.device = device
        self.tta_mode = tta_mode
        self.use_bf16 = use_bf16

        self.models_415: list[torch.nn.Module] = []
        self.models_58: list[torch.nn.Module] = []
        self.joint_models: list[torch.nn.Module] = []
        first_cfg: dict[str, Any] | None = None
        subpixel_align = False

        def _check_align(cfg_cur: dict[str, Any], label: str, dpath: Path) -> None:
            nonlocal first_cfg, subpixel_align
            cur_align = bool(cfg_cur.get("subpixel_align", False))
            if first_cfg is None:
                first_cfg = cfg_cur
                subpixel_align = cur_align
            elif cur_align != subpixel_align:
                raise ValueError(
                    f"Mismatched subpixel_align in ensemble {label} dir {dpath}: {cur_align} != {subpixel_align}"
                )
            # One physics extractor serves every member, so they must share the TX height convention.
            elif bool(cfg_cur.get("exact_tx_z", False)) != bool(first_cfg.get("exact_tx_z", False)):
                raise ValueError(f"Mismatched exact_tx_z in ensemble {label} dir {dpath}")

        for d4 in dirs_415:
            m4, cfg4 = _load_ema_model(Path(d4), band=0, device=device)
            _check_align(cfg4, "band415", Path(d4))
            self.models_415.append(m4)

        default_width = int(first_cfg.get("width", 56)) if first_cfg is not None else 56

        for d5 in dirs_58:
            m5, cfg5 = _load_ema_model(
                Path(d5), band=1, device=device, default_width=default_width
            )
            _check_align(cfg5, "band58", Path(d5))
            self.models_58.append(m5)

        for dj in dirs_joint:
            mj, cfgj = _load_ema_model(Path(dj), band=-1, device=device, default_width=default_width)
            _check_align(cfgj, "joint", Path(dj))
            self.joint_models.append(mj)

        assert first_cfg is not None
        self.physics = LunarPhysicsExtractor(
            n_ray_samples=int(first_cfg.get("n_ray_samples", 128)),
            subpixel_steps=int(first_cfg.get("subpixel_steps", 48)),
            bistatic_grid=int(first_cfg.get("bistatic_grid", 96)),
            subpixel_align=subpixel_align,
            exact_tx_z=bool(first_cfg.get("exact_tx_z", False)),
        ).to(device).eval()

    def _predict_415_from_bundle(self, bundle: Any, mode: str) -> torch.Tensor:
        acc: torch.Tensor | None = None
        for i, m in enumerate(self.models_415):
            p = m.predict_tta(bundle, tta_mode=mode, use_bf16=self.use_bf16).float()
            if self.weights_415 is not None:
                p = p * self.weights_415[i]
            acc = p if acc is None else (acc + p)
        assert acc is not None
        return acc if self.weights_415 is not None else acc / float(len(self.models_415))

    def _predict_58_from_bundle(self, bundle: Any, mode: str, live_415_pred: torch.Tensor) -> torch.Tensor:
        acc: torch.Tensor | None = None
        for i, m in enumerate(self.models_58):
            p = m.predict_tta(bundle, tta_mode=mode, live_415_pred=live_415_pred, use_bf16=self.use_bf16).float()
            if self.weights_58 is not None:
                p = p * self.weights_58[i]
            acc = p if acc is None else (acc + p)
        assert acc is not None
        return acc if self.weights_58 is not None else acc / float(len(self.models_58))

    def _predict_both_from_bundle(self, bundle: Any, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.joint_models:
            # Bit-for-bit identical path when no joint models are present
            return super()._predict_both_from_bundle(bundle, mode)

        sum_415: torch.Tensor | None = None
        sum_58: torch.Tensor | None = None
        n4 = 0
        n5 = 0

        if self.models_415:
            sep_sum_415: torch.Tensor | None = None
            for m4 in self.models_415:
                p4 = m4.predict_tta(bundle, tta_mode=mode, use_bf16=self.use_bf16).float()
                sep_sum_415 = p4 if sep_sum_415 is None else (sep_sum_415 + p4)
            assert sep_sum_415 is not None
            sep_415 = sep_sum_415 / float(len(self.models_415))
            sum_415 = sep_sum_415
            n4 = len(self.models_415)

            sep_sum_58: torch.Tensor | None = None
            for m5 in self.models_58:
                p5 = m5.predict_tta(bundle, tta_mode=mode, live_415_pred=sep_415, use_bf16=self.use_bf16).float()
                sep_sum_58 = p5 if sep_sum_58 is None else (sep_sum_58 + p5)
            assert sep_sum_58 is not None
            sum_58 = sep_sum_58
            n5 = len(self.models_58)

        for mj in self.joint_models:
            jp4, jp5 = mj.predict_tta(bundle, tta_mode=mode, use_bf16=self.use_bf16)
            jp4 = jp4.float()
            jp5 = jp5.float()
            sum_415 = jp4 if sum_415 is None else (sum_415 + jp4)
            sum_58 = jp5 if sum_58 is None else (sum_58 + jp5)
            n4 += 1
            n5 += 1

        assert sum_415 is not None and sum_58 is not None
        return sum_415 / float(n4), sum_58 / float(n5)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean standalone lunar-gc1 inference & certifier")
    parser.add_argument("--ckpt-dir", type=Path, default=None, help="Run dir (with band415/band58 or joint) or single checkpoint dir")
    parser.add_argument("--ensemble-dir", type=Path, default=None, help="Ensemble root dir auto-discovering sorted fold*/band415, fold*/band58, and fold*/joint")
    parser.add_argument("--ckpt-415-dirs", nargs="+", type=Path, default=None, help="Explicit list of band415 checkpoint dirs for ensemble inference/verification")
    parser.add_argument("--ckpt-58-dirs", nargs="+", type=Path, default=None, help="Explicit list of band58 checkpoint dirs for ensemble inference/verification")
    parser.add_argument("--ckpt-joint-dirs", nargs="+", type=Path, default=None, help="Explicit list of joint_dualdec checkpoint dirs for ensemble inference/verification")
    parser.add_argument("--weights-415", nargs="+", type=float, default=None, help="Positive per-model band415 ensemble weights (normalized; default uniform)")
    parser.add_argument("--weights-58", nargs="+", type=float, default=None, help="Positive per-model band58 ensemble weights (normalized; default uniform)")
    parser.add_argument("--verify-ckpt", action="store_true", help="Independently verify checkpoint SHA-256, keys, and finite forward output")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--tta", choices=("1x", "2x", "4x", "8x"), default="4x")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-maps", type=int, default=0, help="Stratified val subset size (0 = all official val maps)")
    parser.add_argument("--eval-val", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--predict-test", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--owner-update-path", type=Path, default=None, help="Optional markdown path (e.g. /workspace/OWNER-UPDATE.md)")
    parser.add_argument("--goal", type=str, default="", help="Optional goal text written to OWNER-UPDATE.md")
    parser.add_argument("--next-step", type=str, default="", help="Optional next-step text written to OWNER-UPDATE.md")
    args = parser.parse_args()

    has_explicit_lists = bool(args.ckpt_415_dirs or args.ckpt_58_dirs or args.ckpt_joint_dirs)
    n_sources = int(args.ckpt_dir is not None) + int(args.ensemble_dir is not None) + int(has_explicit_lists)
    if n_sources == 0:
        parser.error("Must specify --ckpt-dir, --ensemble-dir, or --ckpt-415-dirs / --ckpt-58-dirs / --ckpt-joint-dirs")
    if n_sources > 1:
        parser.error("Specify only one checkpoint source: --ckpt-dir, --ensemble-dir, or --ckpt-*-dirs")

    has_weights = args.weights_415 is not None or args.weights_58 is not None
    if has_weights and args.ckpt_dir is not None:
        parser.error("--weights-415/--weights-58 require --ensemble-dir or --ckpt-415-dirs/--ckpt-58-dirs")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else ("xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"))
    else:
        device = torch.device(args.device)

    def _discover_joint_dirs(root: Path) -> list[Path]:
        dj = sorted(p for p in root.glob("fold*/joint") if (p / "checkpoint.json").exists())
        if not dj and (root / "joint" / "checkpoint.json").exists():
            dj = [root / "joint"]
        return dj

    if args.verify_ckpt:
        targets: list[Path] = []
        if args.ckpt_dir is not None:
            if (args.ckpt_dir / "checkpoint.json").exists():
                targets.append(args.ckpt_dir)
            else:
                for sub in ("band415", "band58", "joint"):
                    if (args.ckpt_dir / sub / "checkpoint.json").exists():
                        targets.append(args.ckpt_dir / sub)
        elif args.ensemble_dir is not None:
            dirs_415, dirs_58 = discover_ensemble_dirs(args.ensemble_dir)
            targets = dirs_415 + dirs_58 + _discover_joint_dirs(args.ensemble_dir)
        else:
            targets = list(args.ckpt_415_dirs or []) + list(args.ckpt_58_dirs or []) + list(args.ckpt_joint_dirs or [])
        if not targets:
            src = args.ckpt_dir or args.ensemble_dir
            raise FileNotFoundError(f"No checkpoint.json found under {src}")
        verified = [verify_checkpoint(t, device=device) for t in targets]
        out_payload = {
            "verified": verified,
            "cgroup_memory": read_cgroup_telemetry(),
            "cuda_vram": read_cuda_vram_stats(device),
        }
        print(json.dumps(out_payload, indent=2), flush=True)
        return

    pipe: _LunarPipelineBase
    if args.ckpt_dir is not None:
        if (args.ckpt_dir / "joint" / "checkpoint.json").exists() and not (args.ckpt_dir / "band415" / "checkpoint.json").exists():
            pipe = LunarInferencePipeline(ckpt_joint_dir=args.ckpt_dir / "joint", device=device, tta_mode=args.tta)
        elif (args.ckpt_dir / "checkpoint.json").exists():
            pipe = LunarInferencePipeline(ckpt_joint_dir=args.ckpt_dir, device=device, tta_mode=args.tta)
        else:
            pipe = LunarInferencePipeline(args.ckpt_dir / "band415", args.ckpt_dir / "band58", device=device, tta_mode=args.tta)
    elif args.ensemble_dir is not None:
        dirs_415, dirs_58 = discover_ensemble_dirs(args.ensemble_dir)
        dirs_joint = _discover_joint_dirs(args.ensemble_dir)
        if not (dirs_415 and dirs_58) and not dirs_joint:
            raise FileNotFoundError(
                f"Expected band415+band58 or joint checkpoints under {args.ensemble_dir} "
                f"(found {len(dirs_415)} band415, {len(dirs_58)} band58, {len(dirs_joint)} joint)"
            )
        pipe = LunarEnsemblePipeline(
            dirs_415,
            dirs_58,
            device=device,
            tta_mode=args.tta,
            joint_dirs=dirs_joint,
            weights_415=args.weights_415,
            weights_58=args.weights_58,
        )
    else:
        if bool(args.ckpt_415_dirs) != bool(args.ckpt_58_dirs):
            raise ValueError("Both --ckpt-415-dirs and --ckpt-58-dirs are required when specifying separate-band dirs")
        pipe = LunarEnsemblePipeline(
            args.ckpt_415_dirs,
            args.ckpt_58_dirs,
            device=device,
            tta_mode=args.tta,
            joint_dirs=args.ckpt_joint_dirs,
            weights_415=args.weights_415,
            weights_58=args.weights_58,
        )

    results: dict[str, Any] = {}
    if isinstance(pipe, LunarEnsemblePipeline) and has_weights:
        results["ensemble_weights"] = {"weights_415": pipe.weights_415, "weights_58": pipe.weights_58}
    if args.benchmark or args.eval_val:
        val_split = load_split("val")
        if args.benchmark:
            results["latency_batch1"] = pipe.benchmark_batch1(val_split.heightmap(0), val_split.tx(0))
        if args.eval_val:
            ev = pipe.evaluate_val(
                val_split,
                batch_size=args.batch_size,
                tta_mode=args.tta,
                max_maps=args.max_maps,
                owner_update_path=args.owner_update_path,
                goal=args.goal,
                next_step=args.next_step,
            )
            tag = f"val_{int(ev['n_val'])}"
            if "ensemble_weights" in results:
                ev["ensemble_weights"] = results["ensemble_weights"]
            if args.out is not None:
                args.out.mkdir(parents=True, exist_ok=True)
                _atomic_write_text(args.out / f"{tag}_{args.tta}.json", json.dumps(ev, indent=2))
            results[tag] = {k: v for k, v in ev.items() if k != "per_sample"}

    if args.predict_test is not None:
        if args.out is None:
            raise ValueError("--out is required when using --predict-test")
        results["test_export"] = pipe.export_test_predictions(
            args.predict_test,
            args.out,
            batch_size=args.batch_size,
            tta_mode=args.tta,
            expected_shape=(256, 256),
        )

    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
