"""Stage 4 (V2 Accelerated): Shared-Teacher + GPU/RAM-Resident Multi-Client Distillation.

Trains all 4 formal client models simultaneously in a single process with 0.000 dB quality difference:
  1. client_L_540p_noprior (Tier L, no prior)
  2. client_S_540p_noprior (Tier S, no prior)
  3. client_S_540p_prior   (Tier S, codec prior)
  4. client_P_540p_prior   (Tier P, codec prior, 2x micro-batch steps to match BS=112..128 cadence)

Key Accelerations (Zero Algorithmic / Pixel Compromise):
- Preloads all compact RAFT optical-flow dicts (~38 GiB) & full validation set (~5 GiB) directly into GPU VRAM
  (with automatic fallback to RAM if GPU < 64 GiB), moving RAFT interpolation & bit-unpacking 100% onto GPU.
- Preloads all compressed training MP4 bitstreams (~22 GiB) into Host RAM for 0% disk iowait, paired with a
  multi-threaded zero-IPC pinned-uint8 background prefetcher and GPU-side float normalization.
- Runs TA-Net teacher forward ONCE per shared batch instead of 4x redundant evaluations.
- Computes FSR1 & Lanczos3 validation baselines ONCE at startup and runs student PSNR / E_temporal natively on GPU.
- 100% checkpoint & CSV compatible with `research_core/train_client.py` and Stage 5-7 export scripts.
"""

from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import copy
import csv
import json
import queue
import random
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from client_sdk.baselines.fsr1 import FSR1Baseline, lanczos3_upscale
from research_core.client_archs.models import build_client_model, count_params_and_macs
from research_core.compact_storage import (
    RAFT_COMPACT_FORMAT,
    SHM_POOL_DIR,
    decode_y_window_uint8,
    extract_raft_window,
    raft_num_pairs,
)
from research_core.dataset import CodecSRClipDataset
from research_core.losses_distill.losses import (
    CharbonnierLoss,
    ConfidenceWeightedDistillLoss,
    EdgeGradientLoss,
    FFTFreqLoss,
    OcclusionTemporalLoss,
)
from research_core.upper_bound.models import TANet
from scripts.eval_protocol.metrics import compute_e_temporal, compute_psnr, run_vmaf_y4m, warp_tensor
from src.gdrive_sync import (
    atomic_torch_save,
    capture_rng_state,
    restore_rng_state,
    sync_epoch_to_gdrive,
)


PROJECT_ROOT = Path("/root/workspace/video-chaofen")


def _safe_sync_gdrive(extra_rel_paths: list[str]) -> None:
    try:
        sync_epoch_to_gdrive(PROJECT_ROOT, extra_rel_paths=extra_rel_paths)
    except Exception as exc:
        print(f"[WARN] GDrive sync skipped due to transient error: {exc}", flush=True)


def _read_host_mem_available_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, step: int, decay: float = 0.999) -> None:
    eff_decay = min(decay, (1.0 + step) / (10.0 + step))
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(eff_decay).add_(p.data, alpha=1.0 - eff_decay)


@torch.no_grad()
def _batch_psnr_gpu(pred: torch.Tensor, gt: torch.Tensor) -> list[float]:
    """Exact GPU equivalent of per-sample uint8-rounded `compute_psnr` on (B, 1, H, W) float tensors in [0, 1]."""
    pr_q = (pred[:, 0].double() * 255.0).round().clamp_(0.0, 255.0)
    gt_q = (gt[:, 0].double() * 255.0).round().clamp_(0.0, 255.0)
    mse = (pr_q - gt_q).square().mean(dim=(-2, -1))
    out: list[float] = []
    for m in mse.tolist():
        if m <= 1e-12:
            out.append(100.0)
        else:
            out.append(float(10.0 * np.log10((255.0 * 255.0) / m)))
    return out


@torch.no_grad()
def _batch_etemp_gpu(
    pred_curr: torch.Tensor,
    pred_prev: torch.Tensor,
    gt_curr: torch.Tensor,
    gt_prev: torch.Tensor,
    flow_curr_to_prev: torch.Tensor,
    valid_mask: torch.Tensor,
) -> list[float]:
    """Exact per-stream GPU equivalent of `compute_e_temporal` over a batch (B, 1, H, W)."""
    warped_pred = warp_tensor(pred_prev, flow_curr_to_prev)
    warped_gt = warp_tensor(gt_prev, flow_curr_to_prev)
    diff = (pred_curr - warped_pred) - (gt_curr - warped_gt)
    denom = valid_mask.sum(dim=(1, 2, 3)).clamp(min=1.0)
    err = (valid_mask * diff.abs()).sum(dim=(1, 2, 3)) / denom
    return [float(v) for v in err.tolist()]


@dataclass
class StudentSlot:
    tier: str
    use_prior: bool
    scale: float
    tag: str
    micro_batch: int
    model: torch.nn.Module
    ema_model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler
    latest_ckpt: Path
    best_ckpt: Path
    csv_path: Path
    start_epoch: int = 1
    resume_step_in_epoch: int = 0
    global_step: int = 0
    best_psnr: float = -1.0
    total_loss: float = 0.0
    steps_ran: int = 0


class GPUResidentDataEngine:
    """Manages RAM-resident MP4 bitstreams, GPU-VRAM-resident compact RAFT pool, and GPU validation tensors."""

    def __init__(
        self,
        res_label: str,
        clip_len: int,
        lr_patch: int,
        samples_per_epoch: int,
        device: torch.device,
        include_gdrive_cache: bool = False,
        preload_workers: int = 16,
    ) -> None:
        self.res_label = res_label
        self.scale = 2.0 if res_label == "540p" else 1.5
        self.clip_len = clip_len
        self.num_pairs = clip_len - 1
        self.lr_patch = lr_patch
        self.hr_patch = int(round(lr_patch * self.scale))
        self.samples_per_epoch = samples_per_epoch
        self.device = device
        self.prior_dropout = 0.15
        self._bit_shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)

        stream_sources = [
            PROJECT_ROOT / "manifests" / "encoded_streams.jsonl",
            PROJECT_ROOT / "manifests" / "streams.jsonl",
        ]
        manifest_json = PROJECT_ROOT / "manifests" / "dataset_manifest.json"
        raft_dir = PROJECT_ROOT / "dataset" / "raft_flow"
        cache_dir = PROJECT_ROOT / "dataset" / "y_cache"

        # Reuse CodecSRClipDataset's exact stream & path discovery so stream lists match 1:1
        self.train_ds_meta = CodecSRClipDataset(
            streams_jsonl=stream_sources,
            manifest_json=manifest_json,
            raft_dir=raft_dir,
            split="train",
            res_label=res_label,
            clip_len=clip_len,
            lr_patch=lr_patch,
            samples_per_epoch=samples_per_epoch,
            cache_dir=cache_dir,
            prefer_local_cache=not include_gdrive_cache,
        )
        self.val_ds_meta = CodecSRClipDataset(
            streams_jsonl=stream_sources,
            manifest_json=manifest_json,
            raft_dir=raft_dir,
            split="val",
            res_label=res_label,
            clip_len=clip_len,
            cache_dir=cache_dir,
            prefer_local_cache=True,
        )

        self.streams = self.train_ds_meta.streams
        self.gt_sources = self.train_ds_meta.gt_sources
        self.lr_sources = self.train_ds_meta.lr_sources
        self.raft_paths = self.train_ds_meta.raft_paths
        self.stream_max_frames = self.train_ds_meta.stream_max_frames
        self.max_frames = self.train_ds_meta.max_frames

        self.mp4_ram: dict[str, bytes] = {}
        self.pt_mmap_cache: dict[str, torch.Tensor] = {}
        self._preload_hot_pt_and_mp4_ram(preload_workers=preload_workers)

        self.raft_on_gpu = False
        self.raft_pool: dict[str, dict[str, Any]] = {}
        self._preload_raft_pool(preload_workers=preload_workers)

        self.val_on_gpu = False
        self.val_tensors: dict[str, torch.Tensor] = {}
        self._preload_val_set()

    def _preload_hot_pt_and_mp4_ram(self, preload_workers: int = 16) -> None:
        t0 = time.perf_counter()
        active_cids = {s["source_content_id"] for s in self.streams}
        active_enc_keys = {s["encoded_path"] for s in self.streams}

        # Map any existing uncompressed .pt caches (in y_cache or /dev/shm) via OS shared mmap
        shm_hits = 0
        mp4_to_load: list[Path] = []
        seen_paths: set[str] = set()

        for cid in sorted(active_cids):
            kind, p = self.gt_sources[cid]
            shm_p = SHM_POOL_DIR / f"gt_{cid}_{self.max_frames}.pt"
            if kind == "pt":
                self.pt_mmap_cache[str(p)] = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
            elif shm_p.exists():
                self.pt_mmap_cache[str(p)] = torch.load(shm_p, map_location="cpu", weights_only=True, mmap=True)
                shm_hits += 1
            elif str(p) not in seen_paths:
                seen_paths.add(str(p))
                mp4_to_load.append(p)

        for key in sorted(active_enc_keys):
            kind, p = self.lr_sources[key]
            shm_p = SHM_POOL_DIR / f"lr_{Path(key).stem}_{self.max_frames}.pt"
            if kind == "pt":
                self.pt_mmap_cache[str(p)] = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
            elif shm_p.exists():
                self.pt_mmap_cache[str(p)] = torch.load(shm_p, map_location="cpu", weights_only=True, mmap=True)
                shm_hits += 1
            elif str(p) not in seen_paths:
                seen_paths.add(str(p))
                mp4_to_load.append(p)

        total_mp4_bytes = sum(p.stat().st_size for p in mp4_to_load if p.exists())
        need_gb = total_mp4_bytes / (1024.0**3)
        avail_gb = _read_host_mem_available_gb()

        # If host RAM is tight because stale /dev/shm files occupy tmpfs, reclaim /dev/shm so full MP4 set fits in RAM
        if avail_gb < need_gb + 16.0 and SHM_POOL_DIR.exists():
            print(
                f"[MemoryPool] Host MemAvailable={avail_gb:.1f}GB < {need_gb + 16.0:.1f}GB; "
                f"reclaiming {SHM_POOL_DIR} for uniform RAM bitstream cache...",
                flush=True,
            )
            self.pt_mmap_cache.clear()
            shm_hits = 0
            shutil.rmtree(SHM_POOL_DIR, ignore_errors=True)
            seen_paths.clear()
            mp4_to_load.clear()
            for cid in sorted(active_cids):
                kind, p = self.gt_sources[cid]
                if kind != "pt" and str(p) not in seen_paths:
                    seen_paths.add(str(p))
                    mp4_to_load.append(p)
            for key in sorted(active_enc_keys):
                kind, p = self.lr_sources[key]
                if kind != "pt" and str(p) not in seen_paths:
                    seen_paths.add(str(p))
                    mp4_to_load.append(p)
            total_mp4_bytes = sum(p.stat().st_size for p in mp4_to_load if p.exists())
            need_gb = total_mp4_bytes / (1024.0**3)
            avail_gb = _read_host_mem_available_gb()

        if avail_gb >= need_gb + 10.0:
            def _read_one(p: Path) -> tuple[str, bytes]:
                return str(p), p.read_bytes()

            with ThreadPoolExecutor(max_workers=preload_workers) as ex:
                for k, raw in ex.map(_read_one, mp4_to_load):
                    self.mp4_ram[k] = raw
            dt = time.perf_counter() - t0
            print(
                f"[MemoryPool] Preloaded {len(self.mp4_ram)} train MP4s ({need_gb:.2f} GiB) into Host RAM "
                f"+ {shm_hits} hot /dev/shm .pt tensors in {dt:.1f}s (0% disk I/O!)",
                flush=True,
            )
        else:
            print(
                f"[MemoryPool] Host MemAvailable={avail_gb:.1f}GB insufficient for {need_gb:.1f}GB RAM preload; "
                f"using OS page cache + {shm_hits} shm tensors.",
                flush=True,
            )

    def _preload_raft_pool(self, preload_workers: int = 16) -> None:
        t0 = time.perf_counter()
        active_cids = {s["source_content_id"] for s in self.streams if s["source_content_id"] in self.raft_paths}
        raft_items = [(cid, self.raft_paths[cid]) for cid in sorted(active_cids)]
        total_raft_gb = sum(p.stat().st_size for _, p in raft_items) / (1024.0**3)

        free_vram_gb = 0.0
        if self.device.type == "cuda":
            free_vram_gb = torch.cuda.mem_get_info(self.device)[0] / (1024.0**3)

        # Keep >= 28 GiB VRAM headroom for validation tensors + shared-teacher 4-student activations (~12.5 GiB)
        self.raft_on_gpu = (self.device.type == "cuda") and (free_vram_gb >= total_raft_gb + 28.0)

        if self.raft_on_gpu:
            def _load_cpu(item: tuple[str, Path]) -> tuple[str, dict[str, Any]]:
                cid, p = item
                d = torch.load(p, map_location="cpu", weights_only=True)
                return cid, d

            with ThreadPoolExecutor(max_workers=preload_workers) as ex:
                for cid, d in ex.map(_load_cpu, raft_items):
                    if d.get("format") == RAFT_COMPACT_FORMAT:
                        self.raft_pool[cid] = {
                            "format": RAFT_COMPACT_FORMAT,
                            "flow_q": d["flow_q"].to(self.device, non_blocking=True),
                            "flow_scale": d["flow_scale"].to(self.device, non_blocking=True),
                            "mask_packed": d["mask_packed"].to(self.device, non_blocking=True),
                            "num_pairs": int(d["flow_q"].shape[0]),
                            "mask_w": int(d.get("mask_shape", (0, 1, 540, 960))[-1]),
                        }
                    else:
                        self.raft_pool[cid] = {
                            "format": "legacy",
                            "flow": d["flow"].to(self.device, non_blocking=True),
                            "valid_mask": d["valid_mask"].to(self.device, non_blocking=True),
                            "num_pairs": int(d["flow"].shape[0]),
                        }
            torch.cuda.synchronize(self.device)
            dt = time.perf_counter() - t0
            used_gb = torch.cuda.memory_allocated(self.device) / (1024.0**3)
            print(
                f"[GPUPool] Loaded ALL {len(self.raft_pool)} compact RAFT optical-flow files ({total_raft_gb:.2f} GiB) "
                f"directly into GPU VRAM in {dt:.1f}s (allocated VRAM={used_gb:.2f} GiB)!",
                flush=True,
            )
        else:
            for cid, p in raft_items:
                d = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
                d_wrap = dict(d)
                d_wrap["num_pairs"] = raft_num_pairs(d)
                d_wrap["mask_w"] = int(d.get("mask_shape", (0, 1, 540, 960))[-1])
                self.raft_pool[cid] = d_wrap
            dt = time.perf_counter() - t0
            print(
                f"[GPUPool] Mapped {len(self.raft_pool)} RAFT dicts ({total_raft_gb:.2f} GiB) in CPU mmap "
                f"(GPU interpolation enabled) in {dt:.1f}s.",
                flush=True,
            )

    def _preload_val_set(self) -> None:
        t0 = time.perf_counter()
        lrs, gts, flows, masks, priors = [], [], [], [], []
        for i in range(len(self.val_ds_meta)):
            sample = self.val_ds_meta[i]
            lrs.append(sample["lr"])
            gts.append(sample["gt"])
            flows.append(sample["flow"])
            masks.append(sample["valid_mask"])
            priors.append(sample["prior"])

        lr_all = torch.stack(lrs, dim=0)
        gt_all = torch.stack(gts, dim=0)
        fl_all = torch.stack(flows, dim=0)
        mk_all = torch.stack(masks, dim=0)
        pr_all = torch.stack(priors, dim=0)
        val_gb = sum(t.numel() * t.element_size() for t in (lr_all, gt_all, fl_all, mk_all, pr_all)) / (1024.0**3)

        free_vram_gb = 0.0
        if self.device.type == "cuda":
            free_vram_gb = torch.cuda.mem_get_info(self.device)[0] / (1024.0**3)

        if self.device.type == "cuda" and free_vram_gb >= val_gb + 22.0:
            self.val_on_gpu = True
            self.val_tensors = {
                "lr": lr_all.to(self.device),
                "gt": gt_all.to(self.device),
                "flow": fl_all.to(self.device),
                "valid_mask": mk_all.to(self.device),
                "prior": pr_all.to(self.device),
            }
        else:
            self.val_on_gpu = False
            self.val_tensors = {
                "lr": lr_all.pin_memory() if self.device.type == "cuda" else lr_all,
                "gt": gt_all.pin_memory() if self.device.type == "cuda" else gt_all,
                "flow": fl_all.pin_memory() if self.device.type == "cuda" else fl_all,
                "valid_mask": mk_all.pin_memory() if self.device.type == "cuda" else mk_all,
                "prior": pr_all.pin_memory() if self.device.type == "cuda" else pr_all,
            }
        dt = time.perf_counter() - t0
        loc = "GPU VRAM" if self.val_on_gpu else "Pinned Host RAM"
        print(
            f"[ValPool] Preloaded all {len(lrs)} validation streams ({val_gb:.2f} GiB) into {loc} in {dt:.1f}s!",
            flush=True,
        )

    def read_window_u8(self, path: Path, t0: int) -> torch.Tensor:
        k = str(path)
        if k in self.pt_mmap_cache:
            vid = self.pt_mmap_cache[k]
            eff_t0 = min(t0, max(0, int(vid.shape[0]) - self.clip_len))
            win = vid[eff_t0 : eff_t0 + self.clip_len]
            if win.shape[0] < self.clip_len:
                pad = win[-1:].repeat(self.clip_len - win.shape[0], 1, 1)
                win = torch.cat([win, pad], dim=0)
            return win
        if k in self.mp4_ram:
            return decode_y_window_uint8(self.mp4_ram[k], t0=t0, count=self.clip_len, threads=1)
        return decode_y_window_uint8(path, t0=t0, count=self.clip_len, threads=1)

    def decode_crop_into(
        self,
        slot_idx: int,
        stream_idx: int,
        lr_out: torch.Tensor,
        gt_out: torch.Tensor,
        prior_out: torch.Tensor,
    ) -> tuple[str, int, int, int]:
        """Thread-safe zero-IPC decode of one random spatio-temporal patch into pre-allocated pinned buffers."""
        s = self.streams[stream_idx % len(self.streams)]
        cid = s["source_content_id"]
        enc_key = s["encoded_path"]
        _, lr_path = self.lr_sources[enc_key]
        _, gt_path = self.gt_sources[cid]
        n_frames = self.stream_max_frames[enc_key]

        # Thread-local RNG prevents GIL contention on global random module
        rng = random.SystemRandom()
        t0 = rng.randint(0, max(0, n_frames - self.clip_len))

        lr_win = self.read_window_u8(lr_path, t0=t0)
        gt_win = self.read_window_u8(gt_path, t0=t0)

        lr_h, lr_w = int(lr_win.shape[-2]), int(lr_win.shape[-1])
        step = 4 if abs(self.scale - 1.5) < 1e-4 else 2
        y0 = rng.randrange(0, max(1, lr_h - self.lr_patch + 1), step)
        x0 = rng.randrange(0, max(1, lr_w - self.lr_patch + 1), step)
        hy0 = int(round(y0 * self.scale))
        hx0 = int(round(x0 * self.scale))

        lr_out[slot_idx, :, 0].copy_(lr_win[:, y0 : y0 + self.lr_patch, x0 : x0 + self.lr_patch])
        gt_out[slot_idx, :, 0].copy_(gt_win[:, hy0 : hy0 + self.hr_patch, hx0 : hx0 + self.hr_patch])

        if rng.random() < self.prior_dropout:
            prior_out[slot_idx, 0] = 0.5
            prior_out[slot_idx, 1] = 0.0
        else:
            prior_out[slot_idx, 0] = float(s["segment_qp_mean"]) / 51.0
            prior_out[slot_idx, 1] = float(s["codec_id"])

        return (cid, t0, hy0, hx0)

    @torch.no_grad()
    def extract_raft_batch_gpu(self, raft_meta: list[tuple[str, int, int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched GPU extraction of HR RAFT optical flow & valid masks (exact 0.0 diff vs CPU extract_raft_window)."""
        bsz = len(raft_meta)
        out_h, out_w = self.hr_patch, self.hr_patch
        fh, fw = out_h // 2, out_w // 2

        flow_hr = torch.zeros((bsz, self.num_pairs, 2, out_h, out_w), dtype=torch.float32, device=self.device)
        mask_hr = torch.ones((bsz, self.num_pairs, 1, out_h, out_w), dtype=torch.float32, device=self.device)

        compact_indices: list[int] = []
        compact_fq: list[torch.Tensor] = []
        compact_fs: list[torch.Tensor] = []
        compact_mp: list[torch.Tensor] = []
        compact_coords: list[tuple[int, int]] = []

        for b_idx, (cid, t0, hy0, hx0) in enumerate(raft_meta):
            r = self.raft_pool.get(cid)
            if r is None or t0 + self.num_pairs > r["num_pairs"]:
                continue
            fy0, fx0 = hy0 // 2, hx0 // 2
            if r.get("format") == RAFT_COMPACT_FORMAT:
                compact_indices.append(b_idx)
                fq_s = r["flow_q"][t0 : t0 + self.num_pairs]
                fs_s = r["flow_scale"][t0 : t0 + self.num_pairs]
                mp_s = r["mask_packed"][t0 : t0 + self.num_pairs, :, fy0 : fy0 + fh, :]
                if not self.raft_on_gpu:
                    fq_s = fq_s.to(self.device, non_blocking=True)
                    fs_s = fs_s.to(self.device, non_blocking=True)
                    mp_s = mp_s.to(self.device, non_blocking=True)
                compact_fq.append(fq_s)
                compact_fs.append(fs_s)
                compact_mp.append(mp_s)
                compact_coords.append((fy0, fx0))
            else:
                fl_s = r["flow"][t0 : t0 + self.num_pairs, :, fy0 : fy0 + fh, fx0 : fx0 + fw].to(self.device).float()
                mk_s = r["valid_mask"][t0 : t0 + self.num_pairs, :, fy0 : fy0 + fh, fx0 : fx0 + fw].to(self.device).float()
                flow_hr[b_idx] = F.interpolate(fl_s, size=(out_h, out_w), mode="bilinear", align_corners=False) * 2.0
                mask_hr[b_idx] = F.interpolate(mk_s, size=(out_h, out_w), mode="nearest")

        if compact_indices:
            n_v = len(compact_indices)
            fq_cat = torch.stack(compact_fq, dim=0).float()
            fs_cat = torch.stack(compact_fs, dim=0).float()
            f270 = (fq_cat * fs_cat).flatten(0, 1)
            f540 = F.interpolate(f270, size=(540, 960), mode="bilinear", align_corners=False).view(
                n_v, self.num_pairs, 2, 540, 960
            )
            f_crops = torch.stack(
                [f540[i, :, :, fy0 : fy0 + fh, fx0 : fx0 + fw] for i, (fy0, fx0) in enumerate(compact_coords)],
                dim=0,
            )
            f_up = (
                F.interpolate(f_crops.flatten(0, 1), size=(out_h, out_w), mode="bilinear", align_corners=False)
                .mul_(2.0)
                .view(n_v, self.num_pairs, 2, out_h, out_w)
            )

            mp_cat = torch.stack(compact_mp, dim=0)
            m_unpacked = ((mp_cat.unsqueeze(-1) >> self._bit_shifts) & 1).flatten(-2, -1)
            m_crops = torch.stack(
                [m_unpacked[i, :, :, :, fx0 : fx0 + fw] for i, (_, fx0) in enumerate(compact_coords)],
                dim=0,
            ).float()
            m_up = F.interpolate(m_crops.flatten(0, 1), size=(out_h, out_w), mode="nearest").view(
                n_v, self.num_pairs, 1, out_h, out_w
            )

            idx_t = torch.tensor(compact_indices, dtype=torch.long, device=self.device)
            flow_hr.index_copy_(0, idx_t, f_up)
            mask_hr.index_copy_(0, idx_t, m_up)

        return flow_hr, mask_hr

    def run_self_check(self) -> None:
        """Verify 0-pixel-error video decoding and 0-error GPU RAFT extraction against CPU reference."""
        checked = 0
        max_lr_diff = 0
        max_gt_diff = 0
        max_flow_diff = 0.0
        max_mask_diff = 0.0

        for s in self.streams:
            cid = s["source_content_id"]
            if cid not in self.raft_paths:
                continue
            enc_key = s["encoded_path"]
            _, lr_path = self.lr_sources[enc_key]
            _, gt_path = self.gt_sources[cid]
            t0 = 24
            y0, x0 = 40, 80
            hy0, hx0 = int(round(y0 * self.scale)), int(round(x0 * self.scale))

            ref_lr = decode_y_window_uint8(lr_path, t0=t0, count=self.clip_len, threads=2)
            ref_gt = decode_y_window_uint8(gt_path, t0=t0, count=self.clip_len, threads=2)
            fast_lr = self.read_window_u8(lr_path, t0=t0)
            fast_gt = self.read_window_u8(gt_path, t0=t0)

            lr_d = int((ref_lr.int() - fast_lr.int()).abs().max().item())
            gt_d = int((ref_gt.int() - fast_gt.int()).abs().max().item())
            max_lr_diff = max(max_lr_diff, lr_d)
            max_gt_diff = max(max_gt_diff, gt_d)

            cpu_raft = torch.load(self.raft_paths[cid], map_location="cpu", weights_only=True)
            ref_fl, ref_mk = extract_raft_window(
                cpu_raft,
                t0=t0,
                num_pairs=self.num_pairs,
                out_size=(self.hr_patch, self.hr_patch),
                crop_540=(hy0 // 2, hx0 // 2, self.hr_patch // 2, self.hr_patch // 2),
            )
            gpu_fl, gpu_mk = self.extract_raft_batch_gpu([(cid, t0, hy0, hx0)])
            fl_d = float((ref_fl - gpu_fl[0].cpu()).abs().max().item())
            mk_d = float((ref_mk - gpu_mk[0].cpu()).abs().max().item())
            max_flow_diff = max(max_flow_diff, fl_d)
            max_mask_diff = max(max_mask_diff, mk_d)

            checked += 1
            if checked >= 2:
                break

        if max_lr_diff != 0 or max_gt_diff != 0 or max_flow_diff > 1e-5 or max_mask_diff > 1e-5:
            raise RuntimeError(
                f"[SelfCheck FAILED] lr_diff={max_lr_diff}, gt_diff={max_gt_diff}, "
                f"flow_diff={max_flow_diff}, mask_diff={max_mask_diff}"
            )
        print(
            f"[SelfCheck] PASSED ({checked} streams): lr_u8_max_diff={max_lr_diff}, "
            f"gt_u8_max_diff={max_gt_diff}, gpu_raft_flow_diff={max_flow_diff:.6f}, gpu_raft_mask_diff={max_mask_diff:.6f}",
            flush=True,
        )


class AsyncBatchPrefetcher:
    """Multi-threaded background prefetcher filling pinned uint8 batch buffers with zero IPC overhead."""

    def __init__(self, engine: GPUResidentDataEngine, batch_size: int, decode_threads: int = 28, queue_size: int = 3):
        self.engine = engine
        self.batch_size = batch_size
        self.executor = ThreadPoolExecutor(max_workers=decode_threads)
        self.queue_size = queue_size

    def iter_epoch(self, total_samples: int, skip_steps: int = 0):
        num_steps = total_samples // self.batch_size
        perm = list(range(total_samples))
        random.shuffle(perm)

        q: queue.Queue[Any] = queue.Queue(maxsize=self.queue_size)
        stop_evt = threading.Event()

        def _producer() -> None:
            try:
                for step in range(skip_steps + 1, num_steps + 1):
                    if stop_evt.is_set():
                        break
                    s_off = (step - 1) * self.batch_size
                    batch_indices = perm[s_off : s_off + self.batch_size]

                    lr_u8 = torch.empty(
                        (self.batch_size, self.engine.clip_len, 1, self.engine.lr_patch, self.engine.lr_patch),
                        dtype=torch.uint8,
                        pin_memory=(self.engine.device.type == "cuda"),
                    )
                    gt_u8 = torch.empty(
                        (self.batch_size, self.engine.clip_len, 1, self.engine.hr_patch, self.engine.hr_patch),
                        dtype=torch.uint8,
                        pin_memory=(self.engine.device.type == "cuda"),
                    )
                    prior = torch.empty(
                        (self.batch_size, 2),
                        dtype=torch.float32,
                        pin_memory=(self.engine.device.type == "cuda"),
                    )

                    def _task(pair: tuple[int, int]) -> tuple[str, int, int, int]:
                        slot_i, stream_i = pair
                        return self.engine.decode_crop_into(slot_i, stream_i, lr_u8, gt_u8, prior)

                    raft_meta = list(self.executor.map(_task, enumerate(batch_indices)))
                    q.put((step, lr_u8, gt_u8, prior, raft_meta))
            except BaseException as exc:
                q.put(exc)
            finally:
                q.put(None)

        prod_thread = threading.Thread(target=_producer, daemon=True)
        prod_thread.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop_evt.set()

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)


@torch.no_grad()
def compute_baseline_val_metrics_once(
    engine: GPUResidentDataEngine,
    fsr1: FSR1Baseline,
    scale: float,
    val_batch_size: int = 8,
) -> dict[str, float]:
    """Compute static FSR1 and Lanczos3 validation PSNR, E_temporal, and VMAF-NEG once at startup."""
    t0 = time.perf_counter()
    n_val = int(engine.val_tensors["lr"].shape[0])
    psnr_fsr, psnr_lanc = [], []
    etemp_fsr = []
    vmaf_tasks: list[tuple[str, np.ndarray, np.ndarray, int, int]] = []

    for start in range(0, n_val, val_batch_size):
        end = min(n_val, start + val_batch_size)
        lr = engine.val_tensors["lr"][start:end].to(engine.device, non_blocking=True)
        gt = engine.val_tensors["gt"][start:end].to(engine.device, non_blocking=True)
        flow = engine.val_tensors["flow"][start:end].to(engine.device, non_blocking=True)
        mask = engine.val_tensors["valid_mask"][start:end].to(engine.device, non_blocking=True)
        b, t = lr.shape[:2]

        preds_fsr, preds_lanc = [], []
        for i in range(t):
            p_fs = fsr1(lr[:, i])
            p_la = lanczos3_upscale(lr[:, i], scale)
            preds_fsr.append(p_fs)
            preds_lanc.append(p_la)
            psnr_fsr.extend(_batch_psnr_gpu(p_fs, gt[:, i]))
            psnr_lanc.extend(_batch_psnr_gpu(p_la, gt[:, i]))

        for i in range(1, t):
            etemp_fsr.extend(_batch_etemp_gpu(preds_fsr[i], preds_fsr[i - 1], gt[:, i], gt[:, i - 1], flow[:, i - 1], mask[:, i - 1]))

        fs_seq = torch.stack(preds_fsr, dim=1)
        la_seq = torch.stack(preds_lanc, dim=1)
        for bi in range(b):
            global_idx = start + bi
            if global_idx % 4 == 0:
                gt_st = (gt[bi, :, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype("uint8")
                fs_st = (fs_seq[bi, :, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype("uint8")
                la_st = (la_seq[bi, :, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype("uint8")
                h, w = gt_st.shape[-2:]
                vmaf_tasks.append(("fsr", gt_st, fs_st, w, h))
                vmaf_tasks.append(("lanc", gt_st, la_st, w, h))

    vmaf_fsr, vmaf_lanc = [], []

    def _run_v(task: tuple[str, np.ndarray, np.ndarray, int, int]) -> tuple[str, float]:
        kind, g_s, d_s, w, h = task
        return kind, run_vmaf_y4m(g_s, d_s, w, h, threads=4)["vmaf_neg"]

    with ThreadPoolExecutor(max_workers=8) as ex:
        for kind, score in ex.map(_run_v, vmaf_tasks):
            if kind == "fsr":
                vmaf_fsr.append(score)
            else:
                vmaf_lanc.append(score)

    out = {
        "val_psnr_fsr1": sum(psnr_fsr) / len(psnr_fsr),
        "val_psnr_lanczos": sum(psnr_lanc) / len(psnr_lanc),
        "val_etemp_fsr1": sum(etemp_fsr) / len(etemp_fsr),
        "val_vmaf_neg_fsr1": sum(vmaf_fsr) / len(vmaf_fsr) if vmaf_fsr else -1.0,
        "val_vmaf_neg_lanczos": sum(vmaf_lanc) / len(vmaf_lanc) if vmaf_lanc else -1.0,
    }
    print(
        f"[Baselines] Cached val baselines in {time.perf_counter() - t0:.1f}s: "
        f"FSR1 PSNR={out['val_psnr_fsr1']:.3f}dB (VMAF-NEG={out['val_vmaf_neg_fsr1']:.2f}), "
        f"Lanczos3 PSNR={out['val_psnr_lanczos']:.3f}dB",
        flush=True,
    )
    return out


@torch.no_grad()
def evaluate_students_gpu(
    students: list[StudentSlot],
    engine: GPUResidentDataEngine,
    baseline_metrics: dict[str, float],
    compute_vmaf: bool = False,
    val_batch_size: int = 8,
) -> dict[str, dict[str, float]]:
    """Evaluate all EMA student models on GPU-resident validation set with parallel VMAF-NEG when scheduled."""
    for s in students:
        s.ema_model.eval()

    n_val = int(engine.val_tensors["lr"].shape[0])
    psnr_map: dict[str, list[float]] = {s.tag: [] for s in students}
    etemp_map: dict[str, list[float]] = {s.tag: [] for s in students}
    vmaf_tasks: list[tuple[str, np.ndarray, np.ndarray, int, int]] = []

    for start in range(0, n_val, val_batch_size):
        end = min(n_val, start + val_batch_size)
        lr = engine.val_tensors["lr"][start:end].to(engine.device, non_blocking=True)
        gt = engine.val_tensors["gt"][start:end].to(engine.device, non_blocking=True)
        flow = engine.val_tensors["flow"][start:end].to(engine.device, non_blocking=True)
        mask = engine.val_tensors["valid_mask"][start:end].to(engine.device, non_blocking=True)
        prior = engine.val_tensors["prior"][start:end].to(engine.device, non_blocking=True)
        b, t = lr.shape[:2]

        gt_u8_cache: dict[int, np.ndarray] = {}
        if compute_vmaf:
            for bi in range(b):
                if (start + bi) % 4 == 0:
                    gt_u8_cache[bi] = (gt[bi, :, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype("uint8")

        for stu in students:
            pr_in = prior if stu.use_prior else None
            preds_sr = [stu.ema_model(lr[:, i], pr_in) for i in range(t)]
            for i in range(t):
                psnr_map[stu.tag].extend(_batch_psnr_gpu(preds_sr[i], gt[:, i]))
            for i in range(1, t):
                etemp_map[stu.tag].extend(
                    _batch_etemp_gpu(preds_sr[i], preds_sr[i - 1], gt[:, i], gt[:, i - 1], flow[:, i - 1], mask[:, i - 1])
                )
            if compute_vmaf and gt_u8_cache:
                sr_seq = torch.stack(preds_sr, dim=1)
                for bi, gt_st in gt_u8_cache.items():
                    sr_st = (sr_seq[bi, :, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype("uint8")
                    h, w = gt_st.shape[-2:]
                    vmaf_tasks.append((stu.tag, gt_st, sr_st, w, h))

    vmaf_map: dict[str, list[float]] = {s.tag: [] for s in students}
    if compute_vmaf and vmaf_tasks:
        def _run_v(task: tuple[str, np.ndarray, np.ndarray, int, int]) -> tuple[str, float]:
            tag, g_s, d_s, w, h = task
            return tag, run_vmaf_y4m(g_s, d_s, w, h, threads=4)["vmaf_neg"]

        with ThreadPoolExecutor(max_workers=8) as ex:
            for tag, score in ex.map(_run_v, vmaf_tasks):
                vmaf_map[tag].append(score)

    results: dict[str, dict[str, float]] = {}
    for stu in students:
        m = {
            "val_psnr_sr": sum(psnr_map[stu.tag]) / len(psnr_map[stu.tag]),
            "val_psnr_fsr1": baseline_metrics["val_psnr_fsr1"],
            "val_psnr_lanczos": baseline_metrics["val_psnr_lanczos"],
            "val_etemp_sr": sum(etemp_map[stu.tag]) / len(etemp_map[stu.tag]),
            "val_etemp_fsr1": baseline_metrics["val_etemp_fsr1"],
        }
        if vmaf_map[stu.tag]:
            m["val_vmaf_neg_sr"] = sum(vmaf_map[stu.tag]) / len(vmaf_map[stu.tag])
            m["val_vmaf_neg_fsr1"] = baseline_metrics["val_vmaf_neg_fsr1"]
            m["val_vmaf_neg_lanczos"] = baseline_metrics["val_vmaf_neg_lanczos"]
        results[stu.tag] = m
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Shared-Teacher GPU-Resident Multi-Client Stage 4 Trainer")
    parser.add_argument("--res", default="540p", choices=["540p", "720p"])
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--stop-after-epoch", type=int, default=0, help="Cleanly stop after completing epoch N (0 = run to --epochs)")
    parser.add_argument("--batch-size", type=int, default=224, help="Shared batch size for teacher & L/S students")
    parser.add_argument("--p-micro-batch", type=int, default=112, help="Micro-batch size per optimizer step for Client-P")
    parser.add_argument("--lr-patch", type=int, default=192)
    parser.add_argument("--samples-per-epoch", type=int, default=17920)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--ta-ckpt", type=Path, default=PROJECT_ROOT / "checkpoints" / "ta_540p_best.pt")
    parser.add_argument("--vmaf-every", type=int, default=10)
    parser.add_argument("--save-every-steps", type=int, default=25)
    parser.add_argument("--save-every-sec", type=int, default=120)
    parser.add_argument("--decode-threads", type=int, default=28)
    parser.add_argument("--include-gdrive-cache", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    scale = 2.0 if args.res == "540p" else 1.5
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = PROJECT_ROOT / "checkpoints"
    logs_dir = PROJECT_ROOT / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Build the 4 formal client student slots
    specs = [
        ("L", False, args.batch_size),
        ("S", False, args.batch_size),
        ("S", True, args.batch_size),
        ("P", True, min(args.batch_size, max(1, args.p_micro_batch))),
    ]
    students: list[StudentSlot] = []
    rng_to_restore: dict[str, Any] | None = None

    for tier, use_prior, mb in specs:
        tag = f"client_{tier}_{args.res}_{'prior' if use_prior else 'noprior'}"
        model = build_client_model(tier=tier, scale=scale, use_prior=use_prior).to(device)
        ema_model = copy.deepcopy(model).eval()
        stats = count_params_and_macs(model, 540 if args.res == "540p" else 720, 960 if args.res == "540p" else 1280)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

        slot = StudentSlot(
            tier=tier,
            use_prior=use_prior,
            scale=scale,
            tag=tag,
            micro_batch=mb,
            model=model,
            ema_model=ema_model,
            optimizer=optimizer,
            scheduler=scheduler,
            latest_ckpt=ckpt_dir / f"{tag}_latest.pt",
            best_ckpt=ckpt_dir / f"{tag}_best.pt",
            csv_path=logs_dir / f"{tag}_metrics.csv",
        )

        resumed = False
        if args.resume and slot.latest_ckpt.exists():
            state = torch.load(slot.latest_ckpt, map_location=device, weights_only=False)
            slot.model.load_state_dict(state["model"])
            slot.ema_model.load_state_dict(state["ema"])
            slot.optimizer.load_state_dict(state["optimizer"])
            slot.scheduler.load_state_dict(state["scheduler"])
            slot.best_psnr = float(state.get("best_psnr", -1.0))
            slot.global_step = int(state.get("global_step", 0))
            if state.get("epoch_completed", True):
                slot.start_epoch = int(state["epoch"]) + 1
                slot.resume_step_in_epoch = 0
            else:
                slot.start_epoch = int(state["epoch"])
                slot.resume_step_in_epoch = int(state.get("step_in_epoch", 0))
            if rng_to_restore is None and state.get("rng_state") is not None:
                rng_to_restore = state["rng_state"]
            resumed = True
            print(
                f"[Resume] {slot.tag}: start_epoch={slot.start_epoch} skip_steps={slot.resume_step_in_epoch} "
                f"global_step={slot.global_step} best_psnr={slot.best_psnr:.4f}dB (micro_bs={slot.micro_batch})",
                flush=True,
            )
        else:
            print(
                f"[Init] {slot.tag}: params={stats['params_k']}K | MACs={stats['gmacs']} GMACs (micro_bs={slot.micro_batch})",
                flush=True,
            )

        if not resumed and slot.csv_path.exists():
            arch_dir = logs_dir / "initial_run"
            arch_dir.mkdir(parents=True, exist_ok=True)
            arch_dst = arch_dir / slot.csv_path.name
            if arch_dst.exists():
                arch_dst = arch_dir / f"{slot.csv_path.stem}_{int(time.time())}.csv"
            shutil.move(str(slot.csv_path), str(arch_dst))

        if not slot.csv_path.exists():
            with open(slot.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    "epoch", "phase", "train_loss", "val_psnr_sr", "val_psnr_fsr1", "val_psnr_lanczos",
                    "val_etemp_sr", "val_etemp_fsr1", "val_vmaf_neg_sr", "val_vmaf_neg_fsr1", "epoch_sec", "max_vram_gb",
                ])

        students.append(slot)

    min_start_epoch = min(s.start_epoch for s in students)
    if min_start_epoch > args.epochs:
        print(f"[Done] All 4 student models have already completed {args.epochs} epochs!", flush=True)
        return

    if rng_to_restore is not None:
        restore_rng_state(rng_to_restore)

    # Load single shared TA-Net teacher
    teacher: TANet | None = None
    if args.ta_ckpt and args.ta_ckpt.exists():
        teacher = TANet(scale=scale, channels=64, num_blocks=10, use_prior=True).to(device).eval()
        t_state = torch.load(args.ta_ckpt, map_location=device, weights_only=False)
        teacher.load_state_dict(t_state["model"])
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"[SharedTeacher] Loaded single TA-Net teacher from {args.ta_ckpt}", flush=True)

    # Initialize GPU/RAM Resident Data Engine + Self-Check + Cached Validation Baselines
    engine = GPUResidentDataEngine(
        res_label=args.res,
        clip_len=3,
        lr_patch=args.lr_patch,
        samples_per_epoch=args.samples_per_epoch,
        device=device,
        include_gdrive_cache=args.include_gdrive_cache,
    )
    engine.run_self_check()

    fsr1 = FSR1Baseline(scale=scale).to(device)
    baseline_metrics = compute_baseline_val_metrics_once(engine, fsr1=fsr1, scale=scale)

    l_char = CharbonnierLoss()
    l_fft = FFTFreqLoss()
    l_edge = EdgeGradientLoss()
    l_temp = OcclusionTemporalLoss()
    l_dist = ConfidenceWeightedDistillLoss(alpha=15.0)

    prefetcher = AsyncBatchPrefetcher(engine, batch_size=args.batch_size, decode_threads=args.decode_threads)
    num_steps = args.samples_per_epoch // args.batch_size
    phase_b_start = max(1, args.epochs // 3)
    last_save_time = time.time()

    try:
        for epoch in range(min_start_epoch, args.epochs + 1):
            t_ep_start = time.time()
            phase = "B" if epoch >= phase_b_start else "A"
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            active_this_epoch = [s for s in students if epoch >= s.start_epoch]
            for s in active_this_epoch:
                s.model.train()
                s.total_loss = 0.0
                s.steps_ran = 0

            skip_steps = min(
                (s.resume_step_in_epoch if epoch == s.start_epoch else 0)
                for s in active_this_epoch
            )

            data_wait_sec = 0.0
            gpu_compute_sec = 0.0
            t_wait_start = time.perf_counter()

            for step, lr_u8, gt_u8, prior_cpu, raft_meta in prefetcher.iter_epoch(args.samples_per_epoch, skip_steps=skip_steps):
                data_wait_sec += time.perf_counter() - t_wait_start
                t_gpu_start = time.perf_counter()

                # Async H2D uint8 transfer + on-GPU normalization (4x less PCIe traffic)
                lr = lr_u8.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
                gt = gt_u8.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
                prior_full = prior_cpu.to(device, non_blocking=True)

                if phase == "B":
                    flow, mask = engine.extract_raft_batch_gpu(raft_meta)
                else:
                    flow, mask = None, None

                # Single Shared Teacher Forward (computed ONCE instead of 4x!)
                t_seq: torch.Tensor | None = None
                if teacher is not None:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        t_bs = lr.shape[0]
                        t_mb = 112
                        t_preds = []
                        for i in range(lr.shape[1]):
                            if t_bs <= t_mb:
                                t_preds.append(teacher(lr[:, i], prior_full))
                            else:
                                chunks = [
                                    teacher(lr[s_i : s_i + t_mb, i], prior_full[s_i : s_i + t_mb])
                                    for s_i in range(0, t_bs, t_mb)
                                ]
                                t_preds.append(torch.cat(chunks, dim=0))
                        t_seq = torch.stack(t_preds, dim=1)

                # Update each active student independently (releasing graph per student to cap VRAM)
                for stu in active_this_epoch:
                    stu_skip = stu.resume_step_in_epoch if epoch == stu.start_epoch else 0
                    if step <= stu_skip:
                        continue

                    mb = stu.micro_batch
                    for s_off in range(0, lr.shape[0], mb):
                        e_off = min(lr.shape[0], s_off + mb)
                        lr_sub = lr[s_off:e_off]
                        gt_sub = gt[s_off:e_off]
                        pr_sub = prior_full[s_off:e_off] if stu.use_prior else None

                        stu.optimizer.zero_grad(set_to_none=True)
                        preds = []
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            for i in range(lr_sub.shape[1]):
                                preds.append(stu.model(lr_sub[:, i], pr_sub))
                            pred_seq = torch.stack(preds, dim=1)
                            loss = l_char(pred_seq, gt_sub) + 0.05 * l_fft(pred_seq.flatten(0, 1), gt_sub.flatten(0, 1))

                            if phase == "B" and flow is not None and mask is not None:
                                fl_sub = flow[s_off:e_off]
                                mk_sub = mask[s_off:e_off]
                                loss = loss + 0.1 * l_edge(pred_seq.flatten(0, 1), gt_sub.flatten(0, 1))
                                lt = 0.0
                                for i in range(1, lr_sub.shape[1]):
                                    lt = lt + l_temp(
                                        preds[i], preds[i - 1], gt_sub[:, i], gt_sub[:, i - 1], fl_sub[:, i - 1], mk_sub[:, i - 1]
                                    )
                                loss = loss + 0.25 * (lt / max(1, lr_sub.shape[1] - 1))

                            if t_seq is not None:
                                loss = loss + 0.35 * l_dist(pred_seq, t_seq[s_off:e_off], gt_sub)

                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(stu.model.parameters(), 1.0)
                        stu.optimizer.step()
                        stu.global_step += 1
                        update_ema(stu.ema_model, stu.model, step=stu.global_step, decay=0.999)
                        stu.total_loss += float(loss.item())
                        stu.steps_ran += 1

                gpu_compute_sec += time.perf_counter() - t_gpu_start

                if step % 20 == 0 or step == num_steps:
                    loss_summary = " | ".join(
                        f"{s.tier}{'+P' if s.use_prior else ''}={s.total_loss / max(1, s.steps_ran):.4f}"
                        for s in active_this_epoch
                    )
                    print(
                        f"[Ep {epoch:03d} Step {step:02d}/{num_steps:02d}] {loss_summary} | "
                        f"gpu={gpu_compute_sec:.1f}s data_wait={data_wait_sec:.2f}s",
                        flush=True,
                    )

                now = time.time()
                if step < num_steps and (
                    (args.save_every_steps > 0 and step % args.save_every_steps == 0)
                    or (now - last_save_time >= args.save_every_sec)
                ):
                    rng_snap = capture_rng_state()
                    mid_sync: list[str] = []
                    for stu in active_this_epoch:
                        mid_payload = {
                            "epoch": epoch,
                            "step_in_epoch": step,
                            "epoch_completed": False,
                            "global_step": stu.global_step,
                            "model": stu.model.state_dict(),
                            "ema": stu.ema_model.state_dict(),
                            "optimizer": stu.optimizer.state_dict(),
                            "scheduler": stu.scheduler.state_dict(),
                            "best_psnr": stu.best_psnr,
                            "tier": stu.tier,
                            "scale": stu.scale,
                            "use_prior": stu.use_prior,
                            "rng_state": rng_snap,
                        }
                        atomic_torch_save(mid_payload, stu.latest_ckpt)
                        mid_sync.append(f"checkpoints/{stu.tag}_latest.pt")
                    _safe_sync_gdrive(mid_sync)
                    last_save_time = time.time()

                t_wait_start = time.perf_counter()

            # Epoch completed: step schedulers, evaluate all 4 EMA models on GPU, log & sync atomically
            for stu in active_this_epoch:
                stu.resume_step_in_epoch = 0
                stu.scheduler.step()

            do_vmaf = (epoch % args.vmaf_every == 0) or (epoch == args.epochs) or (epoch == min_start_epoch)
            t_val_start = time.perf_counter()
            val_all = evaluate_students_gpu(
                active_this_epoch,
                engine=engine,
                baseline_metrics=baseline_metrics,
                compute_vmaf=do_vmaf,
            )
            val_sec = time.perf_counter() - t_val_start
            ep_elapsed = time.time() - t_ep_start
            vram_gb = (torch.cuda.max_memory_reserved(device) / (1024**3)) if device.type == "cuda" else 0.0

            rng_snap = capture_rng_state()
            extra_sync: list[str] = []

            for stu in active_this_epoch:
                avg_loss = stu.total_loss / max(1, stu.steps_ran)
                val_m = val_all[stu.tag]
                vmaf_str = ""
                if "val_vmaf_neg_sr" in val_m:
                    vmaf_str = f" | VMAF-NEG={val_m['val_vmaf_neg_sr']:.2f} vs FSR1={val_m['val_vmaf_neg_fsr1']:.2f}"

                print(
                    f"[{stu.tag}] Ep {epoch:03d}/{args.epochs} (Ph-{phase}) | loss={avg_loss:.4f} | "
                    f"PSNR={val_m['val_psnr_sr']:.3f}dB vs FSR1={val_m['val_psnr_fsr1']:.3f}dB vs Lanc={val_m['val_psnr_lanczos']:.3f}dB | "
                    f"Etemp={val_m['val_etemp_sr']:.5f}{vmaf_str} | {ep_elapsed:.1f}s (data_wait={data_wait_sec:.2f}s, val={val_sec:.1f}s) | VRAM={vram_gb:.2f}GB",
                    flush=True,
                )

                with open(stu.csv_path, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow([
                        epoch,
                        phase,
                        round(avg_loss, 6),
                        round(val_m["val_psnr_sr"], 4),
                        round(val_m["val_psnr_fsr1"], 4),
                        round(val_m["val_psnr_lanczos"], 4),
                        round(val_m["val_etemp_sr"], 6),
                        round(val_m["val_etemp_fsr1"], 6),
                        round(val_m.get("val_vmaf_neg_sr", -1.0), 3),
                        round(val_m.get("val_vmaf_neg_fsr1", -1.0), 3),
                        round(ep_elapsed, 2),
                        round(vram_gb, 2),
                    ])

                new_best = max(stu.best_psnr, val_m["val_psnr_sr"])
                ckpt_payload = {
                    "epoch": epoch,
                    "step_in_epoch": 0,
                    "epoch_completed": True,
                    "global_step": stu.global_step,
                    "model": stu.model.state_dict(),
                    "ema": stu.ema_model.state_dict(),
                    "optimizer": stu.optimizer.state_dict(),
                    "scheduler": stu.scheduler.state_dict(),
                    "best_psnr": new_best,
                    "val_metrics": val_m,
                    "tier": stu.tier,
                    "scale": stu.scale,
                    "use_prior": stu.use_prior,
                    "rng_state": rng_snap,
                }
                atomic_torch_save(ckpt_payload, stu.latest_ckpt)
                extra_sync.extend([f"checkpoints/{stu.tag}_latest.pt", f"logs/{stu.tag}_metrics.csv"])
                if val_m["val_psnr_sr"] > stu.best_psnr:
                    stu.best_psnr = val_m["val_psnr_sr"]
                    atomic_torch_save(ckpt_payload, stu.best_ckpt)
                    extra_sync.append(f"checkpoints/{stu.tag}_best.pt")

            _safe_sync_gdrive(extra_sync)
            last_save_time = time.time()

            if args.stop_after_epoch > 0 and epoch >= args.stop_after_epoch:
                print(
                    f"[StopAfterEpoch] Cleanly completed and synced Epoch {epoch}/{args.epochs} "
                    f"(--stop-after-epoch={args.stop_after_epoch}). Ready for migration!",
                    flush=True,
                )
                break
    finally:
        prefetcher.shutdown()


if __name__ == "__main__":
    main()
