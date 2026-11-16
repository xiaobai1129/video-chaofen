"""Stage 4 (V2 Idea2 Full Engine): Shared-Teacher + GPU/RAM-Resident Multi-Client Distillation.

Implements the unified V2 training architecture over Idea #003-#021:
- Runs RAM-resident training MP4 bitstreams (~22 GiB) + GPU-VRAM compact RAFT pool (~37.7 GiB)
  + GPU-resident T=5 validation set for zero disk iowait (~49 GiB free VRAM headroom on 96GB GPU).
- Jointly distills all 5 V2 students (default: L:prior, L:noprior, S:noprior, S:prior, P:prior) from
  a single shared TA-Net forward per step, using (B*T) batched inference and Client-P high-frequency
  micro-batch stepping (micro_bs=96) to prevent large-batch under-optimization.
- Data curriculum (Idea #009, #014): Modulo-8 macroblock crop grid, 2-candidate texture energy
  tournament (70% prob), Phase B/C 1.35x hard-stream importance sampling, and 10% BT.709 8-bit jitter.
- Losses & Phases (Idea #007, #008, #015, #018, #019):
    * Phase A: Charbonnier + 0.05*FFT + 0.35*WaveletHFDistill
    * Phase B: + 0.10*AsymmetricAntiHaloEdge + 0.06*FP32_MSSSIM + 0.25*MultiHopTemporal (dt=1,2,accel)
               + 1e-5*equivalent_kernel_l2_reg
    * Phase C: Large-patch refinement (192 -> 256, halved batch / doubled optimizer steps) + STE-FP16 QAT
    * Completion: Dual-EMA (0.999 + 0.9997) convex Model Soup selection on full validation set.
"""

from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import copy
import csv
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
from research_core.client_archs.models import V2_PRIOR_DIM, build_client_model, count_params_and_macs
from research_core.compact_storage import (
    RAFT_COMPACT_FORMAT,
    SHM_POOL_DIR,
    decode_y_window_uint8,
    extract_raft_window,
    raft_num_pairs,
)
from research_core.dataset import CodecSRClipDataset, encode_stream_prior_5d
from research_core.losses_distill.losses import (
    AsymmetricAntiHaloEdgeLoss,
    CharbonnierLoss,
    FFTFreqLoss,
    MultiHopTemporalLoss,
    MultiScaleStructureLoss,
    WaveletHFDistillLoss,
)
from research_core.upper_bound.models import TANet
from scripts.eval_protocol.metrics import run_vmaf_y4m, warp_tensor
from src.gdrive_sync import (
    atomic_torch_save,
    capture_rng_state,
    restore_rng_state,
    sync_epoch_to_gdrive,
)


PROJECT_ROOT = Path("/root/workspace/video-chaofen")


def _safe_sync_gdrive(extra_rel_paths: list[str], enabled: bool = True) -> None:
    if not enabled:
        return
    try:
        sync_epoch_to_gdrive(PROJECT_ROOT, extra_rel_paths=extra_rel_paths)
    except Exception as exc:
        print(f"[WARN] GDrive sync skipped due to transient error: {exc}", flush=True)


def _read_host_mem_available_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, step: int, decay: float = 0.999) -> None:
    eff_decay = min(decay, (1.0 + step) / (10.0 + step))
    ema_params = [p.data for p in ema_model.parameters()]
    src_params = [p.data for p in model.parameters()]
    if ema_params:
        torch._foreach_mul_(ema_params, eff_decay)
        torch._foreach_add_(ema_params, src_params, alpha=1.0 - eff_decay)


def ste_fp16(x: torch.Tensor) -> torch.Tensor:
    """Straight-through estimator simulating FP16 truncation for Folded-FP16 QAT (Idea #019)."""
    return x + (x.to(torch.float16).to(x.dtype) - x).detach()


def apply_bt709_quant_jitter(lr: torch.Tensor, prob: float = 0.10) -> torch.Tensor:
    """Apply stochastic 10% BT.709 8-bit limited-range roundtrip jitter during training (Idea #009)."""
    if prob <= 0.0:
        return lr
    mask = (torch.rand((lr.shape[0], 1, 1, 1, 1), device=lr.device) < prob)
    if not mask.any():
        return lr
    q = (torch.round(lr * 219.0) / 219.0).clamp_(0.0, 1.0)
    return torch.where(mask, q, lr)


@torch.no_grad()
def _batch_psnr_gpu(pred: torch.Tensor, gt: torch.Tensor) -> list[float]:
    pr_q = (pred[:, 0].double() * 255.0).round().clamp_(0.0, 255.0)
    gt_q = (gt[:, 0].double() * 255.0).round().clamp_(0.0, 255.0)
    mse = (pr_q - gt_q).square().mean(dim=(-2, -1))
    out: list[float] = []
    for m in mse.tolist():
        out.append(100.0 if m <= 1e-12 else float(10.0 * np.log10((255.0 * 255.0) / m)))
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
    warped_pred = warp_tensor(pred_prev, flow_curr_to_prev)
    warped_gt = warp_tensor(gt_prev, flow_curr_to_prev)
    diff = (pred_curr - warped_pred) - (gt_curr - warped_gt)
    denom = valid_mask.sum(dim=(1, 2, 3)).clamp(min=1.0)
    err = (valid_mask * diff.abs()).sum(dim=(1, 2, 3)) / denom
    return [float(v) for v in err.tolist()]


def parse_student_specs(spec_str: str, batch_size: int, p_micro_batch: int) -> list[tuple[str, bool, int]]:
    specs: list[tuple[str, bool, int]] = []
    for token in [t.strip() for t in spec_str.split(",") if t.strip()]:
        tier_raw, prior_raw = token.split(":", 1)
        tier = tier_raw.strip().upper()
        use_prior = prior_raw.strip().lower() == "prior"
        mb = min(batch_size, max(1, p_micro_batch)) if tier == "P" else batch_size
        specs.append((tier, use_prior, mb))
    if not specs:
        raise ValueError(f"Empty --students spec: {spec_str}")
    return specs


@dataclass
class StudentSlot:
    tier: str
    use_prior: bool
    scale: float
    tag: str
    micro_batch: int
    model: torch.nn.Module
    ema_model: torch.nn.Module
    ema_slow: torch.nn.Module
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
    """Manages RAM-resident MP4 bitstreams, GPU-VRAM compact RAFT pool, and T-frame GPU validation set."""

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
        self.clip_len = int(clip_len)
        self.num_pairs = self.clip_len - 1
        self.lr_patch = int(lr_patch)
        self.hr_patch = int(round(self.lr_patch * self.scale))
        self.samples_per_epoch = int(samples_per_epoch)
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

        self.train_ds_meta = CodecSRClipDataset(
            streams_jsonl=stream_sources,
            manifest_json=manifest_json,
            raft_dir=raft_dir,
            split="train",
            res_label=res_label,
            clip_len=self.clip_len,
            lr_patch=self.lr_patch,
            samples_per_epoch=samples_per_epoch,
            cache_dir=cache_dir,
            prefer_local_cache=not include_gdrive_cache,
            prior_dim=V2_PRIOR_DIM,
        )
        self.val_ds_meta = CodecSRClipDataset(
            streams_jsonl=stream_sources,
            manifest_json=manifest_json,
            raft_dir=raft_dir,
            split="val",
            res_label=res_label,
            clip_len=self.clip_len,
            cache_dir=cache_dir,
            prefer_local_cache=True,
            prior_dim=V2_PRIOR_DIM,
        )

        self.streams = self.train_ds_meta.streams
        self.hard_weights = [
            1.35 if (int(s.get("crf", 26)) >= 30 or s.get("mode") == "live") else 1.0
            for s in self.streams
        ]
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

    def set_patch_size(self, lr_patch: int) -> None:
        self.lr_patch = int(lr_patch)
        self.hr_patch = int(round(self.lr_patch * self.scale))

    def _preload_hot_pt_and_mp4_ram(self, preload_workers: int = 16) -> None:
        t0 = time.perf_counter()
        active_cids = {s["source_content_id"] for s in self.streams}
        active_enc_keys = {s["encoded_path"] for s in self.streams}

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
                f"+ {shm_hits} /dev/shm .pt tensors in {dt:.1f}s (0% disk I/O!)",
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

        self.raft_on_gpu = (self.device.type == "cuda") and (free_vram_gb >= total_raft_gb + 28.0)

        if self.raft_on_gpu:
            def _load_cpu(item: tuple[str, Path]) -> tuple[str, dict[str, Any]]:
                cid, p = item
                return cid, torch.load(p, map_location="cpu", weights_only=True)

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
                f"[GPUPool] Loaded ALL {len(self.raft_pool)} compact RAFT files ({total_raft_gb:.2f} GiB) "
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
            f"[ValPool] Preloaded all {len(lrs)} val streams (T={self.clip_len}, {val_gb:.2f} GiB) "
            f"into {loc} in {dt:.1f}s!",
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
        """Zero-IPC crop into pinned buffers using Mod-8 alignment, 2-candidate texture tournament, and 5D prior."""
        s = self.streams[stream_idx % len(self.streams)]
        cid = s["source_content_id"]
        enc_key = s["encoded_path"]
        _, lr_path = self.lr_sources[enc_key]
        _, gt_path = self.gt_sources[cid]
        n_frames = self.stream_max_frames[enc_key]

        rng = random.SystemRandom()
        t0 = rng.randint(0, max(0, n_frames - self.clip_len))

        lr_win = self.read_window_u8(lr_path, t0=t0)
        gt_win = self.read_window_u8(gt_path, t0=t0)

        lr_h, lr_w = int(lr_win.shape[-2]), int(lr_win.shape[-1])
        # Step=8 aligns with Modulo-8 DCT coding macroblocks (Idea #014) and yields even HR coords
        step = 8
        max_y = max(0, lr_h - self.lr_patch)
        max_x = max(0, lr_w - self.lr_patch)
        y0 = rng.randrange(0, max_y + 1, step)
        x0 = rng.randrange(0, max_x + 1, step)

        # 2-Candidate Texture/Edge Energy Tournament with 70% probability (Idea #009)
        if rng.random() < 0.70 and max_y >= step and max_x >= step:
            y0_b = rng.randrange(0, max_y + 1, step)
            x0_b = rng.randrange(0, max_x + 1, step)
            ca = lr_win[0, y0 : y0 + self.lr_patch, x0 : x0 + self.lr_patch].to(torch.int16)
            cb = lr_win[0, y0_b : y0_b + self.lr_patch, x0_b : x0_b + self.lr_patch].to(torch.int16)
            ea = int((ca[:, 1:] - ca[:, :-1]).abs().sum().item() + (ca[1:, :] - ca[:-1, :]).abs().sum().item())
            eb = int((cb[:, 1:] - cb[:, :-1]).abs().sum().item() + (cb[1:, :] - cb[:-1, :]).abs().sum().item())
            if eb > ea:
                y0, x0 = y0_b, x0_b

        hy0 = int(round(y0 * self.scale))
        hx0 = int(round(x0 * self.scale))

        lr_out[slot_idx, :, 0].copy_(lr_win[:, y0 : y0 + self.lr_patch, x0 : x0 + self.lr_patch])
        gt_out[slot_idx, :, 0].copy_(gt_win[:, hy0 : hy0 + self.hr_patch, hx0 : hx0 + self.hr_patch])

        p5 = encode_stream_prior_5d(s, drop=(rng.random() < self.prior_dropout))
        for j, val in enumerate(p5):
            prior_out[slot_idx, j] = val

        return (cid, t0, hy0, hx0)

    @torch.no_grad()
    def extract_raft_batch_gpu(self, raft_meta: list[tuple[str, int, int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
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

            max_lr_diff = max(max_lr_diff, int((ref_lr.int() - fast_lr.int()).abs().max().item()))
            max_gt_diff = max(max_gt_diff, int((ref_gt.int() - fast_gt.int()).abs().max().item()))

            cpu_raft = torch.load(self.raft_paths[cid], map_location="cpu", weights_only=True)
            ref_fl, ref_mk = extract_raft_window(
                cpu_raft,
                t0=t0,
                num_pairs=self.num_pairs,
                out_size=(self.hr_patch, self.hr_patch),
                crop_540=(hy0 // 2, hx0 // 2, self.hr_patch // 2, self.hr_patch // 2),
            )
            gpu_fl, gpu_mk = self.extract_raft_batch_gpu([(cid, t0, hy0, hx0)])
            max_flow_diff = max(max_flow_diff, float((ref_fl - gpu_fl[0].cpu()).abs().max().item()))
            max_mask_diff = max(max_mask_diff, float((ref_mk - gpu_mk[0].cpu()).abs().max().item()))

            checked += 1
            if checked >= 2:
                break

        if max_lr_diff != 0 or max_gt_diff != 0 or max_flow_diff > 1e-5 or max_mask_diff > 1e-5:
            raise RuntimeError(
                f"[SelfCheck FAILED] lr_diff={max_lr_diff}, gt_diff={max_gt_diff}, "
                f"flow_diff={max_flow_diff}, mask_diff={max_mask_diff}"
            )
        print(
            f"[SelfCheck] PASSED ({checked} streams, T={self.clip_len}): lr_u8_max_diff={max_lr_diff}, "
            f"gt_u8_max_diff={max_gt_diff}, gpu_raft_flow_diff={max_flow_diff:.6f}, gpu_raft_mask_diff={max_mask_diff:.6f}",
            flush=True,
        )


class AsyncBatchPrefetcher:
    """Multi-threaded background prefetcher with dynamic batch_size, Phase C patch size, and importance sampling."""

    def __init__(self, engine: GPUResidentDataEngine, decode_threads: int = 28, queue_size: int = 3):
        self.engine = engine
        self.executor = ThreadPoolExecutor(max_workers=decode_threads)
        self.queue_size = queue_size

    def iter_epoch(
        self,
        total_samples: int,
        batch_size: int,
        skip_steps: int = 0,
        use_importance: bool = False,
    ):
        num_steps = max(1, total_samples // batch_size)
        n_streams = len(self.engine.streams)
        if use_importance:
            perm = random.choices(range(n_streams), weights=self.engine.hard_weights, k=num_steps * batch_size)
        else:
            perm = list(range(num_steps * batch_size))
        random.shuffle(perm)

        lr_patch = self.engine.lr_patch
        hr_patch = self.engine.hr_patch
        clip_len = self.engine.clip_len
        q: queue.Queue[Any] = queue.Queue(maxsize=self.queue_size)
        stop_evt = threading.Event()

        def _producer() -> None:
            try:
                for step in range(skip_steps + 1, num_steps + 1):
                    if stop_evt.is_set():
                        break
                    s_off = (step - 1) * batch_size
                    batch_indices = perm[s_off : s_off + batch_size]

                    lr_u8 = torch.empty(
                        (batch_size, clip_len, 1, lr_patch, lr_patch),
                        dtype=torch.uint8,
                        pin_memory=(self.engine.device.type == "cuda"),
                    )
                    gt_u8 = torch.empty(
                        (batch_size, clip_len, 1, hr_patch, hr_patch),
                        dtype=torch.uint8,
                        pin_memory=(self.engine.device.type == "cuda"),
                    )
                    prior = torch.empty(
                        (batch_size, V2_PRIOR_DIM),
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
    t0 = time.perf_counter()
    n_val = int(engine.val_tensors["lr"].shape[0])
    psnr_fsr, psnr_lanc, etemp_fsr = [], [], []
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
            if (start + bi) % 4 == 0:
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
        f"[Baselines] Cached val baselines (T={engine.clip_len}) in {time.perf_counter() - t0:.1f}s: "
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

        lr_flat = lr.flatten(0, 1)
        pr_flat = prior.unsqueeze(1).expand(-1, t, -1).reshape(b * t, -1)

        for stu in students:
            pr_in = pr_flat if stu.use_prior else None
            sr_flat = stu.ema_model(lr_flat, pr_in)
            sr_seq = sr_flat.view(b, t, 1, gt.shape[-2], gt.shape[-1])
            for i in range(t):
                psnr_map[stu.tag].extend(_batch_psnr_gpu(sr_seq[:, i], gt[:, i]))
            for i in range(1, t):
                etemp_map[stu.tag].extend(
                    _batch_etemp_gpu(sr_seq[:, i], sr_seq[:, i - 1], gt[:, i], gt[:, i - 1], flow[:, i - 1], mask[:, i - 1])
                )
            if compute_vmaf and gt_u8_cache:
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


@torch.no_grad()
def apply_dual_ema_model_soup(
    students: list[StudentSlot],
    engine: GPUResidentDataEngine,
    baseline_metrics: dict[str, float],
) -> dict[str, float]:
    """Select optimal convex combination alpha*ema_fast + (1-alpha)*ema_slow on val set (Idea #018)."""
    alphas = (1.0, 0.7, 0.5, 0.3, 0.0)
    fast_states = {s.tag: {k: v.clone() for k, v in s.ema_model.state_dict().items()} for s in students}
    slow_states = {s.tag: {k: v.clone() for k, v in s.ema_slow.state_dict().items()} for s in students}

    best_alpha: dict[str, float] = {s.tag: 1.0 for s in students}
    best_psnr: dict[str, float] = {s.tag: -1.0 for s in students}

    for alpha in alphas:
        for s in students:
            sf = fast_states[s.tag]
            ss = slow_states[s.tag]
            blended = {
                k: (alpha * sf[k] + (1.0 - alpha) * ss[k] if sf[k].is_floating_point() else sf[k])
                for k in sf
            }
            s.ema_model.load_state_dict(blended)
        res = evaluate_students_gpu(students, engine, baseline_metrics, compute_vmaf=False)
        for s in students:
            p = res[s.tag]["val_psnr_sr"]
            if p > best_psnr[s.tag]:
                best_psnr[s.tag] = p
                best_alpha[s.tag] = alpha

    for s in students:
        alpha = best_alpha[s.tag]
        sf = fast_states[s.tag]
        ss = slow_states[s.tag]
        blended = {
            k: (alpha * sf[k] + (1.0 - alpha) * ss[k] if sf[k].is_floating_point() else sf[k])
            for k in sf
        }
        s.ema_model.load_state_dict(blended)
        print(f"[ModelSoup] {s.tag}: selected alpha={alpha:.1f} -> val PSNR={best_psnr[s.tag]:.4f}dB", flush=True)
    return best_alpha


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 V2 GPU-Resident Multi-Client Trainer (Idea #003-#021)")
    parser.add_argument("--res", default="540p", choices=["540p", "720p"])
    parser.add_argument("--students", default="L:prior,L:noprior,S:noprior,S:prior,P:prior")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--stop-after-epoch", type=int, default=0)
    parser.add_argument("--clip-len", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--p-micro-batch", type=int, default=96)
    parser.add_argument("--lr-patch", type=int, default=192)
    parser.add_argument("--phase-c-patch", type=int, default=256)
    parser.add_argument("--phase-b-start", type=int, default=0, help="0 = auto (~30% of epochs)")
    parser.add_argument("--phase-c-start", type=int, default=0, help="0 = auto (~88% of epochs)")
    parser.add_argument("--qat-epochs", type=int, default=-1, help="-1 = auto (~5% final epochs)")
    parser.add_argument("--samples-per-epoch", type=int, default=17856)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--ta-ckpt", type=Path, default=PROJECT_ROOT / "checkpoints" / "ta_540p_best.pt")
    parser.add_argument("--vmaf-every", type=int, default=10)
    parser.add_argument("--save-every-steps", type=int, default=25)
    parser.add_argument("--save-every-sec", type=int, default=120)
    parser.add_argument("--decode-threads", type=int, default=28)
    parser.add_argument("--ckpt-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    parser.add_argument("--log-dir", type=Path, default=PROJECT_ROOT / "logs")
    parser.add_argument("--no-gdrive-sync", action="store_true")
    parser.add_argument("--include-gdrive-cache", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    scale = 2.0 if args.res == "540p" else 1.5
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = args.ckpt_dir
    logs_dir = args.log_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    sync_enabled = not args.no_gdrive_sync

    phase_b_start = args.phase_b_start if args.phase_b_start > 0 else max(1, int(round(args.epochs * 0.30)))
    phase_c_start = args.phase_c_start if args.phase_c_start > 0 else max(phase_b_start + 1, int(round(args.epochs * 0.88)))
    qat_epochs = args.qat_epochs if args.qat_epochs >= 0 else max(1, int(round(args.epochs * 0.05)))
    qat_start = max(1, args.epochs - qat_epochs + 1) if qat_epochs > 0 else (args.epochs + 99)

    specs = parse_student_specs(args.students, args.batch_size, args.p_micro_batch)
    students: list[StudentSlot] = []
    rng_to_restore: dict[str, Any] | None = None

    for tier, use_prior, mb in specs:
        tag = f"client_{tier}_{args.res}_{'prior' if use_prior else 'noprior'}"
        model = build_client_model(tier=tier, scale=scale, use_prior=use_prior, arch_version="v2").to(device)
        ema_model = copy.deepcopy(model).eval()
        ema_slow = copy.deepcopy(model).eval()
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
            ema_slow=ema_slow,
            optimizer=optimizer,
            scheduler=scheduler,
            latest_ckpt=ckpt_dir / f"{tag}_latest.pt",
            best_ckpt=ckpt_dir / f"{tag}_best.pt",
            csv_path=logs_dir / f"{tag}_metrics.csv",
        )

        resumed = False
        if args.resume and slot.latest_ckpt.exists():
            state = torch.load(slot.latest_ckpt, map_location=device, weights_only=False)
            if state.get("arch_version") != "v2":
                print(
                    f"[Resume-Skip] {slot.latest_ckpt.name} is {state.get('arch_version', 'v1')}, starting V2 fresh.",
                    flush=True,
                )
            else:
                slot.model.load_state_dict(state["model"])
                slot.ema_model.load_state_dict(state["ema"])
                if "ema_slow" in state:
                    slot.ema_slow.load_state_dict(state["ema_slow"])
                else:
                    slot.ema_slow.load_state_dict(state["ema"])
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
                    f"[Resume] {slot.tag} (v2): start_epoch={slot.start_epoch} skip_steps={slot.resume_step_in_epoch} "
                    f"global_step={slot.global_step} best_psnr={slot.best_psnr:.4f}dB (micro_bs={slot.micro_batch})",
                    flush=True,
                )
        if not resumed:
            print(
                f"[Init] {slot.tag} (v2): params={stats['params_k']}K | TrainMACs={stats['gmacs']} GMACs "
                f"(micro_bs={slot.micro_batch})",
                flush=True,
            )

        if not resumed and slot.csv_path.exists():
            arch_dir = logs_dir / "previous_run"
            arch_dir.mkdir(parents=True, exist_ok=True)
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
        print(f"[Done] All {len(students)} V2 student models have already completed {args.epochs} epochs!", flush=True)
        return

    if rng_to_restore is not None:
        restore_rng_state(rng_to_restore)

    teacher: TANet | None = None
    if args.ta_ckpt and args.ta_ckpt.exists():
        teacher = TANet(scale=scale, channels=64, num_blocks=10, use_prior=True).to(device).eval()
        t_state = torch.load(args.ta_ckpt, map_location=device, weights_only=False)
        teacher.load_state_dict(t_state["model"])
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"[SharedTeacher] Loaded single TA-Net teacher from {args.ta_ckpt}", flush=True)

    engine = GPUResidentDataEngine(
        res_label=args.res,
        clip_len=args.clip_len,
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
    l_whf = WaveletHFDistillLoss(alpha=15.0, ll_weight=0.15, hf_weight=1.0).to(device)
    l_edge = AsymmetricAntiHaloEdgeLoss(overshoot_weight=2.0, margin=0.008)
    l_ssim = MultiScaleStructureLoss()
    l_mhtemp = MultiHopTemporalLoss(hop2_weight=0.5, accel_weight=0.25)

    prefetcher = AsyncBatchPrefetcher(engine, decode_threads=args.decode_threads)
    last_save_time = time.time()

    try:
        for epoch in range(min_start_epoch, args.epochs + 1):
            t_ep_start = time.time()
            if epoch >= phase_c_start:
                phase = "C"
                eff_patch = args.phase_c_patch
                eff_bs = max(2, args.batch_size // 2)
            elif epoch >= phase_b_start:
                phase = "B"
                eff_patch = args.lr_patch
                eff_bs = args.batch_size
            else:
                phase = "A"
                eff_patch = args.lr_patch
                eff_bs = args.batch_size

            use_qat = epoch >= qat_start
            engine.set_patch_size(eff_patch)
            num_steps = max(1, args.samples_per_epoch // eff_bs)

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

            for step, lr_u8, gt_u8, prior_cpu, raft_meta in prefetcher.iter_epoch(
                args.samples_per_epoch,
                batch_size=eff_bs,
                skip_steps=skip_steps,
                use_importance=(phase in ("B", "C")),
            ):
                data_wait_sec += time.perf_counter() - t_wait_start
                t_gpu_start = time.perf_counter()

                lr = lr_u8.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
                gt = gt_u8.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
                prior_full = prior_cpu.to(device, non_blocking=True)
                lr = apply_bt709_quant_jitter(lr, prob=0.10)

                if phase in ("B", "C"):
                    flow, mask = engine.extract_raft_batch_gpu(raft_meta)
                else:
                    flow, mask = None, None

                b_cur, t_cur = lr.shape[0], lr.shape[1]

                # Single Shared Teacher Forward using flattened (B*T) batches
                t_seq: torch.Tensor | None = None
                if teacher is not None:
                    lr_t_flat = lr.flatten(0, 1)
                    pr_t_flat = prior_full.unsqueeze(1).expand(-1, t_cur, -1).reshape(b_cur * t_cur, -1)
                    t_chunks = []
                    t_frame_mb = 160
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        for f_off in range(0, b_cur * t_cur, t_frame_mb):
                            t_chunks.append(teacher(lr_t_flat[f_off : f_off + t_frame_mb], pr_t_flat[f_off : f_off + t_frame_mb]))
                        t_seq = torch.cat(t_chunks, dim=0).view(b_cur, t_cur, 1, gt.shape[-2], gt.shape[-1])

                for stu in active_this_epoch:
                    stu_skip = stu.resume_step_in_epoch if epoch == stu.start_epoch else 0
                    if step <= stu_skip:
                        continue

                    mb = max(1, stu.micro_batch // 2) if phase == "C" else stu.micro_batch
                    mb = min(b_cur, mb)
                    for s_off in range(0, b_cur, mb):
                        e_off = min(b_cur, s_off + mb)
                        lr_sub = lr[s_off:e_off]
                        gt_sub = gt[s_off:e_off]
                        b_sub = e_off - s_off
                        pr_sub = prior_full[s_off:e_off] if stu.use_prior else None

                        stu.optimizer.zero_grad(set_to_none=True)
                        lr_flat = lr_sub.flatten(0, 1)
                        pr_flat = pr_sub.unsqueeze(1).expand(-1, t_cur, -1).reshape(b_sub * t_cur, -1) if pr_sub is not None else None

                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            pred_flat = stu.model(lr_flat, pr_flat)
                            if use_qat:
                                pred_flat = ste_fp16(pred_flat)
                            pred_seq = pred_flat.view(b_sub, t_cur, 1, gt_sub.shape[-2], gt_sub.shape[-1])

                            loss = l_char(pred_seq, gt_sub) + 0.05 * l_fft(pred_flat, gt_sub.flatten(0, 1))
                            if t_seq is not None:
                                loss = loss + 0.35 * l_whf(pred_seq, t_seq[s_off:e_off], gt_sub)

                            if phase in ("B", "C") and flow is not None and mask is not None:
                                gt_flat = gt_sub.flatten(0, 1)
                                loss = loss + 0.10 * l_edge(pred_flat, gt_flat)
                                loss = loss + 0.06 * l_ssim(pred_seq, gt_sub)
                                preds_list = [pred_seq[:, i] for i in range(t_cur)]
                                loss = loss + 0.25 * l_mhtemp(preds_list, gt_sub, flow[s_off:e_off], mask[s_off:e_off])
                                loss = loss + 1e-5 * stu.model.equivalent_kernel_l2_reg()

                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(stu.model.parameters(), 1.0)
                        stu.optimizer.step()
                        stu.global_step += 1
                        update_ema(stu.ema_model, stu.model, step=stu.global_step, decay=0.999)
                        update_ema(stu.ema_slow, stu.model, step=stu.global_step, decay=0.9997)
                        stu.total_loss += float(loss.item())
                        stu.steps_ran += 1

                gpu_compute_sec += time.perf_counter() - t_gpu_start

                if step % 20 == 0 or step == num_steps or (num_steps <= 10 and step == 1):
                    loss_summary = " | ".join(
                        f"{s.tier}{'+P' if s.use_prior else ''}={s.total_loss / max(1, s.steps_ran):.4f}"
                        for s in active_this_epoch
                    )
                    print(
                        f"[Ep {epoch:03d} Ph-{phase} p={eff_patch}{' QAT' if use_qat else ''} "
                        f"Step {step:02d}/{num_steps:02d}] {loss_summary} | gpu={gpu_compute_sec:.1f}s wait={data_wait_sec:.2f}s",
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
                            "ema_slow": stu.ema_slow.state_dict(),
                            "optimizer": stu.optimizer.state_dict(),
                            "scheduler": stu.scheduler.state_dict(),
                            "best_psnr": stu.best_psnr,
                            "tier": stu.tier,
                            "scale": stu.scale,
                            "use_prior": stu.use_prior,
                            "arch_version": "v2",
                            "prior_dim": V2_PRIOR_DIM,
                            "rng_state": rng_snap,
                        }
                        atomic_torch_save(mid_payload, stu.latest_ckpt)
                        mid_sync.append(f"checkpoints/{stu.tag}_latest.pt")
                    _safe_sync_gdrive(mid_sync, enabled=sync_enabled)
                    last_save_time = time.time()

                t_wait_start = time.perf_counter()

            for stu in active_this_epoch:
                stu.resume_step_in_epoch = 0
                stu.scheduler.step()

            if epoch == args.epochs:
                apply_dual_ema_model_soup(active_this_epoch, engine, baseline_metrics)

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
                    f"Etemp={val_m['val_etemp_sr']:.5f}{vmaf_str} | {ep_elapsed:.1f}s (wait={data_wait_sec:.2f}s, val={val_sec:.1f}s) | VRAM={vram_gb:.2f}GB",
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
                    "ema_slow": stu.ema_slow.state_dict(),
                    "optimizer": stu.optimizer.state_dict(),
                    "scheduler": stu.scheduler.state_dict(),
                    "best_psnr": new_best,
                    "val_metrics": val_m,
                    "tier": stu.tier,
                    "scale": stu.scale,
                    "use_prior": stu.use_prior,
                    "arch_version": "v2",
                    "prior_dim": V2_PRIOR_DIM,
                    "rng_state": rng_snap,
                }
                atomic_torch_save(ckpt_payload, stu.latest_ckpt)
                extra_sync.extend([f"checkpoints/{stu.tag}_latest.pt", f"logs/{stu.tag}_metrics.csv"])
                if val_m["val_psnr_sr"] > stu.best_psnr:
                    stu.best_psnr = val_m["val_psnr_sr"]
                    atomic_torch_save(ckpt_payload, stu.best_ckpt)
                    extra_sync.append(f"checkpoints/{stu.tag}_best.pt")

            _safe_sync_gdrive(extra_sync, enabled=sync_enabled)
            last_save_time = time.time()

            if args.stop_after_epoch > 0 and epoch >= args.stop_after_epoch:
                print(
                    f"[StopAfterEpoch] Cleanly completed Epoch {epoch}/{args.epochs} "
                    f"(--stop-after-epoch={args.stop_after_epoch}).",
                    flush=True,
                )
                break
    finally:
        prefetcher.shutdown()


if __name__ == "__main__":
    main()
