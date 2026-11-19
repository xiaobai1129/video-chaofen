"""Stage 4 (V2 & V3 Unified Engine): Shared-Teacher + GPU/RAM-Resident Multi-Client Distillation.

Supports both `arch_version="v2"` (legacy) and `arch_version="v3"` (Idea #301-#319):
- Accepts either UpperBoundMultiFrameNet (T-frame packet-aware teacher) or single-frame TA-Net
- Stratified inverse-frequency temperature-balanced sampling (no Phase-A modulo bias)
- Mod-16 crop alignment + D4 dihedral augmentation with exact GPU optical-flow group transforms
- Norm-decoupled FP32 kernel folding, full-stack K=4 HyperBasis, QP-adaptive trust clamp,
  1x1 feature projector KD, Differentiable VIF-NEG, Laplacian-gated edge loss, Bicubic hinge,
  Photometric-gated dt=1/2/4 temporal loss, Adaptive Z-Score Spike Guard
- Phase-C Cosine LR micro-restart (Pure L2 + VIF-NEG), true full-layer STE-FP16 QAT with ema_qat,
  and baked-FP16 multi-metric Model Soup + best.pt selection.
"""

from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from collections import deque
import copy
import csv
import io
import math
import queue
import random
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
import torch.nn.functional as F

from client_sdk.baselines.fsr1 import FSR1Baseline, lanczos3_upscale
from research_core.client_archs.models import (
    V2_PRIOR_DIM,
    V3_PRIOR_DIM,
    apply_d4_flow,
    apply_d4_tensor,
    build_client_model,
    count_params_and_macs,
)
from research_core.compact_storage import (
    RAFT_COMPACT_FORMAT,
    SHM_POOL_DIR,
    decode_y_window_uint8,
    extract_raft_window,
    raft_num_pairs,
)
from research_core.dataset import (
    CodecSRClipDataset,
    compute_stratified_stream_weights,
    default_stream_manifests,
    encode_stream_prior,
)
from research_core.losses_distill.losses import (
    AsymmetricAntiHaloEdgeLoss,
    BicubicNonRegressionMarginLoss,
    CharbonnierLoss,
    DifferentiableVIFNegLoss,
    FFTFreqLoss,
    FeatureProjectorDistillLoss,
    LaplacianGatedAntiHaloEdgeLoss,
    MultiHopTemporalLoss,
    MultiScaleStructureLoss,
    PhaseAwareFFTLoss,
    WaveletHFDistillLoss,
    compute_spatial_focal_weight,
)
from research_core.train_upper_bound import extract_display_rel_packet_bits
from research_core.upper_bound.models import TANet, UpperBoundMultiFrameNet
from scripts.eval_protocol.metrics import run_vmaf_y4m, warp_tensor
from src.gdrive_sync import (
    atomic_torch_save,
    capture_rng_state,
    restore_rng_state,
    sync_epoch_to_gdrive,
)


PROJECT_ROOT = Path("/root/workspace/video-chaofen")


def _rel_to_project(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return path.name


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
    """Exact TV(220-level) <-> RGB888(256-level) roundtrip quantization jitter (Idea #318.2)."""
    if prob <= 0.0:
        return lr
    mask = (torch.rand((lr.shape[0], 1, 1, 1, 1), device=lr.device) < prob)
    if not mask.any():
        return lr
    rgb_q = torch.round(lr * 255.0)
    tv_idx = torch.round(rgb_q * (219.0 / 255.0))
    q = (tv_idx / 219.0).clamp_(0.0, 1.0)
    return torch.where(mask, q, lr)


class AdaptiveSpikeGuard:
    """Sliding-window Z-score loss & grad-norm spike circuit breaker (Idea #301.2)."""

    def __init__(self, window: int = 50, z_thresh: float = 4.5, max_grad_norm: float = 20.0):
        self.hist: deque[float] = deque(maxlen=window)
        self.z_thresh = float(z_thresh)
        self.max_grad_norm = float(max_grad_norm)
        self.skipped = 0

    def reset(self) -> None:
        self.hist.clear()

    def check_and_record(self, loss_val: float, grad_norm: float) -> bool:
        """Returns True if step is healthy and should be applied; False if spike should be skipped."""
        if not (math.isfinite(loss_val) and math.isfinite(grad_norm)):
            self.skipped += 1
            return False
        if grad_norm > self.max_grad_norm:
            self.skipped += 1
            return False
        if len(self.hist) >= 20:
            arr = np.asarray(self.hist, dtype=np.float64)
            mu = float(arr.mean())
            sd = max(float(arr.std()), 1e-4)
            if loss_val > mu + self.z_thresh * sd:
                self.skipped += 1
                return False
        self.hist.append(float(loss_val))
        return True


def compute_utility_score(val_m: dict[str, float]) -> float:
    """Multi-metric Pareto utility U = PSNR + 0.12*VMAF_NEG - 60*E_temp (Idea #312.2 / #319)."""
    psnr = float(val_m.get("val_psnr_sr", 0.0))
    etemp = float(val_m.get("val_etemp_sr", 0.0))
    vmaf_neg = float(val_m.get("val_vmaf_neg_sr", -1.0))
    if vmaf_neg < 0.0:
        vmaf_neg = 55.0 + 2.5 * (psnr - float(val_m.get("val_psnr_lanczos", psnr)))
    return psnr + 0.12 * vmaf_neg - 60.0 * etemp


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
        # Idea #354: tiered large micro-batches -> L:192 (1 fwd), S:192 (1 fwd), P:p_micro_batch (default 96)
        if tier == "P":
            mb = min(batch_size, max(1, p_micro_batch))
        else:
            mb = batch_size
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
    ema_qat: torch.nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler
    latest_ckpt: Path
    best_ckpt: Path
    csv_path: Path
    proj_loss: FeatureProjectorDistillLoss | None = None
    spike_guard: AdaptiveSpikeGuard = field(default_factory=AdaptiveSpikeGuard)
    qat_pool: list[tuple[float, dict[str, torch.Tensor]]] = field(default_factory=list)
    start_epoch: int = 1
    resume_step_in_epoch: int = 0
    global_step: int = 0
    qat_step: int = 0
    qat_forked: bool = False
    phase_c_restarted: bool = False
    best_psnr: float = -1.0
    best_utility: float = -1e9
    best_qat_utility: float = -1e9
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
        prior_dim: int = V3_PRIOR_DIM,
        use_d4: bool = True,
        extra_manifests: list[Path] | tuple[Path, ...] = (),
        pilot_max_streams: int = 0,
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
        self.prior_dim = int(prior_dim)
        self.use_d4 = bool(use_d4)
        self.prior_dropout = 0.15
        self._bit_shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)

        stream_sources = default_stream_manifests(PROJECT_ROOT, extra_manifests=extra_manifests)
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
            prior_dim=self.prior_dim,
            pilot_max_streams=pilot_max_streams,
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
            prior_dim=self.prior_dim,
        )

        self.streams = self.train_ds_meta.streams
        self.stratified_weights = compute_stratified_stream_weights(self.streams, temp=0.55)
        self.pkt_ratios_cache: dict[str, list[float]] = {}
        self.gt_sources = self.train_ds_meta.gt_sources
        self.lr_sources = self.train_ds_meta.lr_sources
        self.raft_paths = self.train_ds_meta.raft_paths
        self.stream_max_frames = self.train_ds_meta.stream_max_frames
        self.max_frames = self.train_ds_meta.max_frames
        # Idea #353.1: static GPU-resident per-frame packet-size-ratio table (N_streams x max_frames, fp16)
        self.pkt_ratios_gpu, self.pkt_row_of = self._build_pkt_ratio_table(preload_workers=preload_workers)

        self.mp4_ram: dict[str, bytes] = {}
        self.pt_mmap_cache: dict[str, torch.Tensor] = {}
        self.u8_ram_cache: dict[str, torch.Tensor] = {}
        self._preload_hot_pt_and_mp4_ram(preload_workers=preload_workers)

        self.raft_on_gpu = False
        self.raft_pool: dict[str, dict[str, Any]] = {}
        self._preload_raft_pool(preload_workers=preload_workers)

        self.val_on_gpu = False
        self.val_tensors: dict[str, torch.Tensor] = {}
        self._preload_val_set()

        self._populate_hot_u8_cache(preload_workers=preload_workers)

    def _build_pkt_ratio_table(self, preload_workers: int = 16) -> tuple[torch.Tensor, dict[str, int]]:
        """Scan every training stream's display-ordered packet sizes ONCE at startup (Idea #353.1)."""
        enc_keys = sorted({s["encoded_path"] for s in self.streams})
        rows = torch.zeros((len(enc_keys), self.max_frames), dtype=torch.float16)
        t0 = time.perf_counter()

        def _one(item: tuple[int, str]) -> tuple[int, torch.Tensor]:
            i, key = item
            ratios = extract_display_rel_packet_bits(key, max_frames=self.max_frames)
            if len(ratios) < self.max_frames:
                if not ratios:
                    ratios = [0.0] * self.max_frames
                ratios = list(ratios) + [ratios[-1]] * (self.max_frames - len(ratios))
            return i, torch.tensor(ratios[: self.max_frames], dtype=torch.float16)

        with ThreadPoolExecutor(max_workers=max(1, preload_workers)) as ex:
            for i, ten in ex.map(_one, enumerate(enc_keys)):
                rows[i] = ten
        row_of = {k: i for i, k in enumerate(enc_keys)}
        print(
            f"[PacketBits] GPU-resident pkt-ratio table {tuple(rows.shape)} "
            f"({rows.numel() * rows.element_size() / (1024**2):.2f} MB fp16) from {len(enc_keys)} "
            f"streams in {time.perf_counter() - t0:.1f}s (0 av.open() in train loop)",
            flush=True,
        )
        return rows.to(self.device, non_blocking=True), row_of

    def get_frame_rel_bits_batch(self, raft_meta: list[tuple[str, int, int, int, int, str]]) -> torch.Tensor:
        idx = torch.tensor([self.pkt_row_of[m[5]] for m in raft_meta], dtype=torch.long, device=self.device)
        t0s = torch.tensor([int(m[1]) for m in raft_meta], dtype=torch.long, device=self.device)
        offs = torch.arange(self.clip_len, dtype=torch.long, device=self.device)
        cols = (t0s.unsqueeze(1) + offs.unsqueeze(0)).clamp_(max=self.max_frames - 1)
        return self.pkt_ratios_gpu[idx.unsqueeze(1), cols].float()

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

        self.raft_on_gpu = (self.device.type == "cuda") and (free_vram_gb >= total_raft_gb + 62.0)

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
            avail_gb = _read_host_mem_available_gb()
            load_to_ram = avail_gb >= (total_raft_gb + 80.0)
            if load_to_ram:
                def _load_ram(item: tuple[str, Path]) -> tuple[str, dict[str, Any]]:
                    cid, p = item
                    d = torch.load(p, map_location="cpu", weights_only=True)
                    d_wrap = dict(d)
                    d_wrap["num_pairs"] = raft_num_pairs(d)
                    d_wrap["mask_w"] = int(d.get("mask_shape", (0, 1, 540, 960))[-1])
                    return cid, d_wrap

                with ThreadPoolExecutor(max_workers=preload_workers) as ex:
                    for cid, d_wrap in ex.map(_load_ram, raft_items):
                        self.raft_pool[cid] = d_wrap
            else:
                for cid, p in raft_items:
                    d = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
                    d_wrap = dict(d)
                    d_wrap["num_pairs"] = raft_num_pairs(d)
                    d_wrap["mask_w"] = int(d.get("mask_shape", (0, 1, 540, 960))[-1])
                    self.raft_pool[cid] = d_wrap
            dt = time.perf_counter() - t0
            mode_str = "Host RAM" if load_to_ram else "CPU mmap"
            print(
                f"[GPUPool] Loaded {len(self.raft_pool)} RAFT dicts ({total_raft_gb:.2f} GiB) in {mode_str} "
                f"(small-crop GPU interpolation enabled) in {dt:.1f}s.",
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

        if self.device.type == "cuda" and (not self.raft_on_gpu) and (val_gb <= 4.0) and free_vram_gb >= val_gb + 36.0:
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

    def _populate_hot_u8_cache(self, preload_workers: int = 16) -> None:
        """Idea #355: decode highest-priority GT & screen/endpoint LR streams into Host uint8 tensors."""
        avail_gb = _read_host_mem_available_gb()
        budget_gb = min(40.0, max(0.0, avail_gb - 55.0))
        if budget_gb < 0.5:
            print(f"[HotU8Pool] Skipped (Host MemAvailable={avail_gb:.1f}GB <= 55.5GB safety floor).", flush=True)
            return

        t0 = time.perf_counter()
        gt_scores: dict[str, float] = {}
        gt_frames: dict[str, int] = {}
        lr_scores: dict[str, float] = {}
        lr_meta: dict[str, tuple[int, int, int]] = {}

        for s, w in zip(self.streams, self.stratified_weights):
            cid = s["source_content_id"]
            enc_key = s["encoded_path"]
            is_scr = bool(s.get("is_screen_content", False))
            crf = int(s.get("crf", 26))
            nf = int(self.stream_max_frames.get(enc_key, self.max_frames))

            gt_scores[cid] = gt_scores.get(cid, 0.0) + w * (1.5 if is_scr else 1.0)
            gt_frames[cid] = max(gt_frames.get(cid, 0), nf)

            lr_mult = 2.0 if (is_scr or crf <= 20 or crf >= 36) else 1.0
            lr_scores[enc_key] = lr_scores.get(enc_key, 0.0) + w * lr_mult
            lr_meta[enc_key] = (nf, int(s.get("width", 960)), int(s.get("height", 540)))

        candidates: list[tuple[float, Path, int]] = []
        seen_paths: set[str] = set()
        for cid, sc in gt_scores.items():
            kind, p = self.gt_sources[cid]
            k = str(p)
            if kind == "pt" or k in self.pt_mmap_cache or k in seen_paths:
                continue
            seen_paths.add(k)
            est_bytes = max(1, gt_frames.get(cid, self.max_frames)) * 1080 * 1920
            candidates.append((sc / max(est_bytes / (1024.0**3), 0.05), p, est_bytes))

        for enc_key, sc in lr_scores.items():
            kind, p = self.lr_sources[enc_key]
            k = str(p)
            if kind == "pt" or k in self.pt_mmap_cache or k in seen_paths:
                continue
            seen_paths.add(k)
            nf, w_px, h_px = lr_meta[enc_key]
            est_bytes = max(1, nf) * w_px * h_px
            candidates.append((sc / max(est_bytes / (1024.0**3), 0.02), p, est_bytes))

        candidates.sort(key=lambda x: -x[0])
        budget_bytes = int(budget_gb * (1024.0**3))
        to_decode: list[Path] = []
        used_est = 0
        for _prio, p, est_b in candidates:
            if used_est + est_b > budget_bytes:
                continue
            to_decode.append(p)
            used_est += est_b

        if not to_decode:
            return

        def _dec_one(p: Path) -> tuple[str, torch.Tensor | None]:
            k = str(p)
            raw = self.mp4_ram.get(k)
            try:
                src = io.BytesIO(raw) if raw is not None else str(p)
                frames: list[torch.Tensor] = []
                with av.open(src) as container:
                    stream = container.streams.video[0]
                    stream.thread_type = "AUTO"
                    stream.thread_count = 1
                    for idx, frame in enumerate(container.decode(stream)):
                        if idx >= self.max_frames:
                            break
                        frames.append(torch.from_numpy(frame.to_ndarray(format="gray").copy()))
                if not frames:
                    return k, None
                return k, torch.stack(frames, dim=0).contiguous()
            except Exception:
                return k, None

        actual_bytes = 0
        with ThreadPoolExecutor(max_workers=max(1, preload_workers)) as ex:
            for k, ten in ex.map(_dec_one, to_decode):
                if ten is not None:
                    self.u8_ram_cache[k] = ten
                    actual_bytes += int(ten.numel() * ten.element_size())

        dt = time.perf_counter() - t0
        print(
            f"[HotU8Pool] Decoded {len(self.u8_ram_cache)} hot GT/LR streams "
            f"({actual_bytes / (1024.0**3):.2f} GiB uint8) into Host RAM in {dt:.1f}s "
            f"(budget={budget_gb:.1f}GB, reserve>=55GB free).",
            flush=True,
        )

    def read_window_u8(self, path: Path, t0: int) -> torch.Tensor:
        k = str(path)
        if k in self.u8_ram_cache:
            vid = self.u8_ram_cache[k]
            eff_t0 = min(t0, max(0, int(vid.shape[0]) - self.clip_len))
            win = vid[eff_t0 : eff_t0 + self.clip_len]
            if win.shape[0] < self.clip_len:
                pad = win[-1:].repeat(self.clip_len - win.shape[0], 1, 1)
                win = torch.cat([win, pad], dim=0)
            return win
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
    ) -> tuple[str, int, int, int, int, str]:
        """Zero-IPC crop into pinned buffers using Mod-16/8 alignment, D4 transform, 2-candidate tournament, and prior."""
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
        max_y = max(0, lr_h - self.lr_patch)
        max_x = max(0, lr_w - self.lr_patch)
        step = 16 if (self.prior_dim >= 7 and max_y >= 16 and max_x >= 16) else 8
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
        d4_op = rng.randint(0, 7) if self.use_d4 else 0

        lr_sub = lr_win[:, y0 : y0 + self.lr_patch, x0 : x0 + self.lr_patch]
        gt_sub = gt_win[:, hy0 : hy0 + self.hr_patch, hx0 : hx0 + self.hr_patch]
        if d4_op != 0:
            lr_sub = apply_d4_tensor(lr_sub, d4_op)
            gt_sub = apply_d4_tensor(gt_sub, d4_op)

        lr_out[slot_idx, :, 0].copy_(lr_sub)
        gt_out[slot_idx, :, 0].copy_(gt_sub)

        p_vec = encode_stream_prior(s, self.prior_dim, drop=(rng.random() < self.prior_dropout))
        for j, val in enumerate(p_vec):
            prior_out[slot_idx, j] = val

        return (cid, t0, hy0, hx0, d4_op, enc_key)

    def prepare_raft_batch_cpu(self, raft_meta: list[tuple[Any, ...]]) -> dict[str, Any] | None:
        """Crop & pack compact RAFT slices on CPU for 13x smaller PCIe transfer (#353/#355)."""
        if self.raft_on_gpu:
            return None
        out_h, out_w = self.hr_patch, self.hr_patch
        fh, fw = out_h // 2, out_w // 2
        ch270 = (fh + 3) // 2 + 1
        cw270 = (fw + 3) // 2 + 1
        bw_bytes_cap = (fw + 14) // 8

        compact_indices: list[int] = []
        compact_fq: list[torch.Tensor] = []
        compact_fs: list[torch.Tensor] = []
        compact_mp: list[torch.Tensor] = []
        compact_coords: list[tuple[int, int, int]] = []
        legacy_items: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        d4_ops: list[int] = []

        for b_idx, meta in enumerate(raft_meta):
            cid, t0, hy0, hx0 = meta[0], int(meta[1]), int(meta[2]), int(meta[3])
            d4_op = int(meta[4]) if len(meta) >= 5 else 0
            d4_ops.append(d4_op)
            r = self.raft_pool.get(cid)
            if r is None or t0 + self.num_pairs > r["num_pairs"]:
                continue
            fy0, fx0 = hy0 // 2, hx0 // 2
            if r.get("format") == RAFT_COMPACT_FORMAT:
                fq_full = r["flow_q"]
                h270, w270 = int(fq_full.shape[-2]), int(fq_full.shape[-1])
                ys, xs = fy0 // 2 - 1, fx0 // 2 - 1
                if ys >= 0 and ys + ch270 <= h270 and xs >= 0 and xs + cw270 <= w270:
                    fq_crop = fq_full[t0 : t0 + self.num_pairs, :, ys : ys + ch270, xs : xs + cw270]
                else:
                    y0_c, y1_c = max(0, ys), min(h270, ys + ch270)
                    x0_c, x1_c = max(0, xs), min(w270, xs + cw270)
                    fq_sub = fq_full[t0 : t0 + self.num_pairs, :, y0_c:y1_c, x0_c:x1_c]
                    fq_crop = F.pad(
                        fq_sub,
                        (max(0, -xs), max(0, xs + cw270 - w270), max(0, -ys), max(0, ys + ch270 - h270)),
                        mode="replicate",
                    )
                fs_s = r["flow_scale"][t0 : t0 + self.num_pairs]
                mp_full = r["mask_packed"]
                mp_w_bytes = int(mp_full.shape[-1])
                bw_bytes = min(mp_w_bytes, bw_bytes_cap)
                bx0_s = min(fx0 // 8, max(0, mp_w_bytes - bw_bytes))
                mp_s = mp_full[t0 : t0 + self.num_pairs, :, fy0 : fy0 + fh, bx0_s : bx0_s + bw_bytes]
                if mp_s.shape[-1] < bw_bytes_cap:
                    mp_s = F.pad(mp_s, (0, bw_bytes_cap - mp_s.shape[-1]))
                compact_indices.append(b_idx)
                compact_fq.append(fq_crop)
                compact_fs.append(fs_s)
                compact_mp.append(mp_s)
                compact_coords.append((fy0, fx0, fx0 - bx0_s * 8))
            else:
                fl_s = r["flow"][t0 : t0 + self.num_pairs, :, fy0 : fy0 + fh, fx0 : fx0 + fw].float()
                mk_s = r["valid_mask"][t0 : t0 + self.num_pairs, :, fy0 : fy0 + fh, fx0 : fx0 + fw].float()
                legacy_items.append((b_idx, fl_s, mk_s))

        fq_cpu = torch.stack(compact_fq, dim=0) if compact_fq else None
        fs_cpu = torch.stack(compact_fs, dim=0) if compact_fs else None
        mp_cpu = torch.stack(compact_mp, dim=0) if compact_mp else None
        if self.device.type == "cuda" and fq_cpu is not None and fs_cpu is not None and mp_cpu is not None:
            fq_cpu = fq_cpu.pin_memory()
            fs_cpu = fs_cpu.pin_memory()
            mp_cpu = mp_cpu.pin_memory()

        return {
            "bsz": len(raft_meta),
            "out_hw": (out_h, out_w),
            "fh_fw": (fh, fw),
            "ch_cw_270": (ch270, cw270),
            "compact_indices": compact_indices,
            "fq_cpu": fq_cpu,
            "fs_cpu": fs_cpu,
            "mp_cpu": mp_cpu,
            "compact_coords": compact_coords,
            "legacy_items": legacy_items,
            "d4_ops": d4_ops,
        }

    @torch.no_grad()
    def extract_raft_batch_gpu(
        self,
        raft_meta: list[tuple[Any, ...]],
        prepacked_raft: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = len(raft_meta)
        out_h, out_w = self.hr_patch, self.hr_patch
        fh, fw = out_h // 2, out_w // 2
        ch270 = (fh + 3) // 2 + 1
        cw270 = (fw + 3) // 2 + 1

        flow_hr = torch.zeros((bsz, self.num_pairs, 2, out_h, out_w), dtype=torch.float32, device=self.device)
        mask_hr = torch.ones((bsz, self.num_pairs, 1, out_h, out_w), dtype=torch.float32, device=self.device)

        if prepacked_raft is None and not self.raft_on_gpu:
            prepacked_raft = self.prepare_raft_batch_cpu(raft_meta)

        if prepacked_raft is not None:
            compact_indices = prepacked_raft["compact_indices"]
            compact_coords = prepacked_raft["compact_coords"]
            d4_ops = prepacked_raft["d4_ops"]
            for b_idx, fl_s, mk_s in prepacked_raft["legacy_items"]:
                fl_g = fl_s.to(self.device, non_blocking=True)
                mk_g = mk_s.to(self.device, non_blocking=True)
                flow_hr[b_idx] = F.interpolate(fl_g, size=(out_h, out_w), mode="bilinear", align_corners=False) * 2.0
                mask_hr[b_idx] = F.interpolate(mk_g, size=(out_h, out_w), mode="nearest")
            if compact_indices:
                fq_cat = prepacked_raft["fq_cpu"].to(self.device, non_blocking=True).float()
                fs_cat = prepacked_raft["fs_cpu"].to(self.device, non_blocking=True).float()
                mp_cat = prepacked_raft["mp_cpu"].to(self.device, non_blocking=True)
                f270_crops = fq_cat * fs_cat
        else:
            compact_indices = []
            compact_fq: list[torch.Tensor] = []
            compact_fs: list[torch.Tensor] = []
            compact_mp: list[torch.Tensor] = []
            compact_coords = []
            d4_ops = []

            bw_bytes_cap = (fw + 14) // 8
            for b_idx, meta in enumerate(raft_meta):
                cid, t0, hy0, hx0 = meta[0], int(meta[1]), int(meta[2]), int(meta[3])
                d4_op = int(meta[4]) if len(meta) >= 5 else 0
                d4_ops.append(d4_op)
                r = self.raft_pool.get(cid)
                if r is None or t0 + self.num_pairs > r["num_pairs"]:
                    continue
                fy0, fx0 = hy0 // 2, hx0 // 2
                if r.get("format") == RAFT_COMPACT_FORMAT:
                    fq_full = r["flow_q"]
                    h270, w270 = int(fq_full.shape[-2]), int(fq_full.shape[-1])
                    ys, xs = fy0 // 2 - 1, fx0 // 2 - 1
                    if ys >= 0 and ys + ch270 <= h270 and xs >= 0 and xs + cw270 <= w270:
                        fq_crop = fq_full[t0 : t0 + self.num_pairs, :, ys : ys + ch270, xs : xs + cw270]
                    else:
                        y0_c, y1_c = max(0, ys), min(h270, ys + ch270)
                        x0_c, x1_c = max(0, xs), min(w270, xs + cw270)
                        fq_sub = fq_full[t0 : t0 + self.num_pairs, :, y0_c:y1_c, x0_c:x1_c]
                        fq_crop = F.pad(
                            fq_sub,
                            (max(0, -xs), max(0, xs + cw270 - w270), max(0, -ys), max(0, ys + ch270 - h270)),
                            mode="replicate",
                        )
                    fs_s = r["flow_scale"][t0 : t0 + self.num_pairs]
                    mp_full = r["mask_packed"]
                    mp_w_bytes = int(mp_full.shape[-1])
                    bw_bytes = min(mp_w_bytes, bw_bytes_cap)
                    bx0_s = min(fx0 // 8, max(0, mp_w_bytes - bw_bytes))
                    mp_s = mp_full[t0 : t0 + self.num_pairs, :, fy0 : fy0 + fh, bx0_s : bx0_s + bw_bytes]
                    if mp_s.shape[-1] < bw_bytes_cap:
                        mp_s = F.pad(mp_s, (0, bw_bytes_cap - mp_s.shape[-1]))
                    compact_indices.append(b_idx)
                    compact_fq.append(fq_crop)
                    compact_fs.append(fs_s)
                    compact_mp.append(mp_s)
                    compact_coords.append((fy0, fx0, fx0 - bx0_s * 8))
                else:
                    fl_s = r["flow"][t0 : t0 + self.num_pairs, :, fy0 : fy0 + fh, fx0 : fx0 + fw].to(self.device).float()
                    mk_s = r["valid_mask"][t0 : t0 + self.num_pairs, :, fy0 : fy0 + fh, fx0 : fx0 + fw].to(self.device).float()
                    flow_hr[b_idx] = F.interpolate(fl_s, size=(out_h, out_w), mode="bilinear", align_corners=False) * 2.0
                    mask_hr[b_idx] = F.interpolate(mk_s, size=(out_h, out_w), mode="nearest")

            if compact_indices:
                f270_crops = torch.stack(compact_fq, dim=0).float() * torch.stack(compact_fs, dim=0).float()
                mp_cat = torch.stack(compact_mp, dim=0)

        if compact_indices:
            n_v = len(compact_indices)
            f540_crops = F.interpolate(
                f270_crops.flatten(0, 1), scale_factor=2.0, mode="bilinear", align_corners=False
            ).view(n_v, self.num_pairs, 2, ch270 * 2, cw270 * 2)
            f_crops = torch.stack(
                [
                    f540_crops[i, :, :, 2 + (fy0 & 1) : 2 + (fy0 & 1) + fh, 2 + (fx0 & 1) : 2 + (fx0 & 1) + fw]
                    for i, (fy0, fx0, _) in enumerate(compact_coords)
                ],
                dim=0,
            )
            f_up = (
                F.interpolate(f_crops.flatten(0, 1), size=(out_h, out_w), mode="bilinear", align_corners=False)
                .mul_(2.0)
                .view(n_v, self.num_pairs, 2, out_h, out_w)
            )

            m_unpacked = ((mp_cat.unsqueeze(-1) >> self._bit_shifts) & 1).flatten(-2, -1)
            m_crops = torch.stack(
                [m_unpacked[i, :, :, :, bit_off : bit_off + fw] for i, (_, _, bit_off) in enumerate(compact_coords)],
                dim=0,
            ).float()
            m_up = F.interpolate(m_crops.flatten(0, 1), size=(out_h, out_w), mode="nearest").view(
                n_v, self.num_pairs, 1, out_h, out_w
            )

            idx_t = torch.tensor(compact_indices, dtype=torch.long, device=self.device)
            flow_hr.index_copy_(0, idx_t, f_up)
            mask_hr.index_copy_(0, idx_t, m_up)

        d4_t = torch.tensor(d4_ops, dtype=torch.long, device=self.device)
        for op_id in range(1, 8):
            sel = torch.nonzero(d4_t == op_id, as_tuple=False).squeeze(-1)
            if sel.numel() > 0:
                flow_hr[sel] = apply_d4_flow(flow_hr[sel], op_id)
                mask_hr[sel] = apply_d4_tensor(mask_hr[sel], op_id)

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
            for y0_c, x0_c in ((y0, x0), (0, 0)):
                hy0_c, hx0_c = int(round(y0_c * self.scale)), int(round(x0_c * self.scale))
                ref_fl, ref_mk = extract_raft_window(
                    cpu_raft,
                    t0=t0,
                    num_pairs=self.num_pairs,
                    out_size=(self.hr_patch, self.hr_patch),
                    crop_540=(hy0_c // 2, hx0_c // 2, self.hr_patch // 2, self.hr_patch // 2),
                )
                gpu_fl, gpu_mk = self.extract_raft_batch_gpu([(cid, t0, hy0_c, hx0_c)])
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
    """Multi-threaded background prefetcher with stratified temperature sampling & D4 augmentation."""

    def __init__(self, engine: GPUResidentDataEngine, decode_threads: int = 28, queue_size: int = 3):
        self.engine = engine
        self.executor = ThreadPoolExecutor(max_workers=decode_threads)
        self.queue_size = queue_size

    def iter_epoch(
        self,
        total_samples: int,
        batch_size: int,
        skip_steps: int = 0,
        use_importance: bool = True,
        prepare_raft: bool = False,
    ):
        num_steps = max(1, total_samples // batch_size)
        n_streams = len(self.engine.streams)
        if use_importance:
            perm = random.choices(range(n_streams), weights=self.engine.stratified_weights, k=num_steps * batch_size)
        else:
            perm = [random.randrange(n_streams) for _ in range(num_steps * batch_size)]
        random.shuffle(perm)

        lr_patch = self.engine.lr_patch
        hr_patch = self.engine.hr_patch
        clip_len = self.engine.clip_len
        p_dim = self.engine.prior_dim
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
                        (batch_size, p_dim),
                        dtype=torch.float32,
                        pin_memory=(self.engine.device.type == "cuda"),
                    )

                    def _task(pair: tuple[int, int]) -> tuple[str, int, int, int, int, str]:
                        slot_i, stream_i = pair
                        return self.engine.decode_crop_into(slot_i, stream_i, lr_u8, gt_u8, prior)

                    raft_meta = list(self.executor.map(_task, enumerate(batch_indices)))
                    prepacked_raft = (
                        self.engine.prepare_raft_batch_cpu(raft_meta)
                        if (prepare_raft and not self.engine.raft_on_gpu)
                        else None
                    )
                    q.put((step, lr_u8, gt_u8, prior, raft_meta, prepacked_raft))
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
            # Match evaluate_students_gpu stratified 32/64 libvmaf subset (Idea #362.2)
            if (start + bi) % 2 == 0:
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


def _unwrap_mod(m: torch.nn.Module) -> torch.nn.Module:
    return getattr(m, "_orig_mod", m)


@torch.no_grad()
def evaluate_students_gpu(
    students: list[StudentSlot],
    engine: GPUResidentDataEngine,
    baseline_metrics: dict[str, float],
    compute_vmaf: bool = False,
    val_batch_size: int = 8,
    use_ema_qat: bool = False,
    use_baked_fp16: bool = False,
) -> dict[str, dict[str, float]]:
    for s in students:
        eval_m = s.ema_qat if (use_ema_qat and s.qat_forked) else s.ema_model
        eval_m.eval()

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
                # Idea #362.2: stratified 32/64 real libvmaf streams instead of 16
                if (start + bi) % 2 == 0:
                    gt_u8_cache[bi] = (gt[bi, :, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype("uint8")

        lr_flat = lr.flatten(0, 1)
        pr_flat = prior.unsqueeze(1).expand(-1, t, -1).reshape(b * t, -1)

        for stu in students:
            eval_m = stu.ema_qat if (use_ema_qat and stu.qat_forked) else stu.ema_model
            pr_in = pr_flat if stu.use_prior else None
            if use_baked_fp16 and hasattr(eval_m, "forward_baked_fp16"):
                sr_flat = eval_m.forward_baked_fp16(lr_flat, pr_in)
            else:
                sr_flat = eval_m(lr_flat, pr_in)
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
        m["val_utility"] = compute_utility_score(m)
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


@torch.no_grad()
def apply_v3_qat_model_soup(
    students: list[StudentSlot],
    engine: GPUResidentDataEngine,
    baseline_metrics: dict[str, float],
) -> dict[str, str]:
    """V3 Multi-Metric Model Soup with 2-round coordinate ascent over
    (ema_qat, ema_fast, ema_slow, top-3 QAT pool average) in baked-FP16 (Idea #362.2)."""
    targets = {s.tag: (s.ema_qat if s.qat_forked else s.ema_model) for s in students}
    qat_states = {s.tag: {k: v.clone() for k, v in targets[s.tag].state_dict().items()} for s in students}
    fast_states = {s.tag: {k: v.clone() for k, v in s.ema_model.state_dict().items()} for s in students}
    slow_states = {s.tag: {k: v.clone() for k, v in s.ema_slow.state_dict().items()} for s in students}
    pool_avgs: dict[str, dict[str, torch.Tensor] | None] = {}

    for s in students:
        if s.qat_pool:
            dev = next(s.ema_qat.parameters()).device
            top_states = [st for _, st in sorted(s.qat_pool, key=lambda x: -x[0])][:3]
            avg_sd: dict[str, torch.Tensor] = {}
            for k, v0 in top_states[0].items():
                if v0.is_floating_point():
                    acc = torch.zeros_like(v0, device=dev, dtype=torch.float32)
                    for st in top_states:
                        acc += st[k].to(device=dev, dtype=torch.float32)
                    avg_sd[k] = (acc / len(top_states)).to(dtype=v0.dtype)
                else:
                    avg_sd[k] = v0.to(device=dev)
            pool_avgs[s.tag] = avg_sd
        else:
            pool_avgs[s.tag] = None

    basis = ("qat", "fast", "slow", "pool")

    def _sd_for(tag: str, weights: tuple[float, float, float, float]) -> dict[str, torch.Tensor]:
        sq, sf, ss = qat_states[tag], fast_states[tag], slow_states[tag]
        sp = pool_avgs[tag]
        w = list(weights)
        if sp is None and w[3] > 0.0:
            w[0] += w[3]
            w[3] = 0.0
        blended = {}
        for k in sq:
            if sq[k].is_floating_point():
                blended[k] = w[0] * sq[k] + w[1] * sf[k] + w[2] * ss[k] + (w[3] * sp[k] if sp is not None else 0.0)
            else:
                blended[k] = sq[k]
        return blended

    def _set_weights(weights: tuple[float, float, float, float]) -> None:
        for s in students:
            targets[s.tag].load_state_dict(_sd_for(s.tag, weights))

    def _score(compute_vmaf: bool) -> dict[str, float]:
        res = evaluate_students_gpu(
            students,
            engine,
            baseline_metrics,
            compute_vmaf=compute_vmaf,
            use_ema_qat=True,
            use_baked_fp16=True,
        )
        return {s.tag: res[s.tag]["val_utility"] for s in students}

    legacy = {
        "qat_100": (1.0, 0.0, 0.0, 0.0),
        "qat70_fast30": (0.7, 0.3, 0.0, 0.0),
        "qat50_fast50": (0.5, 0.5, 0.0, 0.0),
        "qat50_fast30_slow20": (0.5, 0.3, 0.2, 0.0),
        "qat50_pool50": (0.5, 0.0, 0.0, 0.5),
        "pool_100": (0.0, 0.0, 0.0, 1.0),
    }
    best_w: dict[str, tuple[float, float, float, float]] = {s.tag: (1.0, 0.0, 0.0, 0.0) for s in students}
    best_u: dict[str, float] = {s.tag: -1e9 for s in students}

    for w in legacy.values():
        _set_weights(w)
        for tag, u in _score(compute_vmaf=False).items():
            if u > best_u[tag]:
                best_u[tag] = u
                best_w[tag] = w

    # 2 rounds of coordinate ascent, fine-grained +-0.10 / +-0.25 moves on the simplex
    for _ in range(2):
        for coord in range(4):
            for delta in (0.25, 0.10, -0.10, -0.25):
                trial: dict[str, tuple[float, float, float, float]] = {}
                for s in students:
                    w = list(best_w[s.tag])
                    w[coord] = max(0.0, min(1.0, w[coord] + delta))
                    tot = sum(w)
                    if tot <= 1e-6:
                        w = [1.0, 0.0, 0.0, 0.0]
                    else:
                        w = [x / tot for x in w]
                    trial[s.tag] = (w[0], w[1], w[2], w[3])
                for s in students:
                    targets[s.tag].load_state_dict(_sd_for(s.tag, trial[s.tag]))
                scores = _score(compute_vmaf=False)
                for tag, u in scores.items():
                    if u > best_u[tag]:
                        best_u[tag] = u
                        best_w[tag] = trial[tag]

    # Final arbitration with real libvmaf on stratified 32/64 streams
    _set_weights((1.0, 0.0, 0.0, 0.0))
    ref = evaluate_students_gpu(
        students, engine, baseline_metrics, compute_vmaf=True, use_ema_qat=True, use_baked_fp16=True
    )
    best_name: dict[str, str] = {}
    for s in students:
        frozen_w = best_w[s.tag]
        targets[s.tag].load_state_dict(_sd_for(s.tag, frozen_w))
        final = evaluate_students_gpu(
            [s], engine, baseline_metrics, compute_vmaf=True, use_ema_qat=True, use_baked_fp16=True
        )[s.tag]
        if final["val_utility"] >= ref[s.tag]["val_utility"]:
            best_name[s.tag] = "coord_ascent"
        else:
            targets[s.tag].load_state_dict(qat_states[s.tag])
            best_name[s.tag] = "qat_100"
        print(
            f"[ModelSoup-V3] {s.tag}: selected={best_name[s.tag]} (w={frozen_w if best_name[s.tag]=='coord_ascent' else (1,0,0,0)}) "
            f"val_utility={final['val_utility']:.4f} vs qat={ref[s.tag]['val_utility']:.4f}",
            flush=True,
        )
    for s in students:
        if s.qat_forked:
            s.ema_qat.load_state_dict(targets[s.tag].state_dict())
        s.ema_model.load_state_dict(targets[s.tag].state_dict())
    return best_name


def _run_multiframe_teacher(
    teacher: torch.nn.Module,
    lr_seq: torch.Tensor,
    flows: torch.Tensor,
    masks: torch.Tensor,
    prior: torch.Tensor,
    rbits: torch.Tensor,
    trim_halo: int = 1,
    tta: bool = False,
    return_feat: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """B*T vectorized multi-frame teacher forward with optional 2x horizontal-flip TTA (Idea #363)."""

    def _one(
        lr_in: torch.Tensor, fl_in: torch.Tensor, mk_in: torch.Tensor, flip: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        res = teacher(
            lr_in,
            flows_to_prev=fl_in,
            valid_masks=mk_in,
            prior=prior,
            frame_rel_bits=rbits,
            return_feat=return_feat,
            trim_halo=trim_halo,
        )
        if return_feat:
            ts, tf = res
        else:
            ts, tf = res, None
        if flip:
            ts = torch.flip(ts, dims=[-1])
            if tf is not None:
                tf = torch.flip(tf, dims=[-1])
        return ts, tf

    ts, tf = _one(lr_seq, flows, masks, False)
    if tta:
        lr_f = torch.flip(lr_seq, dims=[-1])
        fl_f = torch.flip(flows, dims=[-1]).clone()
        fl_f[..., 0, :, :].neg_()  # horizontal flip negates the dx component
        mk_f = torch.flip(masks, dims=[-1])
        ts2, tf2 = _one(lr_f, fl_f, mk_f, True)
        ts = 0.5 * (ts + ts2)
        if tf is not None and tf2 is not None:
            tf = 0.5 * (tf + tf2)
    return ts, tf


def _compute_reg_loss(
    raw_stu: torch.nn.Module,
    arch_v: str,
    phase: str,
    use_prior: bool,
    prior_sub: torch.Tensor,
    precomputed_wbs: list[tuple[torch.Tensor, torch.Tensor] | None] | None,
) -> torch.Tensor | None:
    """Compute equivalent-kernel L2, basis orthogonality, and diversity regularizers."""
    reg_loss: torch.Tensor | None = None
    if arch_v == "v3" or phase in ("B", "C"):
        reg_loss = 1e-5 * raw_stu.equivalent_kernel_l2_reg(precomputed_wbs=precomputed_wbs)
    if arch_v == "v3" and use_prior:
        ortho = 1e-3 * raw_stu.basis_orthogonality_loss()
        reg_loss = ortho if reg_loss is None else (reg_loss + ortho)
        lp = raw_stu.prior_mod.predict_layer_params(prior_sub) if raw_stu.prior_mod is not None else None
        if lp is not None:
            reg_loss = reg_loss + 1e-3 * raw_stu.basis_diversity_loss(lp)
    return reg_loss


def _load_shared_teacher(teacher_ckpt: Path | None, scale: float, device: torch.device):
    if teacher_ckpt is None or not teacher_ckpt.exists():
        return None, False, 0
    t_state = torch.load(teacher_ckpt, map_location=device, weights_only=False)
    is_mf = (t_state.get("teacher_type") == "upper_bound_multiframe") or any(
        k.startswith("backward_prop.") for k in t_state.get("model", {})
    )
    if is_mf:
        ch = int(t_state.get("channels", 96))
        nb = int(t_state.get("num_blocks", 8))
        pdim = int(t_state.get("prior_dim", V3_PRIOR_DIM))
        arch_v = str(t_state.get("arch_version", "v3"))
        teacher = UpperBoundMultiFrameNet(scale=scale, channels=ch, num_blocks=nb, prior_dim=pdim, arch_version=arch_v).to(device).eval()
        teacher.load_state_dict(t_state["model"])
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"[SharedTeacher] Loaded Multi-Frame UpperBound teacher ({ch}ch, {nb}blk, {arch_v}) from {teacher_ckpt}", flush=True)
        return teacher, True, ch
    arch_v = str(t_state.get("arch_version", "v1"))
    pdim = int(t_state.get("prior_dim", 2 if arch_v == "v1" else V3_PRIOR_DIM))
    ch = int(t_state.get("channels", 64))
    teacher = TANet(scale=scale, channels=ch, num_blocks=10, use_prior=True, prior_dim=pdim, arch_version=arch_v).to(device).eval()
    teacher.load_state_dict(t_state["model"])
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(f"[SharedTeacher] Loaded single-frame TA-Net teacher ({arch_v}) from {teacher_ckpt}", flush=True)
    return teacher, False, ch


def _build_v3_optimizer(model: torch.nn.Module, proj_loss: FeatureProjectorDistillLoss | None, base_lr: float, device: torch.device):
    prior_params, fast_params, main_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "trust_clamp" in name:
            # Idea #359.1: unlock the clamp head with an aggressive, weight-decay-free LR group
            fast_params.append(p)
        elif "prior_mod" in name or "basis_" in name:
            prior_params.append(p)
        else:
            main_params.append(p)
    if proj_loss is not None:
        main_params.extend([p for p in proj_loss.parameters() if p.requires_grad])
    groups = [{"params": main_params, "lr": base_lr, "weight_decay": 1e-4}]
    if prior_params:
        groups.append({"params": prior_params, "lr": 2.0 * base_lr, "weight_decay": 0.0})
    if fast_params:
        groups.append({"params": fast_params, "lr": 5.0 * base_lr, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=base_lr, fused=(device.type == "cuda"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 V2/V3 GPU-Resident Multi-Client Trainer")
    parser.add_argument("--res", default="540p", choices=["540p", "720p"])
    parser.add_argument("--arch-version", default="v3", choices=["v2", "v3"])
    parser.add_argument("--students", default="L:prior,L:noprior,S:noprior,S:prior,P:prior")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--stop-after-epoch", type=int, default=0)
    parser.add_argument("--clip-len", type=int, default=0, help="0 = auto (7 for v3 T=7->center-5 halo, 5 otherwise)")
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--p-micro-batch", type=int, default=96)
    parser.add_argument("--grad-accum-chunk", type=int, default=0, help="0 = no mid-student split (tiered micro-batch only)")
    parser.add_argument("--lr-patch", type=int, default=192)
    parser.add_argument("--phase-c-patch", type=int, default=0, help="0 = auto (192 for v3, 256 for v2)")
    parser.add_argument("--phase-b-start", type=int, default=0, help="0 = auto (~30% of epochs)")
    parser.add_argument("--phase-c-start", type=int, default=0, help="0 = auto (~85% of epochs)")
    parser.add_argument("--qat-epochs", type=int, default=-1, help="-1 = auto (~8% final epochs)")
    parser.add_argument("--samples-per-epoch", type=int, default=17856)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--teacher-ckpt", type=Path, default=None, help="UpperBoundMultiFrameNet or TA-Net checkpoint")
    parser.add_argument("--ta-ckpt", type=Path, default=PROJECT_ROOT / "checkpoints" / "ta_540p_best.pt")
    parser.add_argument("--extra-manifest", type=Path, default=None)
    parser.add_argument("--pilot-max-streams", type=int, default=0)
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile acceleration")
    parser.add_argument("--vmaf-every", type=int, default=10)
    parser.add_argument("--save-every-steps", type=int, default=25)
    parser.add_argument("--save-every-sec", type=int, default=120)
    parser.add_argument("--decode-threads", type=int, default=28)
    parser.add_argument("--ckpt-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    parser.add_argument("--log-dir", type=Path, default=PROJECT_ROOT / "logs")
    parser.add_argument("--no-gdrive-sync", action="store_true")
    parser.add_argument("--include-gdrive-cache", action="store_true")
    parser.add_argument("--teacher-tta", action="store_true", help="2x hflip self-ensemble teacher in Phase B/C (Idea #363)")
    parser.add_argument("--teacher-tta-prob", type=float, default=0.50, help="Per-step probability for 2x TTA in Phase B/C (#363)")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    arch_v = args.arch_version.lower()
    prior_dim = V2_PRIOR_DIM if arch_v == "v2" else V3_PRIOR_DIM
    clip_len = args.clip_len if args.clip_len > 0 else (7 if arch_v == "v3" else 5)
    phase_c_patch = args.phase_c_patch if args.phase_c_patch > 0 else (args.lr_patch if arch_v == "v3" else 256)
    scale = 2.0 if args.res == "540p" else 1.5
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = args.ckpt_dir
    logs_dir = args.log_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    sync_enabled = not args.no_gdrive_sync

    phase_b_start = args.phase_b_start if args.phase_b_start > 0 else max(2 if args.epochs >= 3 else 1, int(round(args.epochs * 0.30)))
    # Idea #362.1: 120-epoch golden ratio -> A 1-36, B 37-98, C 99-120 (v3)
    phase_c_start = args.phase_c_start if args.phase_c_start > 0 else max(
        phase_b_start + 1, int(round(args.epochs * (0.815 if arch_v == "v3" else 0.88)))
    )
    qat_epochs = args.qat_epochs if args.qat_epochs >= 0 else max(
        1, int(round(args.epochs * (0.10 if arch_v == "v3" else 0.05)))
    )
    qat_start = max(1, args.epochs - qat_epochs + 1) if qat_epochs > 0 else (args.epochs + 99)

    teacher_path = args.teacher_ckpt if args.teacher_ckpt is not None else args.ta_ckpt
    teacher, teacher_is_mf, teacher_feat_ch = _load_shared_teacher(teacher_path, scale=scale, device=device)
    if args.compile and hasattr(torch, "_dynamo"):
        torch._dynamo.config.cache_size_limit = max(64, getattr(torch._dynamo.config, "cache_size_limit", 8))
        if hasattr(torch._dynamo.config, "recompile_limit"):
            torch._dynamo.config.recompile_limit = max(64, getattr(torch._dynamo.config, "recompile_limit", 8))

    if args.compile and teacher is not None and hasattr(torch, "compile"):
        teacher = torch.compile(teacher, mode="default")

    specs = parse_student_specs(args.students, args.batch_size, args.p_micro_batch)
    students: list[StudentSlot] = []
    rng_to_restore: dict[str, Any] | None = None

    for tier, use_prior, mb in specs:
        tag = f"client_{tier}_{args.res}_{'prior' if use_prior else 'noprior'}"
        raw_model = build_client_model(tier=tier, scale=scale, use_prior=use_prior, arch_version=arch_v).to(device)
        ema_model = copy.deepcopy(raw_model).eval()
        ema_slow = copy.deepcopy(raw_model).eval()
        ema_qat = copy.deepcopy(raw_model).eval()
        stats = count_params_and_macs(raw_model, 540 if args.res == "540p" else 720, 960 if args.res == "540p" else 1280)

        raw_proj_loss = (
            FeatureProjectorDistillLoss(raw_model.channels, teacher_feat_ch).to(device)
            if (arch_v == "v3" and teacher_feat_ch > 0)
            else None
        )
        if arch_v == "v3":
            optimizer = _build_v3_optimizer(raw_model, raw_proj_loss, args.lr, device)
        else:
            optimizer = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

        train_model = torch.compile(raw_model, mode="default") if (args.compile and hasattr(torch, "compile")) else raw_model
        train_proj_loss = (
            torch.compile(raw_proj_loss, mode="default")
            if (args.compile and raw_proj_loss is not None and hasattr(torch, "compile"))
            else raw_proj_loss
        )

        slot = StudentSlot(
            tier=tier,
            use_prior=use_prior,
            scale=scale,
            tag=tag,
            micro_batch=mb,
            model=train_model,
            ema_model=ema_model,
            ema_slow=ema_slow,
            ema_qat=ema_qat,
            optimizer=optimizer,
            scheduler=scheduler,
            latest_ckpt=ckpt_dir / f"{tag}_latest.pt",
            best_ckpt=ckpt_dir / f"{tag}_best.pt",
            csv_path=logs_dir / f"{tag}_metrics.csv",
            proj_loss=train_proj_loss,
        )

        resumed = False
        if args.resume and slot.latest_ckpt.exists():
            state = torch.load(slot.latest_ckpt, map_location=device, weights_only=False)
            if state.get("arch_version") != arch_v:
                print(
                    f"[Resume-Skip] {slot.latest_ckpt.name} is {state.get('arch_version', 'v1')}, starting {arch_v.upper()} fresh.",
                    flush=True,
                )
            else:
                _unwrap_mod(slot.model).load_state_dict(state["model"])
                slot.ema_model.load_state_dict(state["ema"])
                slot.ema_slow.load_state_dict(state.get("ema_slow", state["ema"]))
                slot.ema_qat.load_state_dict(state.get("ema_qat", state["ema"]))
                if slot.proj_loss is not None and "proj_loss" in state:
                    _unwrap_mod(slot.proj_loss).load_state_dict(state["proj_loss"])
                slot.optimizer.load_state_dict(state["optimizer"])
                slot.scheduler.load_state_dict(state["scheduler"])
                slot.phase_c_restarted = bool(state.get("phase_c_restarted", False))
                if (not slot.phase_c_restarted) and getattr(slot.scheduler, "T_max", args.epochs) != args.epochs:
                    old_tmax = getattr(slot.scheduler, "T_max", None)
                    old_lr0 = slot.optimizer.param_groups[0]["lr"]
                    slot.scheduler.T_max = args.epochs
                    if hasattr(slot.scheduler, "_get_closed_form_lr"):
                        new_lrs = slot.scheduler._get_closed_form_lr()
                        for pg, new_lr in zip(slot.optimizer.param_groups, new_lrs):
                            pg["lr"] = float(new_lr)
                        slot.scheduler._last_lr = [pg["lr"] for pg in slot.optimizer.param_groups]
                    print(
                        f"[Resume-LR-Resync] {slot.tag}: T_max {old_tmax} -> {args.epochs} "
                        f"(last_epoch={slot.scheduler.last_epoch}, lr0 {old_lr0:.6e} -> {slot.optimizer.param_groups[0]['lr']:.6e})",
                        flush=True,
                    )
                slot.best_psnr = float(state.get("best_psnr", -1.0))
                slot.best_utility = float(state.get("best_utility", -1e9))
                slot.best_qat_utility = float(state.get("best_qat_utility", -1e9))
                slot.qat_forked = bool(state.get("qat_forked", False))
                slot.global_step = int(state.get("global_step", 0))
                slot.qat_step = int(state.get("qat_step", 0))
                if state.get("qat_pool"):
                    slot.qat_pool = list(state["qat_pool"])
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
                    f"[Resume] {slot.tag} ({arch_v}): start_epoch={slot.start_epoch} skip_steps={slot.resume_step_in_epoch} "
                    f"global_step={slot.global_step} best_psnr={slot.best_psnr:.4f}dB (micro_bs={slot.micro_batch})",
                    flush=True,
                )
        if not resumed:
            print(
                f"[Init] {slot.tag} ({arch_v}): params={stats['params_k']}K | DeployMACs={stats['gmacs']} GMACs "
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
                    "val_etemp_sr", "val_etemp_fsr1", "val_vmaf_neg_sr", "val_vmaf_neg_fsr1", "val_utility", "epoch_sec", "max_vram_gb",
                ])

        students.append(slot)

    min_start_epoch = min(s.start_epoch for s in students)
    if min_start_epoch > args.epochs:
        print(f"[Done] All {len(students)} {arch_v.upper()} student models completed {args.epochs} epochs!", flush=True)
        return

    if rng_to_restore is not None:
        restore_rng_state(rng_to_restore)

    extra_m = [args.extra_manifest] if args.extra_manifest is not None else ()
    engine = GPUResidentDataEngine(
        res_label=args.res,
        clip_len=clip_len,
        lr_patch=args.lr_patch,
        samples_per_epoch=args.samples_per_epoch,
        device=device,
        prior_dim=prior_dim,
        use_d4=(arch_v == "v3"),
        extra_manifests=extra_m,
        pilot_max_streams=args.pilot_max_streams,
        include_gdrive_cache=args.include_gdrive_cache,
    )
    engine.run_self_check()

    fsr1 = FSR1Baseline(scale=scale).to(device)
    baseline_metrics = compute_baseline_val_metrics_once(engine, fsr1=fsr1, scale=scale)

    l_char = CharbonnierLoss()
    l_fft = PhaseAwareFFTLoss() if arch_v == "v3" else FFTFreqLoss()
    l_whf = WaveletHFDistillLoss(alpha=15.0, ll_weight=0.15, hf_weight=1.0).to(device)
    l_edge = LaplacianGatedAntiHaloEdgeLoss(overshoot_weight=2.0, margin=0.008) if arch_v == "v3" else AsymmetricAntiHaloEdgeLoss(overshoot_weight=2.0, margin=0.008)
    l_perc = DifferentiableVIFNegLoss().to(device) if arch_v == "v3" else MultiScaleStructureLoss()
    l_bic_hinge = BicubicNonRegressionMarginLoss(patch_size=16, margin_ratio=0.995)
    l_mhtemp = (
        MultiHopTemporalLoss(hop2_weight=0.5, accel_weight=0.25, hop4_weight=0.20, photometric_gate=True)
        if arch_v == "v3"
        else MultiHopTemporalLoss(hop2_weight=0.5, accel_weight=0.25)
    )
    if args.compile and hasattr(torch, "compile"):
        l_char_fn = torch.compile(l_char, mode="default")
        l_whf_fn = torch.compile(l_whf, mode="default")
        l_edge_fn = torch.compile(l_edge, mode="default")
        l_perc_fn = torch.compile(l_perc, mode="default")
        l_bic_fn = torch.compile(l_bic_hinge, mode="default")
        l_mht_fn = torch.compile(l_mhtemp, mode="default")
    else:
        l_char_fn, l_whf_fn, l_edge_fn, l_perc_fn, l_bic_fn, l_mht_fn = (
            l_char, l_whf, l_edge, l_perc, l_bic_hinge, l_mhtemp
        )
    l_fft_fn = l_fft  # keep complex rfft2 eager to avoid inductor complex-op overhead

    prefetcher = AsyncBatchPrefetcher(engine, decode_threads=args.decode_threads)
    last_save_time = time.time()
    prev_phase = ""

    try:
        for epoch in range(min_start_epoch, args.epochs + 1):
            t_ep_start = time.time()
            if epoch >= phase_c_start:
                phase = "C"
                eff_patch = phase_c_patch
                eff_bs = args.batch_size if (arch_v == "v3" and phase_c_patch <= args.lr_patch) else max(2, args.batch_size // 2)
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
                if phase != prev_phase:
                    s.spike_guard.reset()
                if arch_v == "v3" and phase == "C" and not s.phase_c_restarted:
                    # Phase C LR micro-restart (Idea #314 / #362.1): 7e-5 -> 2e-6
                    restart_lrs = [7e-5, 1.4e-4, 3.5e-4]
                    for g_i, pg in enumerate(s.optimizer.param_groups):
                        pg["lr"] = restart_lrs[min(g_i, len(restart_lrs) - 1)]
                    rem = max(1, args.epochs - phase_c_start + 1)
                    s.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(s.optimizer, T_max=rem, eta_min=2e-6)
                    s.phase_c_restarted = True
                    print(f"[PhaseC-Restart] {s.tag}: reset LR=7e-5 -> 2e-6 over {rem} epochs (Pure L2 + FastVIF + wavelet anchor)", flush=True)
                if arch_v == "v3" and use_qat and not s.qat_forked:
                    s.ema_qat.load_state_dict(s.ema_model.state_dict())
                    s.qat_forked = True
                    print(f"[QAT-Fork] {s.tag}: forked independent ema_qat (decay=0.992) at Ep {epoch}", flush=True)
            prev_phase = phase

            skip_steps = min(
                (s.resume_step_in_epoch if epoch == s.start_epoch else 0)
                for s in active_this_epoch
            )

            data_wait_sec = 0.0
            gpu_compute_sec = 0.0
            t_wait_start = time.perf_counter()

            need_raft_ep = teacher_is_mf or (phase in ("B", "C"))
            for step, lr_u8, gt_u8, prior_cpu, raft_meta, prepacked_raft in prefetcher.iter_epoch(
                args.samples_per_epoch,
                batch_size=eff_bs,
                skip_steps=skip_steps,
                use_importance=(arch_v == "v3" or phase in ("B", "C")),
                prepare_raft=need_raft_ep,
            ):
                data_wait_sec += time.perf_counter() - t_wait_start
                t_gpu_start = time.perf_counter()
                _t_prof = time.perf_counter()
                prof_teach = prof_ctx = prof_stu = 0.0

                lr = lr_u8.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
                gt = gt_u8.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
                prior_full = prior_cpu.to(device, non_blocking=True)
                lr = apply_bt709_quant_jitter(lr, prob=0.10)

                need_raft = teacher_is_mf or (phase in ("B", "C"))
                if need_raft:
                    flow, mask = engine.extract_raft_batch_gpu(raft_meta, prepacked_raft=prepacked_raft)
                else:
                    flow, mask = None, None

                b_cur, t_in = lr.shape[0], lr.shape[1]
                # Idea #353.3: teacher consumes T=7 with ±1 halo; students distill the center T=5 frames.
                t_trim = 1 if (arch_v == "v3" and t_in >= 7) else 0
                t_stu = t_in - 2 * t_trim
                lr_stu = lr[:, t_trim : t_trim + t_stu]
                gt_stu = gt[:, t_trim : t_trim + t_stu]
                flow_stu = flow[:, t_trim : t_trim + t_stu - 1] if flow is not None else None
                mask_stu = mask[:, t_trim : t_trim + t_stu - 1] if mask is not None else None
                d4_batch = torch.tensor([int(m[4]) for m in raft_meta], dtype=torch.long, device=device) if arch_v == "v3" else None

                # Single Shared Teacher Forward (B*T vectorized, 50% prob 2x hflip TTA in Phase B/C)
                _t0 = time.perf_counter()
                t_seq: torch.Tensor | None = None
                t_feat: torch.Tensor | None = None
                if teacher is not None:
                    use_tta = bool(
                        args.teacher_tta
                        and arch_v == "v3"
                        and phase in ("B", "C")
                        and (random.random() < args.teacher_tta_prob)
                    )
                    need_t_feat = (arch_v != "v3") or (phase == "A")
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        if teacher_is_mf:
                            rbits = engine.get_frame_rel_bits_batch(raft_meta)
                            t_chunks, f_chunks = [], []
                            t_clip_mb = 96
                            for c0 in range(0, b_cur, t_clip_mb):
                                c1 = min(b_cur, c0 + t_clip_mb)
                                ts, tf = _run_multiframe_teacher(
                                    teacher,
                                    lr[c0:c1],
                                    flow[c0:c1],
                                    mask[c0:c1],
                                    prior_full[c0:c1],
                                    rbits[c0:c1],
                                    trim_halo=t_trim,
                                    tta=use_tta,
                                    return_feat=need_t_feat,
                                )
                                t_chunks.append(ts.to(torch.bfloat16))
                                if tf is not None:
                                    if arch_v == "v3" and tf.shape[-2] % 2 == 0 and tf.shape[-1] % 2 == 0:
                                        tf = F.avg_pool2d(tf.flatten(0, 1), kernel_size=2, stride=2).view(
                                            c1 - c0, t_stu, -1, tf.shape[-2] // 2, tf.shape[-1] // 2
                                        )
                                    f_chunks.append(tf.to(torch.bfloat16))
                            t_seq = torch.cat(t_chunks, dim=0)
                            t_feat = torch.cat(f_chunks, dim=0) if f_chunks else None
                        else:
                            lr_t_flat = lr.flatten(0, 1)
                            pr_t_flat = prior_full.unsqueeze(1).expand(-1, t_in, -1).reshape(b_cur * t_in, -1)
                            t_chunks, f_chunks = [], []
                            t_frame_mb = 160
                            for f_off in range(0, b_cur * t_in, t_frame_mb):
                                ts, tf = teacher(lr_t_flat[f_off : f_off + t_frame_mb], pr_t_flat[f_off : f_off + t_frame_mb], return_feat=True)
                                if arch_v == "v3" and tf.shape[-2] % 2 == 0 and tf.shape[-1] % 2 == 0:
                                    tf = F.avg_pool2d(tf, kernel_size=2, stride=2)
                                t_chunks.append(ts.to(torch.bfloat16))
                                f_chunks.append(tf.to(torch.bfloat16))
                            t_seq = torch.cat(t_chunks, dim=0).view(b_cur, t_in, 1, gt.shape[-2], gt.shape[-1])
                            tf_h, tf_w = f_chunks[0].shape[-2], f_chunks[0].shape[-1]
                            t_feat = torch.cat(f_chunks, dim=0).view(b_cur, t_in, teacher_feat_ch, tf_h, tf_w)

                prof_teach = time.perf_counter() - _t0
                _t0 = time.perf_counter()
                # Idea #352: ONE shared GT/teacher/flow/bicubic/DWT/FFT context per step (all 5 students reuse)
                ctx: dict[str, Any] = {}
                focal_w: torch.Tensor | None = None
                bic_flat: torch.Tensor | None = None
                if arch_v == "v3":
                    with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                        gt_f32 = gt_stu.float()
                        lr_f32 = lr_stu.float()
                        bic_flat = F.interpolate(
                            lr_f32.flatten(0, 1), size=gt_f32.shape[-2:], mode="bicubic", align_corners=False
                        )
                        if phase in ("A", "B"):
                            focal_w = compute_spatial_focal_weight(gt_f32)
                        ctx["fft"] = l_fft_fn.precompute_target_ctx(gt_f32)
                        if phase == "A":
                            ctx["whf"] = l_whf_fn.precompute_target_ctx(t_seq.float(), gt_f32, bic_flat) if t_seq is not None else None
                        elif phase == "B":
                            ctx["vif"] = l_perc_fn.precompute_target_ctx(gt_f32)
                            ctx["edge"] = l_edge_fn.precompute_target_ctx(gt_f32)
                            ctx["bic"] = l_bic_fn.precompute_target_ctx(bic_flat, gt_f32)
                            ctx["whf"] = l_whf_fn.precompute_target_ctx(t_seq.float(), gt_f32, bic_flat) if t_seq is not None else None
                            ctx["mht"] = (
                                l_mht_fn.precompute_target_ctx(gt_f32, flow_stu, mask_stu, teacher_seq=t_seq, prior=prior_full)
                                if flow_stu is not None
                                else None
                            )
                        else:
                            ctx["vif"] = l_perc_fn.precompute_target_ctx(gt_f32)
                            ctx["bic"] = l_bic_fn.precompute_target_ctx(bic_flat, gt_f32)
                            ctx["whf"] = l_whf_fn.precompute_target_ctx(t_seq.float(), gt_f32, bic_flat) if t_seq is not None else None
                    prof_ctx = time.perf_counter() - _t0

                _t0 = time.perf_counter()
                for stu in active_this_epoch:
                    stu_skip = stu.resume_step_in_epoch if epoch == stu.start_epoch else 0
                    if step <= stu_skip:
                        continue

                    raw_stu = _unwrap_mod(stu.model)
                    mb = min(b_cur, stu.micro_batch)
                    for s_off in range(0, b_cur, mb):
                        e_off = min(b_cur, s_off + mb)
                        b_sub = e_off - s_off
                        # Idea #354: tiered microbatch already bounds VRAM; no extra mid-batch split by default.
                        sub_mb = min(b_sub, max(1, args.grad_accum_chunk)) if args.grad_accum_chunk > 0 else b_sub
                        num_chunks = (b_sub + sub_mb - 1) // sub_mb

                        stu.optimizer.zero_grad(set_to_none=True)
                        # QP-adaptive perceptual annealing weight as 0-D GPU tensor (zero CUDA sync)
                        if arch_v == "v3":
                            qp_mean = prior_full[s_off:e_off, 0].float() * 51.0
                            w_perc_t = ((qp_mean - 18.0) / 14.0).clamp(0.20, 1.25).mean().detach()
                        else:
                            w_perc_t = 1.0

                        step_wbs = raw_stu.precompute_step_wb() if arch_v == "v3" else None
                        if step_wbs is not None and num_chunks > 1:
                            wb_proxies = [
                                (wb[0].detach().requires_grad_(True), wb[1].detach().requires_grad_(True))
                                if wb is not None
                                else None
                                for wb in step_wbs
                            ]
                            wb_use = wb_proxies
                        else:
                            wb_proxies = None
                            wb_use = step_wbs

                        need_stu_feat = (arch_v == "v3") and (phase == "A") and (stu.proj_loss is not None) and (t_feat is not None)
                        accum_loss_t = torch.zeros((), dtype=torch.float32, device=device)
                        loss_total_t = accum_loss_t

                        for c_off in range(s_off, e_off, sub_mb):
                            c_end = min(e_off, c_off + sub_mb)
                            b_c = c_end - c_off
                            chunk_w = float(b_c) / float(b_sub)
                            lr_c = lr_stu[c_off:c_end]
                            gt_c = gt_stu[c_off:c_end]
                            pr_c = prior_full[c_off:c_end] if stu.use_prior else None
                            frame_slice = (c_off * t_stu, c_end * t_stu)

                            lr_flat = lr_c.flatten(0, 1)
                            pr_flat = pr_c.unsqueeze(1).expand(-1, t_stu, -1).reshape(b_c * t_stu, -1) if pr_c is not None else None
                            d4_flat = d4_batch[c_off:c_end].unsqueeze(1).expand(-1, t_stu).reshape(b_c * t_stu) if d4_batch is not None else None
                            base_c = bic_flat[frame_slice[0] : frame_slice[1]] if bic_flat is not None else None

                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                if arch_v == "v3":
                                    out_stu = stu.model(
                                        lr_flat,
                                        pr_flat,
                                        qat_fp16=use_qat,
                                        d4_op=d4_flat,
                                        return_feat=need_stu_feat,
                                        precomputed_base=base_c,
                                        precomputed_wbs=wb_use,
                                    )
                                    if need_stu_feat:
                                        pred_flat, stu_feat = out_stu
                                    else:
                                        pred_flat, stu_feat = out_stu, None
                                else:
                                    pred_flat = stu.model(lr_flat, pr_flat)
                                    stu_feat = None
                                    if use_qat:
                                        pred_flat = ste_fp16(pred_flat)

                                pred_seq = pred_flat.view(b_c, t_stu, 1, gt_c.shape[-2], gt_c.shape[-1])
                                gt_flat = gt_c.flatten(0, 1)

                                if arch_v == "v3":
                                    if phase == "C":
                                        # Idea #362.3: anti-blur Phase C -> Pure L2 + FastVIF + Hinge + wavelet/FFT anchors
                                        chunk_loss = 10.0 * F.mse_loss(pred_seq.float(), gt_c.float())
                                        chunk_loss = chunk_loss + 0.12 * l_perc_fn(pred_seq, target_ctx=ctx["vif"], frame_slice=frame_slice)
                                        chunk_loss = chunk_loss + 0.50 * l_bic_fn(
                                            pred_flat, target=gt_flat, mse_b_ctx=ctx["bic"], frame_slice=frame_slice
                                        )
                                        if ctx.get("whf") is not None:
                                            chunk_loss = chunk_loss + 0.10 * l_whf_fn(pred_seq, target_ctx=ctx["whf"], frame_slice=frame_slice)
                                        chunk_loss = chunk_loss + 0.03 * w_perc_t * l_fft_fn(pred_flat, target_ctx=ctx["fft"], frame_slice=frame_slice)
                                    else:
                                        chunk_loss = l_char_fn(pred_seq, gt_c, spatial_weight=focal_w[c_off:c_end])
                                        chunk_loss = chunk_loss + 0.05 * w_perc_t * l_fft_fn(pred_flat, target_ctx=ctx["fft"], frame_slice=frame_slice)
                                        if phase == "A":
                                            if ctx.get("whf") is not None:
                                                chunk_loss = chunk_loss + 0.35 * l_whf_fn(pred_seq, target_ctx=ctx["whf"], frame_slice=frame_slice)
                                            if stu.proj_loss is not None and t_feat is not None and stu_feat is not None:
                                                tf_flat = t_feat[c_off:c_end].flatten(0, 1)
                                                chunk_loss = chunk_loss + 0.04 * stu.proj_loss(stu_feat, tf_flat)
                                        else:  # Phase B: perceptual structure + cross-period temporal + TTA soft labels
                                            if ctx.get("whf") is not None:
                                                chunk_loss = chunk_loss + 0.25 * l_whf_fn(pred_seq, target_ctx=ctx["whf"], frame_slice=frame_slice)
                                            chunk_loss = chunk_loss + 0.08 * l_perc_fn(pred_seq, target_ctx=ctx["vif"], frame_slice=frame_slice)
                                            chunk_loss = chunk_loss + 0.10 * w_perc_t * l_edge_fn(pred_flat, target_ctx=ctx["edge"], frame_slice=frame_slice)
                                            chunk_loss = chunk_loss + 0.50 * l_bic_fn(
                                                pred_flat, target=gt_flat, mse_b_ctx=ctx["bic"], frame_slice=frame_slice
                                            )
                                            if ctx.get("mht") is not None:
                                                chunk_loss = chunk_loss + 0.25 * l_mht_fn(
                                                    pred_seq, target_ctx=ctx["mht"], clip_slice=(c_off, c_end)
                                                )
                                else:
                                    chunk_loss = l_char_fn(pred_seq, gt_c)
                                    chunk_loss = chunk_loss + 0.05 * w_perc_t * l_fft_fn(pred_flat, gt_flat)
                                    if t_seq is not None:
                                        chunk_loss = chunk_loss + (0.35 if phase == "A" else 0.25) * l_whf_fn(pred_seq, t_seq[c_off:c_end], gt_c)
                                    if stu.proj_loss is not None and t_feat is not None and stu_feat is not None:
                                        tf_flat = t_feat[c_off:c_end].flatten(0, 1)
                                        chunk_loss = chunk_loss + (0.03 if phase == "A" else 0.015) * stu.proj_loss(stu_feat, tf_flat)
                                    if phase in ("B", "C") and flow_stu is not None:
                                        chunk_loss = chunk_loss + (0.10 * w_perc_t) * l_edge_fn(pred_flat, gt_flat)
                                        chunk_loss = chunk_loss + 0.06 * l_perc_fn(pred_seq, gt_c)
                                        preds_list = [pred_seq[:, i] for i in range(t_stu)]
                                        chunk_loss = chunk_loss + 0.25 * l_mht_fn(
                                            preds_list, gt_c, flow_stu[c_off:c_end], mask_stu[c_off:c_end]
                                        )

                                accum_loss_t = accum_loss_t + chunk_loss.detach().float() * chunk_w
                                bwd_loss = chunk_loss * chunk_w
                                if c_end == e_off:
                                    reg_loss = _compute_reg_loss(
                                        raw_stu, arch_v, phase, stu.use_prior, prior_full[s_off:e_off], wb_use
                                    )
                                    if reg_loss is not None:
                                        loss_total_t = accum_loss_t + reg_loss.detach().float()
                                        bwd_loss = bwd_loss + reg_loss
                                    else:
                                        loss_total_t = accum_loss_t

                            bwd_loss.backward()

                        if wb_proxies is not None and step_wbs is not None:
                            surr_terms: list[torch.Tensor] = []
                            for wb, wp in zip(step_wbs, wb_proxies):
                                if wb is not None and wp is not None:
                                    if wp[0].grad is not None:
                                        surr_terms.append((wb[0] * wp[0].grad.detach()).sum())
                                    if wp[1].grad is not None:
                                        surr_terms.append((wb[1] * wp[1].grad.detach()).sum())
                            if surr_terms:
                                sum(surr_terms).backward()

                        all_params = list(raw_stu.parameters()) + (
                            list(_unwrap_mod(stu.proj_loss).parameters()) if stu.proj_loss is not None else []
                        )
                        grad_norm_t = torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                        vals = torch.stack([loss_total_t.float(), grad_norm_t.float()]).tolist()
                        loss_val, grad_norm = float(vals[0]), float(vals[1])

                        if arch_v == "v3" and not stu.spike_guard.check_and_record(loss_val, grad_norm):
                            stu.optimizer.zero_grad(set_to_none=True)
                            continue

                        stu.optimizer.step()
                        stu.global_step += 1
                        update_ema(stu.ema_model, raw_stu, step=stu.global_step, decay=0.999)
                        update_ema(stu.ema_slow, raw_stu, step=stu.global_step, decay=0.9997)
                        if arch_v == "v3" and use_qat and stu.qat_forked:
                            stu.qat_step += 1
                            update_ema(stu.ema_qat, raw_stu, step=stu.qat_step, decay=0.992)
                        stu.total_loss += loss_val
                        stu.steps_ran += 1

                prof_stu = time.perf_counter() - _t0
                gpu_compute_sec += time.perf_counter() - t_gpu_start

                if os.environ.get("DSH_PROFILE"):
                    print(f"[prof] teach={prof_teach:.2f}s ctx={prof_ctx:.2f}s stu={prof_stu:.2f}s", flush=True)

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
                        raw_stu = _unwrap_mod(stu.model)
                        mid_payload = {
                            "epoch": epoch,
                            "step_in_epoch": step,
                            "epoch_completed": False,
                            "global_step": stu.global_step,
                            "qat_step": stu.qat_step,
                            "qat_forked": stu.qat_forked,
                            "phase_c_restarted": stu.phase_c_restarted,
                            "model": raw_stu.state_dict(),
                            "ema": stu.ema_model.state_dict(),
                            "ema_slow": stu.ema_slow.state_dict(),
                            "ema_qat": stu.ema_qat.state_dict(),
                            "optimizer": stu.optimizer.state_dict(),
                            "scheduler": stu.scheduler.state_dict(),
                            "best_psnr": stu.best_psnr,
                            "best_utility": stu.best_utility,
                            "best_qat_utility": stu.best_qat_utility,
                            "tier": stu.tier,
                            "scale": stu.scale,
                            "use_prior": stu.use_prior,
                            "arch_version": arch_v,
                            "prior_dim": prior_dim,
                            "rng_state": rng_snap,
                        }
                        if stu.proj_loss is not None:
                            mid_payload["proj_loss"] = _unwrap_mod(stu.proj_loss).state_dict()
                        if use_qat and stu.qat_pool:
                            mid_payload["qat_pool"] = stu.qat_pool[:3]
                        atomic_torch_save(mid_payload, stu.latest_ckpt)
                        mid_sync.append(_rel_to_project(stu.latest_ckpt))
                    _safe_sync_gdrive(mid_sync, enabled=sync_enabled)
                    last_save_time = time.time()

                t_wait_start = time.perf_counter()

            for stu in active_this_epoch:
                stu.resume_step_in_epoch = 0
                stu.scheduler.step()

            do_vmaf = (epoch % args.vmaf_every == 0) or (epoch == args.epochs) or (epoch == min_start_epoch) or (arch_v == "v3" and use_qat)
            t_val_start = time.perf_counter()
            val_all = evaluate_students_gpu(
                active_this_epoch,
                engine=engine,
                baseline_metrics=baseline_metrics,
                compute_vmaf=do_vmaf,
                use_ema_qat=(arch_v == "v3" and use_qat),
                use_baked_fp16=(arch_v == "v3" and use_qat),
            )

            # Record top-5 QAT checkpoints before final Model Soup
            if arch_v == "v3" and use_qat:
                for stu in active_this_epoch:
                    u_cur = val_all[stu.tag]["val_utility"]
                    src_m = stu.ema_qat if stu.qat_forked else stu.ema_model
                    stu.qat_pool.append((u_cur, {k: v.detach().cpu().clone() for k, v in src_m.state_dict().items()}))
                    stu.qat_pool.sort(key=lambda x: -x[0])
                    stu.qat_pool = stu.qat_pool[:5]

            if epoch == args.epochs:
                if arch_v == "v3":
                    apply_v3_qat_model_soup(active_this_epoch, engine, baseline_metrics)
                    val_all = evaluate_students_gpu(
                        active_this_epoch,
                        engine=engine,
                        baseline_metrics=baseline_metrics,
                        compute_vmaf=True,
                        use_ema_qat=True,
                        use_baked_fp16=True,
                    )
                else:
                    apply_dual_ema_model_soup(active_this_epoch, engine, baseline_metrics)
                    val_all = evaluate_students_gpu(
                        active_this_epoch,
                        engine=engine,
                        baseline_metrics=baseline_metrics,
                        compute_vmaf=True,
                    )

            val_sec = time.perf_counter() - t_val_start
            ep_elapsed = time.time() - t_ep_start
            vram_gb = (torch.cuda.max_memory_reserved(device) / (1024**3)) if device.type == "cuda" else 0.0

            rng_snap = capture_rng_state()
            extra_sync: list[str] = []

            for stu in active_this_epoch:
                avg_loss = stu.total_loss / max(1, stu.steps_ran)
                val_m = val_all[stu.tag]
                u_val = val_m["val_utility"]
                vmaf_str = ""
                if "val_vmaf_neg_sr" in val_m:
                    vmaf_str = f" | VMAF-NEG={val_m['val_vmaf_neg_sr']:.2f} vs FSR1={val_m['val_vmaf_neg_fsr1']:.2f}"

                print(
                    f"[{stu.tag}] Ep {epoch:03d}/{args.epochs} (Ph-{phase}{'+QAT' if use_qat else ''}) | loss={avg_loss:.4f} | "
                    f"PSNR={val_m['val_psnr_sr']:.3f}dB vs FSR1={val_m['val_psnr_fsr1']:.3f}dB vs Lanc={val_m['val_psnr_lanczos']:.3f}dB | "
                    f"Etemp={val_m['val_etemp_sr']:.5f}{vmaf_str} | U={u_val:.3f} | {ep_elapsed:.1f}s (wait={data_wait_sec:.2f}s, val={val_sec:.1f}s) | VRAM={vram_gb:.2f}GB",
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
                        round(u_val, 4),
                        round(ep_elapsed, 2),
                        round(vram_gb, 2),
                    ])

                raw_stu = _unwrap_mod(stu.model)
                export_ema = stu.ema_qat.state_dict() if (arch_v == "v3" and use_qat and stu.qat_forked) else stu.ema_model.state_dict()
                new_best_psnr = max(stu.best_psnr, val_m["val_psnr_sr"])
                new_best_u = max(stu.best_utility, u_val)
                ckpt_payload = {
                    "epoch": epoch,
                    "step_in_epoch": 0,
                    "epoch_completed": True,
                    "global_step": stu.global_step,
                    "qat_step": stu.qat_step,
                    "qat_forked": stu.qat_forked,
                    "phase_c_restarted": stu.phase_c_restarted,
                    "model": raw_stu.state_dict(),
                    "ema": export_ema,
                    "ema_slow": stu.ema_slow.state_dict(),
                    "ema_qat": stu.ema_qat.state_dict(),
                    "optimizer": stu.optimizer.state_dict(),
                    "scheduler": stu.scheduler.state_dict(),
                    "best_psnr": new_best_psnr,
                    "best_utility": new_best_u,
                    "best_qat_utility": max(stu.best_qat_utility, u_val) if use_qat else stu.best_qat_utility,
                    "val_metrics": val_m,
                    "tier": stu.tier,
                    "scale": stu.scale,
                    "use_prior": stu.use_prior,
                    "arch_version": arch_v,
                    "prior_dim": prior_dim,
                    "rng_state": rng_snap,
                }
                if stu.proj_loss is not None:
                    ckpt_payload["proj_loss"] = _unwrap_mod(stu.proj_loss).state_dict()
                if use_qat and stu.qat_pool:
                    ckpt_payload["qat_pool"] = stu.qat_pool[:3]

                atomic_torch_save(ckpt_payload, stu.latest_ckpt)
                extra_sync.extend([_rel_to_project(stu.latest_ckpt), _rel_to_project(stu.csv_path)])

                save_best = False
                if arch_v == "v3" and use_qat:
                    # Strictly select best.pt within QAT+baked-FP16 regime (Idea #314 / #319)
                    if u_val > stu.best_qat_utility or epoch == qat_start or (epoch == args.epochs and u_val >= stu.best_qat_utility):
                        stu.best_qat_utility = max(stu.best_qat_utility, u_val)
                        stu.best_psnr = max(stu.best_psnr, val_m["val_psnr_sr"])
                        stu.best_utility = max(stu.best_utility, u_val)
                        save_best = True
                elif arch_v == "v3":
                    if u_val > stu.best_utility:
                        stu.best_utility = u_val
                        stu.best_psnr = max(stu.best_psnr, val_m["val_psnr_sr"])
                        save_best = True
                else:
                    if val_m["val_psnr_sr"] > stu.best_psnr:
                        stu.best_psnr = val_m["val_psnr_sr"]
                        save_best = True

                if save_best:
                    atomic_torch_save(ckpt_payload, stu.best_ckpt)
                    extra_sync.append(_rel_to_project(stu.best_ckpt))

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
