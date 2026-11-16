"""Stage 4 (v2.0): Shared-Teacher Multi-Student Joint Distillation (Idea #001 & #002).

Eliminates 3/4 redundant video decoding and 3/4 redundant TA-Net teacher forward passes
by running one DataLoader and one TA-Net forward per step, then optimizing an arbitrary
list of independent student models (e.g. Client-S prior/noprior, Client-L, Client-P)
on the identical batch with independent optimizers, schedulers, EMAs, and checkpoints.

Features:
- Single spawn DataLoader with capped worker CPU threads, uint8 compact IPC, & /dev/shm pool
- 96GB GPU VRAM RAFT & top-K hot GT caches with batched GPU RAFT bit-unpacking
- Flattened (B*T) teacher/student execution, torch.compile, fused AdamW, & _foreach EMA
- Shared teacher confidence & Phase B GT temporal warp precomputation
- Deduplicated batched validation with exact VMAF-NEG subsampling parity
- 100% backward-compatible checkpoint & CSV formats with research_core/train_client.py
- Built-in Phase A & Phase B micro-benchmark mode (--benchmark-steps)
"""

from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
import csv
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from client_sdk.baselines.fsr1 import FSR1Baseline, lanczos3_upscale
from research_core.client_archs.models import build_client_model, count_params_and_macs
from research_core.compact_storage import decode_y_planes_uint8, extract_raft_batch_gpu
from research_core.dataset import CodecSRClipDataset, worker_init_fn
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
CSV_HEADER = [
    "epoch",
    "phase",
    "train_loss",
    "val_psnr_sr",
    "val_psnr_fsr1",
    "val_psnr_lanczos",
    "val_etemp_sr",
    "val_etemp_fsr1",
    "val_vmaf_neg_sr",
    "val_vmaf_neg_fsr1",
    "epoch_sec",
    "max_vram_gb",
]


def _multi_worker_init_fn(worker_id: int) -> None:
    """Prevent CPU oversubscription across C/C++ multimedia libraries in spawn workers."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    torch.set_num_threads(1)
    try:
        import cv2
        cv2.setNumThreads(0)
    except ImportError:
        pass
    worker_init_fn(worker_id)


def _safe_sync_gdrive(extra_rel_paths: list[str]) -> None:
    if not extra_rel_paths:
        return
    try:
        sync_epoch_to_gdrive(PROJECT_ROOT, extra_rel_paths=extra_rel_paths)
    except Exception as exc:
        print(f"[WARN] GDrive sync skipped due to transient error: {exc}", flush=True)


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, step: int, decay: float = 0.999) -> None:
    """Update EMA parameters in-place using fused foreach vector kernels."""
    eff_decay = min(decay, (1.0 + step) / (10.0 + step))
    ema_params = [p.data for p in ema_model.parameters()]
    src_params = [p.data for p in model.parameters()]
    if ema_params:
        torch._foreach_mul_(ema_params, eff_decay)
        torch._foreach_add_(ema_params, src_params, alpha=1.0 - eff_decay)


@dataclass
class StudentSlot:
    tag: str
    tier: str
    use_prior: bool
    sub_batch: int
    model: torch.nn.Module
    fwd_model: torch.nn.Module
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
    resumed: bool = False
    total_loss: float = 0.0
    steps_ran: int = 0


def parse_student_specs(spec_str: str, res_label: str, p_sub_batch: int) -> list[tuple[str, bool, int, str]]:
    """Parse comma-separated `TIER:prior|noprior` specs into `(tier, use_prior, sub_batch, tag)`."""
    parsed: list[tuple[str, bool, int, str]] = []
    seen_tags: set[str] = set()
    for raw in spec_str.split(","):
        token = raw.strip()
        if not token:
            continue
        if ":" not in token:
            raise ValueError(f"Invalid student spec '{token}'; expected TIER:prior|noprior")
        tier_raw, prior_raw = token.split(":", 1)
        tier = tier_raw.strip().upper()
        prior_flag = prior_raw.strip().lower()
        if tier not in {"L", "S", "P"}:
            raise ValueError(f"Unsupported tier '{tier}' in '{token}'; expected L, S, or P")
        if prior_flag not in {"prior", "noprior"}:
            raise ValueError(f"Unsupported prior flag '{prior_flag}' in '{token}'; expected prior or noprior")
        use_prior = prior_flag == "prior"
        tag = f"client_{tier}_{res_label}_{'prior' if use_prior else 'noprior'}"
        if tag in seen_tags:
            raise ValueError(f"Duplicate student tag '{tag}' in --students")
        seen_tags.add(tag)
        sub_bs = p_sub_batch if (tier == "P" and p_sub_batch > 0) else 0
        parsed.append((tier, use_prior, sub_bs, tag))
    if not parsed:
        raise ValueError("No valid students parsed from --students")
    return parsed


def preload_vram_raft_cache(
    raft_paths: dict[str, Path],
    device: torch.device,
    max_workers: int = 16,
) -> tuple[dict[str, dict], float]:
    """Preload all compact RAFT dicts into GPU VRAM in parallel."""
    items = sorted(raft_paths.items())
    if not items or device.type != "cuda":
        return {}, 0.0

    def _load_cpu(pair: tuple[str, Path]) -> tuple[str, dict]:
        cid, pt_path = pair
        return cid, torch.load(pt_path, map_location="cpu", weights_only=True)

    cache: dict[str, dict] = {}
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for cid, rd in pool.map(_load_cpu, items):
            gpu_rd = {}
            for k, v in rd.items():
                if isinstance(v, torch.Tensor):
                    t_dev = v.to(device)
                    total_bytes += t_dev.numel() * t_dev.element_size()
                    gpu_rd[k] = t_dev
                else:
                    gpu_rd[k] = v
            cache[cid] = gpu_rd
    return cache, total_bytes / (1024**3)


def preload_vram_gt_cache(
    streams: list[dict],
    gt_sources: dict[str, tuple[str, Path]],
    max_frames: int,
    budget_gb: float,
    device: torch.device,
    max_workers: int = 16,
) -> tuple[dict[str, torch.Tensor], float]:
    """Decode top-ranked hot GT clips by stream frequency into uint8 GPU VRAM up to budget_gb."""
    if budget_gb <= 0.0 or device.type != "cuda":
        return {}, 0.0

    stream_counts = Counter(s["source_content_id"] for s in streams)
    ranked_cids = sorted(
        (cid for cid in stream_counts if cid in gt_sources),
        key=lambda c: (stream_counts[c], c),
        reverse=True,
    )
    budget_bytes = int(budget_gb * (1024**3))
    cache: dict[str, torch.Tensor] = {}
    used_bytes = 0

    def _decode_one(cid: str) -> tuple[str, torch.Tensor]:
        kind, path = gt_sources[cid]
        if kind == "pt":
            t = torch.load(path, map_location="cpu", weights_only=True)
        else:
            t = decode_y_planes_uint8(path, max_frames=max_frames, threads=1)
        return cid, t

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for start in range(0, len(ranked_cids), max_workers):
            wave = ranked_cids[start : start + max_workers]
            stop_now = False
            for cid, t_cpu in pool.map(_decode_one, wave):
                t_bytes = t_cpu.numel() * t_cpu.element_size()
                if used_bytes + t_bytes > budget_bytes:
                    stop_now = True
                    break
                cache[cid] = t_cpu.to(device)
                used_bytes += t_bytes
            if stop_now:
                break

    return cache, used_bytes / (1024**3)


@torch.no_grad()
def evaluate_multi_client(
    slots: list[StudentSlot],
    val_loader: DataLoader,
    fsr1: FSR1Baseline,
    device: torch.device,
    compute_vmaf: bool,
    baseline_cache: dict[str, float],
    vmaf_threads: int = 12,
) -> dict[str, dict[str, float]]:
    """Evaluate all active students in batched val passes, preserving exact VMAF sampling parity."""
    for slot in slots:
        slot.ema_model.eval()

    need_base_fast = "val_psnr_fsr1" not in baseline_cache
    need_base_vmaf = compute_vmaf and ("val_vmaf_neg_fsr1" not in baseline_cache)

    psnr_sr: dict[str, list[float]] = {s.tag: [] for s in slots}
    etemp_sr: dict[str, list[float]] = {s.tag: [] for s in slots}
    vmaf_sr: dict[str, list[float]] = {s.tag: [] for s in slots}

    psnr_lanc: list[float] = []
    psnr_fsr: list[float] = []
    etemp_fsr: list[float] = []
    vmaf_fsr: list[float] = []
    vmaf_lanc: list[float] = []

    scale = float(fsr1.scale)
    val_offset = 0

    for batch_idx, batch in enumerate(val_loader):
        lr = batch["lr"].to(device, non_blocking=True)
        gt = batch["gt"].to(device, non_blocking=True)
        flow = batch["flow"].to(device, non_blocking=True)
        mask = batch["valid_mask"].to(device, non_blocking=True)
        prior_full = batch["prior"].to(device, non_blocking=True)
        b, t, _, lr_h, lr_w = lr.shape
        hr_h, hr_w = gt.shape[-2:]

        lr_flat = lr.reshape(b * t, 1, lr_h, lr_w)
        prior_bt = prior_full.unsqueeze(1).expand(b, t, 2).reshape(b * t, 2)
        gt_u8_seq = (gt[:, :, 0].cpu().numpy() * 255.0).round().clip(0, 255)
        vmaf_indices = [bi for bi in range(b) if compute_vmaf and ((val_offset + bi) % 4 == 0)]

        if need_base_fast or (need_base_vmaf and vmaf_indices):
            preds_lanc = lanczos3_upscale(lr_flat, scale).view(b, t, 1, hr_h, hr_w)
            preds_fsr = fsr1(lr_flat).view(b, t, 1, hr_h, hr_w)

            if need_base_fast:
                la_np = (preds_lanc[:, :, 0].cpu().numpy() * 255.0).round().clip(0, 255)
                fs_np = (preds_fsr[:, :, 0].cpu().numpy() * 255.0).round().clip(0, 255)
                for bi in range(b):
                    for i in range(t):
                        psnr_lanc.append(compute_psnr(la_np[bi, i], gt_u8_seq[bi, i]))
                        psnr_fsr.append(compute_psnr(fs_np[bi, i], gt_u8_seq[bi, i]))
                    for i in range(1, t):
                        etemp_fsr.append(
                            compute_e_temporal(
                                preds_fsr[bi : bi + 1, i],
                                preds_fsr[bi : bi + 1, i - 1],
                                gt[bi : bi + 1, i],
                                gt[bi : bi + 1, i - 1],
                                flow[bi : bi + 1, i - 1],
                                mask[bi : bi + 1, i - 1],
                            )
                        )
            else:
                fs_np = (preds_fsr[:, :, 0].cpu().numpy() * 255.0).round().clip(0, 255)
                la_np = (preds_lanc[:, :, 0].cpu().numpy() * 255.0).round().clip(0, 255)

            if need_base_vmaf and vmaf_indices:
                for bi in vmaf_indices:
                    gt_stack = gt_u8_seq[bi].astype("uint8")
                    fs_stack = fs_np[bi].astype("uint8")
                    la_stack = la_np[bi].astype("uint8")
                    h, w = gt_stack.shape[-2:]
                    try:
                        vmaf_fsr.append(run_vmaf_y4m(gt_stack, fs_stack, w, h, threads=vmaf_threads)["vmaf_neg"])
                        vmaf_lanc.append(run_vmaf_y4m(gt_stack, la_stack, w, h, threads=vmaf_threads)["vmaf_neg"])
                    except Exception as exc:
                        print(f"[WARN] Baseline VMAF eval failed at val_idx {val_offset + bi}: {exc}", flush=True)

        for slot in slots:
            s_prior = prior_bt if slot.use_prior else None
            preds_sr = slot.ema_model(lr_flat, s_prior).view(b, t, 1, hr_h, hr_w)
            sr_seq_np = (preds_sr[:, :, 0].cpu().numpy() * 255.0).round().clip(0, 255)

            for bi in range(b):
                for i in range(t):
                    psnr_sr[slot.tag].append(compute_psnr(sr_seq_np[bi, i], gt_u8_seq[bi, i]))
                for i in range(1, t):
                    etemp_sr[slot.tag].append(
                        compute_e_temporal(
                            preds_sr[bi : bi + 1, i],
                            preds_sr[bi : bi + 1, i - 1],
                            gt[bi : bi + 1, i],
                            gt[bi : bi + 1, i - 1],
                            flow[bi : bi + 1, i - 1],
                            mask[bi : bi + 1, i - 1],
                        )
                    )

            for bi in vmaf_indices:
                gt_stack_u8 = gt_u8_seq[bi].astype("uint8")
                sr_stack = sr_seq_np[bi].astype("uint8")
                h, w = gt_stack_u8.shape[-2:]
                try:
                    vmaf_sr[slot.tag].append(
                        run_vmaf_y4m(gt_stack_u8, sr_stack, w, h, threads=vmaf_threads)["vmaf_neg"]
                    )
                except Exception as exc:
                    print(f"[WARN] VMAF eval failed for {slot.tag} at val_idx {val_offset + bi}: {exc}", flush=True)

        val_offset += b

    if need_base_fast:
        baseline_cache["val_psnr_fsr1"] = sum(psnr_fsr) / len(psnr_fsr)
        baseline_cache["val_psnr_lanczos"] = sum(psnr_lanc) / len(psnr_lanc)
        baseline_cache["val_etemp_fsr1"] = sum(etemp_fsr) / len(etemp_fsr)
    if need_base_vmaf and vmaf_fsr:
        baseline_cache["val_vmaf_neg_fsr1"] = sum(vmaf_fsr) / len(vmaf_fsr)
        baseline_cache["val_vmaf_neg_lanczos"] = sum(vmaf_lanc) / len(vmaf_lanc)

    results: dict[str, dict[str, float]] = {}
    for slot in slots:
        out = {
            "val_psnr_sr": sum(psnr_sr[slot.tag]) / len(psnr_sr[slot.tag]),
            "val_psnr_fsr1": baseline_cache["val_psnr_fsr1"],
            "val_psnr_lanczos": baseline_cache["val_psnr_lanczos"],
            "val_etemp_sr": sum(etemp_sr[slot.tag]) / len(etemp_sr[slot.tag]),
            "val_etemp_fsr1": baseline_cache["val_etemp_fsr1"],
        }
        if vmaf_sr[slot.tag]:
            out["val_vmaf_neg_sr"] = sum(vmaf_sr[slot.tag]) / len(vmaf_sr[slot.tag])
            if "val_vmaf_neg_fsr1" in baseline_cache:
                out["val_vmaf_neg_fsr1"] = baseline_cache["val_vmaf_neg_fsr1"]
            if "val_vmaf_neg_lanczos" in baseline_cache:
                out["val_vmaf_neg_lanczos"] = baseline_cache["val_vmaf_neg_lanczos"]
        results[slot.tag] = out
    return results


def _prepare_gpu_batch(
    batch: dict,
    phase: str,
    device: torch.device,
    vram_gt_cache: dict[str, torch.Tensor],
    vram_raft_cache: dict[str, dict] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Transfer compact uint8 or legacy float batch, overlay VRAM GT slices, and unpack Phase B RAFT."""
    prior_full = batch["prior"].to(device, non_blocking=True)

    if "lr_u8" in batch:
        lr = batch["lr_u8"].to(device, non_blocking=True).float().mul_(1.0 / 255.0)
        gt_u8 = batch["gt_u8"].to(device, non_blocking=True)
        b_total, t_len, _, hr_h, hr_w = gt_u8.shape

        if vram_gt_cache and "gt_in_vram" in batch:
            gt_hits = batch["gt_in_vram"]
            hit_indices = torch.nonzero(gt_hits, as_tuple=False).flatten().tolist()
            if hit_indices:
                cids = batch["cid"]
                t0_list = batch["t0"].tolist()
                hy0_list = batch["hy0"].tolist()
                hx0_list = batch["hx0"].tolist()
                for bi in hit_indices:
                    vid = vram_gt_cache[cids[bi]]
                    eff_t0 = min(int(t0_list[bi]), max(0, int(vid.shape[0]) - t_len))
                    hy0 = int(hy0_list[bi])
                    hx0 = int(hx0_list[bi])
                    win = vid[eff_t0 : eff_t0 + t_len, hy0 : hy0 + hr_h, hx0 : hx0 + hr_w]
                    if win.shape[0] < t_len:
                        win = torch.cat([win, win[-1:].repeat(t_len - win.shape[0], 1, 1)], dim=0)
                    gt_u8[bi, :, 0] = win

        gt = gt_u8.float().mul_(1.0 / 255.0)
    else:
        lr = batch["lr"].to(device, non_blocking=True)
        gt = batch["gt"].to(device, non_blocking=True)
        b_total, t_len, _, hr_h, hr_w = gt.shape

    flow = None
    mask = None
    if phase == "B":
        if vram_raft_cache is not None and "t0" in batch:
            hy0s = batch["hy0"]
            hx0s = batch["hx0"]
            flow, mask = extract_raft_batch_gpu(
                raft_cache=vram_raft_cache,
                cids=batch["cid"],
                t0s=batch["t0"],
                fy0s=(hy0s // 2),
                fx0s=(hx0s // 2),
                crop_540_hw=(hr_h // 2, hr_w // 2),
                num_pairs=t_len - 1,
                out_size=(hr_h, hr_w),
                device=device,
            )
        else:
            flow = batch["flow"].to(device, non_blocking=True)
            mask = batch["valid_mask"].to(device, non_blocking=True)

    return lr, gt, prior_full, flow, mask


def run_shared_step(
    batch: dict,
    step_slots: list[StudentSlot],
    teacher: torch.nn.Module | None,
    teacher_chunk: int,
    phase: str,
    device: torch.device,
    l_char: CharbonnierLoss,
    l_fft: FFTFreqLoss,
    l_edge: EdgeGradientLoss,
    l_dist: ConfidenceWeightedDistillLoss,
    vram_gt_cache: dict[str, torch.Tensor] | None = None,
    vram_raft_cache: dict[str, dict] | None = None,
) -> dict[str, float]:
    """Prepare batch on GPU once, run TA-Net once, and optimize all step_slots independently."""
    lr, gt, prior_full, flow, mask = _prepare_gpu_batch(
        batch=batch,
        phase=phase,
        device=device,
        vram_gt_cache=(vram_gt_cache or {}),
        vram_raft_cache=vram_raft_cache,
    )
    b_total, t_len, _, lr_h, lr_w = lr.shape
    _, _, _, hr_h, hr_w = gt.shape
    bt = b_total * t_len

    lr_flat = lr.reshape(bt, 1, lr_h, lr_w)
    gt_flat = gt.reshape(bt, 1, hr_h, hr_w)
    prior_bt = prior_full.unsqueeze(1).expand(b_total, t_len, 2).reshape(bt, 2)

    t_flat = None
    t_conf_flat = None
    if teacher is not None:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t_mb = max(1, teacher_chunk)
            if bt <= t_mb:
                t_flat = teacher(lr_flat, prior_bt)
            else:
                t_flat = torch.cat(
                    [teacher(lr_flat[s : s + t_mb], prior_bt[s : s + t_mb]) for s in range(0, bt, t_mb)],
                    dim=0,
                )
            t_conf_flat = torch.exp(-l_dist.alpha * (t_flat - gt_flat).abs()).clamp(0.05, 1.0)

    gt_temp_diffs = None
    mask_f = None
    flow_f = None
    p_len = max(1, t_len - 1)
    if phase == "B":
        assert flow is not None and mask is not None
        with torch.no_grad():
            flow_f = flow.float()
            mask_f = mask.float()
            gt_f = gt.float()
            gt_prev_flat = gt_f[:, :-1].reshape(b_total * p_len, 1, hr_h, hr_w)
            flow_all_flat = flow_f.reshape(b_total * p_len, 2, hr_h, hr_w)
            warped_gt = warp_tensor(gt_prev_flat, flow_all_flat).view(b_total, p_len, 1, hr_h, hr_w)
            gt_temp_diffs = gt_f[:, 1:] - warped_gt

    step_losses: dict[str, float] = {}
    for slot in step_slots:
        slot.optimizer.zero_grad(set_to_none=True)
        s_prior_bt = prior_bt if slot.use_prior else None
        eff_sub = slot.sub_batch if (0 < slot.sub_batch < b_total) else b_total
        step_loss_val = 0.0

        for s_idx in range(0, b_total, eff_sub):
            e_idx = min(b_total, s_idx + eff_sub)
            b_sub = e_idx - s_idx
            bt_s = s_idx * t_len
            bt_e = e_idx * t_len
            w_chunk = float(b_sub) / float(b_total)

            lr_c = lr_flat[bt_s:bt_e]
            gt_c = gt_flat[bt_s:bt_e]
            prior_c = s_prior_bt[bt_s:bt_e] if s_prior_bt is not None else None

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred_flat_c = slot.fwd_model(lr_c, prior_c)
                loss_c = l_char(pred_flat_c, gt_c) + 0.05 * l_fft(pred_flat_c, gt_c)

                if phase == "B":
                    loss_c = loss_c + 0.1 * l_edge(pred_flat_c, gt_c)
                    pred_seq_c = pred_flat_c.view(b_sub, t_len, 1, hr_h, hr_w).float()
                    pred_prev_flat = pred_seq_c[:, :-1].reshape(b_sub * p_len, 1, hr_h, hr_w)
                    flow_sub_flat = flow_f[s_idx:e_idx].reshape(b_sub * p_len, 2, hr_h, hr_w)
                    warped_pred = warp_tensor(pred_prev_flat, flow_sub_flat).view(b_sub, p_len, 1, hr_h, hr_w)
                    diff = (pred_seq_c[:, 1:] - warped_pred) - gt_temp_diffs[s_idx:e_idx]
                    mask_sub = mask_f[s_idx:e_idx]
                    mask_denom = mask_sub.sum(dim=(0, 2, 3, 4)).clamp(min=1.0)
                    lt_mean = ((mask_sub * diff.abs()).sum(dim=(0, 2, 3, 4)) / mask_denom).mean()
                    loss_c = loss_c + 0.25 * lt_mean

                if t_flat is not None and t_conf_flat is not None:
                    loss_c = loss_c + 0.35 * (t_conf_flat[bt_s:bt_e] * (pred_flat_c - t_flat[bt_s:bt_e]).abs()).mean()

            if not torch.isfinite(loss_c):
                raise RuntimeError(f"Non-finite loss for {slot.tag} in phase {phase}: {loss_c.item()}")
            if w_chunk == 1.0:
                loss_c.backward()
            else:
                (loss_c * w_chunk).backward()
            step_loss_val += float(loss_c.item()) * w_chunk

        torch.nn.utils.clip_grad_norm_(slot.model.parameters(), 1.0)
        slot.optimizer.step()
        slot.global_step += 1
        update_ema(slot.ema_model, slot.model, step=slot.global_step, decay=0.999)
        slot.total_loss += step_loss_val
        slot.steps_ran += 1
        step_losses[slot.tag] = step_loss_val

    return step_losses


def run_benchmark(
    slots: list[StudentSlot],
    train_loader: DataLoader,
    teacher: torch.nn.Module | None,
    teacher_chunk: int,
    device: torch.device,
    bench_steps: int,
    l_char: CharbonnierLoss,
    l_fft: FFTFreqLoss,
    l_edge: EdgeGradientLoss,
    l_dist: ConfidenceWeightedDistillLoss,
    vram_gt_cache: dict[str, torch.Tensor] | None = None,
    vram_raft_cache: dict[str, dict] | None = None,
) -> None:
    """Dry-run N steps in Phase A and N steps in Phase B without mutating checkpoints or GDrive."""
    print(f"[Benchmark] Running {bench_steps} Phase A + {bench_steps} Phase B steps (no ckpt/GDrive writes)...", flush=True)
    for slot in slots:
        slot.model.train()

    data_iter = iter(train_loader)
    results: dict[str, dict[str, float]] = {}

    for phase in ("A", "B"):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        step_times: list[float] = []
        for idx in range(bench_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)
            torch.cuda.synchronize(device)
            t0 = time.time()
            losses = run_shared_step(
                batch=batch,
                step_slots=slots,
                teacher=teacher,
                teacher_chunk=teacher_chunk,
                phase=phase,
                device=device,
                l_char=l_char,
                l_fft=l_fft,
                l_edge=l_edge,
                l_dist=l_dist,
                vram_gt_cache=vram_gt_cache,
                vram_raft_cache=vram_raft_cache,
            )
            torch.cuda.synchronize(device)
            dt = time.time() - t0
            step_times.append(dt)
            loss_summary = " ".join(f"{k}={v:.4f}" for k, v in losses.items())
            print(f"[Benchmark Ph-{phase}] step {idx + 1}/{bench_steps}: {dt * 1000:.1f} ms | {loss_summary}", flush=True)

        warm_times = step_times[1:] if len(step_times) > 1 else step_times
        avg_ms = (sum(warm_times) / len(warm_times)) * 1000.0
        peak_res_gb = torch.cuda.max_memory_reserved(device) / (1024**3)
        peak_alloc_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        results[phase] = {
            "warm_ms": avg_ms,
            "peak_reserved_gb": peak_res_gb,
            "peak_allocated_gb": peak_alloc_gb,
        }
        print(
            f"[Benchmark Summary Ph-{phase}] warm_step={avg_ms:.1f} ms | "
            f"peak_alloc={peak_alloc_gb:.2f} GB | peak_reserved={peak_res_gb:.2f} GB",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Shared-Teacher Multi-Student Stage 4 Distillation (Idea #001 & #002)")
    parser.add_argument(
        "--students",
        default="S:prior,S:noprior,L:noprior,P:prior",
        help="Comma-separated TIER:prior|noprior list",
    )
    parser.add_argument("--res", default="540p", choices=["540p", "720p"])
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=224)
    parser.add_argument("--p-sub-batch", type=int, default=0, help="Micro-batch size for Client-P grad accumulation (0=disabled)")
    parser.add_argument("--teacher-chunk", type=int, default=336, help="TA-Net flattened B*T micro-batch size under torch.no_grad()")
    parser.add_argument("--lr-patch", type=int, default=192)
    parser.add_argument("--samples-per-epoch", type=int, default=17920)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--ta-ckpt", type=Path, default=PROJECT_ROOT / "checkpoints" / "ta_540p_best.pt")
    parser.add_argument("--vmaf-every", type=int, default=10)
    parser.add_argument("--vmaf-threads", type=int, default=12)
    parser.add_argument("--val-batch-size", type=int, default=8, help="Batch size for shared validation pass")
    parser.add_argument("--save-every-steps", type=int, default=25, help="Save & sync checkpoints every N steps")
    parser.add_argument("--save-every-sec", type=int, default=120, help="Save & sync checkpoints every T seconds")
    parser.add_argument("--log-every-steps", type=int, default=10, help="Print step progress every K steps")
    parser.add_argument("--num-workers", type=int, default=28, help="Single DataLoader worker processes")
    parser.add_argument("--include-gdrive-cache", action="store_true", help="Include GDrive-symlinked caches in training")
    parser.add_argument(
        "--vram-raft-cache",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Preload compact RAFT flows into GPU VRAM (auto-enabled if VRAM >= 75 GiB)",
    )
    parser.add_argument(
        "--vram-gt-gb",
        type=float,
        default=-1.0,
        help="VRAM budget in GiB for hot GT clip cache (<0: auto 18.0 GiB if VRAM >= 80 GiB else 0.0)",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable torch.compile on teacher and student forward graphs",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--benchmark-steps", type=int, default=0, help="If >0, run Phase A/B timing & VRAM dry-run and exit")
    args = parser.parse_args()

    scale = 2.0 if args.res == "540p" else 1.5
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        gpu_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    else:
        gpu_vram_gb = 0.0

    use_vram_raft = (
        bool(args.vram_raft_cache)
        if args.vram_raft_cache is not None
        else (device.type == "cuda" and gpu_vram_gb >= 75.0)
    )
    vram_gt_gb = (
        float(args.vram_gt_gb)
        if args.vram_gt_gb >= 0.0
        else (18.0 if (device.type == "cuda" and gpu_vram_gb >= 80.0) else 0.0)
    )
    use_compile = bool(args.compile) and (device.type == "cuda")

    specs = parse_student_specs(args.students, args.res, args.p_sub_batch)

    stream_sources = [
        PROJECT_ROOT / "manifests" / "encoded_streams.jsonl",
        PROJECT_ROOT / "manifests" / "streams.jsonl",
    ]
    train_ds = CodecSRClipDataset(
        streams_jsonl=stream_sources,
        manifest_json=PROJECT_ROOT / "manifests" / "dataset_manifest.json",
        raft_dir=PROJECT_ROOT / "dataset" / "raft_flow",
        split="train",
        res_label=args.res,
        clip_len=3,
        lr_patch=args.lr_patch,
        samples_per_epoch=args.samples_per_epoch,
        cache_dir=PROJECT_ROOT / "dataset" / "y_cache",
        prefer_local_cache=not args.include_gdrive_cache,
        return_uint8_compact=(device.type == "cuda"),
        skip_raft=False,
        decode_threads=1,
    )
    val_ds = CodecSRClipDataset(
        streams_jsonl=stream_sources,
        manifest_json=PROJECT_ROOT / "manifests" / "dataset_manifest.json",
        raft_dir=PROJECT_ROOT / "dataset" / "raft_flow",
        split="val",
        res_label=args.res,
        clip_len=3,
        cache_dir=PROJECT_ROOT / "dataset" / "y_cache",
        prefer_local_cache=True,
        decode_threads=2,
    )

    t_preload_start = time.time()
    vram_raft_cache: dict[str, dict] | None = None
    raft_gb = 0.0
    if use_vram_raft:
        vram_raft_cache, raft_gb = preload_vram_raft_cache(train_ds.raft_paths, device=device, max_workers=16)

    vram_gt_cache, gt_gb = preload_vram_gt_cache(
        streams=train_ds.streams,
        gt_sources=train_ds.gt_sources,
        max_frames=train_ds.max_frames,
        budget_gb=vram_gt_gb,
        device=device,
        max_workers=16,
    )

    train_ds.skip_raft = bool(vram_raft_cache is not None)
    train_ds.skip_gt_cids = set(vram_gt_cache.keys())
    if use_vram_raft or vram_gt_cache:
        print(
            f"[VRAMCache] Preloaded RAFT={len(vram_raft_cache or {})} clips ({raft_gb:.2f} GiB) | "
            f"GT={len(vram_gt_cache)} hot clips ({gt_gb:.2f}/{vram_gt_gb:.1f} GiB) in {time.time() - t_preload_start:.1f}s "
            f"| GPU total={gpu_vram_gb:.1f} GiB | compile={use_compile}",
            flush=True,
        )

    use_train_workers = args.num_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=use_train_workers,
        prefetch_factor=(3 if use_train_workers else None),
        multiprocessing_context=("spawn" if use_train_workers else None),
        worker_init_fn=(_multi_worker_init_fn if use_train_workers else None),
    )

    val_workers = 4 if use_train_workers else 0
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, args.val_batch_size),
        shuffle=False,
        num_workers=val_workers,
        pin_memory=True,
        persistent_workers=(val_workers > 0),
        prefetch_factor=(2 if val_workers > 0 else None),
        multiprocessing_context=("spawn" if val_workers > 0 else None),
        worker_init_fn=(_multi_worker_init_fn if val_workers > 0 else None),
    )

    teacher = None
    fwd_teacher = None
    if args.ta_ckpt is not None:
        if not args.ta_ckpt.exists():
            raise FileNotFoundError(f"TA-Net teacher checkpoint not found: {args.ta_ckpt}")
        teacher = TANet(scale=scale, channels=64, num_blocks=10, use_prior=True).to(device).eval()
        t_state = torch.load(args.ta_ckpt, map_location=device, weights_only=False)
        teacher.load_state_dict(t_state["model"])
        for p in teacher.parameters():
            p.requires_grad_(False)
        fwd_teacher = torch.compile(teacher, mode="default") if use_compile else teacher
        print(
            f"[MultiStage4] Loaded shared TA-Net teacher from {args.ta_ckpt} "
            f"(chunk={args.teacher_chunk}, compile={use_compile})",
            flush=True,
        )

    ckpt_dir = PROJECT_ROOT / "checkpoints"
    logs_dir = PROJECT_ROOT / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    h_in = 540 if args.res == "540p" else 720
    w_in = 960 if args.res == "540p" else 1280

    slots: list[StudentSlot] = []
    for tier, use_prior, sub_bs, tag in specs:
        model = build_client_model(tier=tier, scale=scale, use_prior=use_prior).to(device)
        fwd_model = torch.compile(model, mode="default") if use_compile else model
        ema_model = copy.deepcopy(model).eval()
        stats = count_params_and_macs(model, h_in, w_in)
        sub_label = sub_bs if sub_bs > 0 else args.batch_size
        print(
            f"[{tag}] Train-mode params={stats['params_k']}K | MACs={stats['gmacs']} GMACs | "
            f"sub_batch={sub_label}/{args.batch_size} | compile={use_compile}",
            flush=True,
        )
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=1e-4,
            fused=(device.type == "cuda"),
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
        slots.append(
            StudentSlot(
                tag=tag,
                tier=tier,
                use_prior=use_prior,
                sub_batch=sub_bs,
                model=model,
                fwd_model=fwd_model,
                ema_model=ema_model,
                optimizer=optimizer,
                scheduler=scheduler,
                latest_ckpt=ckpt_dir / f"{tag}_latest.pt",
                best_ckpt=ckpt_dir / f"{tag}_best.pt",
                csv_path=logs_dir / f"{tag}_metrics.csv",
            )
        )

    l_char = CharbonnierLoss()
    l_fft = FFTFreqLoss()
    l_edge = EdgeGradientLoss()
    l_dist = ConfidenceWeightedDistillLoss(alpha=15.0)
    fsr1 = FSR1Baseline(scale=scale).to(device)

    if args.benchmark_steps > 0:
        run_benchmark(
            slots=slots,
            train_loader=train_loader,
            teacher=fwd_teacher,
            teacher_chunk=args.teacher_chunk,
            device=device,
            bench_steps=args.benchmark_steps,
            l_char=l_char,
            l_fft=l_fft,
            l_edge=l_edge,
            l_dist=l_dist,
            vram_gt_cache=vram_gt_cache,
            vram_raft_cache=vram_raft_cache,
        )
        return

    rng_restored = False
    for slot in slots:
        if args.resume and slot.latest_ckpt.exists():
            state = torch.load(slot.latest_ckpt, map_location=device, weights_only=False)
            slot.model.load_state_dict(state["model"])
            slot.ema_model.load_state_dict(state["ema"])
            slot.optimizer.load_state_dict(state["optimizer"])
            if device.type == "cuda":
                for st in slot.optimizer.state.values():
                    if "step" in st and isinstance(st["step"], torch.Tensor):
                        st["step"] = st["step"].to(device=device, dtype=torch.float32)
            slot.scheduler.load_state_dict(state["scheduler"])
            if not rng_restored and state.get("rng_state") is not None:
                restore_rng_state(state.get("rng_state"))
                rng_restored = True
            slot.best_psnr = float(state.get("best_psnr", -1.0))
            slot.global_step = int(state.get("global_step", 0))
            if state.get("epoch_completed", True):
                slot.start_epoch = int(state["epoch"]) + 1
                slot.resume_step_in_epoch = 0
            else:
                slot.start_epoch = int(state["epoch"])
                slot.resume_step_in_epoch = int(state.get("step_in_epoch", 0))
            slot.resumed = True
            print(
                f"[Resume] {slot.latest_ckpt} at epoch={state['epoch']} step={slot.resume_step_in_epoch} "
                f"completed={state.get('epoch_completed', True)} (best_psnr={slot.best_psnr:.3f})",
                flush=True,
            )

    if all(slot.start_epoch > args.epochs for slot in slots):
        print(f"[Skip] All students already completed {args.epochs} epochs.", flush=True)
        return

    fresh_csv_rels: list[str] = []
    for slot in slots:
        if not slot.resumed:
            if slot.csv_path.exists():
                arch_dir = logs_dir / "v1_snapshot"
                arch_dir.mkdir(parents=True, exist_ok=True)
                arch_dst = arch_dir / f"{slot.csv_path.stem}_{int(time.time())}.csv"
                shutil.move(str(slot.csv_path), str(arch_dst))
            with open(slot.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(CSV_HEADER)
            fresh_csv_rels.append(f"logs/{slot.csv_path.name}")
    if fresh_csv_rels:
        _safe_sync_gdrive(fresh_csv_rels)

    phase_b_start = max(1, args.epochs // 3)
    min_start_epoch = min(slot.start_epoch for slot in slots)
    total_steps_per_epoch = len(train_loader)
    baseline_cache: dict[str, float] = {}
    last_save_time = time.time()

    print(
        f"[MultiStage4] Training epochs {min_start_epoch}..{args.epochs} | "
        f"steps/epoch={total_steps_per_epoch} | batch={args.batch_size} | phase_b_start={phase_b_start}",
        flush=True,
    )

    for epoch in range(min_start_epoch, args.epochs + 1):
        t_start = time.time()
        phase = "B" if epoch >= phase_b_start else "A"
        active_slots = [slot for slot in slots if slot.start_epoch <= epoch <= args.epochs]
        for slot in active_slots:
            slot.model.train()
            slot.total_loss = 0.0
            slot.steps_ran = 0

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t_train_start = time.time()

        for step, batch in enumerate(train_loader, 1):
            step_slots = [
                slot
                for slot in active_slots
                if not (epoch == slot.start_epoch and step <= slot.resume_step_in_epoch)
            ]
            if not step_slots:
                continue

            step_losses = run_shared_step(
                batch=batch,
                step_slots=step_slots,
                teacher=fwd_teacher,
                teacher_chunk=args.teacher_chunk,
                phase=phase,
                device=device,
                l_char=l_char,
                l_fft=l_fft,
                l_edge=l_edge,
                l_dist=l_dist,
                vram_gt_cache=vram_gt_cache,
                vram_raft_cache=vram_raft_cache,
            )

            if step == 1 or step == total_steps_per_epoch or (args.log_every_steps > 0 and step % args.log_every_steps == 0):
                loss_msg = " ".join(f"{k.replace('client_', '').replace(f'_{args.res}', '')}={v:.4f}" for k, v in step_losses.items())
                print(
                    f"[Ep {epoch:03d}/{args.epochs} Ph-{phase}] step {step:03d}/{total_steps_per_epoch} "
                    f"({time.time() - t_train_start:.1f}s) | {loss_msg}",
                    flush=True,
                )

            now = time.time()
            if step < total_steps_per_epoch and (
                (args.save_every_steps > 0 and step % args.save_every_steps == 0 and (now - last_save_time >= 45.0))
                or (args.save_every_sec > 0 and now - last_save_time >= args.save_every_sec)
            ):
                rng_state = capture_rng_state()
                sync_rels: list[str] = []
                for slot in step_slots:
                    mid_payload = {
                        "epoch": epoch,
                        "step_in_epoch": step,
                        "epoch_completed": False,
                        "global_step": slot.global_step,
                        "model": slot.model.state_dict(),
                        "ema": slot.ema_model.state_dict(),
                        "optimizer": slot.optimizer.state_dict(),
                        "scheduler": slot.scheduler.state_dict(),
                        "best_psnr": slot.best_psnr,
                        "tier": slot.tier,
                        "scale": scale,
                        "use_prior": slot.use_prior,
                        "rng_state": rng_state,
                    }
                    atomic_torch_save(mid_payload, slot.latest_ckpt)
                    sync_rels.append(f"checkpoints/{slot.tag}_latest.pt")
                _safe_sync_gdrive(sync_rels)
                last_save_time = time.time()
                print(f"[MidSave] Ep {epoch:03d} step {step:03d} -> synced {len(sync_rels)} checkpoints", flush=True)

        train_sec = time.time() - t_train_start
        for slot in active_slots:
            slot.resume_step_in_epoch = 0
            slot.scheduler.step()

        t_val_start = time.time()
        do_vmaf = (epoch % args.vmaf_every == 0) or (epoch == args.epochs) or (epoch == min_start_epoch)
        val_map = evaluate_multi_client(
            slots=active_slots,
            val_loader=val_loader,
            fsr1=fsr1,
            device=device,
            compute_vmaf=do_vmaf,
            baseline_cache=baseline_cache,
            vmaf_threads=args.vmaf_threads,
        )
        val_sec = time.time() - t_val_start
        elapsed = time.time() - t_start
        vram_gb = (torch.cuda.max_memory_reserved(device) / (1024**3)) if device.type == "cuda" else 0.0

        rng_state = capture_rng_state()
        epoch_sync_rels: list[str] = []

        for slot in active_slots:
            avg_loss = slot.total_loss / max(1, slot.steps_ran)
            val_m = val_map[slot.tag]
            vmaf_str = ""
            if "val_vmaf_neg_sr" in val_m:
                vmaf_str = (
                    f" | VMAF-NEG={val_m['val_vmaf_neg_sr']:.2f} "
                    f"vs FSR1={val_m.get('val_vmaf_neg_fsr1', -1.0):.2f}"
                )

            print(
                f"[{slot.tag}] Ep {epoch:03d}/{args.epochs} (Ph-{phase}) | loss={avg_loss:.4f} | "
                f"PSNR={val_m['val_psnr_sr']:.3f}dB vs FSR1={val_m['val_psnr_fsr1']:.3f}dB vs Lanc={val_m['val_psnr_lanczos']:.3f}dB | "
                f"Etemp={val_m['val_etemp_sr']:.5f}{vmaf_str} | {elapsed:.1f}s (tr={train_sec:.1f}s val={val_sec:.1f}s) | "
                f"VRAM={vram_gb:.2f}GB",
                flush=True,
            )

            with open(slot.csv_path, "a", newline="", encoding="utf-8") as f:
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
                    round(elapsed, 2),
                    round(vram_gb, 2),
                ])

            new_best = max(slot.best_psnr, val_m["val_psnr_sr"])
            ckpt_payload = {
                "epoch": epoch,
                "step_in_epoch": 0,
                "epoch_completed": True,
                "global_step": slot.global_step,
                "model": slot.model.state_dict(),
                "ema": slot.ema_model.state_dict(),
                "optimizer": slot.optimizer.state_dict(),
                "scheduler": slot.scheduler.state_dict(),
                "best_psnr": new_best,
                "val_metrics": val_m,
                "tier": slot.tier,
                "scale": scale,
                "use_prior": slot.use_prior,
                "rng_state": rng_state,
            }
            atomic_torch_save(ckpt_payload, slot.latest_ckpt)
            epoch_sync_rels.append(f"checkpoints/{slot.tag}_latest.pt")
            epoch_sync_rels.append(f"logs/{slot.tag}_metrics.csv")
            if val_m["val_psnr_sr"] > slot.best_psnr:
                slot.best_psnr = val_m["val_psnr_sr"]
                atomic_torch_save(ckpt_payload, slot.best_ckpt)
                epoch_sync_rels.append(f"checkpoints/{slot.tag}_best.pt")

        _safe_sync_gdrive(epoch_sync_rels)
        last_save_time = time.time()


if __name__ == "__main__":
    main()
