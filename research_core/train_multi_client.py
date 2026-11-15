"""Stage 4 (v2.0): Shared-Teacher Multi-Student Joint Distillation (Idea #001).

Eliminates 3/4 redundant video decoding and 3/4 redundant TA-Net teacher forward passes
by running one DataLoader and one TA-Net forward per step, then optimizing an arbitrary
list of independent student models (e.g. Client-S prior/noprior, Client-L, Client-P)
on the identical batch with independent optimizers, schedulers, EMAs, and checkpoints.

Features:
- Single spawn DataLoader with capped worker CPU threads + shared /dev/shm mmap pool
- Single TA-Net bfloat16 micro-batched no_grad forward shared across all students
- Heterogeneous sub-batch gradient accumulation (e.g., Client-P sub_batch=112 at batch=224)
- Deduplicated validation baselines (Lanczos3 & FSR 1.0 PSNR/E_temp/VMAF-NEG cached across epochs)
- 100% backward-compatible checkpoint & CSV formats with research_core/train_client.py
- Built-in Phase A & Phase B micro-benchmark mode (--benchmark-steps)
"""

from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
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
from research_core.dataset import CodecSRClipDataset, worker_init_fn
from research_core.losses_distill.losses import (
    CharbonnierLoss,
    ConfidenceWeightedDistillLoss,
    EdgeGradientLoss,
    FFTFreqLoss,
    OcclusionTemporalLoss,
)
from research_core.upper_bound.models import TANet
from scripts.eval_protocol.metrics import compute_e_temporal, compute_psnr, run_vmaf_y4m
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
    eff_decay = min(decay, (1.0 + step) / (10.0 + step))
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(eff_decay).add_(p.data, alpha=1.0 - eff_decay)


@dataclass
class StudentSlot:
    tag: str
    tier: str
    use_prior: bool
    sub_batch: int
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
    """Evaluate all active students in one val pass, caching Lanczos3 & FSR1 baselines across epochs."""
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

    for batch_idx, batch in enumerate(val_loader):
        lr = batch["lr"].to(device, non_blocking=True)
        gt = batch["gt"].to(device, non_blocking=True)
        flow = batch["flow"].to(device, non_blocking=True)
        mask = batch["valid_mask"].to(device, non_blocking=True)
        prior_full = batch["prior"].to(device, non_blocking=True)
        b, t = lr.shape[:2]

        gt_u8_seq = (gt[:, :, 0].cpu().numpy() * 255.0).round().clip(0, 255)
        run_vmaf_clip = compute_vmaf and (batch_idx % 4 == 0)

        if need_base_fast or (need_base_vmaf and run_vmaf_clip):
            preds_fsr, preds_lanc = [], []
            for i in range(t):
                preds_lanc.append(lanczos3_upscale(lr[:, i], scale))
                preds_fsr.append(fsr1(lr[:, i]))

            if need_base_fast:
                la_np = (torch.stack(preds_lanc, dim=1)[:, :, 0].cpu().numpy() * 255.0).round().clip(0, 255)
                fs_np = (torch.stack(preds_fsr, dim=1)[:, :, 0].cpu().numpy() * 255.0).round().clip(0, 255)
                for bi in range(b):
                    for i in range(t):
                        psnr_lanc.append(compute_psnr(la_np[bi, i], gt_u8_seq[bi, i]))
                        psnr_fsr.append(compute_psnr(fs_np[bi, i], gt_u8_seq[bi, i]))
                for i in range(1, t):
                    etemp_fsr.append(
                        compute_e_temporal(preds_fsr[i], preds_fsr[i - 1], gt[:, i], gt[:, i - 1], flow[:, i - 1], mask[:, i - 1])
                    )

            if need_base_vmaf and run_vmaf_clip:
                gt_stack = gt_u8_seq[0].astype("uint8")
                fs_stack = (torch.stack(preds_fsr, dim=1)[0, :, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype("uint8")
                la_stack = (torch.stack(preds_lanc, dim=1)[0, :, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype("uint8")
                h, w = gt_stack.shape[-2:]
                try:
                    vmaf_fsr.append(run_vmaf_y4m(gt_stack, fs_stack, w, h, threads=vmaf_threads)["vmaf_neg"])
                    vmaf_lanc.append(run_vmaf_y4m(gt_stack, la_stack, w, h, threads=vmaf_threads)["vmaf_neg"])
                except Exception as exc:
                    print(f"[WARN] Baseline VMAF eval failed on batch {batch_idx}: {exc}", flush=True)

        gt_stack_u8 = gt_u8_seq[0].astype("uint8") if run_vmaf_clip else None
        for slot in slots:
            s_prior = prior_full if slot.use_prior else None
            preds_sr = [slot.ema_model(lr[:, i], s_prior) for i in range(t)]
            sr_seq_np = (torch.stack(preds_sr, dim=1)[:, :, 0].cpu().numpy() * 255.0).round().clip(0, 255)

            for bi in range(b):
                for i in range(t):
                    psnr_sr[slot.tag].append(compute_psnr(sr_seq_np[bi, i], gt_u8_seq[bi, i]))

            for i in range(1, t):
                etemp_sr[slot.tag].append(
                    compute_e_temporal(preds_sr[i], preds_sr[i - 1], gt[:, i], gt[:, i - 1], flow[:, i - 1], mask[:, i - 1])
                )

            if run_vmaf_clip and gt_stack_u8 is not None:
                sr_stack = sr_seq_np[0].astype("uint8")
                h, w = gt_stack_u8.shape[-2:]
                try:
                    vmaf_sr[slot.tag].append(
                        run_vmaf_y4m(gt_stack_u8, sr_stack, w, h, threads=vmaf_threads)["vmaf_neg"]
                    )
                except Exception as exc:
                    print(f"[WARN] VMAF eval failed for {slot.tag} on batch {batch_idx}: {exc}", flush=True)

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


def run_shared_step(
    batch: dict[str, torch.Tensor],
    step_slots: list[StudentSlot],
    teacher: torch.nn.Module | None,
    teacher_chunk: int,
    phase: str,
    device: torch.device,
    l_char: CharbonnierLoss,
    l_fft: FFTFreqLoss,
    l_edge: EdgeGradientLoss,
    l_temp: OcclusionTemporalLoss,
    l_dist: ConfidenceWeightedDistillLoss,
) -> dict[str, float]:
    """Transfer batch once, run TA-Net once, and optimize all step_slots independently."""
    lr = batch["lr"].to(device, non_blocking=True)
    gt = batch["gt"].to(device, non_blocking=True)
    flow = batch["flow"].to(device, non_blocking=True)
    mask = batch["valid_mask"].to(device, non_blocking=True)
    prior_full = batch["prior"].to(device, non_blocking=True)
    b_total, t_len = lr.shape[:2]

    t_seq = None
    if teacher is not None:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t_mb = max(1, teacher_chunk)
            t_preds = []
            for i in range(t_len):
                if b_total <= t_mb:
                    t_preds.append(teacher(lr[:, i], prior_full))
                else:
                    chunks = [
                        teacher(lr[s : s + t_mb, i], prior_full[s : s + t_mb])
                        for s in range(0, b_total, t_mb)
                    ]
                    t_preds.append(torch.cat(chunks, dim=0))
            t_seq = torch.stack(t_preds, dim=1)

    step_losses: dict[str, float] = {}
    for slot in step_slots:
        slot.optimizer.zero_grad(set_to_none=True)
        s_prior_full = prior_full if slot.use_prior else None
        eff_sub = slot.sub_batch if (0 < slot.sub_batch < b_total) else b_total
        step_loss_val = 0.0

        for s_idx in range(0, b_total, eff_sub):
            e_idx = min(b_total, s_idx + eff_sub)
            w_chunk = float(e_idx - s_idx) / float(b_total)
            lr_c = lr[s_idx:e_idx]
            gt_c = gt[s_idx:e_idx]
            prior_c = s_prior_full[s_idx:e_idx] if s_prior_full is not None else None

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                preds_c = [slot.model(lr_c[:, i], prior_c) for i in range(t_len)]
                pred_seq_c = torch.stack(preds_c, dim=1)
                loss_c = l_char(pred_seq_c, gt_c) + 0.05 * l_fft(pred_seq_c.flatten(0, 1), gt_c.flatten(0, 1))

                if phase == "B":
                    loss_c = loss_c + 0.1 * l_edge(pred_seq_c.flatten(0, 1), gt_c.flatten(0, 1))
                    flow_c = flow[s_idx:e_idx]
                    mask_c = mask[s_idx:e_idx]
                    lt = 0.0
                    for i in range(1, t_len):
                        lt = lt + l_temp(
                            preds_c[i],
                            preds_c[i - 1],
                            gt_c[:, i],
                            gt_c[:, i - 1],
                            flow_c[:, i - 1],
                            mask_c[:, i - 1],
                        )
                    loss_c = loss_c + 0.25 * (lt / max(1, t_len - 1))

                if t_seq is not None:
                    loss_c = loss_c + 0.35 * l_dist(pred_seq_c, t_seq[s_idx:e_idx], gt_c)

            if not torch.isfinite(loss_c):
                raise RuntimeError(f"Non-finite loss for {slot.tag} in phase {phase}: {loss_c.item()}")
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
    l_temp: OcclusionTemporalLoss,
    l_dist: ConfidenceWeightedDistillLoss,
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
                l_temp=l_temp,
                l_dist=l_dist,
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
    parser = argparse.ArgumentParser(description="Shared-Teacher Multi-Student Stage 4 Distillation (Idea #001)")
    parser.add_argument(
        "--students",
        default="S:prior,S:noprior,L:noprior,P:prior",
        help="Comma-separated TIER:prior|noprior list",
    )
    parser.add_argument("--res", default="540p", choices=["540p", "720p"])
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=224)
    parser.add_argument("--p-sub-batch", type=int, default=112, help="Micro-batch size for Client-P grad accumulation (0=disabled)")
    parser.add_argument("--teacher-chunk", type=int, default=64, help="TA-Net micro-batch size under torch.no_grad()")
    parser.add_argument("--lr-patch", type=int, default=192)
    parser.add_argument("--samples-per-epoch", type=int, default=17920)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--ta-ckpt", type=Path, default=PROJECT_ROOT / "checkpoints" / "ta_540p_best.pt")
    parser.add_argument("--vmaf-every", type=int, default=10)
    parser.add_argument("--vmaf-threads", type=int, default=12)
    parser.add_argument("--save-every-steps", type=int, default=25, help="Save & sync checkpoints every N steps")
    parser.add_argument("--save-every-sec", type=int, default=120, help="Save & sync checkpoints every T seconds")
    parser.add_argument("--log-every-steps", type=int, default=10, help="Print step progress every K steps")
    parser.add_argument("--num-workers", type=int, default=10, help="Single DataLoader worker processes")
    parser.add_argument("--include-gdrive-cache", action="store_true", help="Include GDrive-symlinked caches in training")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--benchmark-steps", type=int, default=0, help="If >0, run Phase A/B timing & VRAM dry-run and exit")
    args = parser.parse_args()

    scale = 2.0 if args.res == "540p" else 1.5
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
        prefetch_factor=(2 if use_train_workers else None),
        multiprocessing_context=("spawn" if use_train_workers else None),
        worker_init_fn=(_multi_worker_init_fn if use_train_workers else None),
    )

    val_workers = 2 if use_train_workers else 0
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=val_workers,
        pin_memory=True,
        persistent_workers=(val_workers > 0),
        prefetch_factor=(2 if val_workers > 0 else None),
        multiprocessing_context=("spawn" if val_workers > 0 else None),
        worker_init_fn=(_multi_worker_init_fn if val_workers > 0 else None),
    )

    teacher = None
    if args.ta_ckpt is not None:
        if not args.ta_ckpt.exists():
            raise FileNotFoundError(f"TA-Net teacher checkpoint not found: {args.ta_ckpt}")
        teacher = TANet(scale=scale, channels=64, num_blocks=10, use_prior=True).to(device).eval()
        t_state = torch.load(args.ta_ckpt, map_location=device, weights_only=False)
        teacher.load_state_dict(t_state["model"])
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"[MultiStage4] Loaded shared TA-Net teacher from {args.ta_ckpt} (chunk={args.teacher_chunk})", flush=True)

    ckpt_dir = PROJECT_ROOT / "checkpoints"
    logs_dir = PROJECT_ROOT / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    h_in = 540 if args.res == "540p" else 720
    w_in = 960 if args.res == "540p" else 1280

    slots: list[StudentSlot] = []
    for tier, use_prior, sub_bs, tag in specs:
        model = build_client_model(tier=tier, scale=scale, use_prior=use_prior).to(device)
        ema_model = copy.deepcopy(model).eval()
        stats = count_params_and_macs(model, h_in, w_in)
        sub_label = sub_bs if sub_bs > 0 else args.batch_size
        print(
            f"[{tag}] Train-mode params={stats['params_k']}K | MACs={stats['gmacs']} GMACs | "
            f"sub_batch={sub_label}/{args.batch_size}",
            flush=True,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
        slots.append(
            StudentSlot(
                tag=tag,
                tier=tier,
                use_prior=use_prior,
                sub_batch=sub_bs,
                model=model,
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
    l_temp = OcclusionTemporalLoss()
    l_dist = ConfidenceWeightedDistillLoss(alpha=15.0)
    fsr1 = FSR1Baseline(scale=scale).to(device)

    if args.benchmark_steps > 0:
        run_benchmark(
            slots=slots,
            train_loader=train_loader,
            teacher=teacher,
            teacher_chunk=args.teacher_chunk,
            device=device,
            bench_steps=args.benchmark_steps,
            l_char=l_char,
            l_fft=l_fft,
            l_edge=l_edge,
            l_temp=l_temp,
            l_dist=l_dist,
        )
        return

    rng_restored = False
    for slot in slots:
        if args.resume and slot.latest_ckpt.exists():
            state = torch.load(slot.latest_ckpt, map_location=device, weights_only=False)
            slot.model.load_state_dict(state["model"])
            slot.ema_model.load_state_dict(state["ema"])
            slot.optimizer.load_state_dict(state["optimizer"])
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
                teacher=teacher,
                teacher_chunk=args.teacher_chunk,
                phase=phase,
                device=device,
                l_char=l_char,
                l_fft=l_fft,
                l_edge=l_edge,
                l_temp=l_temp,
                l_dist=l_dist,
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
                (args.save_every_steps > 0 and step % args.save_every_steps == 0)
                or (now - last_save_time >= args.save_every_sec)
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
                last_save_time = now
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
        vram_gb = torch.cuda.max_memory_reserved(device) / (1024**3)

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
