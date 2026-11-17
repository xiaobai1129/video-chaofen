"""Stage 3: Train Single-Frame Teacher Assistant (TA-Net, ~1.17M params) on RTX PRO 6000 96G.

Features:
- BF16 mixed precision + large context patches + short temporal window (T=3) for L_temporal
- Auto-resume from checkpoints/ta_x{scale}_latest.pt
- Atomic epoch-end sync to Google Drive via src/gdrive_sync.py
- Val evaluation vs Lanczos3 & AMD FSR 1.0
"""

from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import csv
import shutil
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from client_sdk.baselines.fsr1 import FSR1Baseline, lanczos3_upscale
from research_core.dataset import (
    CodecSRClipDataset,
    V1_PRIOR_DIM,
    V3_PRIOR_DIM,
    default_stream_manifests,
    worker_init_fn,
)
from research_core.losses_distill.losses import (
    CharbonnierLoss,
    EdgeGradientLoss,
    FFTFreqLoss,
    OcclusionTemporalLoss,
)
from research_core.upper_bound.models import TANet
from scripts.eval_protocol.metrics import compute_e_temporal, compute_psnr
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


@torch.no_grad()
def evaluate_ta(
    model: TANet,
    val_loader: DataLoader,
    fsr1: FSR1Baseline,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    psnr_ta, psnr_lanc, psnr_fsr = [], [], []
    etemp_ta, etemp_fsr = [], []

    for batch in val_loader:
        lr = batch["lr"].to(device)        # (B, T, 1, h, w)
        gt = batch["gt"].to(device)        # (B, T, 1, H, W)
        flow = batch["flow"].to(device)    # (B, T-1, 2, H, W)
        mask = batch["valid_mask"].to(device)
        prior = batch["prior"].to(device)
        b, t = lr.shape[:2]

        preds_ta = []
        preds_fsr = []
        for i in range(t):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p_ta = model(lr[:, i], prior).float()
            p_la = lanczos3_upscale(lr[:, i], model.scale)
            p_fs = fsr1(lr[:, i])
            preds_ta.append(p_ta)
            preds_fsr.append(p_fs)

            for bi in range(b):
                gt_u8 = (gt[bi, i, 0].cpu().numpy() * 255.0).round().clip(0, 255)
                psnr_ta.append(compute_psnr((p_ta[bi, 0].cpu().numpy() * 255.0).round().clip(0, 255), gt_u8))
                psnr_lanc.append(compute_psnr((p_la[bi, 0].cpu().numpy() * 255.0).round().clip(0, 255), gt_u8))
                psnr_fsr.append(compute_psnr((p_fs[bi, 0].cpu().numpy() * 255.0).round().clip(0, 255), gt_u8))

        for i in range(1, t):
            etemp_ta.append(compute_e_temporal(preds_ta[i], preds_ta[i - 1], gt[:, i], gt[:, i - 1], flow[:, i - 1], mask[:, i - 1]))
            etemp_fsr.append(compute_e_temporal(preds_fsr[i], preds_fsr[i - 1], gt[:, i], gt[:, i - 1], flow[:, i - 1], mask[:, i - 1]))

    return {
        "val_psnr_ta": sum(psnr_ta) / len(psnr_ta),
        "val_psnr_lanczos": sum(psnr_lanc) / len(psnr_lanc),
        "val_psnr_fsr1": sum(psnr_fsr) / len(psnr_fsr),
        "val_etemp_ta": sum(etemp_ta) / len(etemp_ta),
        "val_etemp_fsr1": sum(etemp_fsr) / len(etemp_fsr),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 3 TA-Net")
    parser.add_argument("--res", default="540p", choices=["540p", "720p"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr-patch", type=int, default=192)
    parser.add_argument("--samples-per-epoch", type=int, default=1600)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--save-every-steps", type=int, default=50, help="Save & sync checkpoint every N steps")
    parser.add_argument("--save-every-sec", type=int, default=120, help="Save & sync checkpoint every T seconds")
    parser.add_argument("--num-workers", type=int, default=8, help="DataLoader worker processes")
    parser.add_argument("--arch-version", default="v1", choices=["v1", "v3"])
    parser.add_argument("--pilot-max-streams", type=int, default=0)
    parser.add_argument("--ckpt-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    parser.add_argument("--log-dir", type=Path, default=PROJECT_ROOT / "logs")
    parser.add_argument("--no-gdrive-sync", action="store_true")
    parser.add_argument("--include-gdrive-cache", action="store_true", help="Include GDrive-symlinked caches in training")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    scale = 2.0 if args.res == "540p" else 1.5
    tag = f"ta_{args.res}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prior_dim = V1_PRIOR_DIM if args.arch_version == "v1" else V3_PRIOR_DIM

    stream_sources = default_stream_manifests(PROJECT_ROOT)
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
        prior_dim=prior_dim,
        pilot_max_streams=args.pilot_max_streams,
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
        prior_dim=prior_dim,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=(3 if args.num_workers > 0 else None),
        multiprocessing_context=("spawn" if args.num_workers > 0 else None),
        worker_init_fn=worker_init_fn,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    model = TANet(
        scale=scale,
        channels=64,
        num_blocks=10,
        use_prior=True,
        prior_dim=prior_dim,
        arch_version=args.arch_version,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    l_char = CharbonnierLoss()
    l_fft = FFTFreqLoss()
    l_edge = EdgeGradientLoss()
    l_temp = OcclusionTemporalLoss()
    fsr1 = FSR1Baseline(scale=scale).to(device)

    ckpt_dir = args.ckpt_dir
    logs_dir = args.log_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = ckpt_dir / f"{tag}_latest.pt"
    best_ckpt = ckpt_dir / f"{tag}_best.pt"
    csv_path = logs_dir / f"{tag}_metrics.csv"

    start_epoch = 1
    resume_step_in_epoch = 0
    global_step = 0
    best_psnr = -1.0
    resumed = False
    if args.resume and latest_ckpt.exists():
        state = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        restore_rng_state(state.get("rng_state"))
        best_psnr = state.get("best_psnr", -1.0)
        global_step = state.get("global_step", 0)
        if state.get("epoch_completed", True):
            start_epoch = state["epoch"] + 1
            resume_step_in_epoch = 0
        else:
            start_epoch = state["epoch"]
            resume_step_in_epoch = state.get("step_in_epoch", 0)
        resumed = True
        print(
            f"[Resume] Loaded {latest_ckpt} at epoch={state['epoch']} step={resume_step_in_epoch} "
            f"completed={state.get('epoch_completed', True)} (best_psnr={best_psnr:.3f})",
            flush=True,
        )

    if not resumed and csv_path.exists():
        arch_dir = logs_dir / "initial_run"
        arch_dir.mkdir(parents=True, exist_ok=True)
        arch_dst = arch_dir / csv_path.name
        if arch_dst.exists():
            arch_dst = arch_dir / f"{csv_path.stem}_{int(time.time())}.csv"
        shutil.move(str(csv_path), str(arch_dst))

    if not csv_path.exists():
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_psnr_ta", "val_psnr_fsr1", "val_psnr_lanczos", "val_etemp_ta", "val_etemp_fsr1", "epoch_sec", "max_vram_gb"])

    last_save_time = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        t_start = time.time()
        model.train()
        total_loss = 0.0
        steps_ran = 0
        torch.cuda.reset_peak_memory_stats(device)

        skip_steps = resume_step_in_epoch if epoch == start_epoch else 0
        for step, batch in enumerate(train_loader, 1):
            if step <= skip_steps:
                continue
            lr = batch["lr"].to(device, non_blocking=True)
            gt = batch["gt"].to(device, non_blocking=True)
            flow = batch["flow"].to(device, non_blocking=True)
            mask = batch["valid_mask"].to(device, non_blocking=True)
            prior = batch["prior"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            preds = []
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for i in range(lr.shape[1]):
                    preds.append(model(lr[:, i], prior))
                pred_seq = torch.stack(preds, dim=1)
                loss = l_char(pred_seq, gt) + 0.05 * l_fft(pred_seq.flatten(0, 1), gt.flatten(0, 1)) + 0.1 * l_edge(pred_seq.flatten(0, 1), gt.flatten(0, 1))
                # Temporal warping loss across adjacent frames
                lt = 0.0
                for i in range(1, lr.shape[1]):
                    lt = lt + l_temp(preds[i], preds[i - 1], gt[:, i], gt[:, i - 1], flow[:, i - 1], mask[:, i - 1])
                loss = loss + 0.25 * (lt / max(1, lr.shape[1] - 1))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            steps_ran += 1
            global_step += 1

            now = time.time()
            if step < len(train_loader) and (
                (args.save_every_steps > 0 and step % args.save_every_steps == 0)
                or (now - last_save_time >= args.save_every_sec)
            ):
                mid_payload = {
                    "epoch": epoch,
                    "step_in_epoch": step,
                    "epoch_completed": False,
                    "global_step": global_step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_psnr": best_psnr,
                    "arch_version": args.arch_version,
                    "prior_dim": prior_dim,
                    "scale": scale,
                    "rng_state": capture_rng_state(),
                }
                atomic_torch_save(mid_payload, latest_ckpt)
                if not args.no_gdrive_sync:
                    _safe_sync_gdrive([f"checkpoints/{tag}_latest.pt"])
                last_save_time = now

        resume_step_in_epoch = 0
        scheduler.step()
        avg_loss = total_loss / max(1, steps_ran)
        val_metrics = evaluate_ta(model, val_loader, fsr1, device)
        elapsed = time.time() - t_start
        vram_gb = torch.cuda.max_memory_reserved(device) / (1024**3)

        print(
            f"[TA-{args.res}] Ep {epoch:03d}/{args.epochs} | loss={avg_loss:.4f} | "
            f"TA={val_metrics['val_psnr_ta']:.3f}dB vs FSR1={val_metrics['val_psnr_fsr1']:.3f}dB vs Lanc={val_metrics['val_psnr_lanczos']:.3f}dB | "
            f"Etemp={val_metrics['val_etemp_ta']:.5f} | {elapsed:.1f}s | VRAM={vram_gb:.2f}GB",
            flush=True,
        )

        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch,
                round(avg_loss, 6),
                round(val_metrics["val_psnr_ta"], 4),
                round(val_metrics["val_psnr_fsr1"], 4),
                round(val_metrics["val_psnr_lanczos"], 4),
                round(val_metrics["val_etemp_ta"], 6),
                round(val_metrics["val_etemp_fsr1"], 6),
                round(elapsed, 2),
                round(vram_gb, 2),
            ])

        ckpt_payload = {
            "epoch": epoch,
            "step_in_epoch": 0,
            "epoch_completed": True,
            "global_step": global_step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_psnr": max(best_psnr, val_metrics["val_psnr_ta"]),
            "val_metrics": val_metrics,
            "arch_version": args.arch_version,
            "prior_dim": prior_dim,
            "scale": scale,
            "rng_state": capture_rng_state(),
        }
        atomic_torch_save(ckpt_payload, latest_ckpt)
        extra_sync = [f"checkpoints/{tag}_latest.pt", f"logs/{tag}_metrics.csv"]
        if val_metrics["val_psnr_ta"] > best_psnr:
            best_psnr = val_metrics["val_psnr_ta"]
            atomic_torch_save(ckpt_payload, best_ckpt)
            extra_sync.append(f"checkpoints/{tag}_best.pt")

        if not args.no_gdrive_sync:
            _safe_sync_gdrive(extra_sync)
        last_save_time = time.time()


if __name__ == "__main__":
    main()
