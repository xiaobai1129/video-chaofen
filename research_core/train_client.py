"""Stage 4: Train Client-L / Client-S / Client-P Edge Models (x2 and x1.5).

Features:
- EMA (decay=0.999)
- Two-phase loss: Phase A fidelity (Charbonnier + FFT) -> Phase B (+ Edge + Occlusion L_temporal + optional TA distillation)
- Prior ablation support (--use-prior / --no-prior)
- Auto-resume + epoch-end atomic Google Drive sync + RepConv3x3 folding check
"""

from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import copy
import csv
import shutil
import time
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


def _safe_sync_gdrive(extra_rel_paths: list[str]) -> None:
    try:
        sync_epoch_to_gdrive(PROJECT_ROOT, extra_rel_paths=extra_rel_paths)
    except Exception as exc:
        print(f"[WARN] GDrive sync skipped due to transient error: {exc}", flush=True)


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, step: int, decay: float = 0.999) -> None:
    eff_decay = min(decay, (1.0 + step) / (10.0 + step))
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(eff_decay).add_(p.data, alpha=1.0 - eff_decay)


@torch.no_grad()
def evaluate_client(
    model: torch.nn.Module,
    val_loader: DataLoader,
    fsr1: FSR1Baseline,
    device: torch.device,
    compute_vmaf: bool = False,
) -> dict[str, float]:
    model.eval()
    psnr_sr, psnr_lanc, psnr_fsr = [], [], []
    etemp_sr, etemp_fsr = [], []
    vmaf_neg_sr, vmaf_neg_fsr, vmaf_neg_lanc = [], [], []

    for batch_idx, batch in enumerate(val_loader):
        lr = batch["lr"].to(device)
        gt = batch["gt"].to(device)
        flow = batch["flow"].to(device)
        mask = batch["valid_mask"].to(device)
        prior = batch["prior"].to(device)
        b, t = lr.shape[:2]

        preds_sr, preds_fsr, preds_lanc = [], [], []
        for i in range(t):
            p_sr = model(lr[:, i], prior)
            p_la = lanczos3_upscale(lr[:, i], model.scale)
            p_fs = fsr1(lr[:, i])
            preds_sr.append(p_sr)
            preds_lanc.append(p_la)
            preds_fsr.append(p_fs)

            for bi in range(b):
                gt_u8 = (gt[bi, i, 0].cpu().numpy() * 255.0).round().clip(0, 255)
                psnr_sr.append(compute_psnr((p_sr[bi, 0].cpu().numpy() * 255.0).round().clip(0, 255), gt_u8))
                psnr_lanc.append(compute_psnr((p_la[bi, 0].cpu().numpy() * 255.0).round().clip(0, 255), gt_u8))
                psnr_fsr.append(compute_psnr((p_fs[bi, 0].cpu().numpy() * 255.0).round().clip(0, 255), gt_u8))

        for i in range(1, t):
            etemp_sr.append(compute_e_temporal(preds_sr[i], preds_sr[i - 1], gt[:, i], gt[:, i - 1], flow[:, i - 1], mask[:, i - 1]))
            etemp_fsr.append(compute_e_temporal(preds_fsr[i], preds_fsr[i - 1], gt[:, i], gt[:, i - 1], flow[:, i - 1], mask[:, i - 1]))

        # Subsample VMAF on representative val clips (every 4th stream) for fast epoch checks
        if compute_vmaf and batch_idx % 4 == 0:
            gt_stack = (gt[0, :, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype("uint8")
            sr_stack = (torch.stack(preds_sr, dim=1)[0, :, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype("uint8")
            fs_stack = (torch.stack(preds_fsr, dim=1)[0, :, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype("uint8")
            la_stack = (torch.stack(preds_lanc, dim=1)[0, :, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype("uint8")
            h, w = gt_stack.shape[-2:]
            try:
                vmaf_neg_sr.append(run_vmaf_y4m(gt_stack, sr_stack, w, h)["vmaf_neg"])
                vmaf_neg_fsr.append(run_vmaf_y4m(gt_stack, fs_stack, w, h)["vmaf_neg"])
                vmaf_neg_lanc.append(run_vmaf_y4m(gt_stack, la_stack, w, h)["vmaf_neg"])
            except Exception as exc:
                print(f"[WARN] VMAF eval failed on batch {batch_idx}: {exc}", flush=True)

    out = {
        "val_psnr_sr": sum(psnr_sr) / len(psnr_sr),
        "val_psnr_fsr1": sum(psnr_fsr) / len(psnr_fsr),
        "val_psnr_lanczos": sum(psnr_lanc) / len(psnr_lanc),
        "val_etemp_sr": sum(etemp_sr) / len(etemp_sr),
        "val_etemp_fsr1": sum(etemp_fsr) / len(etemp_fsr),
    }
    if vmaf_neg_sr:
        out["val_vmaf_neg_sr"] = sum(vmaf_neg_sr) / len(vmaf_neg_sr)
        out["val_vmaf_neg_fsr1"] = sum(vmaf_neg_fsr) / len(vmaf_neg_fsr)
        out["val_vmaf_neg_lanczos"] = sum(vmaf_neg_lanc) / len(vmaf_neg_lanc)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Client-L/S/P models")
    parser.add_argument("--tier", default="S", choices=["L", "S", "P"])
    parser.add_argument("--res", default="540p", choices=["540p", "720p"])
    parser.add_argument("--no-prior", action="store_true")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr-patch", type=int, default=128)
    parser.add_argument("--samples-per-epoch", type=int, default=3200)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--ta-ckpt", type=Path, default=None, help="Optional TA-Net checkpoint for Stage 4 distillation")
    parser.add_argument("--vmaf-every", type=int, default=5)
    parser.add_argument("--save-every-steps", type=int, default=50, help="Save & sync checkpoint every N steps")
    parser.add_argument("--save-every-sec", type=int, default=120, help="Save & sync checkpoint every T seconds")
    parser.add_argument("--num-workers", type=int, default=6, help="DataLoader worker processes")
    parser.add_argument("--include-gdrive-cache", action="store_true", help="Include GDrive-symlinked caches in training")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    scale = 2.0 if args.res == "540p" else 1.5
    use_prior = not args.no_prior
    tag = f"client_{args.tier}_{args.res}_{'prior' if use_prior else 'noprior'}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=(2 if args.num_workers > 0 else None),
        multiprocessing_context=("spawn" if args.num_workers > 0 else None),
        worker_init_fn=worker_init_fn,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    model = build_client_model(tier=args.tier, scale=scale, use_prior=use_prior).to(device)
    ema_model = copy.deepcopy(model).eval()
    stats = count_params_and_macs(model, 540 if args.res == "540p" else 720, 960 if args.res == "540p" else 1280)
    print(f"[{tag}] Train-mode params={stats['params_k']}K | MACs={stats['gmacs']} GMACs", flush=True)

    teacher = None
    if args.ta_ckpt and args.ta_ckpt.exists():
        teacher = TANet(scale=scale, channels=64, num_blocks=10, use_prior=True).to(device).eval()
        t_state = torch.load(args.ta_ckpt, map_location=device, weights_only=False)
        teacher.load_state_dict(t_state["model"])
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"[{tag}] Loaded TA-Net teacher from {args.ta_ckpt}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    l_char = CharbonnierLoss()
    l_fft = FFTFreqLoss()
    l_edge = EdgeGradientLoss()
    l_temp = OcclusionTemporalLoss()
    l_dist = ConfidenceWeightedDistillLoss(alpha=15.0)
    fsr1 = FSR1Baseline(scale=scale).to(device)

    ckpt_dir = PROJECT_ROOT / "checkpoints"
    logs_dir = PROJECT_ROOT / "logs"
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
        ema_model.load_state_dict(state["ema"])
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
            f"[Resume] {latest_ckpt} at epoch={state['epoch']} step={resume_step_in_epoch} "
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
            csv.writer(f).writerow([
                "epoch", "phase", "train_loss", "val_psnr_sr", "val_psnr_fsr1", "val_psnr_lanczos",
                "val_etemp_sr", "val_etemp_fsr1", "val_vmaf_neg_sr", "val_vmaf_neg_fsr1", "epoch_sec", "max_vram_gb",
            ])

    phase_b_start = max(1, args.epochs // 3)
    last_save_time = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        t_start = time.time()
        model.train()
        total_loss = 0.0
        steps_ran = 0
        phase = "B" if epoch >= phase_b_start else "A"
        torch.cuda.reset_peak_memory_stats(device)

        skip_steps = resume_step_in_epoch if epoch == start_epoch else 0
        for step, batch in enumerate(train_loader, 1):
            if step <= skip_steps:
                continue
            lr = batch["lr"].to(device, non_blocking=True)
            gt = batch["gt"].to(device, non_blocking=True)
            flow = batch["flow"].to(device, non_blocking=True)
            mask = batch["valid_mask"].to(device, non_blocking=True)
            prior = batch["prior"].to(device, non_blocking=True) if use_prior else None

            optimizer.zero_grad(set_to_none=True)
            preds = []
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for i in range(lr.shape[1]):
                    preds.append(model(lr[:, i], prior))
                pred_seq = torch.stack(preds, dim=1)
                loss = l_char(pred_seq, gt) + 0.05 * l_fft(pred_seq.flatten(0, 1), gt.flatten(0, 1))

                if phase == "B":
                    loss = loss + 0.1 * l_edge(pred_seq.flatten(0, 1), gt.flatten(0, 1))
                    lt = 0.0
                    for i in range(1, lr.shape[1]):
                        lt = lt + l_temp(preds[i], preds[i - 1], gt[:, i], gt[:, i - 1], flow[:, i - 1], mask[:, i - 1])
                    loss = loss + 0.25 * (lt / max(1, lr.shape[1] - 1))

                if teacher is not None:
                    with torch.no_grad():
                        t_prior_full = batch["prior"].to(device, non_blocking=True)
                        t_bs = lr.shape[0]
                        t_mb = 64
                        t_preds = []
                        for i in range(lr.shape[1]):
                            if t_bs <= t_mb:
                                t_preds.append(teacher(lr[:, i], t_prior_full))
                            else:
                                chunks = [
                                    teacher(lr[s : s + t_mb, i], t_prior_full[s : s + t_mb])
                                    for s in range(0, t_bs, t_mb)
                                ]
                                t_preds.append(torch.cat(chunks, dim=0))
                        t_seq = torch.stack(t_preds, dim=1)
                    loss = loss + 0.35 * l_dist(pred_seq, t_seq, gt)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            global_step += 1
            update_ema(ema_model, model, step=global_step, decay=0.999)
            total_loss += float(loss.item())
            steps_ran += 1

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
                    "ema": ema_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_psnr": best_psnr,
                    "tier": args.tier,
                    "scale": scale,
                    "use_prior": use_prior,
                    "rng_state": capture_rng_state(),
                }
                atomic_torch_save(mid_payload, latest_ckpt)
                _safe_sync_gdrive([f"checkpoints/{tag}_latest.pt"])
                last_save_time = now

        resume_step_in_epoch = 0
        scheduler.step()
        avg_loss = total_loss / max(1, steps_ran)
        do_vmaf = (epoch % args.vmaf_every == 0) or (epoch == args.epochs) or (epoch == start_epoch)
        val_m = evaluate_client(ema_model, val_loader, fsr1, device, compute_vmaf=do_vmaf)
        elapsed = time.time() - t_start
        vram_gb = torch.cuda.max_memory_reserved(device) / (1024**3)

        vmaf_str = ""
        if "val_vmaf_neg_sr" in val_m:
            vmaf_str = f" | VMAF-NEG={val_m['val_vmaf_neg_sr']:.2f} vs FSR1={val_m['val_vmaf_neg_fsr1']:.2f}"

        print(
            f"[{tag}] Ep {epoch:03d}/{args.epochs} (Ph-{phase}) | loss={avg_loss:.4f} | "
            f"PSNR={val_m['val_psnr_sr']:.3f}dB vs FSR1={val_m['val_psnr_fsr1']:.3f}dB vs Lanc={val_m['val_psnr_lanczos']:.3f}dB | "
            f"Etemp={val_m['val_etemp_sr']:.5f}{vmaf_str} | {elapsed:.1f}s | VRAM={vram_gb:.2f}GB",
            flush=True,
        )

        with open(csv_path, "a", newline="", encoding="utf-8") as f:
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

        ckpt_payload = {
            "epoch": epoch,
            "step_in_epoch": 0,
            "epoch_completed": True,
            "global_step": global_step,
            "model": model.state_dict(),
            "ema": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_psnr": max(best_psnr, val_m["val_psnr_sr"]),
            "val_metrics": val_m,
            "tier": args.tier,
            "scale": scale,
            "use_prior": use_prior,
            "rng_state": capture_rng_state(),
        }
        atomic_torch_save(ckpt_payload, latest_ckpt)
        extra_sync = [f"checkpoints/{tag}_latest.pt", f"logs/{tag}_metrics.csv"]
        if val_m["val_psnr_sr"] > best_psnr:
            best_psnr = val_m["val_psnr_sr"]
            atomic_torch_save(ckpt_payload, best_ckpt)
            extra_sync.append(f"checkpoints/{tag}_best.pt")

        _safe_sync_gdrive(extra_sync)
        last_save_time = time.time()


if __name__ == "__main__":
    main()
