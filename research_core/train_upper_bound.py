"""Stage 3b: Train Bidirectional Multi-Frame Upper-Bound Teacher (Idea #308 & #317).

Features:
- Soft-splat inverted RAFT backward propagation + forward propagation over T=7 frames
- Per-frame relative log packet-size ratio r_t from av.Packet.size (I/P/B texture-borrowing guide)
- 7D stream prior conditioning + D4 dihedral augmentation with exact flow transformation
- Strict-FP32 Charbonnier + PhaseAwareFFTLoss + MultiHopTemporalLoss (dt=1, 2, 4)
- Saves checkpoints/ub_{res}_{best,latest}.pt compatible with shared distillation in Stage 4
"""

from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import csv
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import av
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from client_sdk.baselines.fsr1 import FSR1Baseline, lanczos3_upscale
from research_core.client_archs.models import apply_d4_flow, apply_d4_tensor
from research_core.dataset import (
    CodecSRClipDataset,
    V3_PRIOR_DIM,
    compute_stratified_stream_weights,
    default_stream_manifests,
    worker_init_fn,
)
from research_core.losses_distill.losses import (
    CharbonnierLoss,
    DifferentiableVIFNegLoss,
    MultiHopTemporalLoss,
    PhaseAwareFFTLoss,
)
from research_core.upper_bound.models import UpperBoundMultiFrameNet
from scripts.eval_protocol.metrics import compute_e_temporal, compute_psnr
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


def extract_display_rel_packet_bits(mp4_path: str | Path, max_frames: int = 120) -> list[float]:
    """Read display-ordered per-frame log packet-size ratios r_t = log(bytes_t / mean_bytes)."""
    pairs: list[tuple[int, int]] = []
    try:
        with av.open(str(mp4_path)) as container:
            vstream = container.streams.video[0]
            for idx, pkt in enumerate(container.demux(vstream)):
                if pkt.size <= 0:
                    continue
                pts = int(pkt.pts) if pkt.pts is not None else idx
                pairs.append((pts, int(pkt.size)))
                if len(pairs) >= max_frames + 8:
                    break
    except Exception:
        return [0.0] * max_frames
    if not pairs:
        return [0.0] * max_frames
    pairs.sort(key=lambda x: x[0])
    sizes = [float(max(1, sz)) for _, sz in pairs[:max_frames]]
    mean_sz = sum(sizes) / max(1, len(sizes))
    return [float(min(2.0, max(-2.0, math.log(sz / max(mean_sz, 1.0))))) for sz in sizes]


class UpperBoundPacketDataset(Dataset):
    """Wraps CodecSRClipDataset to attach per-frame relative packet-size ratios r_t."""

    def __init__(self, base_ds: CodecSRClipDataset):
        self.base_ds = base_ds
        self.clip_len = base_ds.clip_len
        self.pkt_cache: dict[str, list[float]] = {}
        # Pre-index unique encoded paths on main process if fast/small, else lazy-cache per worker
        if len(base_ds.streams) <= 200:
            for s in base_ds.streams:
                ep = s["encoded_path"]
                if ep not in self.pkt_cache:
                    self.pkt_cache[ep] = extract_display_rel_packet_bits(ep, max_frames=base_ds.max_frames)

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.base_ds[idx]
        ep = str(item["encoded_path"])
        if ep not in self.pkt_cache:
            self.pkt_cache[ep] = extract_display_rel_packet_bits(ep, max_frames=self.base_ds.max_frames)
        ratios = self.pkt_cache[ep]
        t0 = int(item["t0"])
        win = [ratios[min(t0 + k, len(ratios) - 1)] for k in range(self.clip_len)]
        item["frame_rel_bits"] = torch.tensor(win, dtype=torch.float32)
        return item


@torch.no_grad()
def evaluate_ub(
    model: UpperBoundMultiFrameNet,
    val_loader: DataLoader,
    fsr1: FSR1Baseline,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    psnr_ub, psnr_lanc, psnr_fsr = [], [], []
    etemp_ub, etemp_fsr = [], []

    for batch in val_loader:
        lr = batch["lr"].to(device)
        gt = batch["gt"].to(device)
        flow = batch["flow"].to(device)
        mask = batch["valid_mask"].to(device)
        prior = batch["prior"].to(device)
        rbits = batch["frame_rel_bits"].to(device)
        b, t = lr.shape[:2]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred_seq = model(lr, flows_to_prev=flow, valid_masks=mask, prior=prior, frame_rel_bits=rbits).float()

        preds_fsr = []
        for i in range(t):
            p_ub = pred_seq[:, i]
            p_la = lanczos3_upscale(lr[:, i], model.scale)
            p_fs = fsr1(lr[:, i])
            preds_fsr.append(p_fs)
            for bi in range(b):
                gt_u8 = (gt[bi, i, 0].cpu().numpy() * 255.0).round().clip(0, 255)
                psnr_ub.append(compute_psnr((p_ub[bi, 0].cpu().numpy() * 255.0).round().clip(0, 255), gt_u8))
                psnr_lanc.append(compute_psnr((p_la[bi, 0].cpu().numpy() * 255.0).round().clip(0, 255), gt_u8))
                psnr_fsr.append(compute_psnr((p_fs[bi, 0].cpu().numpy() * 255.0).round().clip(0, 255), gt_u8))

        for i in range(1, t):
            etemp_ub.append(compute_e_temporal(pred_seq[:, i], pred_seq[:, i - 1], gt[:, i], gt[:, i - 1], flow[:, i - 1], mask[:, i - 1]))
            etemp_fsr.append(compute_e_temporal(preds_fsr[i], preds_fsr[i - 1], gt[:, i], gt[:, i - 1], flow[:, i - 1], mask[:, i - 1]))

    return {
        "val_psnr_ub": sum(psnr_ub) / len(psnr_ub),
        "val_psnr_lanczos": sum(psnr_lanc) / len(psnr_lanc),
        "val_psnr_fsr1": sum(psnr_fsr) / len(psnr_fsr),
        "val_etemp_ub": sum(etemp_ub) / len(etemp_ub),
        "val_etemp_fsr1": sum(etemp_fsr) / len(etemp_fsr),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 3b Multi-Frame UpperBound Teacher")
    parser.add_argument("--res", default="540p", choices=["540p", "720p"])
    parser.add_argument("--clip-len", type=int, default=7)
    parser.add_argument("--channels", type=int, default=96)
    parser.add_argument("--num-blocks", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr-patch", type=int, default=192)
    parser.add_argument("--samples-per-epoch", type=int, default=6400)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--pilot-max-streams", type=int, default=0)
    parser.add_argument("--extra-manifest", type=Path, default=None)
    parser.add_argument("--ckpt-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    parser.add_argument("--log-dir", type=Path, default=PROJECT_ROOT / "logs")
    parser.add_argument("--no-gdrive-sync", action="store_true")
    parser.add_argument("--include-gdrive-cache", action="store_true")
    parser.add_argument("--save-every-steps", type=int, default=50)
    parser.add_argument("--save-every-sec", type=int, default=120)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    scale = 2.0 if args.res == "540p" else 1.5
    tag = f"ub_{args.res}"
    ckpt_dir = args.ckpt_dir
    logs_dir = args.log_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = ckpt_dir / f"{tag}_latest.pt"
    best_ckpt = ckpt_dir / f"{tag}_best.pt"
    csv_path = logs_dir / f"{tag}_metrics.csv"

    if args.resume and latest_ckpt.exists():
        _peek = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        if bool(_peek.get("epoch_completed", True)) and int(_peek.get("epoch", 0)) >= args.epochs:
            print(f"[Done] UB-{args.res} already completed {args.epochs}/{args.epochs} epochs!", flush=True)
            return
        del _peek

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    extra = [args.extra_manifest] if args.extra_manifest is not None else ()
    stream_sources = default_stream_manifests(PROJECT_ROOT, extra_manifests=extra)
    train_base = CodecSRClipDataset(
        streams_jsonl=stream_sources,
        manifest_json=PROJECT_ROOT / "manifests" / "dataset_manifest.json",
        raft_dir=PROJECT_ROOT / "dataset" / "raft_flow",
        split="train",
        res_label=args.res,
        clip_len=args.clip_len,
        lr_patch=args.lr_patch,
        samples_per_epoch=args.samples_per_epoch,
        cache_dir=PROJECT_ROOT / "dataset" / "y_cache",
        prefer_local_cache=not args.include_gdrive_cache,
        prior_dim=V3_PRIOR_DIM,
        pilot_max_streams=args.pilot_max_streams,
    )
    val_base = CodecSRClipDataset(
        streams_jsonl=stream_sources,
        manifest_json=PROJECT_ROOT / "manifests" / "dataset_manifest.json",
        raft_dir=PROJECT_ROOT / "dataset" / "raft_flow",
        split="val",
        res_label=args.res,
        clip_len=min(5, args.clip_len),
        cache_dir=PROJECT_ROOT / "dataset" / "y_cache",
        prefer_local_cache=True,
        prior_dim=V3_PRIOR_DIM,
    )
    train_ds = UpperBoundPacketDataset(train_base)
    val_ds = UpperBoundPacketDataset(val_base)

    # Stratified sampling across train_base.streams
    stream_w = compute_stratified_stream_weights(train_base.streams, temp=0.55)
    sample_weights = [stream_w[i % len(stream_w)] for i in range(len(train_ds))]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=(2 if args.num_workers > 0 else None),
        multiprocessing_context=("spawn" if args.num_workers > 0 else None),
        worker_init_fn=worker_init_fn,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    model = UpperBoundMultiFrameNet(
        scale=scale,
        channels=args.channels,
        num_blocks=args.num_blocks,
        prior_dim=V3_PRIOR_DIM,
        arch_version="v3",
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
        fused=(device.type == "cuda"),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    l_char = CharbonnierLoss()
    l_fft = PhaseAwareFFTLoss()
    l_vif = DifferentiableVIFNegLoss().to(device)
    l_mhtemp = MultiHopTemporalLoss(hop2_weight=0.5, accel_weight=0.25, hop4_weight=0.2, photometric_gate=True)
    fsr1 = FSR1Baseline(scale=scale).to(device)

    start_epoch = 1
    resume_step_in_epoch = 0
    best_psnr = -1.0
    global_step = 0
    resumed = False
    if args.resume and latest_ckpt.exists():
        st = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        restore_rng_state(st.get("rng_state"))
        best_psnr = float(st.get("best_psnr", -1.0))
        global_step = int(st.get("global_step", 0))
        if st.get("epoch_completed", True):
            start_epoch = int(st["epoch"]) + 1
            resume_step_in_epoch = 0
        else:
            start_epoch = int(st["epoch"])
            resume_step_in_epoch = int(st.get("step_in_epoch", 0))
        resumed = True
        print(
            f"[Resume] Loaded {latest_ckpt} at epoch={st['epoch']} "
            f"(completed={st.get('epoch_completed', True)}, skip_steps={resume_step_in_epoch}, best_psnr={best_psnr:.3f})",
            flush=True,
        )

    if not resumed and csv_path.exists():
        arch_dir = logs_dir / "previous_run"
        arch_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(csv_path), str(arch_dir / f"{csv_path.stem}_{int(time.time())}.csv"))

    if not csv_path.exists():
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "epoch", "train_loss", "val_psnr_ub", "val_psnr_fsr1", "val_psnr_lanczos",
                "val_etemp_ub", "val_etemp_fsr1", "epoch_sec", "max_vram_gb",
            ])

    last_save_time = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        t_start = time.time()
        model.train()
        total_loss = 0.0
        steps_ran = 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        skip_steps = resume_step_in_epoch if epoch == start_epoch else 0
        num_steps = len(train_loader)
        for step_idx, batch in enumerate(train_loader, start=1):
            if step_idx <= skip_steps:
                continue
            lr = batch["lr"].to(device, non_blocking=True)
            gt = batch["gt"].to(device, non_blocking=True)
            flow = batch["flow"].to(device, non_blocking=True)
            mask = batch["valid_mask"].to(device, non_blocking=True)
            prior = batch["prior"].to(device, non_blocking=True)
            rbits = batch["frame_rel_bits"].to(device, non_blocking=True)

            # Batch-level D4 dihedral augmentation (Idea #316)
            d4_op = random.randint(0, 7)
            if d4_op != 0:
                lr = apply_d4_tensor(lr, d4_op)
                gt = apply_d4_tensor(gt, d4_op)
                flow = apply_d4_flow(flow, d4_op)
                mask = apply_d4_tensor(mask, d4_op)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred_seq = model(lr, flows_to_prev=flow, valid_masks=mask, prior=prior, frame_rel_bits=rbits)
                p_flat = pred_seq.flatten(0, 1)
                g_flat = gt.flatten(0, 1)
                loss = l_char(pred_seq, gt) + 0.05 * l_fft(p_flat, g_flat) + 0.08 * l_vif(pred_seq, gt)
                preds_list = [pred_seq[:, i] for i in range(pred_seq.shape[1])]
                loss = loss + 0.25 * l_mhtemp(preds_list, gt, flow, mask)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            steps_ran += 1
            global_step += 1

            now = time.time()
            if step_idx < num_steps and (
                (args.save_every_steps > 0 and step_idx % args.save_every_steps == 0)
                or (now - last_save_time >= args.save_every_sec)
            ):
                mid_payload = {
                    "epoch": epoch,
                    "step_in_epoch": step_idx,
                    "epoch_completed": False,
                    "global_step": global_step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_psnr": best_psnr,
                    "teacher_type": "upper_bound_multiframe",
                    "arch_version": "v3",
                    "channels": args.channels,
                    "num_blocks": args.num_blocks,
                    "prior_dim": V3_PRIOR_DIM,
                    "scale": scale,
                    "rng_state": capture_rng_state(),
                }
                atomic_torch_save(mid_payload, latest_ckpt)
                if not args.no_gdrive_sync:
                    try:
                        sync_epoch_to_gdrive(PROJECT_ROOT, extra_rel_paths=[_rel_to_project(latest_ckpt)])
                    except Exception as exc:
                        print(f"[WARN] GDrive step sync skipped: {exc}", flush=True)
                last_save_time = time.time()

        resume_step_in_epoch = 0
        scheduler.step()
        avg_loss = total_loss / max(1, steps_ran)
        val_m = evaluate_ub(model, val_loader, fsr1, device)
        elapsed = time.time() - t_start
        vram_gb = (torch.cuda.max_memory_reserved(device) / (1024**3)) if device.type == "cuda" else 0.0

        print(
            f"[UB-{args.res}] Ep {epoch:03d}/{args.epochs} | loss={avg_loss:.4f} | "
            f"UB={val_m['val_psnr_ub']:.3f}dB vs FSR1={val_m['val_psnr_fsr1']:.3f}dB vs Lanc={val_m['val_psnr_lanczos']:.3f}dB | "
            f"Etemp={val_m['val_etemp_ub']:.5f} | {elapsed:.1f}s | VRAM={vram_gb:.2f}GB",
            flush=True,
        )

        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch, round(avg_loss, 6), round(val_m["val_psnr_ub"], 4), round(val_m["val_psnr_fsr1"], 4),
                round(val_m["val_psnr_lanczos"], 4), round(val_m["val_etemp_ub"], 6),
                round(val_m["val_etemp_fsr1"], 6), round(elapsed, 2), round(vram_gb, 2),
            ])

        payload = {
            "epoch": epoch,
            "step_in_epoch": 0,
            "epoch_completed": True,
            "global_step": global_step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_psnr": max(best_psnr, val_m["val_psnr_ub"]),
            "val_metrics": val_m,
            "teacher_type": "upper_bound_multiframe",
            "arch_version": "v3",
            "channels": args.channels,
            "num_blocks": args.num_blocks,
            "prior_dim": V3_PRIOR_DIM,
            "scale": scale,
            "rng_state": capture_rng_state(),
        }
        atomic_torch_save(payload, latest_ckpt)
        extra_sync = [_rel_to_project(latest_ckpt), _rel_to_project(csv_path)]
        if val_m["val_psnr_ub"] > best_psnr:
            best_psnr = val_m["val_psnr_ub"]
            atomic_torch_save(payload, best_ckpt)
            extra_sync.append(_rel_to_project(best_ckpt))

        if not args.no_gdrive_sync:
            try:
                sync_epoch_to_gdrive(PROJECT_ROOT, extra_rel_paths=extra_sync)
            except Exception as exc:
                print(f"[WARN] GDrive sync skipped: {exc}", flush=True)
        last_save_time = time.time()


if __name__ == "__main__":
    main()
