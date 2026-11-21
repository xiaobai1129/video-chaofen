"""Stage 4c: Freeze Luma ClientSRNet & Train Dual-Scale YGuidedChromaHead (Idea #011, #312.3, #319.2).

Aligns YUV420 chroma planes 1:1 with PixelUnshuffle(2) luma features for both:
- 540p -> 1080p (scale=2.0): 480x270 UV + 270p Y_feat -> 960x540 UV
- 720p -> 1080p (scale=1.5): 640x360 UV + 360p Y_feat -> 960x540 UV
"""

from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import random
import struct
import time
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
import torch.nn.functional as F

from research_core.client_archs.models import (
    ClientSRNet,
    V2_PRIOR_DIM,
    V3_PRIOR_DIM,
    YGuidedChromaHead,
)
from research_core.dataset import encode_stream_prior
from research_core.losses_distill.losses import CharbonnierLoss, EdgeGradientLoss
from scripts.eval_protocol.metrics import compute_psnr
from src.gdrive_sync import atomic_torch_save, resolve_gdrive_root


PROJECT_ROOT = Path("/root/workspace/video-chaofen")
_GDRIVE_ROOT = resolve_gdrive_root()
GDRIVE_RAW_Y4M = (
    (_GDRIVE_ROOT / "dataset" / "raw_y4m")
    if _GDRIVE_ROOT is not None
    else Path("/content/drive/MyDrive/colab/video-chaofen/dataset/raw_y4m")
)


def decode_yuv420_planes(path: Path, max_frames: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Decode Y (full-range gray matching luma SR) and U,V (yuv420p) as (T,1,H,W) & (T,2,H/2,W/2) uint8."""
    ys, uvs = [], []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for idx, frame in enumerate(container.decode(stream)):
            if idx >= max_frames:
                break
            y = frame.to_ndarray(format="gray")
            yuv = frame.to_ndarray(format="yuv420p")
            h, w = y.shape
            u_size = (h // 2) * (w // 2)
            uv_flat = yuv[h:].reshape(-1)
            u = uv_flat[:u_size].reshape(h // 2, w // 2)
            v = uv_flat[u_size : 2 * u_size].reshape(h // 2, w // 2)
            ys.append(y.copy())
            uvs.append(np.stack([u.copy(), v.copy()], axis=0))
    return np.stack(ys, axis=0)[:, None], np.stack(uvs, axis=0)


def _find_color_gt_path(cid: str, manifest_map: dict[str, dict], encoded_1080_map: dict[str, Path]) -> Path | None:
    raw_str = str(manifest_map.get(cid, {}).get("file_path", "")).strip() if cid in manifest_map else ""
    if raw_str:
        raw_p = Path(raw_str)
        if raw_p.is_file():
            return raw_p
    enc_p = encoded_1080_map.get(cid)
    if enc_p is not None and enc_p.is_file():
        return enc_p
    if raw_str:
        gd_p = GDRIVE_RAW_Y4M / Path(raw_str).name
        if gd_p.is_file():
            return gd_p
    return None


def _pack_chroma_bin(chroma_head: YGuidedChromaHead, out_bin: Path, res_label: str) -> dict[str, Any]:
    tensors, manifest = [], []
    offset = 0
    for name, tensor in chroma_head.state_dict().items():
        arr = tensor.detach().cpu().to(torch.float16).numpy().copy()
        raw = arr.tobytes()
        manifest.append({"name": name, "shape": list(arr.shape), "dtype": "float16", "offset": offset, "nbytes": len(raw)})
        tensors.append(raw)
        offset += len(raw)
    meta = json.dumps({"module": "YGuidedChromaHead", "res": res_label, "scale": chroma_head.scale, "tensors": manifest}, separators=(",", ":")).encode("utf-8")
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_bin.with_suffix(".bin.tmp")
    with open(tmp, "wb") as f:
        f.write(b"CHR1")
        f.write(struct.pack("<I", len(meta)))
        f.write(meta)
        for chunk in tensors:
            f.write(chunk)
    tmp.replace(out_bin)
    return {"out_bin": str(out_bin), "size_kb": round(out_bin.stat().st_size / 1024.0, 2), "num_tensors": len(manifest)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Dual-Scale YGuidedChromaHead over frozen ClientSRNet")
    parser.add_argument("--luma-ckpt", type=Path, required=True)
    parser.add_argument("--res", default="540p", choices=["540p", "720p"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--max-frames", type=int, default=20)
    parser.add_argument("--max-train-streams", type=int, default=24)
    parser.add_argument("--max-val-streams", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--ckpt-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    parser.add_argument("--shader-dir", type=Path, default=PROJECT_ROOT / "client_sdk" / "shaders")
    parser.add_argument("--report-out", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = torch.load(args.luma_ckpt, map_location="cpu", weights_only=False)
    tier = str(st.get("tier", "S"))
    scale = float(st.get("scale", 2.0 if args.res == "540p" else 1.5))
    use_prior = bool(st.get("use_prior", True))
    arch_v = str(st.get("arch_version", "v3"))
    prior_dim = int(st.get("prior_dim", V3_PRIOR_DIM if arch_v == "v3" else V2_PRIOR_DIM))

    luma_net = ClientSRNet(tier=tier, scale=scale, use_prior=use_prior, use_rep=True, deploy=False, arch_version=arch_v).to(device)
    luma_net.load_state_dict(st.get("ema", st["model"]))
    luma_net.eval()
    for p in luma_net.parameters():
        p.requires_grad_(False)

    chroma_head = YGuidedChromaHead(y_feat_ch=luma_net.channels, chroma_ch=16, scale=scale).to(device)
    optimizer = torch.optim.AdamW(chroma_head.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    manifest_list = json.loads((PROJECT_ROOT / "manifests" / "dataset_manifest.json").read_text(encoding="utf-8"))
    manifest_map = {m["source_content_id"]: m for m in manifest_list}
    enc_lines = []
    for m_name in ("encoded_streams.jsonl", "streams.jsonl"):
        m_path = PROJECT_ROOT / "manifests" / m_name
        if m_path.is_file():
            enc_lines.extend(json.loads(l) for l in m_path.read_text(encoding="utf-8").splitlines() if l.strip())

    encoded_1080_map: dict[str, Path] = {}
    for r in enc_lines:
        if r["res_label"] == "1080p" and r["codec"] == "libx264" and int(r["crf"]) == 22:
            p = Path(r["encoded_path"])
            if p.is_file():
                encoded_1080_map[r["source_content_id"]] = p

    def _gather_pairs(split_name: str, limit: int) -> list[dict[str, Any]]:
        seen_enc: set[str] = set()
        cands: list[dict[str, Any]] = []
        for r in enc_lines:
            ep = str(r.get("encoded_path", ""))
            if not ep or ep in seen_enc:
                continue
            if r.get("split") != split_name or r.get("res_label") != args.res:
                continue
            p = Path(ep)
            if not p.is_file():
                continue
            gt_p = _find_color_gt_path(r["source_content_id"], manifest_map, encoded_1080_map)
            if gt_p is not None and gt_p.is_file():
                seen_enc.add(ep)
                cands.append({**r, "_gt_color_path": gt_p})

        if len(cands) <= limit:
            return cands

        rng = random.Random(42)
        if split_name == "train":
            screen_cands = [r for r in cands if bool(r.get("is_screen_content", False))]
            nat_cands = [r for r in cands if not bool(r.get("is_screen_content", False))]
            selected = list(screen_cands[: max(1, limit // 2)])
            rem = max(0, limit - len(selected))
            if rem > 0 and nat_cands:
                buckets: dict[tuple[str, int], list[dict[str, Any]]] = {}
                for r in nat_cands:
                    buckets.setdefault((str(r.get("codec", "")), int(r.get("crf", 26))), []).append(r)
                for b_list in buckets.values():
                    rng.shuffle(b_list)
                bucket_keys = sorted(buckets.keys())
                idx = 0
                while len(selected) < limit:
                    added = False
                    for bk in bucket_keys:
                        if idx < len(buckets[bk]):
                            selected.append(buckets[bk][idx])
                            added = True
                            if len(selected) >= limit:
                                break
                    if not added:
                        break
                    idx += 1
            return selected

        # Stratified val coverage across all source_content_ids
        by_cid: dict[str, list[dict[str, Any]]] = {}
        for r in cands:
            by_cid.setdefault(str(r["source_content_id"]), []).append(r)
        selected_val: list[dict[str, Any]] = []
        cid_keys = sorted(by_cid.keys())
        idx = 0
        while len(selected_val) < limit:
            added = False
            for ck in cid_keys:
                if idx < len(by_cid[ck]):
                    selected_val.append(by_cid[ck][idx])
                    added = True
                    if len(selected_val) >= limit:
                        break
            if not added:
                break
            idx += 1
        return selected_val

    train_recs = _gather_pairs("train", args.max_train_streams)
    val_recs = _gather_pairs("val", args.max_val_streams)
    if not train_recs or not val_recs:
        raise RuntimeError(f"Insufficient color YUV420 pairs found (train={len(train_recs)}, val={len(val_recs)})")

    # Pre-extract frozen luma features + color UV tensors for fast training
    def _build_cache(recs: list[dict[str, Any]]) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]]:
        gt_uv_cache: dict[str, torch.Tensor] = {}
        items = []
        for r in recs:
            cid = r["source_content_id"]
            if cid not in gt_uv_cache:
                _, uv_gt = decode_yuv420_planes(r["_gt_color_path"], max_frames=args.max_frames)
                gt_uv_cache[cid] = torch.from_numpy(uv_gt)
            y_lr_np, uv_lr_np = decode_yuv420_planes(Path(r["encoded_path"]), max_frames=args.max_frames)
            nf = min(len(y_lr_np), len(gt_uv_cache[cid]))
            y_lr_t = torch.from_numpy(y_lr_np[:nf]).float() / 255.0
            uv_lr_t = torch.from_numpy(uv_lr_np[:nf]).float() / 255.0
            uv_gt_t = gt_uv_cache[cid][:nf].float() / 255.0
            if float(uv_gt_t.std().item()) < 0.002 or float(uv_lr_t.std().item()) < 0.002:
                continue
            pr_t = torch.tensor(encode_stream_prior(r, prior_dim, drop=False), dtype=torch.float32) if use_prior else None

            feats = []
            with torch.no_grad():
                for i in range(0, nf, 10):
                    yb = y_lr_t[i : i + 10].to(device)
                    pb = pr_t.unsqueeze(0).expand(yb.shape[0], -1).to(device) if pr_t is not None else None
                    # Idea #364.2: extract features in the true fold+bake FP16 deploy regime
                    _, yf = luma_net.forward_baked_fp16_feat(yb, pb)
                    feats.append(yf.cpu().to(torch.float16))
            y_feat_t = torch.cat(feats, dim=0)
            items.append((uv_lr_t, y_feat_t, uv_gt_t, y_lr_t.to(torch.float16), bool(r.get("is_screen_content", False))))
        return items

    t0 = time.time()
    train_items = _build_cache(train_recs)
    val_items = _build_cache(val_recs)
    print(f"[Chroma-{args.res}] Cached {len(train_items)} train / {len(val_items)} val color clips in {time.time() - t0:.1f}s", flush=True)

    l_char = CharbonnierLoss()
    l_edge = EdgeGradientLoss()

    def _eval_chroma() -> dict[str, float]:
        chroma_head.eval()
        u_sr, v_sr, u_bi, v_bi = [], [], [], []
        with torch.no_grad():
            for uv_lr, yf, uv_gt, _y_lr, _is_scr in val_items:
                uv_lr_d = uv_lr.to(device)
                yf_d = yf.to(device).float()
                out_uv = chroma_head(uv_lr_d, yf_d).cpu()
                bi_uv = F.interpolate(uv_lr, size=uv_gt.shape[-2:], mode="bicubic", align_corners=False).clamp(0.0, 1.0)
                for k in range(len(uv_gt)):
                    g = (uv_gt[k].numpy() * 255.0).round().clip(0, 255)
                    p = (out_uv[k].numpy() * 255.0).round().clip(0, 255)
                    b = (bi_uv[k].numpy() * 255.0).round().clip(0, 255)
                    u_sr.append(compute_psnr(p[0], g[0]))
                    v_sr.append(compute_psnr(p[1], g[1]))
                    u_bi.append(compute_psnr(b[0], g[0]))
                    v_bi.append(compute_psnr(b[1], g[1]))
        return {
            "psnr_u": round(float(np.mean(u_sr)), 4),
            "psnr_v": round(float(np.mean(v_sr)), 4),
            "bicubic_psnr_u": round(float(np.mean(u_bi)), 4),
            "bicubic_psnr_v": round(float(np.mean(v_bi)), 4),
        }

    # Build frame-level index (2x repeat for screen UI frames to protect crisp colored text edges)
    frame_pairs = []
    for uv_lr, yf, uv_gt, y_lr, is_scr in train_items:
        rep = 2 if is_scr else 1
        for fi in range(len(uv_lr)):
            for _ in range(rep):
                frame_pairs.append((uv_lr[fi], yf[fi], uv_gt[fi], y_lr[fi]))

    best_uv_psnr = -1.0
    best_metrics: dict[str, float] = {}
    ckpt_path = args.ckpt_dir / f"chroma_{tier}_{args.res}_best.pt"
    bin_path = args.shader_dir / f"chroma_{tier}_{args.res}.bin"
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        chroma_head.train()
        random.shuffle(frame_pairs)
        ep_loss = 0.0
        n_steps = 0
        for s_off in range(0, len(frame_pairs), args.batch_size):
            batch = frame_pairs[s_off : s_off + args.batch_size]
            uv_b = torch.stack([x[0] for x in batch], dim=0).to(device)
            yf_b = torch.stack([x[1] for x in batch], dim=0).to(device).float()
            gt_b = torch.stack([x[2] for x in batch], dim=0).to(device)
            y_lr_b = torch.stack([x[3] for x in batch], dim=0).to(device).float()
            # Crop 128x128 UV patch for speed & memory efficiency
            _, _, uh, uw = uv_b.shape
            if uh > 144 and uw > 144:
                cy = random.randrange(0, uh - 128 + 1, 2)
                cx = random.randrange(0, uw - 128 + 1, 2)
                hy, hx = int(round(cy * scale)), int(round(cx * scale))
                h_out = int(round(128 * scale))
                uv_b = uv_b[:, :, cy : cy + 128, cx : cx + 128]
                yf_b = yf_b[:, :, cy : cy + 128, cx : cx + 128]
                gt_b = gt_b[:, :, hy : hy + h_out, hx : hx + h_out]
                # Y plane is 2x the spatial resolution of YUV420 UV planes (Idea #364.3 exact alignment)
                y_lr_b = y_lr_b[:, :, 2 * cy : 2 * (cy + 128), 2 * cx : 2 * (cx + 128)]

            # Idea #364.3: luma-edge-guided chroma anti-bleed weight (mean-normalized)
            y_up = F.interpolate(y_lr_b, size=gt_b.shape[-2:], mode="bicubic", align_corners=False)
            gx = 0.5 * (F.pad(y_up, (1, 1, 0, 0), mode="replicate")[:, :, :, 2:] - F.pad(y_up, (1, 1, 0, 0), mode="replicate")[:, :, :, :-2])
            gy = 0.5 * (F.pad(y_up, (0, 0, 1, 1), mode="replicate")[:, :, 2:] - F.pad(y_up, (0, 0, 1, 1), mode="replicate")[:, :, :-2])
            g_mag = torch.sqrt(gx * gx + gy * gy + 1e-8)
            w_bleed = (0.65 + 0.70 * g_mag / (g_mag.mean(dim=(-2, -1), keepdim=True) + 1e-4)).clamp(0.65, 2.20)
            w_bleed = w_bleed / w_bleed.mean(dim=(-2, -1), keepdim=True).clamp(min=1e-4)

            optimizer.zero_grad(set_to_none=True)
            pred = chroma_head(uv_b, yf_b)
            pdx = pred[..., :, 1:] - pred[..., :, :-1]
            gdx = gt_b[..., :, 1:] - gt_b[..., :, :-1]
            pdy = pred[..., 1:, :] - pred[..., :-1, :]
            gdy = gt_b[..., 1:, :] - gt_b[..., :-1, :]
            ym_x = 0.5 * (g_mag[..., :, 1:] + g_mag[..., :, :-1])
            ym_y = 0.5 * (g_mag[..., 1:, :] + g_mag[..., :-1, :])
            wx = torch.where(
                (ym_x < 0.015) & (pdx.abs() > (gdx.abs() + 0.006)),
                2.0,
                torch.where(ym_x > 0.04, 1.5, 1.0),
            )
            wy = torch.where(
                (ym_y < 0.015) & (pdy.abs() > (gdy.abs() + 0.006)),
                2.0,
                torch.where(ym_y > 0.04, 1.5, 1.0),
            )
            cross_bleed_loss = 0.5 * ((wx * (pdx - gdx).abs()).mean() + (wy * (pdy - gdy).abs()).mean())
            loss = l_char(pred, gt_b, spatial_weight=w_bleed.expand_as(gt_b)) + 0.10 * l_edge(pred, gt_b) + 0.08 * cross_bleed_loss
            loss.backward()
            optimizer.step()
            ep_loss += float(loss.item())
            n_steps += 1

        scheduler.step()
        m = _eval_chroma()
        mean_uv = 0.5 * (m["psnr_u"] + m["psnr_v"])
        if mean_uv > best_uv_psnr:
            best_uv_psnr = mean_uv
            best_metrics = m
            atomic_torch_save(
                {
                    "state_dict": chroma_head.state_dict(),
                    "y_feat_ch": luma_net.channels,
                    "chroma_ch": 16,
                    "scale": scale,
                    "res_label": args.res,
                    "tier": tier,
                    "metrics": m,
                },
                ckpt_path,
            )
        print(
            f"[Chroma-{tier}-{args.res}] Ep {ep:02d}/{args.epochs} | loss={ep_loss / max(1, n_steps):.5f} | "
            f"PSNR-U={m['psnr_u']:.3f}dB (Bic={m['bicubic_psnr_u']:.3f}) | PSNR-V={m['psnr_v']:.3f}dB (Bic={m['bicubic_psnr_v']:.3f})",
            flush=True,
        )

    best_st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    chroma_head.cpu().load_state_dict(best_st["state_dict"])
    pack_info = _pack_chroma_bin(chroma_head, bin_path, args.res)
    summary = {"ckpt": str(ckpt_path), "blob": pack_info, "metrics": best_metrics}
    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Chroma-{tier}-{args.res}] Exported {pack_info['out_bin']} ({pack_info['size_kb']} KB)", flush=True)


if __name__ == "__main__":
    main()
