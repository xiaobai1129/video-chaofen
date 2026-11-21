"""Stage 2: Evaluate A0 (Native 1080p), A1 (Lanczos3), and A1+ (AMD FSR 1.0) Baselines on Val Set.

Outputs:
- reports/baselines_val.csv (per-sequence, per-CRF/mode raw RD table)
- reports/baselines_bdrate_val.json (PCHIP BD-rate summary with common quality interval checks)
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch

from client_sdk.baselines.fsr1 import FSR1Baseline, lanczos3_upscale
from research_core.dataset import decode_y_planes_uint8
from scripts.eval_protocol.metrics import compute_pchip_bdrate, compute_psnr, run_vmaf_y4m


PROJECT_ROOT = Path("/root/workspace/video-chaofen")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Stage 2 baselines (A0, A1, A1+)")
    parser.add_argument("--streams", type=Path, default=PROJECT_ROOT / "manifests" / "encoded_streams.jsonl")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "manifests" / "dataset_manifest.json")
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument("--out-csv", type=Path, default=PROJECT_ROOT / "reports" / "baselines_val.csv")
    parser.add_argument("--out-json", type=Path, default=PROJECT_ROOT / "reports" / "baselines_bdrate_val.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = {m["source_content_id"]: m for m in json.loads(args.manifest.read_text(encoding="utf-8"))}
    streams = [json.loads(line) for line in args.streams.read_text(encoding="utf-8").splitlines() if line.strip()]
    val_streams = [s for s in streams if s["split"] == "val"]

    gt_cache: dict[str, torch.Tensor] = {}
    for s in val_streams:
        cid = s["source_content_id"]
        if cid not in gt_cache:
            raw_p = Path(manifest[cid]["file_path"])
            if raw_p.exists():
                gt_cache[cid] = decode_y_planes_uint8(raw_p, max_frames=args.max_frames)
            else:
                pt_p = PROJECT_ROOT / "dataset" / "y_cache" / f"gt_{cid}_120.pt"
                cmp_p = PROJECT_ROOT / "dataset" / "gt_compact" / f"gt_{cid}_120.mp4"
                gd_raw_p = Path("/content/drive/MyDrive/colab/video-chaofen/dataset/raw_y4m") / raw_p.name
                if not gd_raw_p.exists():
                    gd_raw_p = Path("/content/gdrive/MyDrive/colab/video-chaofen/dataset/raw_y4m") / raw_p.name
                if pt_p.exists():
                    gt_cache[cid] = torch.load(pt_p, map_location="cpu", weights_only=True)[: args.max_frames]
                elif cmp_p.exists():
                    gt_cache[cid] = decode_y_planes_uint8(cmp_p, max_frames=args.max_frames)
                elif gd_raw_p.exists():
                    gt_cache[cid] = decode_y_planes_uint8(gd_raw_p, max_frames=args.max_frames)
                else:
                    raise FileNotFoundError(f"No GT source found for val clip {cid}")

    fsr_x2 = FSR1Baseline(scale=2.0).to(device)
    fsr_x15 = FSR1Baseline(scale=1.5).to(device)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for idx, s in enumerate(val_streams, 1):
        cid = s["source_content_id"]
        gt_u8 = gt_cache[cid].numpy()  # (T, 1080, 1920)
        dec_u8 = decode_y_planes_uint8(Path(s["encoded_path"]), max_frames=args.max_frames)
        t_lr = dec_u8.unsqueeze(1).float().to(device) / 255.0

        res_label = s["res_label"]
        if res_label == "1080p":
            methods = [("A0_native1080p", dec_u8.numpy())]
        else:
            scale = 2.0 if res_label == "540p" else 1.5
            fsr_mod = fsr_x2 if res_label == "540p" else fsr_x15
            with torch.no_grad():
                lanc_u8 = (lanczos3_upscale(t_lr, scale)[:, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype("uint8")
                fsr_u8 = (fsr_mod(t_lr)[:, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype("uint8")
            methods = [("A1_lanczos3", lanc_u8), ("A1plus_fsr1", fsr_u8)]

        for method_name, pred_u8 in methods:
            psnr_y = compute_psnr(pred_u8, gt_u8)
            vmaf_scores = run_vmaf_y4m(gt_u8, pred_u8, gt_u8.shape[2], gt_u8.shape[1])
            row = {
                "source_content_id": cid,
                "res_label": res_label,
                "codec": s["codec"],
                "mode": s["mode"],
                "crf": s["crf"],
                "method": method_name,
                "es_bitrate_kbps": s["es_bitrate_kbps"],
                "psnr_y": round(psnr_y, 4),
                "vmaf": round(vmaf_scores["vmaf"], 3),
                "vmaf_neg": round(vmaf_scores["vmaf_neg"], 3),
            }
            rows.append(row)

        if idx % 10 == 0 or idx == len(val_streams):
            print(f"[Baselines] Evaluated {idx}/{len(val_streams)} val streams", flush=True)

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Compute PCHIP BD-rate vs A0_native1080p for VOD curves
    grouped = defaultdict(list)
    for r in rows:
        if r["mode"] == "vod":
            grouped[(r["source_content_id"], r["codec"], r["res_label"], r["method"])].append(r)

    bd_summary = []
    for (cid, codec, res_label, method), pts in sorted(grouped.items()):
        if method == "A0_native1080p":
            continue
        anc_pts = grouped.get((cid, codec, "1080p", "A0_native1080p"), [])
        if not anc_pts:
            continue
        res_vmaf_neg = compute_pchip_bdrate(
            [p["es_bitrate_kbps"] for p in anc_pts],
            [p["vmaf_neg"] for p in anc_pts],
            [p["es_bitrate_kbps"] for p in pts],
            [p["vmaf_neg"] for p in pts],
        )
        res_psnr = compute_pchip_bdrate(
            [p["es_bitrate_kbps"] for p in anc_pts],
            [p["psnr_y"] for p in anc_pts],
            [p["es_bitrate_kbps"] for p in pts],
            [p["psnr_y"] for p in pts],
        )
        bd_summary.append({
            "source_content_id": cid,
            "codec": codec,
            "res_label": res_label,
            "method": method,
            "bdrate_vmaf_neg": res_vmaf_neg,
            "bdrate_psnr_y": res_psnr,
        })

    args.out_json.write_text(json.dumps(bd_summary, indent=2), encoding="utf-8")
    print(f"[Done] Saved {args.out_csv} and {args.out_json}")


if __name__ == "__main__":
    main()
