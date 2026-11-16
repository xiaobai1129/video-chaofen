"""Empirical Full-Validation BD-Rate, Badcase Audit, and Calibrated ABR Ladder Export.

Supports both Round-1 (V1) and Round-2 (V2) client checkpoints across all 64
540p validation streams (VOD + Live VBV, libx264 + libx265, CRF 22..38),
reporting PSNR-Y, VMAF v0.6.1 NEG, E_temporal, halo overshoot, flat MSE,
per-subgroup gains, PCHIP BD-rate vs A0_native1080p & A1_lanczos3, and worst badcases.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/root/workspace/video-chaofen")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from client_sdk.baselines.fsr1 import FSR1Baseline, lanczos3_upscale
from research_core.client_archs.models import ClientSRNet
from research_core.compact_storage import decode_y_planes_uint8, extract_raft_window, raft_num_pairs
from scripts.eval_protocol.metrics import compute_e_temporal, compute_pchip_bdrate, compute_psnr, run_vmaf_y4m


def build_prior_tensor(stream: dict[str, Any], prior_dim: int, device: torch.device) -> torch.Tensor:
    qp_norm = float(stream.get("segment_qp_mean", 26.0)) / 51.0
    codec_id = float(stream.get("codec_id", 0))
    if prior_dim <= 2:
        vec = [qp_norm, codec_id]
    else:
        is_live = 1.0 if stream.get("mode") == "live" else 0.0
        w = max(1, int(stream.get("width", 960)))
        h = max(1, int(stream.get("height", 540)))
        fps = max(1.0, float(stream.get("native_fps", 30.0)))
        kbps = max(1.0, float(stream.get("es_bitrate_kbps", 800.0)))
        bpp = (kbps * 1000.0) / (w * h * fps)
        log_bpp_norm = float(np.clip((math.log10(max(bpp, 1e-4)) + 2.5) / 2.0, 0.0, 1.0))
        vec = [qp_norm, codec_id, is_live, log_bpp_norm, 1.0]
    return torch.tensor([vec], dtype=torch.float32, device=device)


def instantiate_model_from_ckpt(state: dict[str, Any], device: torch.device) -> tuple[ClientSRNet, str, int]:
    tier = state.get("tier", "S")
    scale = float(state.get("scale", 2.0))
    use_prior = bool(state.get("use_prior", True))
    arch_version = str(state.get("arch_version", "v1"))
    prior_dim = int(state.get("prior_dim", 2 if arch_version == "v1" else 5))

    sig = inspect.signature(ClientSRNet.__init__)
    kwargs: dict[str, Any] = dict(tier=tier, scale=scale, use_prior=use_prior, use_rep=True, deploy=False)
    if "arch_version" in sig.parameters:
        kwargs["arch_version"] = arch_version
    model = ClientSRNet(**kwargs).to(device)
    weights = state.get("ema", state["model"])
    model.load_state_dict(weights)
    model.eval()
    return model, arch_version, prior_dim


def load_val_y_and_raft(val_streams: list[dict[str, Any]], max_frames: int) -> tuple[dict, dict, dict]:
    y_cache_dir = ROOT / "dataset" / "y_cache"
    raft_dir = ROOT / "dataset" / "raft_flow"
    manifest = {m["source_content_id"]: m for m in json.loads((ROOT / "manifests" / "dataset_manifest.json").read_text())}

    gt_u8_map: dict[str, torch.Tensor] = {}
    lr_u8_map: dict[str, torch.Tensor] = {}
    raft_map: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    for s in val_streams:
        cid = s["source_content_id"]
        if cid not in gt_u8_map:
            pt_gt = y_cache_dir / f"gt_{cid}_120.pt"
            if pt_gt.exists():
                gt_u8_map[cid] = torch.load(pt_gt, map_location="cpu", weights_only=True)[:max_frames]
            else:
                gt_u8_map[cid] = decode_y_planes_uint8(Path(manifest[cid]["file_path"]), max_frames=max_frames)
            raft_p = raft_dir / f"{cid}_raft.pt"
            if raft_p.exists():
                rd = torch.load(raft_p, map_location="cpu", weights_only=True)
                n_pairs = min(int(gt_u8_map[cid].shape[0]) - 1, raft_num_pairs(rd))
                if n_pairs > 0:
                    h, w = int(gt_u8_map[cid].shape[-2]), int(gt_u8_map[cid].shape[-1])
                    raft_map[cid] = extract_raft_window(rd, t0=0, num_pairs=n_pairs, out_size=(h, w))

        enc_p = Path(s["encoded_path"])
        pt_lr = y_cache_dir / f"lr_{enc_p.stem}_120.pt"
        if pt_lr.exists():
            lr_u8_map[s["encoded_path"]] = torch.load(pt_lr, map_location="cpu", weights_only=True)[:max_frames]
        else:
            lr_u8_map[s["encoded_path"]] = decode_y_planes_uint8(enc_p, max_frames=max_frames)
    return gt_u8_map, lr_u8_map, raft_map


def grad_mag(t: torch.Tensor) -> torch.Tensor:
    dx = F.pad((t[..., :, 1:] - t[..., :, :-1]).abs(), (0, 1, 0, 0))
    dy = F.pad((t[..., 1:, :] - t[..., :-1, :]).abs(), (0, 0, 0, 1))
    return 0.5 * (dx + dy)


def compute_spatial_diagnostics(pred: torch.Tensor, gt: torch.Tensor) -> tuple[float, float]:
    gp = grad_mag(pred)
    gg = grad_mag(gt)
    overshoot = torch.clamp(gp - gg - 0.008, min=0.0).mean() / gg.mean().clamp(min=1e-4)
    flat_mask = (gg < 0.02).float()
    flat_mse = (((pred - gt) ** 2) * flat_mask).sum() / flat_mask.sum().clamp(min=1.0)
    return float(overshoot.item()), float(flat_mse.item())


def load_native_1080p_rd(baselines_csv: Path) -> dict[tuple[str, str], list[dict[str, float]]]:
    grouped: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    if not baselines_csv.exists():
        return grouped
    with open(baselines_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("method") == "A0_native1080p" and row.get("mode") == "vod":
                grouped[(row["source_content_id"], row["codec"])].append({
                    "es_bitrate_kbps": float(row["es_bitrate_kbps"]),
                    "psnr_y": float(row["psnr_y"]),
                    "vmaf_neg": float(row["vmaf_neg"]),
                })
    return grouped


def discover_checkpoints(ckpt_dir: Path) -> list[Path]:
    selected: dict[str, Path] = {}
    for p in sorted(ckpt_dir.glob("client_*_latest.pt")):
        selected[p.name[: -len("_latest.pt")]] = p
    for p in sorted(ckpt_dir.glob("client_*_best.pt")):
        selected[p.name[: -len("_best.pt")]] = p
    return [selected[k] for k in sorted(selected)]


@torch.no_grad()
def evaluate_method(
    name: str,
    model_or_fn: Any,
    prior_dim: int,
    use_prior: bool,
    val_streams: list[dict[str, Any]],
    gt_u8_map: dict[str, torch.Tensor],
    lr_u8_map: dict[str, torch.Tensor],
    raft_map: dict[str, tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    vmaf_workers: int = 8,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    vmaf_jobs: list[tuple[int, np.ndarray, np.ndarray, int, int]] = []

    for idx, s in enumerate(val_streams):
        cid = s["source_content_id"]
        gt_u8 = gt_u8_map[cid]
        lr_u8 = lr_u8_map[s["encoded_path"]]
        n_f = min(int(gt_u8.shape[0]), int(lr_u8.shape[0]))
        gt_t = gt_u8[:n_f].unsqueeze(1).to(device=device, dtype=torch.float32) / 255.0
        lr_t = lr_u8[:n_f].unsqueeze(1).to(device=device, dtype=torch.float32) / 255.0

        prior = build_prior_tensor(s, prior_dim, device) if use_prior else None
        if isinstance(model_or_fn, torch.nn.Module):
            preds = []
            for start in range(0, n_f, 10):
                batch_lr = lr_t[start : start + 10]
                pr_b = prior.expand(batch_lr.shape[0], -1) if prior is not None else None
                preds.append(model_or_fn(batch_lr, pr_b))
            pred_t = torch.cat(preds, dim=0)
        else:
            pred_t = model_or_fn(lr_t)

        pred_u8 = (pred_t[:, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        gt_np = gt_u8[:n_f].numpy()
        psnr_y = compute_psnr(pred_u8, gt_np)
        overshoot, flat_mse = compute_spatial_diagnostics(pred_t, gt_t)

        etemp = None
        if cid in raft_map:
            fl, mk = raft_map[cid]
            npairs = min(n_f - 1, int(fl.shape[0]))
            if npairs > 0:
                etemp = compute_e_temporal(
                    pred_t[1 : npairs + 1],
                    pred_t[:npairs],
                    gt_t[1 : npairs + 1],
                    gt_t[:npairs],
                    fl[:npairs].to(device),
                    mk[:npairs].to(device),
                )

        rec = {
            "source_content_id": cid,
            "res_label": s["res_label"],
            "codec": s["codec"],
            "mode": s["mode"],
            "crf": int(s["crf"]),
            "es_bitrate_kbps": float(s["es_bitrate_kbps"]),
            "psnr_y": round(psnr_y, 4),
            "e_temporal": round(etemp, 6) if etemp is not None else None,
            "halo_overshoot": round(overshoot, 5),
            "flat_mse_1e4": round(flat_mse * 1e4, 4),
        }
        records.append(rec)
        vmaf_jobs.append((idx, gt_np, pred_u8, int(gt_np.shape[2]), int(gt_np.shape[1])))

    def _run(job: tuple[int, np.ndarray, np.ndarray, int, int]) -> tuple[int, dict[str, float]]:
        j_idx, ref_np, dist_np, w, h = job
        return j_idx, run_vmaf_y4m(ref_np, dist_np, w, h, threads=2)

    with ThreadPoolExecutor(max_workers=vmaf_workers) as ex:
        for j_idx, vm in ex.map(_run, vmaf_jobs):
            records[j_idx]["vmaf"] = round(vm["vmaf"], 3)
            records[j_idx]["vmaf_neg"] = round(vm["vmaf_neg"], 3)

    return records


def summarize_records(
    records: list[dict[str, Any]],
    lanc_records: list[dict[str, Any]],
    fsr_records: list[dict[str, Any]],
    native1080_rd: dict[tuple[str, str], list[dict[str, float]]],
) -> dict[str, Any]:
    paired = []
    for r, rl, rf in zip(records, lanc_records, fsr_records):
        item = dict(r)
        item["d_psnr_vs_lanc"] = round(r["psnr_y"] - rl["psnr_y"], 4)
        item["d_vmaf_neg_vs_lanc"] = round(r["vmaf_neg"] - rl["vmaf_neg"], 3)
        item["d_psnr_vs_fsr1"] = round(r["psnr_y"] - rf["psnr_y"], 4)
        item["d_vmaf_neg_vs_fsr1"] = round(r["vmaf_neg"] - rf["vmaf_neg"], 3)
        paired.append(item)

    etemps = [p["e_temporal"] for p in paired if p["e_temporal"] is not None]
    overall = {
        "num_streams": len(paired),
        "psnr_y": round(float(np.mean([p["psnr_y"] for p in paired])), 4),
        "vmaf_neg": round(float(np.mean([p["vmaf_neg"] for p in paired])), 3),
        "vmaf": round(float(np.mean([p["vmaf"] for p in paired])), 3),
        "e_temporal": round(float(np.mean(etemps)), 6) if etemps else None,
        "halo_overshoot": round(float(np.mean([p["halo_overshoot"] for p in paired])), 5),
        "flat_mse_1e4": round(float(np.mean([p["flat_mse_1e4"] for p in paired])), 4),
        "d_psnr_vs_lanc": round(float(np.mean([p["d_psnr_vs_lanc"] for p in paired])), 4),
        "d_vmaf_neg_vs_lanc": round(float(np.mean([p["d_vmaf_neg_vs_lanc"] for p in paired])), 3),
        "d_psnr_vs_fsr1": round(float(np.mean([p["d_psnr_vs_fsr1"] for p in paired])), 4),
        "d_vmaf_neg_vs_fsr1": round(float(np.mean([p["d_vmaf_neg_vs_fsr1"] for p in paired])), 3),
    }

    def _agg(group_key: str) -> dict[str, dict[str, Any]]:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p in paired:
            buckets[str(p[group_key])].append(p)
        out = {}
        for k in sorted(buckets):
            rows = buckets[k]
            out[k] = {
                "n": len(rows),
                "psnr_y": round(float(np.mean([x["psnr_y"] for x in rows])), 4),
                "vmaf_neg": round(float(np.mean([x["vmaf_neg"] for x in rows])), 3),
                "d_psnr_vs_lanc": round(float(np.mean([x["d_psnr_vs_lanc"] for x in rows])), 4),
                "d_vmaf_neg_vs_lanc": round(float(np.mean([x["d_vmaf_neg_vs_lanc"] for x in rows])), 3),
            }
        return out

    # PCHIP BD-rates on VOD curves vs native 1080p and vs Lanczos3
    sr_vod = defaultdict(list)
    lanc_vod = defaultdict(list)
    for p, rl in zip(paired, lanc_records):
        if p["mode"] == "vod":
            sr_vod[(p["source_content_id"], p["codec"])].append(p)
            lanc_vod[(rl["source_content_id"], rl["codec"])].append(rl)

    bd_vs_1080 = []
    bd_vs_lanc = []
    for key, pts in sorted(sr_vod.items()):
        cid, codec = key
        anc_1080 = native1080_rd.get(key, [])
        if anc_1080:
            bd_v = compute_pchip_bdrate(
                [a["es_bitrate_kbps"] for a in anc_1080],
                [a["vmaf_neg"] for a in anc_1080],
                [a["es_bitrate_kbps"] for a in pts],
                [a["vmaf_neg"] for a in pts],
            )
            bd_p = compute_pchip_bdrate(
                [a["es_bitrate_kbps"] for a in anc_1080],
                [a["psnr_y"] for a in anc_1080],
                [a["es_bitrate_kbps"] for a in pts],
                [a["psnr_y"] for a in pts],
            )
            bd_vs_1080.append({"cid": cid, "codec": codec, "vmaf_neg": bd_v, "psnr_y": bd_p})
        anc_l = lanc_vod.get(key, [])
        if anc_l:
            bd_lv = compute_pchip_bdrate(
                [a["es_bitrate_kbps"] for a in anc_l],
                [a["vmaf_neg"] for a in anc_l],
                [a["es_bitrate_kbps"] for a in pts],
                [a["vmaf_neg"] for a in pts],
            )
            bd_lp = compute_pchip_bdrate(
                [a["es_bitrate_kbps"] for a in anc_l],
                [a["psnr_y"] for a in anc_l],
                [a["es_bitrate_kbps"] for a in pts],
                [a["psnr_y"] for a in pts],
            )
            bd_vs_lanc.append({"cid": cid, "codec": codec, "vmaf_neg": bd_lv, "psnr_y": bd_lp})

    valid_1080_v = [b["vmaf_neg"]["bd_rate_pct"] for b in bd_vs_1080 if b["vmaf_neg"]["valid"]]
    valid_lanc_v = [b["vmaf_neg"]["bd_rate_pct"] for b in bd_vs_lanc if b["vmaf_neg"]["valid"]]
    valid_lanc_p = [b["psnr_y"]["bd_rate_pct"] for b in bd_vs_lanc if b["psnr_y"]["valid"]]

    worst_vmaf_delta = sorted(paired, key=lambda x: x["d_vmaf_neg_vs_lanc"])[:8]
    worst_psnr_delta = sorted(paired, key=lambda x: x["d_psnr_vs_lanc"])[:8]
    worst_etemp = sorted([p for p in paired if p["e_temporal"] is not None], key=lambda x: -x["e_temporal"])[:8]

    return {
        "overall": overall,
        "mean_bdrate_vmaf_neg_vs_1080p_pct": round(float(np.mean(valid_1080_v)), 3) if valid_1080_v else None,
        "bdrate_valid_pairs_vs_1080p": f"{len(valid_1080_v)}/{len(bd_vs_1080)}",
        "mean_bdrate_vmaf_neg_vs_lanczos_pct": round(float(np.mean(valid_lanc_v)), 3) if valid_lanc_v else None,
        "mean_bdrate_psnr_vs_lanczos_pct": round(float(np.mean(valid_lanc_p)), 3) if valid_lanc_p else None,
        "by_codec": _agg("codec"),
        "by_mode": _agg("mode"),
        "by_crf": _agg("crf"),
        "by_clip": _agg("source_content_id"),
        "bdrate_vs_1080p_detail": bd_vs_1080,
        "bdrate_vs_lanczos_detail": bd_vs_lanc,
        "worst_badcases_vmaf_delta": worst_vmaf_delta,
        "worst_badcases_psnr_delta": worst_psnr_delta,
        "worst_badcases_etemp": worst_etemp,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Empirical full-val BD-rate, badcase audit, and ABR ladder builder")
    parser.add_argument("--ckpt-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--res", default="540p", choices=["540p", "720p"])
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument("--vmaf-workers", type=int, default=8)
    parser.add_argument("--report-out", type=Path, default=ROOT / "reports" / "eval_models_bdrate_and_badcases.json")
    parser.add_argument("--ladder-out", type=Path, default=ROOT / "reports" / "empirical_sr_ladder.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scale = 2.0 if args.res == "540p" else 1.5
    all_streams = [json.loads(l) for l in (ROOT / "manifests" / "encoded_streams.jsonl").read_text().splitlines() if l.strip()]
    val_streams = [s for s in all_streams if s["split"] == "val" and s["res_label"] == args.res]

    gt_u8_map, lr_u8_map, raft_map = load_val_y_and_raft(val_streams, max_frames=args.max_frames)
    native1080_rd = load_native_1080p_rd(ROOT / "reports" / "baselines_val.csv")

    fsr_mod = FSR1Baseline(scale=scale).to(device)
    lanc_recs = evaluate_method(
        "A1_lanczos3", lambda x: lanczos3_upscale(x, scale), 2, False,
        val_streams, gt_u8_map, lr_u8_map, raft_map, device, vmaf_workers=args.vmaf_workers,
    )
    fsr_recs = evaluate_method(
        "A1plus_fsr1", lambda x: fsr_mod(x), 2, False,
        val_streams, gt_u8_map, lr_u8_map, raft_map, device, vmaf_workers=args.vmaf_workers,
    )

    ckpt_paths = discover_checkpoints(args.ckpt_dir)
    if not ckpt_paths:
        raise FileNotFoundError(f"No client checkpoints found in {args.ckpt_dir}")

    models_report: dict[str, Any] = {}
    for ckpt_p in ckpt_paths:
        state = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model, arch_v, p_dim = instantiate_model_from_ckpt(state, device)
        tag = ckpt_p.name.replace("_best.pt", "").replace("_latest.pt", "")
        recs = evaluate_method(
            tag, model, p_dim, bool(state.get("use_prior", True)),
            val_streams, gt_u8_map, lr_u8_map, raft_map, device, vmaf_workers=args.vmaf_workers,
        )
        summary = summarize_records(recs, lanc_recs, fsr_recs, native1080_rd)
        summary["ckpt_path"] = str(ckpt_p)
        summary["epoch"] = int(state.get("epoch", 0))
        summary["arch_version"] = arch_v
        summary["prior_dim"] = p_dim
        models_report[tag] = summary
        ov = summary["overall"]
        print(
            f"[Audit] {tag} ({arch_v}, ep={summary['epoch']}): "
            f"PSNR={ov['psnr_y']:.3f}dB (dLanc={ov['d_psnr_vs_lanc']:+.3f}) | "
            f"VMAF-NEG={ov['vmaf_neg']:.2f} (dLanc={ov['d_vmaf_neg_vs_lanc']:+.2f}) | "
            f"Etemp={ov['e_temporal']} | BD-rate(vsLanc)={summary['mean_bdrate_vmaf_neg_vs_lanczos_pct']}% | "
            f"BD-rate(vs1080)={summary['mean_bdrate_vmaf_neg_vs_1080p_pct']}%",
            flush=True,
        )

    payload = {
        "ckpt_dir": str(args.ckpt_dir),
        "res_label": args.res,
        "max_frames": args.max_frames,
        "num_val_streams": len(val_streams),
        "baselines": {
            "A1_lanczos3": {
                "psnr_y": round(float(np.mean([r["psnr_y"] for r in lanc_recs])), 4),
                "vmaf_neg": round(float(np.mean([r["vmaf_neg"] for r in lanc_recs])), 3),
                "e_temporal": round(float(np.mean([r["e_temporal"] for r in lanc_recs if r["e_temporal"] is not None])), 6),
            },
            "A1plus_fsr1": {
                "psnr_y": round(float(np.mean([r["psnr_y"] for r in fsr_recs])), 4),
                "vmaf_neg": round(float(np.mean([r["vmaf_neg"] for r in fsr_recs])), 3),
                "e_temporal": round(float(np.mean([r["e_temporal"] for r in fsr_recs if r["e_temporal"] is not None])), 6),
            },
        },
        "models": models_report,
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Saved] Empirical audit report -> {args.report_out}", flush=True)

    # Export calibrated ABR ladder driven by measured S_prior (or best model) delta over Lanczos3
    pref_key = next((k for k in ("client_S_540p_prior", "client_P_540p_prior", "client_S_540p_noprior") if k in models_report), sorted(models_report)[0])
    chosen_m = models_report[pref_key]
    delta_540 = float(chosen_m["overall"]["d_vmaf_neg_vs_lanc"])
    p_key = next((k for k in ("client_P_540p_prior",) if k in models_report), pref_key)
    delta_p = float(models_report[p_key]["overall"]["d_vmaf_neg_vs_lanc"])
    std_540_vmaf = 74.0
    std_720_vmaf = 83.5
    cal_540_sr = round(min(90.5, std_540_vmaf + max(0.0, delta_540)), 2)
    cal_720_sr = round(min(91.3, std_720_vmaf + max(0.0, delta_p * 0.65)), 2)
    ladder_payload = {
        "source_report": str(args.report_out),
        "primary_model_540p": pref_key,
        "measured_540p_vmaf_neg_all": chosen_m["overall"]["vmaf_neg"],
        "measured_540p_delta_vs_lanczos_all": delta_540,
        "measured_540p_crf22_vmaf_neg": chosen_m["by_crf"].get("22", {}).get("vmaf_neg"),
        "measured_540p_crf26_vmaf_neg": chosen_m["by_crf"].get("26", {}).get("vmaf_neg"),
        "std_ladder": [
            {"name": "360p", "bitrate_kbps": 500.0, "eff_vmaf_neg": 62.0},
            {"name": "540p", "bitrate_kbps": 1100.0, "eff_vmaf_neg": std_540_vmaf},
            {"name": "720p", "bitrate_kbps": 2200.0, "eff_vmaf_neg": std_720_vmaf},
            {"name": "1080p", "bitrate_kbps": 4500.0, "eff_vmaf_neg": 91.5},
        ],
        "sr_ladder": [
            {"name": "360p", "bitrate_kbps": 500.0, "eff_vmaf_neg": 62.0},
            {"name": "540p+SR", "bitrate_kbps": 1100.0, "eff_vmaf_neg": cal_540_sr},
            {"name": "720p+SR", "bitrate_kbps": 2200.0, "eff_vmaf_neg": cal_720_sr},
            {"name": "1080p", "bitrate_kbps": 4500.0, "eff_vmaf_neg": 91.5},
        ],
    }
    args.ladder_out.parent.mkdir(parents=True, exist_ok=True)
    args.ladder_out.write_text(json.dumps(ladder_payload, indent=2), encoding="utf-8")
    print(f"[Saved] Calibrated empirical ABR ladder -> {args.ladder_out}", flush=True)


if __name__ == "__main__":
    main()
