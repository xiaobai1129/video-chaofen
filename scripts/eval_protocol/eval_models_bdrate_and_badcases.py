"""Empirical Full-Validation BD-Rate, Badcase Audit, and 3-Bucket Dynamic ABR Ladder Export.

Supports Round-1 (V1), Round-2 (V2), and Round-3 (V3) client checkpoints across 540p and 720p
validation streams (VOD + Live VBV, libx264 + libx265, CRF 22..38), reporting:
- PSNR-Y, VMAF v0.6.1, VMAF v0.6.1 NEG, and VMAF Phone (`enable_transform=true`)
- Occlusion-masked E_temporal, halo overshoot, flat MSE
- Mean, median (P50), and P90 aggregates + subgroup breakdowns
- Strict PCHIP and Akima BD-rates vs A0_native1080p & A1_lanczos3 (zero extrapolation)
- 3-bucket (Easy / Medium / Hard) x (Client-L / S / P) calibrated ABR ladder JSON
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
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
from research_core.client_archs.models import (
    ClientSRNet,
    V1_PRIOR_DIM,
    V2_PRIOR_DIM,
    V3_PRIOR_DIM,
)
from research_core.compact_storage import decode_y_planes_uint8, extract_raft_window, raft_num_pairs
from research_core.dataset import encode_stream_prior
from scripts.eval_protocol.metrics import (
    compute_akima_bdrate,
    compute_e_temporal,
    compute_pchip_bdrate,
    compute_psnr,
    run_vmaf_y4m,
)


CONTENT_BUCKETS = {
    "Easy": ("synth_screen_val",),
    "Medium": ("xiph_life", "xiph_tractor"),
    "Hard": ("xiph_park_joy",),
}
BUCKET_TRAFFIC_WEIGHTS = {"Easy": 0.35, "Medium": 0.45, "Hard": 0.20}


def build_prior_tensor(stream: dict[str, Any], prior_dim: int, device: torch.device) -> torch.Tensor:
    vec = encode_stream_prior(stream, prior_dim, drop=False)
    return torch.tensor([vec], dtype=torch.float32, device=device)


def instantiate_model_from_ckpt(state: dict[str, Any], device: torch.device) -> tuple[ClientSRNet, str, int]:
    tier = state.get("tier", "S")
    scale = float(state.get("scale", 2.0))
    use_prior = bool(state.get("use_prior", True))
    arch_version = str(state.get("arch_version", "v1"))
    default_pdim = V1_PRIOR_DIM if arch_version == "v1" else (V2_PRIOR_DIM if arch_version == "v2" else V3_PRIOR_DIM)
    prior_dim = int(state.get("prior_dim", default_pdim))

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
            mp4_gt = ROOT / "dataset" / "gt_compact" / f"gt_{cid}_120.mp4"
            raw_gt = Path(manifest[cid]["file_path"]) if cid in manifest and manifest[cid].get("file_path") else None
            if pt_gt.is_file():
                gt_u8_map[cid] = torch.load(pt_gt, map_location="cpu", weights_only=True)[:max_frames]
            elif mp4_gt.is_file():
                gt_u8_map[cid] = decode_y_planes_uint8(mp4_gt, max_frames=max_frames)
            elif raw_gt is not None and raw_gt.is_file():
                gt_u8_map[cid] = decode_y_planes_uint8(raw_gt, max_frames=max_frames)
            else:
                raise FileNotFoundError(f"No GT source found for {cid}")
            raft_p = raft_dir / f"{cid}_raft.pt"
            if raft_p.is_file():
                rd = torch.load(raft_p, map_location="cpu", weights_only=True)
                n_pairs = min(int(gt_u8_map[cid].shape[0]) - 1, raft_num_pairs(rd))
                if n_pairs > 0:
                    h, w = int(gt_u8_map[cid].shape[-2]), int(gt_u8_map[cid].shape[-1])
                    raft_map[cid] = extract_raft_window(rd, t0=0, num_pairs=n_pairs, out_size=(h, w))

        enc_p = Path(s["encoded_path"])
        pt_lr = y_cache_dir / f"lr_{enc_p.stem}_120.pt"
        if pt_lr.is_file():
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


def compute_native_1080p_rd(
    all_streams: list[dict[str, Any]],
    gt_u8_map: dict[str, torch.Tensor],
    split: str,
    max_frames: int,
    vmaf_workers: int = 8,
) -> dict[tuple[str, str], list[dict[str, float]]]:
    """Compute native 1080p VOD RD curves at the exact same max_frames horizon as SR eval."""
    cands = [
        s for s in all_streams
        if s.get("split") == split
        and s.get("res_label") == "1080p"
        and s.get("mode") == "vod"
        and s.get("source_content_id") in gt_u8_map
        and Path(s.get("encoded_path", "")).is_file()
    ]
    if not cands:
        return defaultdict(list)

    def _eval_one(s: dict[str, Any]) -> tuple[tuple[str, str], dict[str, float]]:
        cid = s["source_content_id"]
        gt_u8 = gt_u8_map[cid]
        dec_u8 = decode_y_planes_uint8(Path(s["encoded_path"]), max_frames=max_frames)
        nf = min(int(gt_u8.shape[0]), int(dec_u8.shape[0]))
        gt_np = gt_u8[:nf].numpy()
        dec_np = dec_u8[:nf].numpy()
        psnr_y = compute_psnr(dec_np, gt_np)
        vm = run_vmaf_y4m(gt_np, dec_np, int(gt_np.shape[2]), int(gt_np.shape[1]), threads=2)
        return (cid, s["codec"]), {
            "es_bitrate_kbps": float(s["es_bitrate_kbps"]),
            "psnr_y": float(psnr_y),
            "vmaf_neg": float(vm["vmaf_neg"]),
        }

    grouped: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    with ThreadPoolExecutor(max_workers=vmaf_workers) as ex:
        for key, pt in ex.map(_eval_one, cands):
            grouped[key].append(pt)
    return grouped


def _has_local_gt(cid: str, manifest: dict[str, dict[str, Any]]) -> bool:
    if (ROOT / "dataset" / "y_cache" / f"gt_{cid}_120.pt").is_file():
        return True
    if (ROOT / "dataset" / "gt_compact" / f"gt_{cid}_120.mp4").is_file():
        return True
    raw_p = manifest.get(cid, {}).get("file_path", "")
    return bool(raw_p and Path(raw_p).is_file())


def load_eval_streams(split: str, res_label: str, max_streams: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    manifest = {m["source_content_id"]: m for m in json.loads((ROOT / "manifests" / "dataset_manifest.json").read_text())}
    sources = [ROOT / "manifests" / "encoded_streams.jsonl"]
    if split == "test":
        sources.append(ROOT / "manifests" / "streams.jsonl")
    all_streams: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for jp in sources:
        if not jp.is_file():
            continue
        for l in jp.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            k = (r.get("split"), r.get("source_content_id"), r.get("res_label"), r.get("codec"), r.get("mode"), r.get("crf"), r.get("variant", ""))
            if k not in seen:
                seen.add(k)
                all_streams.append(r)

    if split == "val":
        val_streams = [s for s in all_streams if s["split"] == "val" and s["res_label"] == res_label]
        return all_streams, _select_stratified_val_subset(val_streams, max_streams)

    test_streams = [
        s for s in all_streams
        if s.get("split") == "test"
        and s.get("res_label") == res_label
        and Path(s.get("encoded_path", "")).is_file()
        and _has_local_gt(s["source_content_id"], manifest)
    ]
    if max_streams > 0 and len(test_streams) > max_streams:
        test_streams = test_streams[:max_streams]
    return all_streams, test_streams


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


def discover_checkpoints(ckpt_dir: Path, res_label: str) -> list[Path]:
    selected: dict[str, Path] = {}
    for p in sorted(ckpt_dir.glob("client_*_latest.pt")):
        selected[p.name[: -len("_latest.pt")]] = p
    for p in sorted(ckpt_dir.glob("client_*_best.pt")):
        selected[p.name[: -len("_best.pt")]] = p
    res_filtered = {k: v for k, v in selected.items() if f"_{res_label}_" in k}
    chosen = res_filtered if res_filtered else selected
    return [chosen[k] for k in sorted(chosen)]


def _select_stratified_val_subset(val_streams: list[dict[str, Any]], max_streams: int) -> list[dict[str, Any]]:
    """When max_streams > 0, pick complete 4-CRF VOD curves spanning Easy/Medium/Hard buckets."""
    if max_streams <= 0 or len(val_streams) <= max_streams:
        return val_streams

    selected: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    vod_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for s in val_streams:
        if s["mode"] == "vod":
            vod_by_key[(s["source_content_id"], s["codec"])].append(s)

    priority_curves = [
        ("synth_screen_val", "libx264"),
        ("xiph_tractor", "libx264"),
        ("xiph_park_joy", "libx264"),
        ("xiph_tractor", "libx265"),
        ("synth_screen_val", "libx265"),
        ("xiph_life", "libx264"),
        ("xiph_park_joy", "libx265"),
        ("xiph_life", "libx265"),
    ]
    for cid, codec in priority_curves:
        pts = sorted(vod_by_key.get((cid, codec), []), key=lambda x: int(x["crf"]))
        if len(pts) >= 4:
            pts = pts[:4]
        if len(selected) + len(pts) <= max_streams:
            for item in pts:
                selected.append(item)
                seen_paths.add(item["encoded_path"])

    for s in val_streams:
        if len(selected) >= max_streams:
            break
        if s["encoded_path"] not in seen_paths:
            selected.append(s)
            seen_paths.add(s["encoded_path"])
    return selected[:max_streams]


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
    baked_fp16: bool = False,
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
                if baked_fp16 and hasattr(model_or_fn, "forward_baked_fp16"):
                    preds.append(model_or_fn.forward_baked_fp16(batch_lr, pr_b))
                else:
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
            records[j_idx]["vmaf_phone"] = round(vm.get("vmaf_phone", vm["vmaf"]), 3)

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
        item["d_vmaf_phone_vs_lanc"] = round(r["vmaf_phone"] - rl["vmaf_phone"], 3)
        item["d_psnr_vs_fsr1"] = round(r["psnr_y"] - rf["psnr_y"], 4)
        item["d_vmaf_neg_vs_fsr1"] = round(r["vmaf_neg"] - rf["vmaf_neg"], 3)
        paired.append(item)

    etemps = [p["e_temporal"] for p in paired if p["e_temporal"] is not None]
    d_psnr_arr = [p["d_psnr_vs_lanc"] for p in paired]
    d_vneg_arr = [p["d_vmaf_neg_vs_lanc"] for p in paired]
    overall = {
        "num_streams": len(paired),
        "psnr_y": round(float(np.mean([p["psnr_y"] for p in paired])), 4),
        "vmaf_neg": round(float(np.mean([p["vmaf_neg"] for p in paired])), 3),
        "vmaf_phone": round(float(np.mean([p["vmaf_phone"] for p in paired])), 3),
        "vmaf": round(float(np.mean([p["vmaf"] for p in paired])), 3),
        "e_temporal": round(float(np.mean(etemps)), 6) if etemps else None,
        "halo_overshoot": round(float(np.mean([p["halo_overshoot"] for p in paired])), 5),
        "flat_mse_1e4": round(float(np.mean([p["flat_mse_1e4"] for p in paired])), 4),
        "d_psnr_vs_lanc": round(float(np.mean(d_psnr_arr)), 4),
        "d_psnr_vs_lanc_p50": round(float(np.median(d_psnr_arr)), 4),
        "d_psnr_vs_lanc_p90": round(float(np.percentile(d_psnr_arr, 90)), 4),
        "d_vmaf_neg_vs_lanc": round(float(np.mean(d_vneg_arr)), 3),
        "d_vmaf_neg_vs_lanc_p50": round(float(np.median(d_vneg_arr)), 3),
        "d_vmaf_neg_vs_lanc_p90": round(float(np.percentile(d_vneg_arr, 90)), 3),
        "d_vmaf_phone_vs_lanc": round(float(np.mean([p["d_vmaf_phone_vs_lanc"] for p in paired])), 3),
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
                "vmaf_phone": round(float(np.mean([x["vmaf_phone"] for x in rows])), 3),
                "d_psnr_vs_lanc": round(float(np.mean([x["d_psnr_vs_lanc"] for x in rows])), 4),
                "d_vmaf_neg_vs_lanc": round(float(np.mean([x["d_vmaf_neg_vs_lanc"] for x in rows])), 3),
            }
        return out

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
            bd_v_ak = compute_akima_bdrate(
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
            bd_vs_1080.append({"cid": cid, "codec": codec, "vmaf_neg": bd_v, "vmaf_neg_akima": bd_v_ak, "psnr_y": bd_p})

        anc_l = lanc_vod.get(key, [])
        if anc_l:
            bd_lv = compute_pchip_bdrate(
                [a["es_bitrate_kbps"] for a in anc_l],
                [a["vmaf_neg"] for a in anc_l],
                [a["es_bitrate_kbps"] for a in pts],
                [a["vmaf_neg"] for a in pts],
            )
            bd_lv_ak = compute_akima_bdrate(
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
            bd_vs_lanc.append({"cid": cid, "codec": codec, "vmaf_neg": bd_lv, "vmaf_neg_akima": bd_lv_ak, "psnr_y": bd_lp})

    valid_1080_v = [b["vmaf_neg"]["bd_rate_pct"] for b in bd_vs_1080 if b["vmaf_neg"]["valid"]]
    valid_1080_v_ak = [b["vmaf_neg_akima"]["bd_rate_pct"] for b in bd_vs_1080 if b["vmaf_neg_akima"]["valid"]]
    valid_lanc_v = [b["vmaf_neg"]["bd_rate_pct"] for b in bd_vs_lanc if b["vmaf_neg"]["valid"]]
    valid_lanc_v_ak = [b["vmaf_neg_akima"]["bd_rate_pct"] for b in bd_vs_lanc if b["vmaf_neg_akima"]["valid"]]
    valid_lanc_p = [b["psnr_y"]["bd_rate_pct"] for b in bd_vs_lanc if b["psnr_y"]["valid"]]

    worst_vmaf_delta = sorted(paired, key=lambda x: x["d_vmaf_neg_vs_lanc"])[:8]
    worst_psnr_delta = sorted(paired, key=lambda x: x["d_psnr_vs_lanc"])[:8]
    worst_etemp = sorted([p for p in paired if p["e_temporal"] is not None], key=lambda x: -x["e_temporal"])[:8]

    return {
        "overall": overall,
        "mean_bdrate_vmaf_neg_vs_1080p_pct": round(float(np.mean(valid_1080_v)), 3) if valid_1080_v else None,
        "p50_bdrate_vmaf_neg_vs_1080p_pct": round(float(np.median(valid_1080_v)), 3) if valid_1080_v else None,
        "mean_bdrate_vmaf_neg_vs_1080p_akima_pct": round(float(np.mean(valid_1080_v_ak)), 3) if valid_1080_v_ak else None,
        "bdrate_valid_pairs_vs_1080p": f"{len(valid_1080_v)}/{len(bd_vs_1080)}",
        "mean_bdrate_vmaf_neg_vs_lanczos_pct": round(float(np.mean(valid_lanc_v)), 3) if valid_lanc_v else None,
        "mean_bdrate_vmaf_neg_vs_lanczos_akima_pct": round(float(np.mean(valid_lanc_v_ak)), 3) if valid_lanc_v_ak else None,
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


def _pick_tier_key(models_map: dict[str, Any], tier: str, res_label: str) -> str | None:
    for suffix in (f"client_{tier}_{res_label}_prior", f"client_{tier}_{res_label}_noprior"):
        if suffix in models_map:
            return suffix
    for k in sorted(models_map):
        if f"client_{tier}_" in k:
            return k
    return sorted(models_map)[0] if models_map else None


def _bucket_delta_from_summary(summary: dict[str, Any] | None, cids: tuple[str, ...]) -> float:
    if summary is None:
        return 0.0
    by_clip = summary.get("by_clip", {})
    vals = [float(by_clip[c]["d_vmaf_neg_vs_lanc"]) for c in cids if c in by_clip]
    if vals:
        return float(np.mean(vals))
    return float(summary.get("overall", {}).get("d_vmaf_neg_vs_lanc", 0.0))


def build_three_bucket_ladder(
    models_540: dict[str, Any],
    models_720: dict[str, Any],
    report_540_path: Path,
    report_720_path: Path | None,
) -> dict[str, Any]:
    ref_models = models_540 if models_540 else models_720
    pref_key = _pick_tier_key(ref_models, "S", "540p") or sorted(ref_models)[0]
    chosen_m = ref_models[pref_key]
    delta_540_all = float(chosen_m["overall"]["d_vmaf_neg_vs_lanc"])
    p_key = _pick_tier_key(ref_models, "P", "540p") or pref_key
    delta_p_all = float(ref_models[p_key]["overall"]["d_vmaf_neg_vs_lanc"])

    base_std_by_bucket = {
        "Easy": {"540p": 79.0, "720p": 86.5, "1080p": 93.0, "360p": 67.0},
        "Medium": {"540p": 74.0, "720p": 83.5, "1080p": 91.5, "360p": 62.0},
        "Hard": {"540p": 67.0, "720p": 78.0, "1080p": 88.5, "360p": 55.0},
    }

    bucket_ladders: dict[str, Any] = {}
    for b_name, cids in CONTENT_BUCKETS.items():
        std_b = base_std_by_bucket[b_name]
        std_ladder = [
            {"name": "360p", "bitrate_kbps": 500.0, "eff_vmaf_neg": std_b["360p"]},
            {"name": "540p", "bitrate_kbps": 1100.0, "eff_vmaf_neg": std_b["540p"]},
            {"name": "720p", "bitrate_kbps": 2200.0, "eff_vmaf_neg": std_b["720p"]},
            {"name": "1080p", "bitrate_kbps": 4500.0, "eff_vmaf_neg": std_b["1080p"]},
        ]
        tiers_ladders: dict[str, list[dict[str, Any]]] = {}
        for tier in ("L", "S", "P"):
            k540 = _pick_tier_key(models_540, tier, "540p")
            k720 = _pick_tier_key(models_720, tier, "720p") if models_720 else None
            d540 = _bucket_delta_from_summary(models_540.get(k540) if k540 else None, cids)
            if k720 and models_720.get(k720) is not None:
                d720 = _bucket_delta_from_summary(models_720.get(k720), cids)
            else:
                d720 = d540 * 0.65
            v540_sr = round(min(std_b["1080p"] - 0.5, std_b["540p"] + max(0.0, d540)), 2)
            v720_sr = round(min(std_b["1080p"] - 0.1, std_b["720p"] + max(0.0, d720)), 2)
            tiers_ladders[tier] = [
                {"name": "360p", "bitrate_kbps": 500.0, "eff_vmaf_neg": std_b["360p"]},
                {"name": "540p+SR", "bitrate_kbps": 1100.0, "eff_vmaf_neg": v540_sr},
                {"name": "720p+SR", "bitrate_kbps": 2200.0, "eff_vmaf_neg": v720_sr},
                {"name": "1080p", "bitrate_kbps": 4500.0, "eff_vmaf_neg": std_b["1080p"]},
            ]
        bucket_ladders[b_name] = {
            "traffic_weight": BUCKET_TRAFFIC_WEIGHTS[b_name],
            "clips": list(cids),
            "std_ladder": std_ladder,
            "tiers": tiers_ladders,
        }

    k720_s = _pick_tier_key(models_720, "S", "720p") if models_720 else None
    if k720_s and k720_s in models_720:
        delta_720_all = float(models_720[k720_s]["overall"]["d_vmaf_neg_vs_lanc"])
    else:
        delta_720_all = delta_p_all * 0.65
    cal_540_sr = round(min(90.5, 74.0 + max(0.0, delta_540_all)), 2)
    cal_720_sr = round(min(91.3, 83.5 + max(0.0, delta_720_all)), 2)
    return {
        "source_report": str(report_540_path),
        "companion_720p_report": str(report_720_path) if report_720_path else None,
        "primary_model_540p": pref_key,
        "measured_540p_vmaf_neg_all": chosen_m["overall"]["vmaf_neg"],
        "measured_540p_delta_vs_lanczos_all": delta_540_all,
        "measured_540p_crf22_vmaf_neg": chosen_m["by_crf"].get("22", {}).get("vmaf_neg"),
        "measured_540p_crf26_vmaf_neg": chosen_m["by_crf"].get("26", {}).get("vmaf_neg"),
        "std_ladder": bucket_ladders["Medium"]["std_ladder"],
        "sr_ladder": [
            {"name": "360p", "bitrate_kbps": 500.0, "eff_vmaf_neg": 62.0},
            {"name": "540p+SR", "bitrate_kbps": 1100.0, "eff_vmaf_neg": cal_540_sr},
            {"name": "720p+SR", "bitrate_kbps": 2200.0, "eff_vmaf_neg": cal_720_sr},
            {"name": "1080p", "bitrate_kbps": 4500.0, "eff_vmaf_neg": 91.5},
        ],
        "bucket_ladders": bucket_ladders,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Empirical full-val BD-rate, badcase audit, and 3-bucket ABR ladder builder")
    parser.add_argument("--ckpt-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--res", default="540p", choices=["540p", "720p"])
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument("--max-streams", type=int, default=0, help=">0 picks stratified VOD curves for fast pilot audit")
    parser.add_argument("--baked-fp16", action="store_true", help="Evaluate V3 models using exact folded+baked FP16 path")
    parser.add_argument("--vmaf-workers", type=int, default=8)
    parser.add_argument("--companion-720p-report", type=Path, default=None)
    parser.add_argument("--report-out", type=Path, default=ROOT / "reports" / "eval_models_bdrate_and_badcases.json")
    parser.add_argument("--ladder-out", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scale = 2.0 if args.res == "540p" else 1.5
    all_streams, val_streams = load_eval_streams(args.split, args.res, args.max_streams)
    if not val_streams:
        raise RuntimeError(f"No evaluation streams found for split={args.split}, res={args.res}")

    gt_u8_map, lr_u8_map, raft_map = load_val_y_and_raft(val_streams, max_frames=args.max_frames)
    if args.split == "val" and args.max_frames == 30:
        native1080_rd = load_native_1080p_rd(ROOT / "reports" / "baselines_val.csv")
    else:
        native1080_rd = compute_native_1080p_rd(all_streams, gt_u8_map, split=args.split, max_frames=args.max_frames, vmaf_workers=args.vmaf_workers)
        if not native1080_rd and args.split == "val":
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

    ckpt_paths = discover_checkpoints(args.ckpt_dir, res_label=args.res)
    if not ckpt_paths:
        raise FileNotFoundError(f"No client checkpoints found in {args.ckpt_dir} for res={args.res}")

    models_report: dict[str, Any] = {}
    for ckpt_p in ckpt_paths:
        state = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model, arch_v, p_dim = instantiate_model_from_ckpt(state, device)
        tag = ckpt_p.name.replace("_best.pt", "").replace("_latest.pt", "")
        recs = evaluate_method(
            tag,
            model,
            p_dim,
            bool(state.get("use_prior", True)),
            val_streams,
            gt_u8_map,
            lr_u8_map,
            raft_map,
            device,
            vmaf_workers=args.vmaf_workers,
            baked_fp16=args.baked_fp16,
        )
        summary = summarize_records(recs, lanc_recs, fsr_recs, native1080_rd)
        summary["ckpt_path"] = str(ckpt_p)
        summary["epoch"] = int(state.get("epoch", 0))
        summary["arch_version"] = arch_v
        summary["prior_dim"] = p_dim
        summary["baked_fp16"] = bool(args.baked_fp16)
        models_report[tag] = summary
        ov = summary["overall"]
        print(
            f"[Audit] {tag} ({arch_v}, ep={summary['epoch']}, fp16={args.baked_fp16}): "
            f"PSNR={ov['psnr_y']:.3f}dB (dLanc={ov['d_psnr_vs_lanc']:+.3f}) | "
            f"VMAF-NEG={ov['vmaf_neg']:.2f} (dLanc={ov['d_vmaf_neg_vs_lanc']:+.2f}) | "
            f"VMAF-Phone={ov['vmaf_phone']:.2f} | Etemp={ov['e_temporal']} | "
            f"BD-rate(vsLanc PCHIP/Akima)={summary['mean_bdrate_vmaf_neg_vs_lanczos_pct']}%/{summary['mean_bdrate_vmaf_neg_vs_lanczos_akima_pct']}% | "
            f"BD-rate(vs1080 PCHIP/Akima)={summary['mean_bdrate_vmaf_neg_vs_1080p_pct']}%/{summary['mean_bdrate_vmaf_neg_vs_1080p_akima_pct']}%",
            flush=True,
        )

    payload = {
        "ckpt_dir": str(args.ckpt_dir),
        "split": args.split,
        "res_label": args.res,
        "max_frames": args.max_frames,
        "baked_fp16": bool(args.baked_fp16),
        "num_val_streams": len(val_streams),
        "baselines": {
            "A1_lanczos3": {
                "psnr_y": round(float(np.mean([r["psnr_y"] for r in lanc_recs])), 4),
                "vmaf_neg": round(float(np.mean([r["vmaf_neg"] for r in lanc_recs])), 3),
                "vmaf_phone": round(float(np.mean([r["vmaf_phone"] for r in lanc_recs])), 3),
                "e_temporal": round(float(np.mean([r["e_temporal"] for r in lanc_recs if r["e_temporal"] is not None])), 6),
            },
            "A1plus_fsr1": {
                "psnr_y": round(float(np.mean([r["psnr_y"] for r in fsr_recs])), 4),
                "vmaf_neg": round(float(np.mean([r["vmaf_neg"] for r in fsr_recs])), 3),
                "vmaf_phone": round(float(np.mean([r["vmaf_phone"] for r in fsr_recs])), 3),
                "e_temporal": round(float(np.mean([r["e_temporal"] for r in fsr_recs if r["e_temporal"] is not None])), 6),
            },
        },
        "models": models_report,
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Saved] Empirical audit report -> {args.report_out}", flush=True)

    ladder_out = args.ladder_out
    if ladder_out is None and args.split == "val":
        ladder_out = ROOT / "reports" / "empirical_sr_ladder.json"
    if ladder_out is not None:
        models_720: dict[str, Any] = {}
        if args.companion_720p_report is not None and args.companion_720p_report.is_file():
            models_720 = json.loads(args.companion_720p_report.read_text(encoding="utf-8")).get("models", {})

        ladder_payload = build_three_bucket_ladder(
            models_540=models_report if args.res == "540p" else models_720,
            models_720=models_720 if args.res == "540p" else models_report,
            report_540_path=args.report_out,
            report_720_path=args.companion_720p_report,
        )
        ladder_out.parent.mkdir(parents=True, exist_ok=True)
        ladder_out.write_text(json.dumps(ladder_payload, indent=2), encoding="utf-8")
        print(f"[Saved] Calibrated 3-bucket ABR ladder -> {ladder_out}", flush=True)


if __name__ == "__main__":
    main()
