#!/usr/bin/env python3
"""EXP-INF-10: Multi-Trace Real-Network ABR Simulation (Lyapunov BOLA) & Visual Crop / x-t Slice Export.

Zero retraining.
Part 1: Builds the 3-bucket measured PCHIP ladder from EXP-INF-01 26-clip blind test reports,
        loads >=100 real traces per public dataset (FCC Broadband, Norway HSDPA, Ghent 4G/LTE, Lumos5G),
        and simulates Standard ABR vs SR-Aware Rate-Cap / Lyapunov BOLA / RobustMPC.
Part 2: Exports high-resolution PNG crops, amplified residual/halo error maps, and 60-frame x-t
        spatio-temporal slices for 3 representative blind test scenarios.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch

ROOT = Path("/root/workspace/video-chaofen")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from abr_simulator.simulate import (
    POLICIES,
    POLICY_LABELS,
    TIER_WEIGHTS,
    _agg_sim,
    _parse_ladder,
    _round_agg,
    _weighted_combine,
    simulate_session,
)
from client_sdk.baselines.fsr1 import FSR1Baseline, lanczos3_upscale
from research_core.compact_storage import decode_y_planes_uint8
from research_core.dataset import encode_stream_prior_7d
from scripts.eval_protocol import eval_models_bdrate_and_badcases as ev
from scripts.external_sota_models import load_external_sota_models

BUCKET_TRAFFIC_WEIGHTS = ev.BUCKET_TRAFFIC_WEIGHTS
NON_REGRESSION_REBUF_TOL_PP = 0.25


def _resample_trace_1hz(timestamps_s: list[float], kbps_vals: list[float], min_len: int = 60, max_len: int = 240) -> list[list[float]]:
    if len(timestamps_s) < 2:
        return []
    t0 = timestamps_s[0]
    ts = np.asarray([t - t0 for t in timestamps_s], dtype=np.float64)
    ks = np.asarray(kbps_vals, dtype=np.float64)
    dur = float(ts[-1])
    if dur < 10.0:
        return []
    grid = np.arange(0.0, dur, 1.0)
    # Step/linear interpolation clipped to [50, 200000] kbps
    interp_k = np.interp(grid, ts, ks).clip(50.0, 200_000.0)
    if len(interp_k) < min_len:
        # Tile short logs cleanly to at least 120s
        reps = int(np.ceil(120.0 / len(interp_k)))
        interp_k = np.tile(interp_k, reps)[:120]
    chunks: list[list[float]] = []
    if len(interp_k) >= 2 * min_len:
        step = 120
        for s0 in range(0, len(interp_k) - min_len + 1, step):
            seg = interp_k[s0 : min(s0 + max_len, len(interp_k))]
            if len(seg) >= min_len:
                chunks.append([round(float(v), 2) for v in seg])
    else:
        chunks.append([round(float(v), 2) for v in interp_k[:max_len]])
    return chunks


def load_public_trace_suites(max_per_suite: int = 120) -> dict[str, list[list[float]]]:
    trace_root = ROOT / "abr_simulator" / "traces"
    suites: dict[str, list[list[float]]] = {
        "FCC_Broadband": [],
        "Norway_HSDPA": [],
        "Ghent_4G_LTE": [],
        "Lumos5G": [],
    }

    # 1. FCC Broadband (time_s, mbps)
    fcc_files = sorted(set((trace_root / "real_world_bw").rglob("trace_*")))
    for fp in fcc_files:
        if not fp.is_file():
            continue
        ts, ks = [], []
        for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.strip().split()
            if len(parts) >= 2:
                try:
                    ts.append(float(parts[0]))
                    ks.append(float(parts[1]) * 1000.0)
                except ValueError:
                    continue
        suites["FCC_Broadband"].extend(_resample_trace_1hz(ts, ks, min_len=60, max_len=120))
        if len(suites["FCC_Broadband"]) >= max_per_suite:
            break
    suites["FCC_Broadband"] = suites["FCC_Broadband"][:max_per_suite]

    # 2. Norway HSDPA (time_s, mbps)
    norway_files = sorted((trace_root / "real_world_bw" / "traces_3gp").glob("*.log"))
    norway_files += sorted(
        p for p in (trace_root / "real_world_bw" / "fcc_and_hsdpa" / "cooked_traces").glob("*.log")
        if not p.name.startswith("trace_")
    )
    for fp in norway_files:
        ts, ks = [], []
        for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.strip().split()
            if len(parts) >= 2:
                try:
                    ts.append(float(parts[0]))
                    ks.append(float(parts[1]) * 1000.0)
                except ValueError:
                    continue
        suites["Norway_HSDPA"].extend(_resample_trace_1hz(ts, ks, min_len=60, max_len=120))
        if len(suites["Norway_HSDPA"]) >= max_per_suite:
            break
    suites["Norway_HSDPA"] = suites["Norway_HSDPA"][:max_per_suite]

    # 3. Ghent 4G/LTE (epoch_ms, exp_ms, lat, lon, bytes, interval_ms)
    ghent_files = sorted((trace_root / "belgium_4g").glob("*.log"))
    for fp in ghent_files:
        ts, ks = [], []
        for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.strip().split()
            if len(parts) >= 6:
                try:
                    exp_s = float(parts[1]) / 1000.0
                    nbytes = float(parts[4])
                    dur_ms = max(1.0, float(parts[5]))
                    kbps = (nbytes * 8.0) / dur_ms
                    ts.append(exp_s)
                    ks.append(kbps)
                except ValueError:
                    continue
        suites["Ghent_4G_LTE"].extend(_resample_trace_1hz(ts, ks, min_len=60, max_len=120))
        if len(suites["Ghent_4G_LTE"]) >= max_per_suite:
            break
    suites["Ghent_4G_LTE"] = suites["Ghent_4G_LTE"][:max_per_suite]

    # 4. Lumos5G (run_num, seq_num, ..., Throughput [Mbps])
    lumos_csv = trace_root / "Lumos5G-v1.0.csv"
    if lumos_csv.is_file():
        by_run: dict[str, list[float]] = defaultdict(list)
        with open(lumos_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    tp_mbps = float(r["Throughput"])
                    by_run[r["run_num"]].append(max(50.0, tp_mbps * 1000.0))
                except (KeyError, ValueError):
                    continue
        for run_id in sorted(by_run):
            arr = by_run[run_id]
            if len(arr) < 40:
                continue
            if len(arr) < 60:
                arr = (arr * 2)[:60]
            suites["Lumos5G"].append([round(float(v), 2) for v in arr[:120]])
            if len(suites["Lumos5G"]) >= max_per_suite:
                break

    return suites


def simulate_multitrace_abr(out_json: Path, r540_path: Path, r720_path: Path, vmaf_cap: float = 88.0) -> None:
    d540 = json.loads(r540_path.read_text(encoding="utf-8"))
    d720 = json.loads(r720_path.read_text(encoding="utf-8")) if r720_path.is_file() else {}
    ladder_payload = ev.build_three_bucket_ladder(
        models_540=d540.get("models", {}),
        models_720=d720.get("models", {}),
        report_540_path=r540_path,
        report_720_path=r720_path if r720_path.is_file() else None,
        lanczos_540=(d540.get("baselines", {}).get("A1_lanczos3", {}) or {}).get("per_stream_records"),
        lanczos_720=(d720.get("baselines", {}).get("A1_lanczos3", {}) or {}).get("per_stream_records"),
        native_1080p_rd=ev._deserialize_native_rd(d540.get("native_1080p_rd")),
    )
    bucket_ladders = ladder_payload["bucket_ladders"]
    suites = load_public_trace_suites(max_per_suite=120)

    rng = np.random.default_rng(2026)
    suite_results: dict[str, Any] = {}
    for suite_name, traces in suites.items():
        if not traces:
            continue
        flat_traces = [v for tr in traces for v in tr]
        # Per-trace weighted MB/min across buckets & tiers for bootstrap 95% CI
        per_trace_policy_mb: dict[str, list[float]] = {p: [] for p in POLICIES}
        per_trace_policy_qoe: dict[str, list[float]] = {p: [] for p in POLICIES}
        per_trace_policy_rebuf: dict[str, list[float]] = {p: [] for p in POLICIES}
        per_trace_policy_vmaf: dict[str, list[float]] = {p: [] for p in POLICIES}
        per_trace_policy_sw: dict[str, list[float]] = {p: [] for p in POLICIES}

        for tr in traces:
            for pol in POLICIES:
                bucket_items_mb, bucket_items_qoe, bucket_items_reb, bucket_items_vmaf, bucket_items_sw = [], [], [], [], []
                for b_name, b_w in BUCKET_TRAFFIC_WEIGHTS.items():
                    if b_name not in bucket_ladders:
                        continue
                    b_data = bucket_ladders[b_name]
                    if pol == "standard_abr":
                        std_l = _parse_ladder(b_data["std_ladder"])
                        r = simulate_session(tr, std_l, vmaf_cap=None, policy="standard_abr")
                        bucket_items_mb.append((b_w, r["mb_per_min"]))
                        bucket_items_qoe.append((b_w, r["qoe_vmaf"]))
                        bucket_items_reb.append((b_w, r["rebuf_ratio_pct"]))
                        bucket_items_vmaf.append((b_w, r["avg_vmaf_neg"]))
                        bucket_items_sw.append((b_w, r["switches"]))
                    else:
                        t_mb, t_qoe, t_reb, t_vmaf, t_sw = [], [], [], [], []
                        for tier, t_w in TIER_WEIGHTS.items():
                            sr_l = _parse_ladder(b_data["tiers"][tier])
                            r = simulate_session(tr, sr_l, vmaf_cap=vmaf_cap, policy=pol)
                            t_mb.append((t_w, r["mb_per_min"]))
                            t_qoe.append((t_w, r["qoe_vmaf"]))
                            t_reb.append((t_w, r["rebuf_ratio_pct"]))
                            t_vmaf.append((t_w, r["avg_vmaf_neg"]))
                            t_sw.append((t_w, r["switches"]))
                        def _wavg(xs):
                            ws = sum(w for w, _ in xs) or 1.0
                            return sum(w * v for w, v in xs) / ws
                        bucket_items_mb.append((b_w, _wavg(t_mb)))
                        bucket_items_qoe.append((b_w, _wavg(t_qoe)))
                        bucket_items_reb.append((b_w, _wavg(t_reb)))
                        bucket_items_vmaf.append((b_w, _wavg(t_vmaf)))
                        bucket_items_sw.append((b_w, _wavg(t_sw)))
                def _wavg_b(xs):
                    ws = sum(w for w, _ in xs) or 1.0
                    return sum(w * v for w, v in xs) / ws
                per_trace_policy_mb[pol].append(_wavg_b(bucket_items_mb))
                per_trace_policy_qoe[pol].append(_wavg_b(bucket_items_qoe))
                per_trace_policy_rebuf[pol].append(_wavg_b(bucket_items_reb))
                per_trace_policy_vmaf[pol].append(_wavg_b(bucket_items_vmaf))
                per_trace_policy_sw[pol].append(_wavg_b(bucket_items_sw))

        std_mb = np.asarray(per_trace_policy_mb["standard_abr"])
        std_qoe = float(np.mean(per_trace_policy_qoe["standard_abr"]))
        std_reb = float(np.mean(per_trace_policy_rebuf["standard_abr"]))
        std_vmaf = float(np.mean(per_trace_policy_vmaf["standard_abr"]))

        pol_summary = {}
        n_tr = len(traces)
        boot_idx = rng.integers(0, n_tr, size=(2000, n_tr))
        for pol in POLICIES:
            mb_arr = np.asarray(per_trace_policy_mb[pol])
            sav_mean = float(100.0 * (1.0 - mb_arr.mean() / max(std_mb.mean(), 1e-6)))
            boot_sav = 100.0 * (1.0 - mb_arr[boot_idx].mean(axis=1) / np.maximum(std_mb[boot_idx].mean(axis=1), 1e-6))
            ci_lo, ci_hi = float(np.percentile(boot_sav, 2.5)), float(np.percentile(boot_sav, 97.5))
            reb_mean = float(np.mean(per_trace_policy_rebuf[pol]))
            qoe_mean = float(np.mean(per_trace_policy_qoe[pol]))
            vmaf_mean = float(np.mean(per_trace_policy_vmaf[pol]))
            pol_summary[pol] = {
                "label": POLICY_LABELS[pol],
                "mb_per_min": round(float(mb_arr.mean()), 3),
                "cdn_bytes_saving_pct": round(sav_mean, 2),
                "saving_95ci_pct": [round(ci_lo, 2), round(ci_hi, 2)],
                "avg_vmaf_neg": round(vmaf_mean, 2),
                "rebuf_ratio_pct": round(reb_mean, 3),
                "switches": round(float(np.mean(per_trace_policy_sw[pol])), 2),
                "qoe_vmaf": round(qoe_mean, 3),
                "rebuffer_non_regression": bool(reb_mean <= std_reb + NON_REGRESSION_REBUF_TOL_PP),
                "qoe_non_regression": bool(qoe_mean >= std_qoe),
            }

        suite_results[suite_name] = {
            "num_traces": n_tr,
            "trace_bw_stats_kbps": {
                "mean": round(float(np.mean(flat_traces)), 1),
                "p10": round(float(np.percentile(flat_traces, 10)), 1),
                "p50": round(float(np.percentile(flat_traces, 50)), 1),
                "p90": round(float(np.percentile(flat_traces, 90)), 1),
            },
            "policies": pol_summary,
        }
        print(
            f"[EXP-INF-10 ABR] {suite_name} (n={n_tr}): "
            f"RateCap={pol_summary['sr_rate_cap']['cdn_bytes_saving_pct']}% | "
            f"BOLA={pol_summary['sr_bola']['cdn_bytes_saving_pct']}% | "
            f"MPC={pol_summary['sr_robust_mpc']['cdn_bytes_saving_pct']}%",
            flush=True,
        )

    out_payload = {
        "vmaf_cap": vmaf_cap,
        "bola_formula": "Lyapunov BOLA: (V * (utility(r) + gamma) - buf_s) / size_bits(r)",
        "test_ladder_meta": {
            "source_540p": str(r540_path),
            "source_720p": str(r720_path),
            "bucket_policy": ladder_payload["bucket_policy"],
            "bucket_ladders": bucket_ladders,
        },
        "trace_suites": suite_results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"[EXP-INF-10] Wrote {out_json}", flush=True)


@torch.no_grad()
def export_visual_crops_and_xt(crop_dir: Path, device: torch.device) -> None:
    """Export lossless PNG crops, amplified residual maps, and 60-frame x-t slices."""
    crop_dir.mkdir(parents=True, exist_ok=True)
    all_streams, test_streams, _ = ev.load_eval_streams("test", "540p", max_streams=0)
    manifest = {m["source_content_id"]: m for m in json.loads((ROOT / "manifests" / "dataset_manifest.json").read_text())}

    targets = [
        ("scc_slide_editing", "libx265", "vod", 26, 20, "scc_ui_text"),
        ("hevc_cactus", "libx265", "vod", 34, 40, "hevc_deblock"),
        ("uvg_jockey", "libx264", "vod", 30, 30, "uvg_motion"),
    ]

    ckpt_s = torch.load(ROOT / "checkpoints" / "v3" / "client_S_540p_prior_best.pt", map_location="cpu", weights_only=False)
    mod_s, _, _ = ev.instantiate_model_from_ckpt(ckpt_s, device)
    ckpt_p = torch.load(ROOT / "checkpoints" / "v3" / "client_P_540p_prior_best.pt", map_location="cpu", weights_only=False)
    mod_p, _, _ = ev.instantiate_model_from_ckpt(ckpt_p, device)
    fsr = FSR1Baseline(scale=2.0).to(device).eval()
    ext = load_external_sota_models(device)
    span_mod = ext["ZeroShot_SPAN_x2_ch48"]

    summary_crops = []
    for cid, codec, mode, crf, f_idx, tag in targets:
        stream = next(
            (s for s in test_streams if s["source_content_id"] == cid and s["codec"] == codec and s["mode"] == mode and int(s["crf"]) == crf),
            None,
        )
        if stream is None:
            print(f"[WARN] Visual crop stream missing: {cid} {codec} crf{crf}", flush=True)
            continue

        gt_u8 = decode_y_planes_uint8(Path(manifest[cid]["file_path"]), max_frames=90)
        lr_u8 = decode_y_planes_uint8(Path(stream["encoded_path"]), max_frames=90)
        n_f = min(int(gt_u8.shape[0]), int(lr_u8.shape[0]), 60)
        gt_np_all = gt_u8[:n_f].numpy()
        lr_t = lr_u8[:n_f].unsqueeze(1).to(device=device, dtype=torch.float32) / 255.0
        pr_t = ev.build_prior_tensor(stream, 7, device)

        # Predict 60 frames for all methods (needed for both single-frame crop & x-t slice)
        def _run_ffmpeg_lanczos_u8(x_t: torch.Tensor) -> np.ndarray:
            arr_u8 = (x_t[:, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            p = subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray",
                    "-s", f"{arr_u8.shape[2]}x{arr_u8.shape[1]}", "-r", "30", "-i", "pipe:0",
                    "-vf", "scale=1920:1080:flags=lanczos+accurate_rnd+full_chroma_int",
                    "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
                ],
                input=arr_u8.tobytes(), capture_output=True, check=True,
            )
            return np.frombuffer(p.stdout, dtype=np.uint8).reshape(arr_u8.shape[0], 1080, 1920).copy()

        def _to_u8(t: torch.Tensor) -> np.ndarray:
            return (t[:, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)

        baked_s = mod_s.bake_segment_prior(pr_t[0]).half()
        baked_p = mod_p.bake_segment_prior(pr_t[0]).half()
        preds_u8 = {
            "GT": gt_np_all,
            "Keys_Bicubic": _to_u8(lanczos3_upscale(lr_t, 2.0)),
            "Exact_Lanczos3": _run_ffmpeg_lanczos_u8(lr_t),
            "AMD_FSR1": _to_u8(fsr(lr_t)),
            "ZeroShot_SPAN": _to_u8(span_mod(lr_t)),
            "CodecSR_S": _to_u8(torch.cat([baked_s(lr_t[i : i + 10].half(), None).float() for i in range(0, n_f, 10)], dim=0)),
            "CodecSR_P": _to_u8(torch.cat([baked_p(lr_t[i : i + 10].half(), None).float() for i in range(0, n_f, 10)], dim=0)),
        }

        # Pick 320x320 crop with highest GT gradient energy (avoiding black borders)
        f_pick = min(f_idx, n_f - 1)
        g_frame = gt_np_all[f_pick].astype(np.float32)
        gx = np.abs(np.diff(g_frame, axis=1, prepend=g_frame[:, :1]))
        gy = np.abs(np.diff(g_frame, axis=0, prepend=g_frame[:1, :]))
        grad = gx + gy
        crop_sz = 320
        best_score, best_y, best_x = -1.0, 380, 800
        for yy in range(120, 1080 - crop_sz - 120, 40):
            for xx in range(280, 1920 - crop_sz - 280, 40):
                sc = float(grad[yy : yy + crop_sz, xx : xx + crop_sz].mean())
                if sc > best_score:
                    best_score, best_y, best_x = sc, yy, xx

        scen_dir = crop_dir / f"{tag}_{cid}_{codec}_crf{crf}"
        scen_dir.mkdir(parents=True, exist_ok=True)
        gt_crop = gt_np_all[f_pick, best_y : best_y + crop_sz, best_x : best_x + crop_sz]
        tile_imgs = []
        for mname, arr in preds_u8.items():
            crop = arr[f_pick, best_y : best_y + crop_sz, best_x : best_x + crop_sz]
            Image.fromarray(crop, mode="L").save(scen_dir / f"{mname}.png")
            tile_imgs.append(Image.fromarray(crop, mode="L"))
            if mname in ("Keys_Bicubic", "AMD_FSR1", "ZeroShot_SPAN", "CodecSR_S", "CodecSR_P"):
                err = np.clip(np.abs(crop.astype(np.float32) - gt_crop.astype(np.float32)) * 4.0, 0, 255).astype(np.uint8)
                Image.fromarray(err, mode="L").save(scen_dir / f"Residual4x_{mname}.png")

        # Composite horizontal strip
        comp = Image.new("L", (crop_sz * len(tile_imgs), crop_sz))
        for i, im in enumerate(tile_imgs):
            comp.paste(im, (i * crop_sz, 0))
        comp.save(scen_dir / "Composite_Compare.png")

        # 60-frame x-t spatio-temporal slice along y_row = best_y + crop_sz // 2, x in [best_x : best_x + 480]
        y_row = best_y + crop_sz // 2
        x0 = max(0, min(best_x, 1920 - 480))
        xt_strip = Image.new("L", (480, n_f * 5))
        for mname in ("GT", "Keys_Bicubic", "AMD_FSR1", "CodecSR_S", "CodecSR_P"):
            xt_arr = preds_u8[mname][:, y_row, x0 : x0 + 480]
            Image.fromarray(xt_arr, mode="L").save(scen_dir / f"XT_Slice_60f_{mname}.png")
        for idx_m, mname in enumerate(("GT", "Keys_Bicubic", "AMD_FSR1", "CodecSR_S", "CodecSR_P")):
            xt_arr = preds_u8[mname][:, y_row, x0 : x0 + 480]
            xt_strip.paste(Image.fromarray(xt_arr, mode="L"), (0, idx_m * n_f))
        xt_strip.save(scen_dir / "XT_Slice_60f_Stacked.png")

        summary_crops.append({
            "scenario": tag,
            "cid": cid,
            "stream": f"{codec}_{mode}_crf{crf}",
            "frame": f_pick,
            "crop_yx": [best_y, best_x, crop_sz],
            "out_dir": str(scen_dir),
        })
        print(f"[EXP-INF-10 Visual] Exported {tag} -> {scen_dir}", flush=True)

    (crop_dir / "visual_crops_manifest.json").write_text(json.dumps(summary_crops, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-INF-10: Multi-Trace ABR & Visual Crop Export")
    parser.add_argument("--report-540p", type=Path, default=ROOT / "reports" / "paper_inf" / "EXP_INF_01_test_540p_full24.json")
    parser.add_argument("--report-720p", type=Path, default=ROOT / "reports" / "paper_inf" / "EXP_INF_01_test_720p_full24.json")
    parser.add_argument("--out-json", type=Path, default=ROOT / "reports" / "paper_inf" / "EXP_INF_10_abr_multitrace.json")
    parser.add_argument("--crop-dir", type=Path, default=ROOT / "reports" / "paper_inf" / "visual_crops")
    parser.add_argument("--skip-abr", action="store_true")
    parser.add_argument("--skip-visuals", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.skip_abr:
        simulate_multitrace_abr(args.out_json, args.report_540p, args.report_720p)
    if not args.skip_visuals:
        export_visual_crops_and_xt(args.crop_dir, device)


if __name__ == "__main__":
    main()
