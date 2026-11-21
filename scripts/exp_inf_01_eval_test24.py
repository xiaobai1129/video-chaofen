#!/usr/bin/env python3
"""EXP-INF-01: Blind 26-Clip Test Evaluation & Inferential Statistics.

Runs eval_models_bdrate_and_badcases.py (--split test --max-frames 120 --baked-fp16)
on 540p and 720p, and computes:
  1. Paired Wilcoxon signed-rank tests vs A1_lanczos3 and A1plus_fsr1 with Holm-Bonferroni correction.
  2. 10,000-resample content-block (clip-level) Bootstrap 95% CIs.
  3. Domain breakdowns across UVG-16, Xiph-Test-2, HEVC Class B (5), JCT-VC Class F SCC (3),
     codec, mode, and natural vs screen content.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path("/root/workspace/video-chaofen")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def _safe_wilcoxon(diffs: np.ndarray) -> tuple[float | None, float | None]:
    diffs = np.asarray(diffs, dtype=np.float64)
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) < 2 or np.allclose(diffs, 0.0):
        return None, 1.0
    stat, p = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
    return float(stat), float(p)


def _content_block_bootstrap(
    cids: list[str],
    clip_arrays: dict[str, np.ndarray],
    n_boot: int = 10000,
    seed: int = 2026,
) -> tuple[float, float, float]:
    valid_cids = [c for c in cids if c in clip_arrays and len(clip_arrays[c]) > 0]
    if not valid_cids:
        return 0.0, 0.0, 0.0
    clip_means = np.asarray([float(np.mean(clip_arrays[c])) for c in valid_cids], dtype=np.float64)
    clip_counts = np.asarray([len(clip_arrays[c]) for c in valid_cids], dtype=np.float64)
    clip_sums = clip_means * clip_counts
    n_clips = len(valid_cids)
    obs_mean = float(clip_sums.sum() / max(clip_counts.sum(), 1e-12))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clips, size=(n_boot, n_clips))
    boot_vals = clip_sums[idx].sum(axis=1) / np.maximum(clip_counts[idx].sum(axis=1), 1e-12)
    lo, hi = float(np.percentile(boot_vals, 2.5)), float(np.percentile(boot_vals, 97.5))
    return obs_mean, lo, hi


def _clip_domain_meta(manifest_path: Path) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    if not manifest_path.is_file():
        return meta
    for ln in manifest_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        cid = str(r["source_content_id"])
        if cid in meta:
            continue
        ds = str(r.get("source_dataset", "unknown"))
        if ds == "unknown":
            if cid.startswith("uvg_"):
                ds = "uvg"
            elif cid.startswith("xiph_"):
                ds = "xiph_test"
            elif cid.startswith("hevc_"):
                ds = "hevc_class_b"
            elif cid.startswith("scc_"):
                ds = "jctvc_class_f_scc"
        meta[cid] = {
            "source_content_id": cid,
            "source_dataset": ds,
            "is_screen_content": bool(r.get("is_screen_content", cid.startswith("scc_"))),
        }
    return meta


def _rec_key(r: dict[str, Any]) -> tuple[str, str, str, str, int]:
    return (
        str(r["source_content_id"]),
        str(r["res_label"]),
        str(r["codec"]),
        str(r["mode"]),
        int(r["crf"]),
    )


def analyze_report(report_path: Path, clip_meta: dict[str, dict[str, Any]], n_boot: int = 10000) -> dict[str, Any]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    lanc_recs = {_rec_key(r): r for r in data["baselines"]["A1_lanczos3"]["per_stream_records"]}
    fsr_recs = {_rec_key(r): r for r in data["baselines"]["A1plus_fsr1"]["per_stream_records"]}

    all_cids = sorted({r["source_content_id"] for r in lanc_recs.values()})
    model_names = list(data["models"].keys())

    # Collect raw p-values per hypothesis family for Holm adjustment across models in this resolution
    raw_p_lanc_vmaf: list[float] = []
    raw_p_fsr_vmaf: list[float] = []
    raw_p_lanc_psnr: list[float] = []
    raw_p_lanc_etemp: list[float] = []
    raw_p_bdrate_lanc: list[float] = []
    raw_p_bdrate_1080: list[float] = []

    per_model_stats: dict[str, Any] = {}
    for m_name in model_names:
        m_data = data["models"][m_name]
        recs = m_data["per_stream_records"]

        d_vmaf_lanc, d_vmaf_fsr, d_psnr_lanc, d_etemp_lanc = [], [], [], []
        by_clip_vmaf = defaultdict(list)
        by_clip_dvmaf_lanc = defaultdict(list)
        by_clip_dvmaf_fsr = defaultdict(list)
        by_clip_psnr = defaultdict(list)
        by_clip_dpsnr_lanc = defaultdict(list)
        by_clip_etemp = defaultdict(list)

        by_ds = defaultdict(list)
        by_screen = defaultdict(list)
        by_codec = defaultdict(list)
        by_mode = defaultdict(list)

        for r in recs:
            rk = _rec_key(r)
            cid = str(r["source_content_id"])
            lr = lanc_recs.get(rk)
            fr = fsr_recs.get(rk)
            if lr is None or fr is None:
                continue
            dv_l = float(r["vmaf_neg"]) - float(lr["vmaf_neg"])
            dv_f = float(r["vmaf_neg"]) - float(fr["vmaf_neg"])
            dp_l = float(r["psnr_y"]) - float(lr["psnr_y"])
            d_vmaf_lanc.append(dv_l)
            d_vmaf_fsr.append(dv_f)
            d_psnr_lanc.append(dp_l)
            if r.get("e_temporal") is not None and lr.get("e_temporal") is not None:
                d_etemp_lanc.append(float(r["e_temporal"]) - float(lr["e_temporal"]))
                by_clip_etemp[cid].append(float(r["e_temporal"]))

            by_clip_vmaf[cid].append(float(r["vmaf_neg"]))
            by_clip_dvmaf_lanc[cid].append(dv_l)
            by_clip_dvmaf_fsr[cid].append(dv_f)
            by_clip_psnr[cid].append(float(r["psnr_y"]))
            by_clip_dpsnr_lanc[cid].append(dp_l)

            meta = clip_meta.get(cid, {})
            ds = meta.get("source_dataset", "unknown")
            scr = "screen_scc" if meta.get("is_screen_content", False) else "natural"
            row_sub = {
                "psnr_y": float(r["psnr_y"]),
                "d_psnr_vs_lanc": dp_l,
                "vmaf_neg": float(r["vmaf_neg"]),
                "d_vmaf_neg_vs_lanc": dv_l,
                "d_vmaf_neg_vs_fsr1": dv_f,
                "e_temporal": r.get("e_temporal"),
            }
            by_ds[ds].append(row_sub)
            by_screen[scr].append(row_sub)
            by_codec[str(r.get("codec", "unknown"))].append(row_sub)
            by_mode[str(r.get("mode", "unknown"))].append(row_sub)

        # Curve BD-rate arrays per clip
        bd_lanc_vals, bd_1080_vals = [], []
        by_clip_bd_lanc = defaultdict(list)
        by_clip_bd_1080 = defaultdict(list)
        for pt in m_data.get("bdrate_vs_lanczos_detail", []):
            if pt.get("valid") and pt.get("bd_rate_pct") is not None:
                v = float(pt["bd_rate_pct"])
                bd_lanc_vals.append(v)
                by_clip_bd_lanc[str(pt["source_content_id"])].append(v)
        for pt in m_data.get("bdrate_vs_1080p_detail", []):
            if pt.get("valid") and pt.get("bd_rate_pct") is not None:
                v = float(pt["bd_rate_pct"])
                bd_1080_vals.append(v)
                by_clip_bd_1080[str(pt["source_content_id"])].append(v)

        _, p_vl = _safe_wilcoxon(np.asarray(d_vmaf_lanc))
        _, p_vf = _safe_wilcoxon(np.asarray(d_vmaf_fsr))
        _, p_pl = _safe_wilcoxon(np.asarray(d_psnr_lanc))
        _, p_el = _safe_wilcoxon(np.asarray(d_etemp_lanc))
        _, p_bdl = _safe_wilcoxon(np.asarray(bd_lanc_vals))
        _, p_bd1080 = _safe_wilcoxon(np.asarray(bd_1080_vals))

        raw_p_lanc_vmaf.append(p_vl)
        raw_p_fsr_vmaf.append(p_vf)
        raw_p_lanc_psnr.append(p_pl)
        raw_p_lanc_etemp.append(p_el)
        raw_p_bdrate_lanc.append(p_bdl)
        raw_p_bdrate_1080.append(p_bd1080)

        vm_m, vm_lo, vm_hi = _content_block_bootstrap(all_cids, by_clip_vmaf, n_boot=n_boot, seed=2026)
        dvl_m, dvl_lo, dvl_hi = _content_block_bootstrap(all_cids, by_clip_dvmaf_lanc, n_boot=n_boot, seed=2027)
        dvf_m, dvf_lo, dvf_hi = _content_block_bootstrap(all_cids, by_clip_dvmaf_fsr, n_boot=n_boot, seed=2028)
        ps_m, ps_lo, ps_hi = _content_block_bootstrap(all_cids, by_clip_psnr, n_boot=n_boot, seed=2029)
        dpl_m, dpl_lo, dpl_hi = _content_block_bootstrap(all_cids, by_clip_dpsnr_lanc, n_boot=n_boot, seed=2030)
        et_m, et_lo, et_hi = _content_block_bootstrap(all_cids, by_clip_etemp, n_boot=n_boot, seed=2031)
        bdl_m, bdl_lo, bdl_hi = _content_block_bootstrap(all_cids, by_clip_bd_lanc, n_boot=n_boot, seed=2032)
        bd1_m, bd1_lo, bd1_hi = _content_block_bootstrap(all_cids, by_clip_bd_1080, n_boot=n_boot, seed=2033)

        def _summarize_sub(grp: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
            out = {}
            for k, rows in sorted(grp.items()):
                ets = [x["e_temporal"] for x in rows if x["e_temporal"] is not None]
                out[k] = {
                    "count": len(rows),
                    "psnr_y": round(float(np.mean([x["psnr_y"] for x in rows])), 4),
                    "d_psnr_vs_lanc": round(float(np.mean([x["d_psnr_vs_lanc"] for x in rows])), 4),
                    "vmaf_neg": round(float(np.mean([x["vmaf_neg"] for x in rows])), 3),
                    "d_vmaf_neg_vs_lanc": round(float(np.mean([x["d_vmaf_neg_vs_lanc"] for x in rows])), 3),
                    "d_vmaf_neg_vs_fsr1": round(float(np.mean([x["d_vmaf_neg_vs_fsr1"] for x in rows])), 3),
                    "e_temporal": round(float(np.mean(ets)), 6) if ets else None,
                }
            return out

        per_model_stats[m_name] = {
            "n_streams": len(recs),
            "n_clips": len(all_cids),
            "bdrate_valid_pairs_vs_lanczos": m_data.get("bdrate_valid_pairs_vs_lanczos"),
            "bdrate_valid_pairs_vs_1080p": m_data.get("bdrate_valid_pairs_vs_1080p"),
            "bootstrap_95ci_10k_content_block": {
                "vmaf_neg": [round(vm_m, 3), round(vm_lo, 3), round(vm_hi, 3)],
                "d_vmaf_neg_vs_lanc": [round(dvl_m, 3), round(dvl_lo, 3), round(dvl_hi, 3)],
                "d_vmaf_neg_vs_fsr1": [round(dvf_m, 3), round(dvf_lo, 3), round(dvf_hi, 3)],
                "psnr_y": [round(ps_m, 4), round(ps_lo, 4), round(ps_hi, 4)],
                "d_psnr_vs_lanc": [round(dpl_m, 4), round(dpl_lo, 4), round(dpl_hi, 4)],
                "e_temporal": [round(et_m, 6), round(et_lo, 6), round(et_hi, 6)],
                "bdrate_vmaf_neg_vs_lanczos_pct": [round(bdl_m, 3), round(bdl_lo, 3), round(bdl_hi, 3)],
                "bdrate_vmaf_neg_vs_1080p_pct": [round(bd1_m, 3), round(bd1_lo, 3), round(bd1_hi, 3)],
            },
            "wilcoxon_raw_p": {
                "d_vmaf_neg_vs_lanc": float(p_vl),
                "d_vmaf_neg_vs_fsr1": float(p_vf),
                "d_psnr_vs_lanc": float(p_pl),
                "d_etemp_vs_lanc": float(p_el),
                "bdrate_vmaf_neg_vs_lanc": float(p_bdl),
                "bdrate_vmaf_neg_vs_1080p": float(p_bd1080),
            },
            "subgroups": {
                "by_dataset": _summarize_sub(by_ds),
                "by_content_type": _summarize_sub(by_screen),
                "by_codec": _summarize_sub(by_codec),
                "by_mode": _summarize_sub(by_mode),
            },
        }

    # Holm-Bonferroni correction across the models for this resolution
    h_vl = holm_adjust(raw_p_lanc_vmaf)
    h_vf = holm_adjust(raw_p_fsr_vmaf)
    h_pl = holm_adjust(raw_p_lanc_psnr)
    h_el = holm_adjust(raw_p_lanc_etemp)
    h_bdl = holm_adjust(raw_p_bdrate_lanc)
    h_bd1 = holm_adjust(raw_p_bdrate_1080)
    for i, m_name in enumerate(model_names):
        per_model_stats[m_name]["wilcoxon_holm_p"] = {
            "d_vmaf_neg_vs_lanc": float(h_vl[i]),
            "d_vmaf_neg_vs_fsr1": float(h_vf[i]),
            "d_psnr_vs_lanc": float(h_pl[i]),
            "d_etemp_vs_lanc": float(h_el[i]),
            "bdrate_vmaf_neg_vs_lanc": float(h_bdl[i]),
            "bdrate_vmaf_neg_vs_1080p": float(h_bd1[i]),
        }

    return {
        "report_path": str(report_path),
        "n_clips": len(all_cids),
        "clips": all_cids,
        "num_streams": data["num_val_streams"],
        "baselines": {
            k: {bk: bv for bk, bv in v.items() if bk != "per_stream_records"}
            for k, v in data["baselines"].items()
        },
        "models": per_model_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-INF-01 Blind 26-Clip Evaluation & Statistical Analysis")
    parser.add_argument("--vmaf-workers", type=int, default=10)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--stats-only", action="store_true", help="Skip eval if EXP_INF_01 JSONs already exist")
    args = parser.parse_args()

    out_dir = ROOT / "reports" / "paper_inf"
    out_dir.mkdir(parents=True, exist_ok=True)
    r540 = out_dir / "EXP_INF_01_test_540p_full24.json"
    r720 = out_dir / "EXP_INF_01_test_720p_full24.json"
    ladder_out = out_dir / "EXP_INF_01_ladder_test24.json"
    stats_out = out_dir / "EXP_INF_01_stats_summary.json"

    if not args.stats_only:
        for res_label, rep_out in [("540p", r540), ("720p", r720)]:
            cmd = [
                sys.executable,
                "-u",
                str(ROOT / "scripts" / "eval_protocol" / "eval_models_bdrate_and_badcases.py"),
                "--ckpt-dir", str(ROOT / "checkpoints" / "v3"),
                "--res", res_label,
                "--split", "test",
                "--max-frames", str(args.max_frames),
                "--baked-fp16",
                "--vmaf-workers", str(args.vmaf_workers),
                "--report-out", str(rep_out),
            ]
            if res_label == "540p":
                cmd += ["--companion-720p-report", str(r720)]
            else:
                # Run 720p first or rebuild ladder once both exist; let's run 720p first? No, 540p first then pass ladder-out on second pass or let 720p run first!
                pass
            print(f"[EXP-INF-01] Running {res_label} evaluation -> {rep_out}", flush=True)
            subprocess.run(cmd, check=True, cwd=str(ROOT))

        # Rebuild 3-bucket test ladder cleanly once BOTH 540p and 720p exist
        import scripts.eval_protocol.eval_models_bdrate_and_badcases as ev
        d540 = json.loads(r540.read_text(encoding="utf-8"))
        d720 = json.loads(r720.read_text(encoding="utf-8"))
        ladder_payload = ev.build_three_bucket_ladder(
            models_540=d540.get("models", {}),
            models_720=d720.get("models", {}),
            report_540_path=r540,
            report_720_path=r720,
            lanczos_540=(d540.get("baselines", {}).get("A1_lanczos3", {}) or {}).get("per_stream_records"),
            lanczos_720=(d720.get("baselines", {}).get("A1_lanczos3", {}) or {}).get("per_stream_records"),
            native_1080p_rd=ev._deserialize_native_rd(d540.get("native_1080p_rd")),
        )
        ladder_out.write_text(json.dumps(ladder_payload, indent=2), encoding="utf-8")
        print(f"[EXP-INF-01] Saved test24 3-bucket ladder -> {ladder_out}", flush=True)

    clip_meta = _clip_domain_meta(ROOT / "manifests" / "test_full24_streams.jsonl")
    stats_payload = {
        "n_boot": args.n_boot,
        "max_frames": args.max_frames,
        "res_540p": analyze_report(r540, clip_meta, n_boot=args.n_boot) if r540.is_file() else None,
        "res_720p": analyze_report(r720, clip_meta, n_boot=args.n_boot) if r720.is_file() else None,
    }
    stats_out.write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")
    print(f"[EXP-INF-01] Saved inferential stats & domain breakdown -> {stats_out}", flush=True)


if __name__ == "__main__":
    main()
