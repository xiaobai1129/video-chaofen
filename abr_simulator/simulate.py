"""Stage 7: SR-Aware ABR Discrete-Event Simulator over Network Bandwidth Traces.

Compares Standard ABR (fetches native 1080p when bandwidth allows) vs
SR-Aware ABR (caps to 540p/720p + Client-S/P when equivalent VMAF-NEG >= target_vmaf),
reporting downloaded MB/min, average equivalent VMAF-NEG, and rebuffering ratio.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass
class LadderRung:
    name: str
    bitrate_kbps: float
    eff_vmaf_neg: float


DEFAULT_STD_LADDER = [
    LadderRung("360p", 500.0, 62.0),
    LadderRung("540p", 1100.0, 74.0),
    LadderRung("720p", 2200.0, 83.5),
    LadderRung("1080p", 4500.0, 91.5),
]

DEFAULT_SR_LADDER = [
    LadderRung("360p", 500.0, 62.0),
    LadderRung("540p+SR", 1100.0, 88.5),
    LadderRung("720p+SR", 2200.0, 91.0),
    LadderRung("1080p", 4500.0, 91.5),
]


def simulate_session(
    trace_kbps: Sequence[float],
    ladder: Sequence[LadderRung],
    seg_dur_s: float = 2.0,
    max_buf_s: float = 16.0,
    vmaf_cap: float | None = None,
) -> dict[str, float]:
    """Simulate a playback session over 1-second bandwidth samples."""
    buf_s = 0.0
    rebuf_s = 0.0
    total_bytes = 0.0
    qual_samples = []
    switches = 0
    prev_rung = None
    t_idx = 0
    n_trace = len(trace_kbps)

    num_segs = max(1, n_trace // int(seg_dur_s))
    for _ in range(num_segs):
        bw = float(trace_kbps[t_idx % n_trace])
        safe_bw = bw * 0.85

        # Pick highest-quality affordable rung (or lowest if none affordable)
        candidates = [r for r in ladder if r.bitrate_kbps <= safe_bw]
        chosen = max(candidates, key=lambda r: r.eff_vmaf_neg) if candidates else min(ladder, key=lambda r: r.bitrate_kbps)

        # SR-aware ABR cap: if a lower-bitrate SR rung already meets vmaf_cap, cap there
        if vmaf_cap is not None:
            satisfactory = [r for r in (candidates or [chosen]) if r.eff_vmaf_neg >= vmaf_cap]
            if satisfactory:
                chosen = min(satisfactory, key=lambda r: r.bitrate_kbps)

        if prev_rung is not None and chosen.name != prev_rung:
            switches += 1
        prev_rung = chosen.name

        seg_bits = chosen.bitrate_kbps * 1000.0 * seg_dur_s
        dl_time = seg_bits / max(bw * 1000.0, 50_000.0)
        total_bytes += seg_bits / 8.0
        qual_samples.append(chosen.eff_vmaf_neg)

        if dl_time > buf_s:
            rebuf_s += dl_time - buf_s
            buf_s = seg_dur_s
        else:
            buf_s = min(max_buf_s, buf_s - dl_time + seg_dur_s)

        t_idx += max(1, int(round(dl_time)))

    play_min = (num_segs * seg_dur_s) / 60.0
    return {
        "mb_per_min": round((total_bytes / (1024 * 1024)) / play_min, 3),
        "avg_vmaf_neg": round(float(np.mean(qual_samples)), 2),
        "rebuf_ratio_pct": round(100.0 * rebuf_s / (num_segs * seg_dur_s + rebuf_s), 3),
        "switches": switches,
    }


def generate_synthetic_traces(num_traces: int = 50, length_s: int = 120, seed: int = 42) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    traces = []
    for _ in range(num_traces):
        base = rng.uniform(1400.0, 7500.0)
        t = []
        cur = base
        for _ in range(length_s):
            cur = float(np.clip(cur * rng.normal(1.0, 0.12), 450.0, 12000.0))
            t.append(cur)
        traces.append(t)
    return traces


TIER_WEIGHTS = {"L": 0.25, "S": 0.55, "P": 0.20}


def _agg_sim(results: list[dict[str, float]]) -> dict[str, float]:
    return {
        "mb_per_min": float(np.mean([r["mb_per_min"] for r in results])),
        "avg_vmaf_neg": float(np.mean([r["avg_vmaf_neg"] for r in results])),
        "rebuf_ratio_pct": float(np.mean([r["rebuf_ratio_pct"] for r in results])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 7 SR-aware ABR trace simulation")
    parser.add_argument("--vmaf-cap", type=float, default=88.0)
    parser.add_argument(
        "--ladder-json",
        type=Path,
        default=Path("/root/workspace/video-chaofen/reports/empirical_sr_ladder.json"),
        help="Optional empirical RD ladder JSON generated from validation evaluation",
    )
    parser.add_argument("--out", type=Path, default=Path("/root/workspace/video-chaofen/reports/abr_sim_summary.json"))
    args = parser.parse_args()

    std_ladder = DEFAULT_STD_LADDER
    sr_ladder = DEFAULT_SR_LADDER
    ladder_source = "default_static_ladder"
    bucket_ladders = None
    if args.ladder_json and args.ladder_json.is_file():
        l_data = json.loads(args.ladder_json.read_text(encoding="utf-8"))
        if l_data.get("std_ladder") and l_data.get("sr_ladder"):
            std_ladder = [LadderRung(**r) for r in l_data["std_ladder"]]
            sr_ladder = [LadderRung(**r) for r in l_data["sr_ladder"]]
            ladder_source = str(args.ladder_json)
        if l_data.get("bucket_ladders"):
            bucket_ladders = l_data["bucket_ladders"]

    traces = generate_synthetic_traces(num_traces=100)

    if bucket_ladders:
        by_bucket: dict[str, Any] = {}
        tier_accum: dict[str, list[tuple[float, dict[str, float]]]] = {t: [] for t in TIER_WEIGHTS}
        std_mb_total = std_vmaf_total = std_reb_total = 0.0
        sr_mb_total = sr_vmaf_total = sr_reb_total = 0.0
        w_sum = 0.0

        for b_name, b_data in bucket_ladders.items():
            bw = float(b_data.get("traffic_weight", 1.0 / max(1, len(bucket_ladders))))
            w_sum += bw
            b_std = [LadderRung(**r) for r in b_data["std_ladder"]]
            b_std_agg = _agg_sim([simulate_session(tr, b_std, vmaf_cap=None) for tr in traces])

            std_mb_total += bw * b_std_agg["mb_per_min"]
            std_vmaf_total += bw * b_std_agg["avg_vmaf_neg"]
            std_reb_total += bw * b_std_agg["rebuf_ratio_pct"]

            b_sr_mb = b_sr_vmaf = b_sr_reb = 0.0
            t_map = b_data.get("tiers", {})
            tw_sum = 0.0
            b_tiers_out: dict[str, Any] = {}
            for tier, tw in TIER_WEIGHTS.items():
                if tier not in t_map:
                    continue
                tw_sum += tw
                t_ladder = [LadderRung(**r) for r in t_map[tier]]
                t_agg = _agg_sim([simulate_session(tr, t_ladder, vmaf_cap=args.vmaf_cap) for tr in traces])
                b_sr_mb += tw * t_agg["mb_per_min"]
                b_sr_vmaf += tw * t_agg["avg_vmaf_neg"]
                b_sr_reb += tw * t_agg["rebuf_ratio_pct"]
                tier_accum[tier].append((bw, t_agg))
                b_tiers_out[tier] = {
                    "mb_per_min": round(t_agg["mb_per_min"], 3),
                    "avg_vmaf_neg": round(t_agg["avg_vmaf_neg"], 2),
                    "saving_vs_std_pct": round(100.0 * (b_std_agg["mb_per_min"] - t_agg["mb_per_min"]) / b_std_agg["mb_per_min"], 2),
                }

            if tw_sum > 0:
                b_sr_mb /= tw_sum
                b_sr_vmaf /= tw_sum
                b_sr_reb /= tw_sum
            sr_mb_total += bw * b_sr_mb
            sr_vmaf_total += bw * b_sr_vmaf
            sr_reb_total += bw * b_sr_reb

            by_bucket[b_name] = {
                "traffic_weight": bw,
                "std_mb_per_min": round(b_std_agg["mb_per_min"], 3),
                "sr_mb_per_min": round(b_sr_mb, 3),
                "std_avg_vmaf_neg": round(b_std_agg["avg_vmaf_neg"], 2),
                "sr_avg_vmaf_neg": round(b_sr_vmaf, 2),
                "cdn_bytes_saving_pct": round(100.0 * (b_std_agg["mb_per_min"] - b_sr_mb) / b_std_agg["mb_per_min"], 2),
                "tiers": b_tiers_out,
            }

        std_mb = std_mb_total / max(w_sum, 1e-6)
        sr_mb = sr_mb_total / max(w_sum, 1e-6)
        std_vmaf = std_vmaf_total / max(w_sum, 1e-6)
        sr_vmaf = sr_vmaf_total / max(w_sum, 1e-6)
        std_reb = std_reb_total / max(w_sum, 1e-6)
        sr_reb = sr_reb_total / max(w_sum, 1e-6)

        by_tier = {}
        for tier, items in tier_accum.items():
            if not items:
                continue
            tw_b = sum(w for w, _ in items)
            t_mb = sum(w * a["mb_per_min"] for w, a in items) / tw_b
            t_vm = sum(w * a["avg_vmaf_neg"] for w, a in items) / tw_b
            by_tier[tier] = {
                "device_weight": TIER_WEIGHTS[tier],
                "mb_per_min": round(t_mb, 3),
                "avg_vmaf_neg": round(t_vm, 2),
                "cdn_bytes_saving_pct": round(100.0 * (std_mb - t_mb) / std_mb, 2),
            }

        summary = {
            "num_traces": len(traces),
            "mode": "3bucket_multitier",
            "vmaf_cap": args.vmaf_cap,
            "ladder_source": ladder_source,
            "standard_abr": {
                "mb_per_min": round(std_mb, 3),
                "avg_vmaf_neg": round(std_vmaf, 2),
                "rebuf_ratio_pct": round(std_reb, 3),
            },
            "sr_aware_abr": {
                "mb_per_min": round(sr_mb, 3),
                "avg_vmaf_neg": round(sr_vmaf, 2),
                "rebuf_ratio_pct": round(sr_reb, 3),
            },
            "cdn_bytes_saving_pct": round(100.0 * (std_mb - sr_mb) / std_mb, 2),
            "by_bucket": by_bucket,
            "by_tier": by_tier,
        }
    else:
        std_res = [simulate_session(tr, std_ladder, vmaf_cap=None) for tr in traces]
        sr_res = [simulate_session(tr, sr_ladder, vmaf_cap=args.vmaf_cap) for tr in traces]

        std_mb = float(np.mean([r["mb_per_min"] for r in std_res]))
        sr_mb = float(np.mean([r["mb_per_min"] for r in sr_res]))
        summary = {
            "num_traces": len(traces),
            "mode": "single_ladder",
            "vmaf_cap": args.vmaf_cap,
            "ladder_source": ladder_source,
            "standard_abr": {
                "mb_per_min": round(std_mb, 3),
                "avg_vmaf_neg": round(float(np.mean([r["avg_vmaf_neg"] for r in std_res])), 2),
                "rebuf_ratio_pct": round(float(np.mean([r["rebuf_ratio_pct"] for r in std_res])), 3),
            },
            "sr_aware_abr": {
                "mb_per_min": round(sr_mb, 3),
                "avg_vmaf_neg": round(float(np.mean([r["avg_vmaf_neg"] for r in sr_res])), 2),
                "rebuf_ratio_pct": round(float(np.mean([r["rebuf_ratio_pct"] for r in sr_res])), 3),
            },
            "cdn_bytes_saving_pct": round(100.0 * (std_mb - sr_mb) / std_mb, 2),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
