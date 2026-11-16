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
    if args.ladder_json and args.ladder_json.is_file():
        l_data = json.loads(args.ladder_json.read_text(encoding="utf-8"))
        if l_data.get("std_ladder") and l_data.get("sr_ladder"):
            std_ladder = [LadderRung(**r) for r in l_data["std_ladder"]]
            sr_ladder = [LadderRung(**r) for r in l_data["sr_ladder"]]
            ladder_source = str(args.ladder_json)

    traces = generate_synthetic_traces(num_traces=100)
    std_res = [simulate_session(tr, std_ladder, vmaf_cap=None) for tr in traces]
    sr_res = [simulate_session(tr, sr_ladder, vmaf_cap=args.vmaf_cap) for tr in traces]

    std_mb = float(np.mean([r["mb_per_min"] for r in std_res]))
    sr_mb = float(np.mean([r["mb_per_min"] for r in sr_res]))
    summary = {
        "num_traces": len(traces),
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
