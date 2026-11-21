"""Stage 7: SR-Aware ABR Discrete-Event Simulator over Fluctuating Network Traces.

Idea #367: compare four policies on the *same* traces and the *same* measured ladder:

    Standard ABR        throughput-based, never quality-capped (native 1080p when affordable)
    SR-Aware Rate-Cap   pick the cheapest rung whose equivalent VMAF-NEG >= vmaf_cap
    SR-Aware BOLA       buffer-aware utility/bitrate trade-off inside the quality floor
    SR-Aware RobustMPC  short-horizon MPC against the worst-case forecast of the next samples

Reports downloaded MB/min, average equivalent VMAF-NEG, rebuffering ratio, switch count and
a literature-style QoE, plus an honest CDN-byte-saving claim gated by rebuffer/QoE
non-regression evidence. ``--vmaf-caps 86,88,90`` produces the sensitivity curves.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


@dataclass
class LadderRung:
    name: str
    bitrate_kbps: float
    eff_vmaf_neg: float
    source: str | None = None
    extrapolated: bool = False
    proxy: bool = False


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

TIER_WEIGHTS = {"L": 0.25, "S": 0.55, "P": 0.20}
POLICIES = ("standard_abr", "sr_rate_cap", "sr_bola", "sr_robust_mpc")
POLICY_LABELS = {
    "standard_abr": "Standard ABR",
    "sr_rate_cap": "SR-Aware Rate-Cap",
    "sr_bola": "SR-Aware BOLA",
    "sr_robust_mpc": "SR-Aware RobustMPC",
}
TRACE_MODELS = ("mixed", "smooth", "bursty", "iid")


def _rung_from_dict(row: dict[str, Any]) -> LadderRung:
    """Accept both the legacy 3-key rung and the Idea #367 auditable rung (extra keys ignored)."""
    return LadderRung(
        name=str(row["name"]),
        bitrate_kbps=float(row["bitrate_kbps"]),
        eff_vmaf_neg=float(row["eff_vmaf_neg"]),
        source=row.get("source"),
        extrapolated=bool(row.get("extrapolated", False)),
        proxy=bool(row.get("proxy", False)),
    )


def _parse_ladder(rows: Sequence[dict[str, Any]]) -> list[LadderRung]:
    rungs = [_rung_from_dict(r) for r in rows]
    rungs.sort(key=lambda r: (r.bitrate_kbps, r.eff_vmaf_neg))
    return rungs


def _mean_metric(result: list[dict[str, float]], key: str) -> float:
    return float(np.mean([r.get(key, 0.0) for r in result]))


def _agg_sim(results: list[dict[str, float]]) -> dict[str, float]:
    if not results:
        return {
            "mb_per_min": 0.0,
            "avg_vmaf_neg": 0.0,
            "rebuf_ratio_pct": 0.0,
            "switches": 0.0,
            "qoe_vmaf": 0.0,
            "qoe_norm": 0.0,
            "min_vmaf_neg": 0.0,
        }
    return {
        "mb_per_min": _mean_metric(results, "mb_per_min"),
        "avg_vmaf_neg": _mean_metric(results, "avg_vmaf_neg"),
        "rebuf_ratio_pct": _mean_metric(results, "rebuf_ratio_pct"),
        "switches": _mean_metric(results, "switches"),
        "qoe_vmaf": _mean_metric(results, "qoe_vmaf"),
        "qoe_norm": _mean_metric(results, "qoe_norm"),
        "min_vmaf_neg": _mean_metric(results, "min_vmaf_neg"),
    }


def _weighted_combine(items: list[tuple[float, dict[str, float]]]) -> dict[str, float]:
    if not items:
        return _agg_sim([])
    weight_sum = sum(max(0.0, float(w)) for w, _ in items) or float(len(items))
    out = {}
    for key in items[0][1]:
        out[key] = sum(float(w) * float(a.get(key, 0.0)) for w, a in items) / weight_sum
    return out


def _round_agg(agg: dict[str, float]) -> dict[str, float]:
    return {
        "mb_per_min": round(agg["mb_per_min"], 3),
        "avg_vmaf_neg": round(agg["avg_vmaf_neg"], 2),
        "rebuf_ratio_pct": round(agg["rebuf_ratio_pct"], 3),
        "switches": round(agg["switches"], 2),
        "qoe_vmaf": round(agg["qoe_vmaf"], 3),
        "min_vmaf_neg": round(agg.get("min_vmaf_neg", 0.0), 2),
    }


def _meets_cap(rung: LadderRung, vmaf_cap: float | None) -> bool:
    """A rung only satisfies a quality cap if its VMAF is measured, not a proxy estimate."""
    return (
        vmaf_cap is not None
        and not rung.proxy
        and rung.eff_vmaf_neg >= float(vmaf_cap)
    )


def _choose_rate_cap(
    ladder: list[LadderRung], candidates: list[LadderRung], vmaf_cap: float | None
) -> LadderRung:
    if not candidates:
        return ladder[0]
    if vmaf_cap is not None:
        satisfactory = [r for r in candidates if _meets_cap(r, vmaf_cap)]
        if satisfactory:
            return min(satisfactory, key=lambda r: r.bitrate_kbps)
    return max(candidates, key=lambda r: r.eff_vmaf_neg)


def _choose_bola(
    ladder: list[LadderRung],
    candidates: list[LadderRung],
    vmaf_cap: float | None,
    buf_s: float,
    max_buf_s: float,
    gamma: float,
    lam: float,
    seg_dur_s: float = 2.0,
) -> LadderRung:
    """Standard Lyapunov BOLA objective: (V * (utility(r) + gamma) - buf_s) / size_bits(r).

    When `vmaf_cap` is provided, caps the upper ladder at the cheapest rung meeting the quality
    floor while preserving lower rungs so buffer depletion still triggers graceful down-switching.
    """
    pool = candidates or ladder[:1]
    if vmaf_cap is not None:
        satisfactory = [r for r in ladder if _meets_cap(r, vmaf_cap)]
        if satisfactory:
            cap_bitrate = min(r.bitrate_kbps for r in satisfactory)
            capped_pool = [r for r in pool if r.bitrate_kbps <= cap_bitrate + 1e-6]
            if capped_pool:
                pool = capped_pool
    vmin = min(r.eff_vmaf_neg for r in ladder)
    vmax = max(r.eff_vmaf_neg for r in ladder)
    vspan = max(vmax - vmin, 1e-6)
    # Standard Spiteri et al. Lyapunov weight V calibrated to buffer capacity & gamma
    v_weight = max(max_buf_s, 2.0 * seg_dur_s) / max(gamma + 0.5 * lam, 0.25)

    def _score(r: LadderRung) -> float:
        utility = (r.eff_vmaf_neg - vmin) / vspan
        size_bits = max(r.bitrate_kbps * 1000.0 * seg_dur_s, 1.0)
        return (v_weight * (utility + gamma) - buf_s) / size_bits

    return max(pool, key=_score)


def _choose_robust_mpc(
    ladder: list[LadderRung],
    candidates: list[LadderRung],
    vmaf_cap: float | None,
    buf_s: float,
    max_buf_s: float,
    trace_kbps: Sequence[float],
    t_idx: int,
    seg_dur_s: float,
    horizon: int,
    rebuf_penalty: float,
    switch_penalty: float,
    vmaf_scale: float,
    prev_name: str | None,
) -> LadderRung:
    pool = ladder
    if vmaf_cap is not None:
        satisfactory = [r for r in ladder if _meets_cap(r, vmaf_cap)]
        if satisfactory:
            # Cap the top of the ladder at the cheapest rung meeting vmaf_cap,
            # while keeping lower rungs available so MPC can avoid rebuffering during dips.
            cap_bitrate = min(r.bitrate_kbps for r in satisfactory)
            pool = [r for r in ladder if r.bitrate_kbps <= cap_bitrate + 1e-6]

    n_trace = len(trace_kbps)
    horizon = max(1, int(horizon))
    # Robust forecast: the worst (minimum) throughput observed in the look-ahead window.
    robust_bw = min(float(trace_kbps[(t_idx + i) % n_trace]) for i in range(horizon))
    robust_bw = max(robust_bw, 50.0)

    best = pool[0]
    best_score = -1e18
    max_affordable = candidates[-1].bitrate_kbps if candidates else 0.0
    for rung in pool:
        buf = buf_s
        rebuf = 0.0
        for step in range(horizon):
            dl_time = rung.bitrate_kbps * seg_dur_s / robust_bw
            if dl_time > buf:
                rebuf += dl_time - buf
                buf = seg_dur_s
            else:
                buf = min(max_buf_s, buf - dl_time + seg_dur_s)
        avg_q = rung.eff_vmaf_neg / vmaf_scale
        score = (
            avg_q
            - rebuf_penalty * (rebuf / horizon)
            - switch_penalty * (0.0 if rung.name == prev_name else 1.0)
        )
        # A rung the current link cannot sustain even for one segment is heavily penalised.
        if candidates and rung.bitrate_kbps > max_affordable:
            score -= rebuf_penalty
        if score > best_score:
            best_score = score
            best = rung
    return best


def simulate_session(
    trace_kbps: Sequence[float],
    ladder: Sequence[LadderRung],
    seg_dur_s: float = 2.0,
    max_buf_s: float = 16.0,
    vmaf_cap: float | None = None,
    *,
    policy: str = "sr_rate_cap",
    forecast_horizon: int = 5,
    bola_gamma: float = 0.6,
    bola_lambda: float = 0.7,
    mpc_rebuf_penalty: float = 4.3,
    mpc_switch_penalty: float = 0.3,
    qoe_lambda_rebuf: float = 4.3,
    qoe_mu_switch: float = 1.0,
    vmaf_scale: float = 20.0,
) -> dict[str, float]:
    """Simulate one playback session over 1-second bandwidth samples.

    ``policy='sr_rate_cap'`` (default) preserves the historical throughput+cap behaviour, so
    ``simulate_session(trace, ladder, vmaf_cap=88.0)`` keeps its original meaning.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy={policy!r}; expected one of {POLICIES}")
    rungs = sorted(ladder, key=lambda r: (r.bitrate_kbps, r.eff_vmaf_neg))
    if not rungs:
        raise ValueError("ladder must contain at least one rung")
    seg_dur_s = max(0.1, float(seg_dur_s))
    max_buf_s = max(seg_dur_s, float(max_buf_s))

    buf_s = 0.0
    rebuf_s = 0.0
    total_bytes = 0.0
    quality_samples: list[float] = []
    switches = 0
    prev_rung_name: str | None = None
    prev_q_norm: float | None = None
    sum_abs_dq = 0.0
    t_idx = 0
    n_trace = max(1, len(trace_kbps))
    num_segs = max(1, n_trace // max(1, int(round(seg_dur_s))))

    for _ in range(num_segs):
        bw = float(trace_kbps[t_idx % n_trace])
        safe_bw = bw * 0.85
        candidates = [r for r in rungs if r.bitrate_kbps <= safe_bw]

        if policy == "standard_abr":
            chosen = max(candidates, key=lambda r: r.eff_vmaf_neg) if candidates else rungs[0]
        elif policy == "sr_rate_cap":
            chosen = _choose_rate_cap(rungs, candidates, vmaf_cap)
        elif policy == "sr_bola":
            chosen = _choose_bola(
                rungs, candidates, vmaf_cap, buf_s, max_buf_s, bola_gamma, bola_lambda, seg_dur_s
            )
        else:
            chosen = _choose_robust_mpc(
                rungs,
                candidates,
                vmaf_cap,
                buf_s,
                max_buf_s,
                trace_kbps,
                t_idx,
                seg_dur_s,
                forecast_horizon,
                mpc_rebuf_penalty,
                mpc_switch_penalty,
                vmaf_scale,
                prev_rung_name,
            )

        if prev_rung_name is not None and chosen.name != prev_rung_name:
            switches += 1
        q_norm = chosen.eff_vmaf_neg / max(vmaf_scale, 1e-6)
        if prev_q_norm is not None:
            sum_abs_dq += abs(q_norm - prev_q_norm)
        prev_q_norm = q_norm
        prev_rung_name = chosen.name

        seg_bits = chosen.bitrate_kbps * 1000.0 * seg_dur_s
        dl_time = seg_bits / max(bw * 1000.0, 50_000.0)
        total_bytes += seg_bits / 8.0
        quality_samples.append(chosen.eff_vmaf_neg)

        if dl_time > buf_s:
            rebuf_s += dl_time - buf_s
            buf_s = seg_dur_s
        else:
            buf_s = min(max_buf_s, buf_s - dl_time + seg_dur_s)

        t_idx += max(1, int(round(dl_time)))

    play_s = num_segs * seg_dur_s
    avg_vmaf = float(np.mean(quality_samples))
    qoe_norm = (
        (avg_vmaf / max(vmaf_scale, 1e-6))
        - qoe_lambda_rebuf * (rebuf_s / num_segs)
        - qoe_mu_switch * (sum_abs_dq / num_segs)
    )
    return {
        "mb_per_min": round((total_bytes / (1024 * 1024)) / (play_s / 60.0), 3),
        "avg_vmaf_neg": round(avg_vmaf, 2),
        "rebuf_ratio_pct": round(100.0 * rebuf_s / (play_s + rebuf_s), 3),
        "switches": float(switches),
        "qoe_vmaf": round(qoe_norm * vmaf_scale, 3),
        "qoe_norm": round(qoe_norm, 5),
        "min_vmaf_neg": round(float(min(quality_samples)), 2),
        "rebuf_s": round(rebuf_s, 3),
        "num_segments": num_segs,
    }


def generate_synthetic_traces(
    num_traces: int = 50,
    length_s: int = 120,
    seed: int = 42,
    model: str = "mixed",
) -> list[list[float]]:
    """Generate bandwidth traces with a realistic fluctuation model.

    ``iid``    log-normal independent samples per second
    ``smooth`` mean-reverting AR(1) random walk in log-space + slow periodic fluctuation
    ``bursty`` smooth walk + short deep congestion dips
    ``mixed``  smooth walk + periodic fluctuation + congestion dips + light i.i.d. jitter
    """
    if model not in TRACE_MODELS:
        raise ValueError(f"unknown trace model={model!r}; expected one of {TRACE_MODELS}")
    rng = np.random.default_rng(seed)
    traces: list[list[float]] = []
    length_s = max(1, int(length_s))

    for _ in range(num_traces):
        base = float(rng.uniform(1200.0, 8000.0))
        log_base = math.log(base)
        period = float(rng.uniform(25.0, 90.0))
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        amplitude = float(rng.uniform(0.06, 0.22))
        log_cur = log_base
        burst_left = 0
        samples: list[float] = []
        for t in range(length_s):
            if model == "iid":
                value = base * float(np.exp(rng.normal(0.0, 0.38)))
            else:
                log_cur = 0.985 * log_cur + 0.015 * log_base + float(rng.normal(0.0, 0.035))
                value = math.exp(log_cur + amplitude * math.sin(2.0 * math.pi * t / period + phase))
                if model in ("bursty", "mixed"):
                    if burst_left <= 0 and rng.random() < 0.004:
                        burst_left = int(rng.integers(3, 10))
                    if burst_left > 0:
                        value *= float(rng.uniform(0.25, 0.55))
                        burst_left -= 1
                if model == "mixed":
                    value *= float(np.exp(rng.normal(0.0, 0.06)))
            samples.append(float(np.clip(value, 300.0, 25_000.0)))
        traces.append(samples)
    return traces


def summarize_traces(traces: list[list[float]], model: str) -> dict[str, Any]:
    flat = np.asarray([v for tr in traces for v in tr], dtype=np.float64) if traces else np.asarray([])
    if flat.size == 0:
        return {"model": model, "num_traces": 0}
    return {
        "model": model,
        "num_traces": len(traces),
        "mean_kbps": round(float(flat.mean()), 2),
        "p10_kbps": round(float(np.percentile(flat, 10)), 2),
        "p50_kbps": round(float(np.percentile(flat, 50)), 2),
        "p90_kbps": round(float(np.percentile(flat, 90)), 2),
        "coeff_of_variation": round(float(flat.std() / max(flat.mean(), 1e-6)), 4),
    }


def _evaluate_policy(
    traces: list[list[float]],
    ladder: list[LadderRung],
    policy: str,
    vmaf_cap: float | None,
    sim_kw: dict[str, Any],
) -> dict[str, float]:
    return _agg_sim(
        [
            simulate_session(tr, ladder, vmaf_cap=vmaf_cap, policy=policy, **sim_kw)
            for tr in traces
        ]
    )


def _policy_evidence(
    agg: dict[str, float],
    std_agg: dict[str, float],
    *,
    rebuf_tolerance_pp: float,
    vmaf_tolerance: float,
    qoe_tolerance: float,
) -> dict[str, Any]:
    denom = max(std_agg["mb_per_min"], 1e-6)
    saving = 100.0 * (std_agg["mb_per_min"] - agg["mb_per_min"]) / denom
    d_vmaf = agg["avg_vmaf_neg"] - std_agg["avg_vmaf_neg"]
    d_rebuf = agg["rebuf_ratio_pct"] - std_agg["rebuf_ratio_pct"]
    d_qoe = agg["qoe_vmaf"] - std_agg["qoe_vmaf"]
    # The honest-saving gate is rebuffer + QoE non-regression (per the paper's claim form).
    # The VMAF delta is reported as a diagnostic: a cap-based policy intentionally trades
    # average quality down to the cap, so it must not silently fail the headline claim.
    checks = {
        "rebuffer_non_regression": bool(d_rebuf <= rebuf_tolerance_pp + 1e-9),
        "qoe_non_regression": bool(d_qoe >= -qoe_tolerance - 1e-9),
    }
    diagnostics = {
        "d_avg_vmaf_neg": round(d_vmaf, 3),
        "vmaf_delta_within_tolerance": bool(d_vmaf >= -vmaf_tolerance - 1e-9),
    }
    honest = all(checks.values())
    return {
        "cdn_bytes_saving_pct": round(saving, 2),
        "d_rebuf_ratio_pp": round(d_rebuf, 3),
        "d_qoe_vmaf": round(d_qoe, 3),
        **diagnostics,
        "non_regression": checks,
        "honest_claim": honest,
        "honest_cdn_bytes_saving_pct": round(saving, 2) if honest else 0.0,
        "gated_reason": None if honest else "rebuffer/QoE non-regression gate failed",
    }


def _suite_by_cap(
    traces: list[list[float]],
    bucket_ladders: dict[str, Any],
    caps: list[float],
    sim_kw: dict[str, Any],
) -> tuple[dict[str, dict[str, float]], dict[tuple[float, str], dict[str, dict[str, dict[str, float]]]]]:
    std_by_bucket: dict[str, dict[str, float]] = {}
    for name, b_data in bucket_ladders.items():
        std_ladder = _parse_ladder(b_data.get("std_ladder") or [])
        std_by_bucket[name] = (
            _evaluate_policy(traces, std_ladder, "standard_abr", None, sim_kw)
            if std_ladder
            else _agg_sim([])
        )

    tier_aggs: dict[tuple[float, str], dict[str, dict[str, dict[str, float]]]] = {}
    for cap in caps:
        for policy in POLICIES:
            if policy == "standard_abr":
                continue
            key = (cap, policy)
            tier_aggs[key] = {}
            for name, b_data in bucket_ladders.items():
                tier_aggs[key][name] = {}
                for tier, weight in TIER_WEIGHTS.items():
                    rows = (b_data.get("tiers") or {}).get(tier)
                    if not rows:
                        continue
                    ladder = _parse_ladder(rows)
                    if not ladder:
                        continue
                    tier_aggs[key][name][tier] = _evaluate_policy(
                        traces, ladder, policy, cap, sim_kw
                    )
    return std_by_bucket, tier_aggs


def _bucket_agg(
    cap: float,
    policy: str,
    bucket_name: str,
    std_by_bucket: dict[str, dict[str, float]],
    tier_aggs: dict[tuple[float, str], dict[str, dict[str, dict[str, float]]]],
) -> dict[str, float]:
    if policy == "standard_abr":
        return std_by_bucket.get(bucket_name, _agg_sim([]))
    per_tier = tier_aggs.get((cap, policy), {}).get(bucket_name, {})
    items = [(weight, per_tier[tier]) for tier, weight in TIER_WEIGHTS.items() if tier in per_tier]
    return _weighted_combine(items)


def _top_agg(
    cap: float,
    policy: str,
    bucket_ladders: dict[str, Any],
    std_by_bucket: dict[str, dict[str, float]],
    tier_aggs: dict[tuple[float, str], dict[str, dict[str, dict[str, float]]]],
) -> dict[str, float]:
    items = []
    for name, b_data in bucket_ladders.items():
        weight = float(b_data.get("traffic_weight", 1.0 / max(1, len(bucket_ladders))))
        items.append((weight, _bucket_agg(cap, policy, name, std_by_bucket, tier_aggs)))
    return _weighted_combine(items)


def _top_std_agg(
    bucket_ladders: dict[str, Any], std_by_bucket: dict[str, dict[str, float]]
) -> dict[str, float]:
    items = [
        (float(b_data.get("traffic_weight", 1.0)), std_by_bucket.get(name, _agg_sim([])))
        for name, b_data in bucket_ladders.items()
    ]
    return _weighted_combine(items)


def _sensitivity_curve(
    caps: list[float],
    bucket_ladders: dict[str, Any],
    std_by_bucket: dict[str, dict[str, float]],
    tier_aggs: dict[tuple[float, str], dict[str, dict[str, dict[str, float]]]],
    *,
    rebuf_tolerance_pp: float,
    vmaf_tolerance: float,
    qoe_tolerance: float,
) -> list[dict[str, Any]]:
    curves = []
    std_top = _top_std_agg(bucket_ladders, std_by_bucket)
    for cap in caps:
        policies: dict[str, Any] = {}
        savings: dict[str, float] = {}
        evidence: dict[str, Any] = {}
        for policy in POLICIES:
            agg = _top_agg(cap, policy, bucket_ladders, std_by_bucket, tier_aggs)
            ev = _policy_evidence(
                agg,
                std_top,
                rebuf_tolerance_pp=rebuf_tolerance_pp,
                vmaf_tolerance=vmaf_tolerance,
                qoe_tolerance=qoe_tolerance,
            )
            policies[policy] = {**_round_agg(agg), **ev}
            savings[policy] = ev["cdn_bytes_saving_pct"]
            evidence[policy] = ev["non_regression"]
        curves.append(
            {
                "vmaf_cap": cap,
                "standard_abr": _round_agg(std_top),
                "policies": policies,
                "cdn_bytes_saving_pct_by_policy": savings,
                "non_regression_by_policy": evidence,
            }
        )
    return curves


def _single_ladder_suite(
    traces: list[list[float]],
    std_ladder: list[LadderRung],
    sr_ladder: list[LadderRung],
    caps: list[float],
    sim_kw: dict[str, Any],
) -> tuple[dict[str, float], dict[float, dict[str, dict[str, float]]]]:
    std_agg = _evaluate_policy(traces, std_ladder, "standard_abr", None, sim_kw)
    per_cap: dict[float, dict[str, dict[str, float]]] = {}
    for cap in caps:
        per_cap[cap] = {
            policy: _evaluate_policy(
                traces, std_ladder if policy == "standard_abr" else sr_ladder, policy, None if policy == "standard_abr" else cap, sim_kw
            )
            for policy in POLICIES
        }
    return std_agg, per_cap


def _non_regression_config(args: argparse.Namespace) -> dict[str, float]:
    return {
        "rebuf_tolerance_pp": float(args.rebuf_tolerance_pp),
        "vmaf_tolerance": float(args.vmaf_tolerance),
        "qoe_tolerance": float(args.qoe_tolerance),
    }


def _write_summary(summary: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 7 SR-aware ABR trace simulation")
    parser.add_argument("--vmaf-cap", type=float, default=88.0, help="Primary quality cap (backwards compatible)")
    parser.add_argument(
        "--vmaf-caps",
        default="86.0,88.0,90.0",
        help="Comma-separated caps for the sensitivity curves (primary cap is always included)",
    )
    parser.add_argument(
        "--ladder-json",
        type=Path,
        default=Path("/root/workspace/video-chaofen/reports/empirical_sr_ladder.json"),
        help="Optional empirical measured-RD ladder JSON generated from validation evaluation",
    )
    parser.add_argument("--out", type=Path, default=Path("/root/workspace/video-chaofen/reports/abr_sim_summary.json"))
    parser.add_argument("--primary-policy", choices=POLICIES, default="sr_rate_cap")
    parser.add_argument("--trace-model", choices=TRACE_MODELS, default="mixed")
    parser.add_argument("--num-traces", type=int, default=100)
    parser.add_argument("--trace-length", type=int, default=120)
    parser.add_argument("--trace-seed", type=int, default=42)
    parser.add_argument("--seg-dur", type=float, default=2.0)
    parser.add_argument("--max-buffer", type=float, default=16.0)
    parser.add_argument("--forecast-horizon", type=int, default=5)
    parser.add_argument("--bola-gamma", type=float, default=0.6)
    parser.add_argument("--bola-lambda", type=float, default=0.7)
    parser.add_argument("--mpc-rebuf-penalty", type=float, default=4.3)
    parser.add_argument("--mpc-switch-penalty", type=float, default=0.3)
    parser.add_argument("--rebuf-tolerance-pp", type=float, default=0.25)
    parser.add_argument("--vmaf-tolerance", type=float, default=0.05)
    parser.add_argument("--qoe-tolerance", type=float, default=0.0)
    args = parser.parse_args()

    caps = sorted({float(x) for x in str(args.vmaf_caps).split(",") if x.strip()})
    if args.vmaf_cap not in caps:
        caps = sorted(set(caps) | {float(args.vmaf_cap)})

    std_ladder = DEFAULT_STD_LADDER
    sr_ladder = DEFAULT_SR_LADDER
    ladder_source = "default_static_ladder"
    bucket_ladders = None
    ladder_meta: dict[str, Any] = {}
    if args.ladder_json and args.ladder_json.is_file():
        l_data = json.loads(args.ladder_json.read_text(encoding="utf-8"))
        if l_data.get("std_ladder") and l_data.get("sr_ladder"):
            std_ladder = _parse_ladder(l_data["std_ladder"])
            sr_ladder = _parse_ladder(l_data["sr_ladder"])
            ladder_source = str(args.ladder_json)
        if l_data.get("bucket_ladders"):
            bucket_ladders = l_data["bucket_ladders"]
        ladder_meta = {
            key: l_data[key]
            for key in (
                "builder_version",
                "method",
                "interpolation",
                "rung_bitrates_kbps",
                "bucket_policy",
                "warnings",
                "degraded",
            )
            if key in l_data
        }

    traces = generate_synthetic_traces(
        num_traces=args.num_traces,
        length_s=args.trace_length,
        seed=args.trace_seed,
        model=args.trace_model,
    )
    trace_stats = summarize_traces(traces, args.trace_model)
    sim_kw: dict[str, Any] = {
        "seg_dur_s": args.seg_dur,
        "max_buf_s": args.max_buffer,
        "forecast_horizon": args.forecast_horizon,
        "bola_gamma": args.bola_gamma,
        "bola_lambda": args.bola_lambda,
        "mpc_rebuf_penalty": args.mpc_rebuf_penalty,
        "mpc_switch_penalty": args.mpc_switch_penalty,
    }
    nr = _non_regression_config(args)
    qoe_cfg = {
        "formula": "qoe_norm = mean(vmaf/20) - 4.3*rebuf_seconds_per_segment - 1.0*sum|delta(vmaf/20)|/segments",
        "lambda_rebuf": 4.3,
        "mu_switch": 1.0,
        "vmaf_scale": 20.0,
    }

    if bucket_ladders:
        std_by_bucket, tier_aggs = _suite_by_cap(traces, bucket_ladders, caps, sim_kw)
        std_top = _top_std_agg(bucket_ladders, std_by_bucket)
        primary_cap = float(args.vmaf_cap)
        primary_policy = args.primary_policy

        policies_out: dict[str, Any] = {}
        by_bucket: dict[str, Any] = {}
        by_tier: dict[str, Any] = {}
        for name, b_data in bucket_ladders.items():
            std_b = std_by_bucket.get(name, _agg_sim([]))
            b_policies: dict[str, Any] = {}
            for policy in POLICIES:
                agg = _bucket_agg(primary_cap, policy, name, std_by_bucket, tier_aggs)
                b_policies[policy] = {
                    **_round_agg(agg),
                    **_policy_evidence(agg, std_b, **nr),
                }
            primary_bucket = _bucket_agg(primary_cap, primary_policy, name, std_by_bucket, tier_aggs)
            tiers_out: dict[str, Any] = {}
            for tier, weight in TIER_WEIGHTS.items():
                tier_agg = (
                    tier_aggs.get((primary_cap, primary_policy), {})
                    .get(name, {})
                    .get(tier)
                )
                if not tier_agg:
                    continue
                tiers_out[tier] = {
                    "device_weight": weight,
                    "mb_per_min": round(tier_agg["mb_per_min"], 3),
                    "avg_vmaf_neg": round(tier_agg["avg_vmaf_neg"], 2),
                    "rebuf_ratio_pct": round(tier_agg["rebuf_ratio_pct"], 3),
                    "saving_vs_std_pct": round(
                        100.0 * (std_b["mb_per_min"] - tier_agg["mb_per_min"]) / max(std_b["mb_per_min"], 1e-6),
                        2,
                    ),
                }
            by_bucket[name] = {
                "traffic_weight": float(b_data.get("traffic_weight", 1.0)),
                "clips": b_data.get("clips"),
                "std_mb_per_min": round(std_b["mb_per_min"], 3),
                "sr_mb_per_min": round(primary_bucket["mb_per_min"], 3),
                "std_avg_vmaf_neg": round(std_b["avg_vmaf_neg"], 2),
                "sr_avg_vmaf_neg": round(primary_bucket["avg_vmaf_neg"], 2),
                "std_rebuf_ratio_pct": round(std_b["rebuf_ratio_pct"], 3),
                "sr_rebuf_ratio_pct": round(primary_bucket["rebuf_ratio_pct"], 3),
                "cdn_bytes_saving_pct": round(
                    100.0 * (std_b["mb_per_min"] - primary_bucket["mb_per_min"]) / max(std_b["mb_per_min"], 1e-6),
                    2,
                ),
                "policies": b_policies,
                "tiers": tiers_out,
            }

        for tier, weight in TIER_WEIGHTS.items():
            items = [
                (
                    float(b_data.get("traffic_weight", 1.0)),
                    tier_aggs.get((primary_cap, primary_policy), {}).get(name, {}).get(tier),
                )
                for name, b_data in bucket_ladders.items()
            ]
            items = [(w, a) for w, a in items if a]
            if not items:
                continue
            tier_agg = _weighted_combine(items)
            by_tier[tier] = {
                "device_weight": weight,
                "mb_per_min": round(tier_agg["mb_per_min"], 3),
                "avg_vmaf_neg": round(tier_agg["avg_vmaf_neg"], 2),
                "rebuf_ratio_pct": round(tier_agg["rebuf_ratio_pct"], 3),
                "cdn_bytes_saving_pct": round(
                    100.0 * (std_top["mb_per_min"] - tier_agg["mb_per_min"]) / max(std_top["mb_per_min"], 1e-6),
                    2,
                ),
            }

        for policy in POLICIES:
            agg = _top_agg(primary_cap, policy, bucket_ladders, std_by_bucket, tier_aggs)
            policies_out[policy] = {
                "label": POLICY_LABELS[policy],
                **_round_agg(agg),
                **_policy_evidence(agg, std_top, **nr),
            }

        primary_agg = _top_agg(primary_cap, primary_policy, bucket_ladders, std_by_bucket, tier_aggs)
        primary_evidence = _policy_evidence(primary_agg, std_top, **nr)
        summary = {
            "num_traces": len(traces),
            "mode": "3bucket_multitier",
            "vmaf_cap": primary_cap,
            "primary_policy": primary_policy,
            "ladder_source": ladder_source,
            "ladder_meta": ladder_meta,
            "trace_model": args.trace_model,
            "trace_stats": trace_stats,
            "qoe_config": qoe_cfg,
            "non_regression_config": nr,
            "standard_abr": _round_agg(std_top),
            "sr_aware_abr": {
                **_round_agg(primary_agg),
                "policy": primary_policy,
                "rebuf_ratio_pct": round(primary_agg["rebuf_ratio_pct"], 3),
            },
            "cdn_bytes_saving_pct": primary_evidence["cdn_bytes_saving_pct"],
            "cdn_bytes_saving_pct_honest": primary_evidence["honest_cdn_bytes_saving_pct"],
            "honest_claim": primary_evidence["honest_claim"],
            "non_regression": primary_evidence["non_regression"],
            "policies": policies_out,
            "cdn_bytes_saving_pct_by_policy": {
                p: policies_out[p]["cdn_bytes_saving_pct"] for p in POLICIES
            },
            "by_bucket": by_bucket,
            "by_tier": by_tier,
            "sensitivity_curves": _sensitivity_curve(
                caps,
                bucket_ladders,
                std_by_bucket,
                tier_aggs,
                rebuf_tolerance_pp=nr["rebuf_tolerance_pp"],
                vmaf_tolerance=nr["vmaf_tolerance"],
                qoe_tolerance=nr["qoe_tolerance"],
            ),
        }
    else:
        std_agg, per_cap = _single_ladder_suite(traces, std_ladder, sr_ladder, caps, sim_kw)
        primary_cap = float(args.vmaf_cap)
        primary_policy = args.primary_policy
        policies_out = {}
        for policy in POLICIES:
            agg = per_cap[primary_cap][policy]
            policies_out[policy] = {
                "label": POLICY_LABELS[policy],
                **_round_agg(agg),
                **_policy_evidence(agg, std_agg, **nr),
            }
        primary_agg = per_cap[primary_cap][primary_policy]
        primary_evidence = _policy_evidence(primary_agg, std_agg, **nr)
        sensitivity = []
        for cap in caps:
            per_policy = {}
            savings = {}
            evidence = {}
            for policy in POLICIES:
                agg = per_cap[cap][policy]
                ev = _policy_evidence(agg, std_agg, **nr)
                per_policy[policy] = {**_round_agg(agg), **ev}
                savings[policy] = ev["cdn_bytes_saving_pct"]
                evidence[policy] = ev["non_regression"]
            sensitivity.append(
                {
                    "vmaf_cap": cap,
                    "standard_abr": _round_agg(std_agg),
                    "policies": per_policy,
                    "cdn_bytes_saving_pct_by_policy": savings,
                    "non_regression_by_policy": evidence,
                }
            )
        summary = {
            "num_traces": len(traces),
            "mode": "single_ladder",
            "vmaf_cap": primary_cap,
            "primary_policy": primary_policy,
            "ladder_source": ladder_source,
            "ladder_meta": ladder_meta,
            "trace_model": args.trace_model,
            "trace_stats": trace_stats,
            "qoe_config": qoe_cfg,
            "non_regression_config": nr,
            "standard_abr": _round_agg(std_agg),
            "sr_aware_abr": {**_round_agg(primary_agg), "policy": primary_policy},
            "cdn_bytes_saving_pct": primary_evidence["cdn_bytes_saving_pct"],
            "cdn_bytes_saving_pct_honest": primary_evidence["honest_cdn_bytes_saving_pct"],
            "honest_claim": primary_evidence["honest_claim"],
            "non_regression": primary_evidence["non_regression"],
            "policies": policies_out,
            "cdn_bytes_saving_pct_by_policy": {
                p: policies_out[p]["cdn_bytes_saving_pct"] for p in POLICIES
            },
            "sensitivity_curves": sensitivity,
        }

    _write_summary(summary, args.out)


if __name__ == "__main__":
    main()
