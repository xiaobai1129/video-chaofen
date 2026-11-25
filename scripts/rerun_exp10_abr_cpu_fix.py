#!/usr/bin/env python3
"""Pure-CPU fix for EXP-INF-10 Multi-Trace ABR Simulation (Per-Title Measured RD + Finite-Buffer Lyapunov BOLA).

Zero GPU usage, zero model/checkpoint changes, preserves visual_crops/ untouched.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = Path("/root/workspace/video-chaofen")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from abr_simulator.simulate import LadderRung, POLICIES, POLICY_LABELS, TIER_WEIGHTS
from scripts.eval_protocol import eval_models_bdrate_and_badcases as ev
from scripts.exp_inf_10_abr_and_visuals import load_public_trace_suites

BUCKET_TRAFFIC_WEIGHTS = {"Easy": 0.35, "Medium": 0.45, "Hard": 0.20}
NON_REGRESSION_REBUF_TOL_PP = 0.25
NON_REGRESSION_QOE_TOL = 0.50


def _pchip_at_kbps(pts: list[tuple[float, float]], target_kbps: float) -> float:
    pts_sorted = sorted(pts, key=lambda x: x[0])
    ux, uy = [], []
    for kbps, val in pts_sorted:
        lx = float(np.log2(max(float(kbps), 1.0)))
        if not ux or lx > ux[-1] + 1e-6:
            ux.append(lx)
            uy.append(float(val))
    if len(ux) == 1:
        return uy[0]
    xq = float(np.clip(np.log2(max(target_kbps, 1.0)), ux[0], ux[-1]))
    return float(PchipInterpolator(ux, uy)(xq))


def build_per_clip_ladders(
    d540: dict[str, Any],
    d720: dict[str, Any],
    bucket_members: dict[str, list[str]],
) -> dict[str, dict[str, Any]]:
    n1080 = ev._deserialize_native_rd(d540.get("native_1080p_rd"))
    l540_rec = d540["baselines"]["A1_lanczos3"]["per_stream_records"]
    l720_rec = d720["baselines"]["A1_lanczos3"]["per_stream_records"]
    tier_540 = {t: d540["models"][f"client_{t}_540p_prior"]["per_stream_records"] for t in ("L", "S", "P")}
    tier_720 = {t: d720["models"][f"client_{t}_720p_prior"]["per_stream_records"] for t in ("L", "S", "P")}

    clip_ladders: dict[str, dict[str, Any]] = {}
    for b_name, cids in bucket_members.items():
        w_clip = BUCKET_TRAFFIC_WEIGHTS[b_name] / max(len(cids), 1)
        for cid in cids:
            v360 = float(np.mean([
                _pchip_at_kbps([(r["es_bitrate_kbps"], r["vmaf_neg"]) for r in l540_rec
                                if r["source_content_id"] == cid and r["mode"] == "vod" and r["codec"] == c], 500.0)
                for c in ("libx264", "libx265")
            ]))
            v540 = float(np.mean([
                _pchip_at_kbps([(r["es_bitrate_kbps"], r["vmaf_neg"]) for r in l540_rec
                                if r["source_content_id"] == cid and r["mode"] == "vod" and r["codec"] == c], 1100.0)
                for c in ("libx264", "libx265")
            ]))
            v720 = float(np.mean([
                _pchip_at_kbps([(r["es_bitrate_kbps"], r["vmaf_neg"]) for r in l720_rec
                                if r["source_content_id"] == cid and r["mode"] == "vod" and r["codec"] == c], 2200.0)
                for c in ("libx264", "libx265")
            ]))
            v1080 = float(np.mean([
                _pchip_at_kbps([(p["es_bitrate_kbps"], p["vmaf_neg"]) for p in n1080[(cid, c)]], 4500.0)
                for c in ("libx264", "libx265")
            ]))
            std_l = [
                LadderRung("360p", 500.0, round(v360, 3), proxy=True),
                LadderRung("540p", 1100.0, round(v540, 3)),
                LadderRung("720p", 2200.0, round(v720, 3)),
                LadderRung("1080p", 4500.0, round(v1080, 3)),
            ]
            tiers = {}
            for t in ("L", "S", "P"):
                vs540 = float(np.mean([
                    _pchip_at_kbps([(r["es_bitrate_kbps"], r["vmaf_neg"]) for r in tier_540[t]
                                    if r["source_content_id"] == cid and r["mode"] == "vod" and r["codec"] == c], 1100.0)
                    for c in ("libx264", "libx265")
                ]))
                vs720 = float(np.mean([
                    _pchip_at_kbps([(r["es_bitrate_kbps"], r["vmaf_neg"]) for r in tier_720[t]
                                    if r["source_content_id"] == cid and r["mode"] == "vod" and r["codec"] == c], 2200.0)
                    for c in ("libx264", "libx265")
                ]))
                tiers[t] = [
                    LadderRung("360p", 500.0, round(v360, 3), proxy=True),
                    LadderRung("540p+SR", 1100.0, round(vs540, 3)),
                    LadderRung("720p+SR", 2200.0, round(vs720, 3)),
                    LadderRung("1080p", 4500.0, round(v1080, 3)),
                ]
            clip_ladders[cid] = {
                "bucket": b_name,
                "traffic_weight": w_clip,
                "std_ladder": std_l,
                "tiers": tiers,
            }
    return clip_ladders


def _capped_pool(rungs: list[LadderRung], vmaf_cap: float | None) -> list[LadderRung]:
    if vmaf_cap is None:
        return rungs
    v_1080 = rungs[-1].eff_vmaf_neg
    # Cap when a measured lower rung reaches vmaf_cap (88.0) OR strictly dominates native 1080p on convex hull
    sat = [r for r in rungs if not r.proxy and (r.eff_vmaf_neg >= vmaf_cap or r.eff_vmaf_neg >= v_1080)]
    if sat:
        cap_br = min(r.bitrate_kbps for r in sat)
        return [r for r in rungs if r.bitrate_kbps <= cap_br + 1e-6]
    return rungs


def simulate_session_calibrated(
    trace_kbps: list[float],
    rungs: list[LadderRung],
    policy: str,
    vmaf_cap: float = 88.0,
    seg_dur_s: float = 2.0,
    max_buf_s: float = 16.0,
) -> dict[str, float]:
    pool_rungs = _capped_pool(rungs, vmaf_cap if policy != "standard_abr" else None)

    # Spiteri et al. (INFOCOM 2016) finite-buffer Lyapunov calibration (Q_low=2s -> rung 0, Q_high=10s -> top rung M)
    if policy == "sr_bola":
        s_arr = [r.bitrate_kbps for r in pool_rungs]
        u_arr = [float(np.log(r.bitrate_kbps / s_arr[0])) for r in pool_rungs]
        if len(pool_rungs) >= 2:
            q_low, q_high = 2.0, 10.0
            sM, uM = s_arr[-1], u_arr[-1]
            v_cands = [
                (q_high - q_low) * (sM - s_arr[m]) / (sM * u_arr[m] - s_arr[m] * uM)
                for m in range(len(pool_rungs) - 1)
                if (sM * u_arr[m] - s_arr[m] * uM) > 1e-6
            ]
            v_bola = min(v_cands) if v_cands else (q_high - q_low) / max(uM, 1e-6)
            gp_bola = q_low / max(v_bola, 1e-6)
        else:
            v_bola, gp_bola = 1.0, 2.0

    buf_s = 0.0
    rebuf_s = 0.0
    tot_bytes = 0.0
    q_samples: list[float] = []
    switches = 0
    prev_name: str | None = None
    prev_qn: float | None = None
    sum_dq = 0.0
    t_idx = 0
    n_tr = max(1, len(trace_kbps))
    n_seg = max(1, n_tr // int(round(seg_dur_s)))

    for _ in range(n_seg):
        bw = float(trace_kbps[t_idx % n_tr])
        safe_bw = bw * 0.85
        cands = [r for r in pool_rungs if r.bitrate_kbps <= safe_bw]

        if policy in ("standard_abr", "sr_rate_cap"):
            chosen = max(cands, key=lambda r: r.eff_vmaf_neg) if cands else pool_rungs[0]
        elif policy == "sr_bola":
            avail = cands if cands else pool_rungs[:1]
            best_i = max(
                (pool_rungs.index(r) for r in avail),
                key=lambda i: (v_bola * (u_arr[i] + gp_bola) - buf_s) / s_arr[i],
            )
            chosen = pool_rungs[best_i]
        else:
            rbw = max(50.0, min(float(trace_kbps[(t_idx + i) % n_tr]) for i in range(5)))
            max_aff = cands[-1].bitrate_kbps if cands else 0.0
            chosen, best_sc = pool_rungs[0], -1e18
            for r in pool_rungs:
                b_tmp, reb_tmp = buf_s, 0.0
                for _s in range(5):
                    dt = r.bitrate_kbps * seg_dur_s / rbw
                    if dt > b_tmp:
                        reb_tmp += dt - b_tmp
                        b_tmp = seg_dur_s
                    else:
                        b_tmp = min(max_buf_s, b_tmp - dt + seg_dur_s)
                sc = (r.eff_vmaf_neg / 20.0) - 4.3 * (reb_tmp / 5.0) - 0.3 * (0.0 if r.name == prev_name else 1.0)
                if cands and r.bitrate_kbps > max_aff:
                    sc -= 4.3
                if sc > best_sc:
                    best_sc = sc
                    chosen = r

        if prev_name is not None and chosen.name != prev_name:
            switches += 1
        qn = chosen.eff_vmaf_neg / 20.0
        if prev_qn is not None:
            sum_dq += abs(qn - prev_qn)
        prev_qn = qn
        prev_name = chosen.name

        dl_s = (chosen.bitrate_kbps * seg_dur_s) / max(bw, 50.0)
        tot_bytes += chosen.bitrate_kbps * 1000.0 * seg_dur_s / 8.0
        q_samples.append(chosen.eff_vmaf_neg)
        if dl_s > buf_s:
            rebuf_s += dl_s - buf_s
            buf_s = seg_dur_s
        else:
            buf_s = min(max_buf_s, buf_s - dl_s + seg_dur_s)
        t_idx += max(1, int(round(dl_s)))

    play_s = n_seg * seg_dur_s
    avg_vmaf = float(np.mean(q_samples))
    qoe_vmaf = ((avg_vmaf / 20.0) - 4.3 * (rebuf_s / n_seg) - 1.0 * (sum_dq / n_seg)) * 20.0
    return {
        "mb_per_min": (tot_bytes / (1024.0 * 1024.0)) / (play_s / 60.0),
        "avg_vmaf_neg": avg_vmaf,
        "rebuf_ratio_pct": 100.0 * rebuf_s / (play_s + rebuf_s),
        "switches": float(switches),
        "qoe_vmaf": qoe_vmaf,
    }


def main() -> None:
    r540_path = ROOT / "reports" / "paper_inf" / "EXP_INF_01_test_540p_full24.json"
    r720_path = ROOT / "reports" / "paper_inf" / "EXP_INF_01_test_720p_full24.json"
    out_json = ROOT / "reports" / "paper_inf" / "EXP_INF_10_abr_multitrace.json"
    vmaf_cap = 88.0

    d540 = json.loads(r540_path.read_text(encoding="utf-8"))
    d720 = json.loads(r720_path.read_text(encoding="utf-8"))
    ladder_payload = ev.build_three_bucket_ladder(
        models_540=d540.get("models", {}),
        models_720=d720.get("models", {}),
        report_540_path=r540_path,
        report_720_path=r720_path,
        lanczos_540=(d540.get("baselines", {}).get("A1_lanczos3", {}) or {}).get("per_stream_records"),
        lanczos_720=(d720.get("baselines", {}).get("A1_lanczos3", {}) or {}).get("per_stream_records"),
        native_1080p_rd=ev._deserialize_native_rd(d540.get("native_1080p_rd")),
    )
    bucket_members = ladder_payload["bucket_policy"]["bucket_members"]
    clip_ladders = build_per_clip_ladders(d540, d720, bucket_members)

    suites = load_public_trace_suites(max_per_suite=120)
    assert all(len(v) >= 100 for v in suites.values()), f"Trace suites incomplete: { {k: len(v) for k, v in suites.items()} }"

    rng = np.random.default_rng(2026)
    suite_results: dict[str, Any] = {}

    for suite_name, traces in suites.items():
        flat_traces = [v for tr in traces for v in tr]
        n_tr = len(traces)
        per_tr: dict[str, dict[str, np.ndarray]] = {
            pol: {m: np.zeros(n_tr, dtype=np.float64) for m in ("mb", "vmaf", "rebuf", "sw", "qoe")}
            for pol in POLICIES
        }
        per_bucket_mb: dict[str, dict[str, float]] = {b: {p: 0.0 for p in POLICIES} for b in BUCKET_TRAFFIC_WEIGHTS}
        per_bucket_vmaf: dict[str, dict[str, float]] = {b: {p: 0.0 for p in POLICIES} for b in BUCKET_TRAFFIC_WEIGHTS}

        for cid, cdata in clip_ladders.items():
            w_c = cdata["traffic_weight"]
            b_name = cdata["bucket"]
            w_in_b = 1.0 / len(bucket_members[b_name])
            for ti, tr in enumerate(traces):
                r_std = simulate_session_calibrated(tr, cdata["std_ladder"], "standard_abr", vmaf_cap=vmaf_cap)
                per_tr["standard_abr"]["mb"][ti] += w_c * r_std["mb_per_min"]
                per_tr["standard_abr"]["vmaf"][ti] += w_c * r_std["avg_vmaf_neg"]
                per_tr["standard_abr"]["rebuf"][ti] += w_c * r_std["rebuf_ratio_pct"]
                per_tr["standard_abr"]["sw"][ti] += w_c * r_std["switches"]
                per_tr["standard_abr"]["qoe"][ti] += w_c * r_std["qoe_vmaf"]
                per_bucket_mb[b_name]["standard_abr"] += w_in_b * r_std["mb_per_min"] / n_tr
                per_bucket_vmaf[b_name]["standard_abr"] += w_in_b * r_std["avg_vmaf_neg"] / n_tr

                for pol in POLICIES[1:]:
                    for tier, tw in TIER_WEIGHTS.items():
                        r_sr = simulate_session_calibrated(tr, cdata["tiers"][tier], pol, vmaf_cap=vmaf_cap)
                        per_tr[pol]["mb"][ti] += w_c * tw * r_sr["mb_per_min"]
                        per_tr[pol]["vmaf"][ti] += w_c * tw * r_sr["avg_vmaf_neg"]
                        per_tr[pol]["rebuf"][ti] += w_c * tw * r_sr["rebuf_ratio_pct"]
                        per_tr[pol]["sw"][ti] += w_c * tw * r_sr["switches"]
                        per_tr[pol]["qoe"][ti] += w_c * tw * r_sr["qoe_vmaf"]
                        per_bucket_mb[b_name][pol] += w_in_b * tw * r_sr["mb_per_min"] / n_tr
                        per_bucket_vmaf[b_name][pol] += w_in_b * tw * r_sr["avg_vmaf_neg"] / n_tr

        std_mb = per_tr["standard_abr"]["mb"]
        std_vmaf = float(per_tr["standard_abr"]["vmaf"].mean())
        std_reb = float(per_tr["standard_abr"]["rebuf"].mean())
        std_qoe = float(per_tr["standard_abr"]["qoe"].mean())
        boot_idx = rng.integers(0, n_tr, size=(2000, n_tr))

        pol_summary: dict[str, Any] = {}
        for pol in POLICIES:
            mb_arr = per_tr[pol]["mb"]
            sav_mean = float(100.0 * (1.0 - mb_arr.mean() / max(std_mb.mean(), 1e-6)))
            boot_sav = 100.0 * (1.0 - mb_arr[boot_idx].mean(axis=1) / np.maximum(std_mb[boot_idx].mean(axis=1), 1e-6))
            ci_lo, ci_hi = float(np.percentile(boot_sav, 2.5)), float(np.percentile(boot_sav, 97.5))
            vmaf_m = float(per_tr[pol]["vmaf"].mean())
            reb_m = float(per_tr[pol]["rebuf"].mean())
            qoe_m = float(per_tr[pol]["qoe"].mean())
            pol_summary[pol] = {
                "label": POLICY_LABELS[pol],
                "mb_per_min": round(float(mb_arr.mean()), 3),
                "cdn_bytes_saving_pct": round(sav_mean, 2),
                "saving_95ci_pct": [round(ci_lo, 2), round(ci_hi, 2)],
                "avg_vmaf_neg": round(vmaf_m, 2),
                "d_avg_vmaf_neg": round(vmaf_m - std_vmaf, 2),
                "rebuf_ratio_pct": round(reb_m, 3),
                "d_rebuf_ratio_pp": round(reb_m - std_reb, 3),
                "switches": round(float(per_tr[pol]["sw"].mean()), 2),
                "qoe_vmaf": round(qoe_m, 3),
                "d_qoe_vmaf": round(qoe_m - std_qoe, 3),
                "rebuffer_non_regression": bool(reb_m <= std_reb + NON_REGRESSION_REBUF_TOL_PP),
                "qoe_non_regression": bool(qoe_m >= std_qoe - NON_REGRESSION_QOE_TOL),
            }

        bucket_breakdown = {
            b: {
                p: {
                    "mb_per_min": round(per_bucket_mb[b][p], 3),
                    "cdn_bytes_saving_pct": round(100.0 * (1.0 - per_bucket_mb[b][p] / max(per_bucket_mb[b]["standard_abr"], 1e-6)), 2),
                    "avg_vmaf_neg": round(per_bucket_vmaf[b][p], 2),
                }
                for p in POLICIES
            }
            for b in BUCKET_TRAFFIC_WEIGHTS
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
            "by_bucket": bucket_breakdown,
        }
        print(
            f"[EXP-INF-10 Fixed] {suite_name:14s} (n={n_tr}): "
            f"RateCap={pol_summary['sr_rate_cap']['cdn_bytes_saving_pct']:+6.2f}% (dVMAF={pol_summary['sr_rate_cap']['d_avg_vmaf_neg']:+.2f}) | "
            f"BOLA={pol_summary['sr_bola']['cdn_bytes_saving_pct']:+6.2f}% (dVMAF={pol_summary['sr_bola']['d_avg_vmaf_neg']:+.2f}) | "
            f"MPC={pol_summary['sr_robust_mpc']['cdn_bytes_saving_pct']:+6.2f}% (dVMAF={pol_summary['sr_robust_mpc']['d_avg_vmaf_neg']:+.2f})",
            flush=True,
        )

    out_payload = {
        "evaluation_mode": "per_title_measured_pchip_ladder_weighted_by_3bucket_traffic",
        "vmaf_cap": vmaf_cap,
        "bola_formula": "Spiteri et al. (INFOCOM 2016) finite-buffer Lyapunov BOLA (Q_low=2s, Q_high=10s, log bitrate utility)",
        "test_ladder_meta": {
            "source_540p": str(r540_path),
            "source_720p": str(r720_path),
            "bucket_policy": ladder_payload["bucket_policy"],
            "bucket_ladders": ladder_payload["bucket_ladders"],
        },
        "trace_suites": suite_results,
    }
    tmp_out = out_json.with_suffix(".json.tmp")
    tmp_out.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    tmp_out.replace(out_json)
    print(f"[OK] Atomically updated {out_json}", flush=True)


if __name__ == "__main__":
    main()
