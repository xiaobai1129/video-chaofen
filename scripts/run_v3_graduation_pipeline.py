"""V3 End-to-End Orchestrator (Pilot Verification Mode & Formal Training Mode).

Runs all 7 stages cleanly:
  Stage 1: Train-only continuous-CRF, screen-UI & UGC supplement (`build_v3_supplement.py`)
  Stage 2: Bidirectional T=7 multi-frame UpperBound teachers (`train_upper_bound.py`, 540p & 720p)
  Stage 3: V3 multi-client QAT + FP16-baking distillation (`train_multi_client_gpu.py`, 540p & 720p)
  Stage 4: Dual-scale YGuidedChromaHead training & CHR1 packing (`train_chroma_head.py`, 540p & 720p)
  Stage 5: Strict-FP32 folding, segment-baking verification & FP16+INT8 packing
  Stage 6: GLES 3.2 compute shader alignment, x264/x265 sender-opt & hot-VOD sidecar track
  Stage 7: Empirical BD-rate (PCHIP+Akima, VMAF-NEG+Phone) & 3-bucket ABR traffic simulation

In `--mode pilot`, all artifacts are strictly isolated under:
  checkpoints/pilot_v3/, logs/pilot_v3/, outputs/pilot_v3/, reports/pilot_v3/
leaving formal V2 checkpoints and reports untouched.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/root/workspace/video-chaofen")


def _run(cmd: list[str], step_name: str) -> None:
    print(f"\n========== [V3 Pipeline] {step_name} ==========", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    t0 = time.time()
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)
    print(f"---------- [DONE] {step_name} in {time.time() - t0:.1f}s ----------", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Orchestrate V3 7-stage pipeline (pilot or formal)")
    parser.add_argument("--mode", default="pilot", choices=["pilot", "formal"])
    parser.add_argument("--from-stage", type=int, default=1, help="Start from stage 1..7")
    args = parser.parse_args()

    is_pilot = args.mode == "pilot"
    py = sys.executable

    if is_pilot:
        ckpt_dir = ROOT / "checkpoints" / "pilot_v3"
        log_dir = ROOT / "logs" / "pilot_v3"
        exp_dir = ROOT / "outputs" / "pilot_v3" / "exported"
        shd_dir = ROOT / "outputs" / "pilot_v3" / "shaders"
        rep_dir = ROOT / "reports" / "pilot_v3"
        supp_jsonl = ROOT / "outputs" / "pilot_v3" / "pilot_v3_supplement_streams.jsonl"
    else:
        ckpt_dir = ROOT / "checkpoints" / "v3"
        log_dir = ROOT / "logs" / "v3"
        exp_dir = ROOT / "outputs" / "v3" / "exported"
        shd_dir = ROOT / "outputs" / "v3" / "shaders"
        rep_dir = ROOT / "reports" / "v3"
        supp_jsonl = ROOT / "manifests" / "v3_supplement_streams.jsonl"

    for d in (ckpt_dir, log_dir, exp_dir, shd_dir, rep_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Stage 1: Data Supplement
    if args.from_stage <= 1:
        cmd1 = [py, "-u", "scripts/data_governance/build_v3_supplement.py"]
        if is_pilot:
            cmd1.append("--pilot-mode")
        else:
            cmd1.extend(["--out-jsonl", str(supp_jsonl)])
        _run(cmd1, "Stage 1: Build V3 Train Supplement")

    # Stage 2: T=7 Bidirectional Multi-Frame UpperBound Teachers (540p & 720p)
    if args.from_stage <= 2:
        for res in ("540p", "720p"):
            cmd2 = [
                py, "-u", "research_core/train_upper_bound.py",
                "--res", res,
                "--clip-len", "5" if is_pilot else "7",
                "--epochs", "2" if is_pilot else "45",
                "--batch-size", "8" if is_pilot else "12",
                "--lr-patch", "192",
                "--samples-per-epoch", "32" if is_pilot else "6400",
                "--num-workers", "4" if is_pilot else "8",
                "--extra-manifest", str(supp_jsonl),
                "--ckpt-dir", str(ckpt_dir),
                "--log-dir", str(log_dir),
            ]
            if is_pilot:
                cmd2.extend(["--pilot-max-streams", "48", "--no-gdrive-sync"])
            _run(cmd2, f"Stage 2: Train UpperBound Teacher ({res})")

    # Stage 3: V3 Multi-Client Distillation + QAT + FP16 Baking
    if args.from_stage <= 3:
        for res in ("540p", "720p"):
            teacher_ckpt = ckpt_dir / f"ub_{res}_best.pt"
            if not teacher_ckpt.exists():
                teacher_ckpt = ckpt_dir / f"ub_{res}_latest.pt"
            cmd3 = [
                py, "-u", "research_core/train_multi_client_gpu.py",
                "--res", res,
                "--arch-version", "v3",
                "--epochs", "4" if is_pilot else "150",
                "--qat-epochs", "2" if is_pilot else "12",
                "--batch-size", "32" if is_pilot else "192",
                "--p-micro-batch", "16" if is_pilot else "96",
                "--lr-patch", "192",
                "--samples-per-epoch", "64" if is_pilot else "17856",
                "--teacher-ckpt", str(teacher_ckpt),
                "--extra-manifest", str(supp_jsonl),
                "--ckpt-dir", str(ckpt_dir),
                "--log-dir", str(log_dir),
                "--vmaf-every", "4" if is_pilot else "10",
                "--decode-threads", "12" if is_pilot else "28",
            ]
            if is_pilot:
                cmd3.extend(["--pilot-max-streams", "48", "--no-gdrive-sync"])
            else:
                cmd3.append("--compile")
            _run(cmd3, f"Stage 3: Train V3 Multi-Client Students ({res})")

    # Stage 4: Dual-Scale YGuidedChromaHead Training & Export
    if args.from_stage <= 4:
        for res in ("540p", "720p"):
            s_ckpt = ckpt_dir / f"client_S_{res}_prior_best.pt"
            if not s_ckpt.exists():
                s_ckpt = ckpt_dir / f"client_S_{res}_prior_latest.pt"
            cmd4 = [
                py, "-u", "research_core/train_chroma_head.py",
                "--luma-ckpt", str(s_ckpt),
                "--res", res,
                "--epochs", "2" if is_pilot else "15",
                "--max-frames", "10" if is_pilot else "20",
                "--max-train-streams", "4" if is_pilot else "24",
                "--max-val-streams", "2" if is_pilot else "8",
                "--ckpt-dir", str(ckpt_dir),
                "--shader-dir", str(shd_dir),
                "--report-out", str(rep_dir / f"chroma_{res}_summary.json"),
            ]
            _run(cmd4, f"Stage 4: Train Dual-Scale YGuidedChromaHead ({res})")

    # Stage 5: Fold & Verify + Pack Mobile Shader Weights (.bin & .int8.bin)
    if args.from_stage <= 5:
        _run(
            [
                py, "-u", "research_core/fold_and_verify.py",
                "--ckpt-dir", str(ckpt_dir),
                "--out-dir", str(exp_dir),
                "--summary-out", str(rep_dir / "export_fold_summary.json"),
            ],
            "Stage 5a: Fold & Verify V3 Deploy Models",
        )
        _run(
            [
                py, "-u", "client_sdk/pack_shader_weights.py",
                "--export-dir", str(exp_dir),
                "--shader-dir", str(shd_dir),
                "--summary-out", str(rep_dir / "shader_pack_summary.json"),
            ],
            "Stage 5b: Pack FP16 (.bin) & INT8 (.int8.bin) Shader Blobs",
        )

    # Stage 6: Headless GLES 3.2 Shader Check + Sender Recipe Search + Hot-VOD Sidecar
    s_540_ckpt = ckpt_dir / "client_S_540p_prior_best.pt"
    if not s_540_ckpt.exists():
        s_540_ckpt = ckpt_dir / "client_S_540p_prior_latest.pt"

    if args.from_stage <= 6:
        _run(
            [
                py, "-u", "client_sdk/verify_compute_shader.py",
                "--bin-dir", str(shd_dir),
                "--report-out", str(rep_dir / "shader_verify.json"),
            ],
            "Stage 6a: Verify Packed Shaders in Headless OpenGL ES 3.2",
        )
        cmd6b = [
            py, "-u", "research_core/sender_opt/search_shared_recipe.py",
            "--sr-ckpt", str(s_540_ckpt),
            "--codec", "both",
            "--out", str(rep_dir / "sender_opt_pareto.json"),
        ]
        if is_pilot:
            cmd6b.append("--quick-smoke")
        _run(cmd6b, "Stage 6b: Dual-Population Sender Recipe Search (x264 & x265)")

        cmd6c = [
            py, "-u", "research_core/sender_opt/optimize_hot_vod_sidecar.py",
            "--sr-ckpt", str(s_540_ckpt),
            "--out", str(rep_dir / "hot_vod_sidecar.json"),
        ]
        if is_pilot:
            cmd6c.append("--quick-smoke")
        _run(cmd6c, "Stage 6c: Hot-VOD INT8 Sidecar Experiment")

    # Stage 7: Evaluation (720p -> 540p) + 3-Bucket ABR Traffic Simulation
    if args.from_stage <= 7:
        rep_720 = rep_dir / "eval_720p_bdrate.json"
        rep_540 = rep_dir / "eval_540p_bdrate.json"
        ladder_out = rep_dir / "empirical_sr_ladder.json"
        abr_out = rep_dir / "abr_sim_summary.json"

        cmd7a = [
            py, "-u", "scripts/eval_protocol/eval_models_bdrate_and_badcases.py",
            "--ckpt-dir", str(ckpt_dir),
            "--res", "720p",
            "--max-frames", "10" if is_pilot else "30",
            "--baked-fp16",
            "--report-out", str(rep_720),
            "--ladder-out", str(rep_dir / "ladder_720p_tmp.json"),
        ]
        if is_pilot:
            cmd7a.extend(["--max-streams", "16"])
        _run(cmd7a, "Stage 7a: Evaluate 720p V3 Models (Baked FP16)")

        cmd7b = [
            py, "-u", "scripts/eval_protocol/eval_models_bdrate_and_badcases.py",
            "--ckpt-dir", str(ckpt_dir),
            "--res", "540p",
            "--max-frames", "10" if is_pilot else "30",
            "--baked-fp16",
            "--companion-720p-report", str(rep_720),
            "--report-out", str(rep_540),
            "--ladder-out", str(ladder_out),
        ]
        if is_pilot:
            cmd7b.extend(["--max-streams", "16"])
        _run(cmd7b, "Stage 7b: Evaluate 540p V3 Models & Build 3-Bucket ABR Ladder")

        cmd7c = [
            py, "-u", "abr_simulator/simulate.py",
            "--ladder-json", str(ladder_out),
            "--out", str(abr_out),
        ]
        if is_pilot:
            # Pilot 4-epoch models haven't reached formal 88 VMAF yet; keep 88 or test 85+ so savings trigger cleanly?
            # Leave default 88.0 so Easy bucket triggers savings even on 4-epoch pilot, reporting honest savings!
            pass
        _run(cmd7c, "Stage 7c: 3-Bucket x L/S/P ABR Traffic Simulation")

    print(f"\n[V3 Pipeline ({args.mode})] ALL STAGES COMPLETED! Reports under {rep_dir}", flush=True)


if __name__ == "__main__":
    main()
