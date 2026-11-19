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
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/root/workspace/video-chaofen")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gdrive_sync import resolve_gdrive_root


def _run(cmd: list[str], step_name: str) -> None:
    print(f"\n========== [V3 Pipeline] {step_name} ==========", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    t0 = time.time()
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)
    print(f"---------- [DONE] {step_name} in {time.time() - t0:.1f}s ----------", flush=True)


def _sync_gdrive(tag: str) -> None:
    try:
        print(f"\n[GDrive-Sync] Syncing after {tag}...", flush=True)
        subprocess.run(["bash", "colab_sync.sh", "--sync"], cwd=str(ROOT), check=False)
    except Exception as exc:
        print(f"[WARN] GDrive sync skipped ({tag}): {exc}", flush=True)


def _git_commit_and_sync(rel_paths: list[str], msg: str) -> None:
    try:
        subprocess.run(["git", "add", "--", *rel_paths], cwd=str(ROOT), check=False)
        diff_rc = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=str(ROOT), check=False).returncode
        if diff_rc != 0:
            subprocess.run(["git", "commit", "-m", msg], cwd=str(ROOT), check=True)
            print(f"[Git] Committed: {msg}", flush=True)
        else:
            print(f"[Git] No staged changes for: {msg}", flush=True)
    except Exception as exc:
        print(f"[WARN] Git auto-commit skipped ({msg}): {exc}", flush=True)
    _sync_gdrive(msg)


def _supplement_ready(supp_jsonl: Path, is_pilot: bool) -> bool:
    if not supp_jsonl.is_file():
        return False
    lines = [l for l in supp_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    min_lines = 10 if is_pilot else 1000
    if len(lines) < min_lines:
        return False
    for line in lines:
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            return False
        for k in ("encoded_path", "gt_path", "raft_path"):
            p = Path(rec.get(k, ""))
            if not p.is_file():
                return False
    return True


def _archive_v3_supplement(supp_jsonl: Path) -> None:
    gdrive_root = resolve_gdrive_root()
    if gdrive_root is None or not gdrive_root.exists():
        print("[WARN] GDrive not mounted; skipping v3_supplement.tar archive.", flush=True)
        return
    dst_tar = gdrive_root / "dataset" / "compact_shards" / "v3_supplement.tar"
    if dst_tar.is_file() and dst_tar.stat().st_size >= 10 * 1024 * 1024:
        print(f"[Supplement-Archive] Already archived at {dst_tar}", flush=True)
        return
    supp_dir = ROOT / "dataset" / "v3_supplement"
    if not supp_dir.is_dir() or not supp_jsonl.is_file():
        return
    dst_tar.parent.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    tmp_local = Path(f"/tmp/v3_supplement_stage_{pid}.tar")
    tmp_gdrive = dst_tar.with_name(f"{dst_tar.name}.tmp.{pid}")
    try:
        print(f"[Supplement-Archive] Packing dataset/v3_supplement -> {dst_tar} ...", flush=True)
        subprocess.run(
            [
                "tar",
                "-cf",
                str(tmp_local),
                "-C",
                str(ROOT),
                "dataset/v3_supplement",
                str(supp_jsonl.relative_to(ROOT)),
            ],
            check=True,
        )
        shutil.copy2(tmp_local, tmp_gdrive)
        try:
            with open(tmp_gdrive, "rb") as f:
                os.fsync(f.fileno())
        except OSError:
            pass
        os.replace(tmp_gdrive, dst_tar)
        os.sync()
        print(f"[Supplement-Archive] Uploaded {dst_tar} ({dst_tar.stat().st_size / (1024**2):.1f} MB)", flush=True)
    except Exception as exc:
        tmp_gdrive.unlink(missing_ok=True)
        print(f"[WARN] v3_supplement.tar archive failed (continuing pipeline): {exc}", flush=True)
    finally:
        tmp_local.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Orchestrate V3 7-stage pipeline (pilot or formal)")
    parser.add_argument("--mode", default="pilot", choices=["pilot", "formal"])
    parser.add_argument("--from-stage", type=int, default=1, help="Start from stage 1..7")
    parser.add_argument(
        "--teacher-tta",
        action="store_true",
        help="Explicitly enable 2x hflip self-ensemble teacher in Phase B/C (Idea #363; default on in formal mode)",
    )
    parser.add_argument(
        "--no-teacher-tta",
        action="store_true",
        help="Disable default 50%%-prob 2x hflip teacher TTA in formal Phase B/C (Idea #363)",
    )
    parser.add_argument(
        "--run-final-blind-test",
        action="store_true",
        help="Idea #368: run Stage 7d Test-split blind evaluation ONLY after Val SOTA + checkpoint SHA256 freeze",
    )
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
        if _supplement_ready(supp_jsonl, is_pilot):
            print(f"[Skip] Stage 1 V3 supplement already ready: {supp_jsonl}", flush=True)
        else:
            cmd1 = [py, "-u", "scripts/data_governance/build_v3_supplement.py"]
            if is_pilot:
                cmd1.append("--pilot-mode")
            else:
                cmd1.extend(["--workers", "20", "--out-jsonl", str(supp_jsonl)])
            _run(cmd1, "Stage 1: Build V3 Train Supplement")
        if not is_pilot:
            _archive_v3_supplement(supp_jsonl)
            _git_commit_and_sync(
                ["manifests/v3_supplement_streams.jsonl"],
                "data(v3): add formal V3 train-only supplement manifest",
            )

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
                "--save-every-steps", "50",
                "--save-every-sec", "120",
                "--resume",
            ]
            if is_pilot:
                cmd2.extend(["--pilot-max-streams", "48", "--no-gdrive-sync"])
            _run(cmd2, f"Stage 2: Train UpperBound Teacher ({res})")
            if not is_pilot:
                _sync_gdrive(f"Stage 2 UpperBound ({res})")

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
                "--epochs", "4" if is_pilot else "120",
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
                "--save-every-steps", "25",
                "--save-every-sec", "120",
                "--resume",
            ]
            if not is_pilot:
                cmd3.extend(["--phase-b-start", "37", "--phase-c-start", "99"])
            use_teacher_tta = (not is_pilot and not args.no_teacher_tta) or args.teacher_tta
            if use_teacher_tta and not is_pilot:
                cmd3.extend(["--teacher-tta", "--teacher-tta-prob", "0.50"])
            if is_pilot:
                cmd3.extend(["--pilot-max-streams", "48", "--no-gdrive-sync"])
            else:
                cmd3.append("--compile")
            _run(cmd3, f"Stage 3: Train V3 Multi-Client Students ({res})")
            if not is_pilot:
                _sync_gdrive(f"Stage 3 Students ({res})")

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
                "--epochs", "2" if is_pilot else "25",
                "--max-frames", "10" if is_pilot else "12",
                "--max-train-streams", "4" if is_pilot else "120",
                "--max-val-streams", "2" if is_pilot else "32",
                "--ckpt-dir", str(ckpt_dir),
                "--shader-dir", str(shd_dir),
                "--report-out", str(rep_dir / f"chroma_{res}_summary.json"),
            ]
            _run(cmd4, f"Stage 4: Train Dual-Scale YGuidedChromaHead ({res})")
        if not is_pilot:
            _git_commit_and_sync(
                ["reports/v3"],
                "feat(v3-stage4): add dual-scale YGuidedChromaHead summaries",
            )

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
        if not is_pilot:
            _git_commit_and_sync(
                ["reports/v3"],
                "feat(v3-stage5): add V3 fold verification and FP16/INT8 shader pack summaries",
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
        if not is_pilot:
            _git_commit_and_sync(
                ["reports/v3"],
                "feat(v3-stage6): add GLES 3.2 verification, sender pareto, and hot-VOD sidecar reports",
            )

    # Stage 7: Evaluation (720p -> 540p) + 3-Bucket ABR Traffic Simulation
    if args.from_stage <= 7:
        if not is_pilot:
            _run(
                [py, "-u", "scripts/data_governance/build_v35_val_anchors.py", "--split", "val", "--workers", "12"],
                "Stage 7.0: Ensure V3.5 Val CRF18/42 Anchor Endpoints",
            )
        rep_720 = rep_dir / "eval_720p_bdrate.json"
        rep_540 = rep_dir / "eval_540p_bdrate.json"
        ladder_out = rep_dir / "empirical_sr_ladder.json"
        abr_out = rep_dir / "abr_sim_summary.json"

        cmd7a = [
            py, "-u", "scripts/eval_protocol/eval_models_bdrate_and_badcases.py",
            "--ckpt-dir", str(ckpt_dir),
            "--res", "720p",
            "--max-frames", "10" if is_pilot else "120",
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
            "--max-frames", "10" if is_pilot else "120",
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

        if args.run_final_blind_test:
            if not is_pilot:
                _run(
                    [
                        py, "-u", "scripts/data_governance/build_v35_val_anchors.py",
                        "--split", "test", "--allow-blind-test", "--workers", "12",
                    ],
                    "Stage 7d.0: Ensure Test CRF18/42 Anchor Endpoints",
                )
            for test_res in ("720p", "540p"):
                cmd7d = [
                    py, "-u", "scripts/eval_protocol/eval_models_bdrate_and_badcases.py",
                    "--ckpt-dir", str(ckpt_dir),
                    "--res", test_res,
                    "--split", "test",
                    "--max-frames", "10" if is_pilot else "120",
                    "--baked-fp16",
                    "--report-out", str(rep_dir / f"eval_test_{test_res}_bdrate.json"),
                ]
                if is_pilot:
                    cmd7d.extend(["--max-streams", "8"])
                _run(cmd7d, f"Stage 7d: Blind Test-Split ({test_res}) V3 Evaluation (UVG)")
        elif not is_pilot:
            print(
                "[Stage 7d] Test-split blind eval locked (Idea #368). "
                "Pass --run-final-blind-test only after freezing checkpoint SHA256.",
                flush=True,
            )
        if not is_pilot:
            _git_commit_and_sync(
                ["reports/v3"],
                "feat(v3-release): complete V3 full-scale evaluation and 3-bucket ABR simulation",
            )
            done_ts = time.strftime("%Y-%m-%d %H:%M:%S UTC\n", time.gmtime())
            (ROOT / "logs" / "v3_pipeline_all_done.flag").write_text(done_ts, encoding="utf-8")
            (ROOT / "logs" / "pipeline_all_done.flag").write_text(done_ts, encoding="utf-8")
            (ROOT / "logs" / "v3_pipeline.enabled").unlink(missing_ok=True)
            (ROOT / "logs" / "auto_pipeline.enabled").unlink(missing_ok=True)
            _sync_gdrive("V3 Final Sync")

    print(f"\n[V3 Pipeline ({args.mode})] ALL STAGES COMPLETED! Reports under {rep_dir}", flush=True)


if __name__ == "__main__":
    main()
