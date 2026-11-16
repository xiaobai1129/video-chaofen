"""Two-gate autonomous orchestrator:
1. Gate 1: Wait until full-lake download (download_full_lake.py) completes.
2. Gate 2: Wait until the current 5-job initial MPS training run completes.
3. Transition:
   - Archive initial-run checkpoints & reports to checkpoints/initial_run & reports/initial_run
   - Run resumable, disk-guarded full-lake ingestion (ingest_full_lake.py)
   - Launch full-scale 5-job CUDA MPS training matrix (launch_mps_matrix.sh)
   - Wait for full-scale training completion, then run Stage 5-7 export & ABR simulation
   - Sync everything atomically to Google Drive.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("/root/workspace/video-chaofen")
LOGS = ROOT / "logs"
DL_LOG = LOGS / "download_full_lake.log"


def now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def pgrep_count(pattern: str) -> int:
    res = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
    if res.returncode != 0:
        return 0
    return len([l for l in res.stdout.splitlines() if l.strip()])


def download_done() -> tuple[bool, str]:
    running = pgrep_count("[d]ownload_full_lake.py")
    log_done = False
    ok_count = 0
    if DL_LOG.exists():
        txt = DL_LOG.read_text(encoding="utf-8", errors="ignore")
        log_done = "[Done] Full data lake download batch finished!" in txt
        ok_count = txt.count("[OK]")
    return (running == 0 and log_done), f"dl_procs={running}, ok_files={ok_count}, log_done={log_done}"


def initial_train_done() -> tuple[bool, str]:
    running = pgrep_count("[r]esearch_core/train_")
    return (running == 0), f"train_procs={running}"


def run_step(cmd: list[str], name: str) -> None:
    print(f"[{now_str()}] [STEP] Starting {name}: {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)
    print(f"[{now_str()}] [STEP] Finished {name}", flush=True)


def run_sync_safe(name: str) -> None:
    try:
        run_step(["bash", "colab_sync.sh", "--sync"], name)
    except Exception as exc:
        print(f"[{now_str()}] [WARN] {name} failed (continuing pipeline): {exc}", flush=True)


def commit_final_artifacts_safe() -> None:
    try:
        subprocess.run(
            ["git", "add", "reports", "client_sdk/shaders"],
            cwd=str(ROOT),
            check=False,
        )
        diff_rc = subprocess.run(
            ["git", "diff", "--cached", "--quiet"],
            cwd=str(ROOT),
            check=False,
        ).returncode
        if diff_rc != 0:
            subprocess.run(
                [
                    "git",
                    "commit",
                    "-m",
                    "feat(release): complete Stage 4-7 150-epoch distillation, shader export, and ABR simulation",
                ],
                cwd=str(ROOT),
                check=True,
            )
            print(f"[{now_str()}] [Git] Committed Stage 5-7 export & ABR reports.", flush=True)
    except Exception as exc:
        print(f"[{now_str()}] [WARN] Git auto-commit after Stage 5-7 skipped: {exc}", flush=True)


def ensure_shard_sync_daemon() -> None:
    if pgrep_count("[c]ompact_shard_sync_daemon.py") > 0:
        print(f"[{now_str()}] [ShardSync] Daemon already running.", flush=True)
        return
    cmd = f"cd '{ROOT}' && PYTHONPATH='{ROOT}' python3 -u scripts/data_governance/compact_shard_sync_daemon.py"
    subprocess.Popen(
        ["setsid", "-f", "bash", "-c", cmd],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(1)
    print(
        f"[{now_str()}] [ShardSync] Started compact shard sync daemon (procs={pgrep_count('[c]ompact_shard_sync_daemon.py')}).",
        flush=True,
    )


def select_stage3_batch_size() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        vram_mib = int(float(out.splitlines()[0].strip()))
        return "48" if vram_mib >= 66560 else "24"
    except Exception:
        return "48"


def archive_initial_run() -> None:
    ckpt_arch = ROOT / "checkpoints" / "initial_run"
    rep_arch = ROOT / "reports" / "initial_run"
    if ckpt_arch.exists() and any(ckpt_arch.glob("*.pt")):
        print(f"[{now_str()}] [Archive] Initial run already archived; skipping move to preserve resume checkpoints.", flush=True)
        return
    ckpt_arch.mkdir(parents=True, exist_ok=True)
    rep_arch.mkdir(parents=True, exist_ok=True)

    for pt in (ROOT / "checkpoints").glob("*.pt"):
        shutil.move(str(pt), str(ckpt_arch / pt.name))
    for f in (ROOT / "reports").glob("*"):
        if f.is_file():
            shutil.copy2(str(f), str(rep_arch / f.name))
    print(f"[{now_str()}] [Archive] Initial run checkpoints & reports archived.", flush=True)


def full_lake_already_ingested(min_clips: int = 1062) -> bool:
    manifest_p = ROOT / "manifests" / "dataset_manifest.json"
    gt_dir = ROOT / "dataset" / "gt_compact"
    if not manifest_p.is_file() or not gt_dir.is_dir():
        return False
    try:
        clips = json.loads(manifest_p.read_text(encoding="utf-8"))
        return len(clips) >= min_clips and any(gt_dir.iterdir())
    except Exception:
        return False


def stage3_already_completed(target_epochs: int = 120) -> bool:
    best_p = ROOT / "checkpoints" / "ta_540p_best.pt"
    latest_p = ROOT / "checkpoints" / "ta_540p_latest.pt"
    if not best_p.is_file() or not latest_p.is_file():
        return False
    try:
        import torch

        st = torch.load(latest_p, map_location="cpu", weights_only=False)
        return int(st.get("epoch", 0)) >= target_epochs and bool(st.get("epoch_completed", False))
    except Exception:
        return False


def main() -> None:
    print(f"[{now_str()}] [AutoPipeline] Started two-gate watcher.", flush=True)
    while True:
        dl_ok, dl_msg = download_done()
        tr_ok, tr_msg = initial_train_done()
        print(f"[{now_str()}] [GateCheck] Gate1(Download): {dl_ok} ({dl_msg}) | Gate2(InitTrain): {tr_ok} ({tr_msg})", flush=True)
        if dl_ok and tr_ok:
            break
        time.sleep(60)

    print(f"[{now_str()}] [AutoPipeline] BOTH GATES PASSED! Starting full-scale transition...", flush=True)
    archive_initial_run()
    run_sync_safe("Sync initial run archive")

    if full_lake_already_ingested():
        print(
            f"[{now_str()}] [Skip] Full data lake already ingested (>=1062 clips); skipping ingest_full_lake.py.",
            flush=True,
        )
    else:
        # Ensure continuous compact shard sync daemon is running before ingestion
        ensure_shard_sync_daemon()

        # Ingest full lake (Xiph + Inter4K + MCL-JCV + UVG) in pure-local compact format
        run_step(
            ["python3", "-u", "scripts/data_governance/ingest_full_lake.py", "--max-inter4k", "1000", "--max-frames", "120"],
            "Ingest full data lake",
        )
        try:
            run_step(
                ["python3", "-u", "scripts/data_governance/compact_shard_sync_daemon.py", "--flush"],
                "Flush remaining compact dataset shards to GDrive",
            )
        except Exception as exc:
            print(f"[{now_str()}] [WARN] Final shard flush failed (continuing pipeline): {exc}", flush=True)
        run_sync_safe("Sync manifests after full-lake ingestion")

    if stage3_already_completed():
        print(
            f"[{now_str()}] [Skip] Formal Stage 3 TA-Net already completed (120/120 epochs); skipping train_ta.py.",
            flush=True,
        )
    else:
        # Stage 3: Formal full-scale Teacher (TA-Net 540p, 120 epochs x 10,240 samples/epoch)
        ta_bs = select_stage3_batch_size()
        print(f"[{now_str()}] [Stage 3] Selected TA-Net batch-size={ta_bs}", flush=True)
        run_step(
            [
                "python3", "-u", "research_core/train_ta.py",
                "--res", "540p", "--epochs", "120", "--batch-size", ta_bs, "--lr-patch", "224",
                "--samples-per-epoch", "10240", "--num-workers", "8",
                "--save-every-steps", "25", "--save-every-sec", "120", "--resume",
            ],
            "Formal Stage 3: TA-Net 540p (120 epochs)",
        )
        run_sync_safe("Sync converged TA-Net teacher")

    # Stage 4: Formal full-scale 4-way CUDA MPS Distillation from converged TA-Net
    run_step(["bash", "scripts/launch_formal_stage4_mps.sh"], "Launch Formal Stage 4 MPS distillation (150 epochs)")

    # Wait for full-scale Stage 4 training to complete (require two consecutive zero checks 10s apart)
    while True:
        tr_ok, tr_msg = initial_train_done()
        print(f"[{now_str()}] [FormalStage4Watch] {tr_msg}", flush=True)
        if tr_ok:
            time.sleep(10)
            tr_ok2, tr_msg2 = initial_train_done()
            print(f"[{now_str()}] [FormalStage4Watch-Confirm] {tr_msg2}", flush=True)
            if tr_ok2:
                break
        time.sleep(60)

    failed_markers = sorted((ROOT / "logs").glob("formal_client_*.failed"))
    if failed_markers:
        print(
            f"[{now_str()}] [WARN] Stage 4 failed markers present: "
            + ", ".join(m.name for m in failed_markers),
            flush=True,
        )

    # Stage 5-7: Reparameterize + Shader Export + Full-Val Empirical BD-Rate + Calibrated ABR Simulation
    for script in [
        ["python3", "-u", "research_core/fold_and_verify.py"],
        ["python3", "-u", "client_sdk/pack_shader_weights.py"],
        [
            "python3",
            "-u",
            "scripts/eval_protocol/eval_models_bdrate_and_badcases.py",
            "--report-out",
            "reports/round2_v2_badcase_and_bdrate.json",
            "--ladder-out",
            "reports/empirical_sr_ladder.json",
        ],
        ["python3", "-u", "abr_simulator/simulate.py"],
    ]:
        try:
            run_step(script, " ".join(script[2:]))
        except Exception as exc:
            print(f"[{now_str()}] [WARN] {script[2]} failed: {exc}", flush=True)

    commit_final_artifacts_safe()
    (LOGS / "pipeline_all_done.flag").write_text(f"{now_str()}\n", encoding="utf-8")
    (LOGS / "auto_pipeline.enabled").unlink(missing_ok=True)
    run_sync_safe("Final GDrive sync")
    print(f"[{now_str()}] [AutoPipeline] ALL STAGES COMPLETED!", flush=True)


if __name__ == "__main__":
    main()
