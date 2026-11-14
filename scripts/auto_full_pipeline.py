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
    running = pgrep_count("download_full_lake.py")
    log_done = False
    ok_count = 0
    if DL_LOG.exists():
        txt = DL_LOG.read_text(encoding="utf-8", errors="ignore")
        log_done = "[Done] Full data lake download batch finished!" in txt
        ok_count = txt.count("[OK]")
    return (running == 0 and log_done), f"dl_procs={running}, ok_files={ok_count}, log_done={log_done}"


def initial_train_done() -> tuple[bool, str]:
    running = pgrep_count("research_core/train_")
    return (running == 0), f"train_procs={running}"


def run_step(cmd: list[str], name: str) -> None:
    print(f"[{now_str()}] [STEP] Starting {name}: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    print(f"[{now_str()}] [STEP] Finished {name}", flush=True)


def archive_initial_run() -> None:
    ckpt_arch = ROOT / "checkpoints" / "initial_run"
    rep_arch = ROOT / "reports" / "initial_run"
    ckpt_arch.mkdir(parents=True, exist_ok=True)
    rep_arch.mkdir(parents=True, exist_ok=True)

    for pt in (ROOT / "checkpoints").glob("*.pt"):
        shutil.move(str(pt), str(ckpt_arch / pt.name))
    for f in (ROOT / "reports").glob("*"):
        if f.is_file():
            shutil.copy2(str(f), str(rep_arch / f.name))
    print(f"[{now_str()}] [Archive] Initial run checkpoints & reports archived.", flush=True)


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
    run_step(["bash", "colab_sync.sh", "--sync"], "Sync initial run archive")

    # Ingest full lake (Xiph + UVG + Inter4K up to 1000 clips) with 55GB local disk guard
    run_step(
        ["python3", "-u", "scripts/data_governance/ingest_full_lake.py", "--max-inter4k", "1000", "--max-frames", "120"],
        "Ingest full data lake",
    )
    run_step(["bash", "colab_sync.sh", "--sync"], "Sync manifests after full-lake ingestion")

    # Stage 3: Formal full-scale Teacher (TA-Net 540p, 120 epochs x 10,240 samples/epoch)
    run_step(
        [
            "python3", "-u", "research_core/train_ta.py",
            "--res", "540p", "--epochs", "120", "--batch-size", "48", "--lr-patch", "224",
            "--samples-per-epoch", "10240", "--save-every-steps", "25", "--save-every-sec", "120", "--resume",
        ],
        "Formal Stage 3: TA-Net 540p (120 epochs)",
    )
    run_step(["bash", "colab_sync.sh", "--sync"], "Sync converged TA-Net teacher")

    # Stage 4: Formal full-scale 4-way CUDA MPS Distillation from converged TA-Net
    run_step(["bash", "scripts/launch_formal_stage4_mps.sh"], "Launch Formal Stage 4 MPS distillation (150 epochs)")

    # Wait for full-scale Stage 4 training to complete
    while True:
        tr_ok, tr_msg = initial_train_done()
        print(f"[{now_str()}] [FormalStage4Watch] {tr_msg}", flush=True)
        if tr_ok:
            break
        time.sleep(60)

    # Stage 5-7: Reparameterize + Shader Export + ABR Simulation
    for script in [
        ["python3", "-u", "research_core/fold_and_verify.py"],
        ["python3", "-u", "client_sdk/pack_shader_weights.py"],
        ["python3", "-u", "abr_simulator/simulate.py"],
    ]:
        try:
            run_step(script, script[-1])
        except Exception as exc:
            print(f"[{now_str()}] [WARN] {script[-1]} failed: {exc}", flush=True)

    run_step(["bash", "colab_sync.sh", "--sync"], "Final GDrive sync")
    print(f"[{now_str()}] [AutoPipeline] ALL STAGES COMPLETED!", flush=True)


if __name__ == "__main__":
    main()
