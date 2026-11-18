"""Colab server keepalive, GPU/DriveFS heartbeat, and pipeline/sync watchdog.

Designed to prevent idle disconnects and ensure continuous persistence:
1. Detached background daemon (started via setsid -f) with PID guard.
2. Periodically touches Google Drive FUSE and atomically syncs logs/keepalive_heartbeat.json.
3. Monitors the 30s GDrive sync daemon and auto_full_pipeline.py, auto-restarting if missing.
4. Performs an ephemeral CUDA pulse ONLY when GPU is idle (0% util & <256 MiB VRAM used)
   in a short-lived subprocess so zero VRAM stays occupied during real training.
5. Sends a lightweight read-only GET to local Jupyter /api/status to monitor
   kernels/connections idle-reclaim risk, triggers a proactive 23.5h full sync, and
   cleans stale .tmp files.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

try:
    from src.gdrive_sync import (
        DEFAULT_PROJECT_NAME,
        atomic_write_json,
        resolve_gdrive_root,
        sync_files_to_gdrive,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.gdrive_sync import (
        DEFAULT_PROJECT_NAME,
        atomic_write_json,
        resolve_gdrive_root,
        sync_files_to_gdrive,
    )


COLAB_NOTEBOOK_CELL_SNIPPET = '''# === Colab Keepalive Cell (在 Colab Notebook 中单独开一个 Cell 运行) ===
import time, json, pathlib
from datetime import datetime, timezone

hb_path = pathlib.Path("/root/workspace/video-chaofen/logs/keepalive_heartbeat.json")
print("[Colab Keepalive] 启动前端 Notebook 心跳监控...")
while True:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    info = {}
    if hb_path.exists():
        try:
            info = json.loads(hb_path.read_text())
        except Exception:
            pass
    gpu = info.get("gpu", {})
    print(f"[{now}] alive | gpu_util={gpu.get('util_pct', '?')}% | "
          f"vram={gpu.get('mem_used_mb', '?')}/{gpu.get('mem_total_mb', '?')}MB | "
          f"sync_daemon_pid={info.get('sync_daemon_pid', '?')} | "
          f"pipeline_pid={info.get('pipeline_pid', '?')}")
    time.sleep(60)
'''

BROWSER_CONSOLE_JS_SNIPPET = r"""// === 浏览器 DevTools Console 防休眠保活脚本 (若未开启 Colab 后台执行可粘贴) ===
function ColabKeepAlive() {
  const btn = document.querySelector("colab-connect-button")
    || document.querySelector("#top-toolbar colab-connect-button");
  if (btn && btn.shadowRoot) {
    const inner = btn.shadowRoot.querySelector("#connect");
    if (inner) inner.click();
  }
  const okBtn = document.querySelector("mwc-button[dialogAction='ok']");
  if (okBtn) okBtn.click();
  console.log("[ColabKeepAlive] ping at", new Date().toISOString());
}
setInterval(ColabKeepAlive, 60 * 1000);
"""


def query_gpu_status() -> dict:
    """Query primary GPU status via nvidia-smi."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
        first = out.splitlines()[0] if out else ""
        parts = [p.strip() for p in first.split(",")]
        if len(parts) >= 6:
            return {
                "available": True,
                "name": parts[0],
                "util_pct": int(float(parts[1])),
                "mem_used_mb": int(float(parts[2])),
                "mem_total_mb": int(float(parts[3])),
                "temp_c": int(float(parts[4])),
                "power_w": float(parts[5]) if parts[5] not in ("N/A", "[N/A]", "") else None,
            }
    except Exception as exc:
        return {"available": False, "error": str(exc)}
    return {"available": False}


def run_ephemeral_gpu_pulse() -> str:
    """Run a tiny CUDA op in an isolated subprocess so zero VRAM stays held afterward."""
    code = (
        "import torch; "
        "assert torch.cuda.is_available(); "
        "x = torch.randn(256, 256, device='cuda'); "
        "y = (x @ x).sum().item(); "
        "torch.cuda.synchronize(); "
        "print(f'{y:.2f}')"
    )
    try:
        out = subprocess.check_output(
            [sys.executable, "-c", code],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=20,
        ).strip()
        return f"ok({out})"
    except Exception as exc:
        return f"skip({exc})"


def query_local_jupyter() -> tuple[str, dict]:
    """Issue a benign read-only GET to local Jupyter /api/status and parse telemetry."""
    for host in ("172.28.0.12:9000", "127.0.0.1:9000", "127.0.0.1:8888"):
        url = f"http://{host}/api/status"
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    kernels = data.get("kernels")
                    connections = data.get("connections")
                    detail = {
                        "host": host,
                        "kernels": kernels,
                        "connections": connections,
                        "last_activity": data.get("last_activity"),
                        "started": data.get("started"),
                    }
                    return f"ok({host},k={kernels},c={connections})", detail
        except Exception:
            continue
    return "unavailable", {"host": None, "kernels": None, "connections": None}


def ping_local_jupyter() -> str:
    """Issue a benign read-only GET to local Jupyter server if running."""
    status, _ = query_local_jupyter()
    return status


def get_pipeline_pid() -> int | None:
    """Return PID of active V3 or legacy pipeline orchestrator if currently running."""
    try:
        out = subprocess.check_output(
            ["pgrep", "-f", "^python3 .*scripts/(run_v3_graduation_pipeline|auto_full_pipeline)\\.py"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        for line in out.splitlines():
            pid = int(line.strip())
            if pid != os.getpid():
                return pid
    except Exception:
        pass
    return None


def ensure_pipeline_alive(local_root: Path) -> tuple[int | None, str]:
    """Ensure V3 or legacy pipeline is running when enabled and not yet completed."""
    pid = get_pipeline_pid()
    if pid is not None:
        return pid, "running"

    logs_dir = local_root / "logs"
    if (logs_dir / "v3_pipeline.enabled").exists():
        if (logs_dir / "v3_pipeline_all_done.flag").exists():
            return None, "completed"
        pipeline_script = local_root / "scripts" / "run_v3_graduation_pipeline.py"
        if not pipeline_script.is_file():
            return None, "missing_script"
        (logs_dir / "v3").mkdir(parents=True, exist_ok=True)
        cmd = (
            f"cd '{local_root}' && PYTHONPATH='{local_root}' "
            f"PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' "
            f"python3 -u scripts/run_v3_graduation_pipeline.py --mode formal >> logs/v3/v3_formal_pipeline.log 2>&1"
        )
    elif (logs_dir / "auto_pipeline.enabled").exists():
        if (logs_dir / "pipeline_all_done.flag").exists():
            return None, "completed"
        pipeline_script = local_root / "scripts" / "auto_full_pipeline.py"
        if not pipeline_script.is_file():
            return None, "missing_script"
        cmd = (
            f"cd '{local_root}' && PYTHONPATH='{local_root}' "
            f"python3 -u scripts/auto_full_pipeline.py >> logs/auto_pipeline.log 2>&1"
        )
    elif (logs_dir / "v3_pipeline_all_done.flag").exists() or (logs_dir / "pipeline_all_done.flag").exists():
        return None, "completed"
    else:
        return None, "disabled"

    try:
        subprocess.run(
            ["setsid", "-f", "bash", "-c", cmd],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        time.sleep(1.0)
        new_pid = get_pipeline_pid()
        return new_pid, f"restarted({new_pid})"
    except Exception as exc:
        return None, f"restart_failed({exc})"


def maybe_run_pre_24h_sync(
    local_root: Path,
    project_name: str,
    uptime_sec: float | None,
    threshold_sec: float = 84600.0,
) -> str:
    """Trigger a one-time proactive full GDrive sync near 23.5h uptime."""
    marker = Path(f"/tmp/{project_name}_pre_24h_synced.flag")
    if uptime_sec is None or uptime_sec < threshold_sec:
        return "pending"
    if marker.exists():
        return "already_synced"

    sync_script = local_root / "colab_sync.sh"
    if not sync_script.is_file():
        return "missing_sync_script"

    try:
        res = subprocess.run(
            ["bash", str(sync_script), "--sync"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=180,
            check=False,
        )
        if res.returncode == 0:
            marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()), encoding="utf-8")
            return "synced_ok"
        return f"failed(rc={res.returncode})"
    except Exception as exc:
        return f"failed({exc})"


def get_sync_daemon_pid(daemon_tag: str) -> int | None:
    """Return PID of the background GDrive sync daemon if alive."""
    try:
        out = subprocess.check_output(
            ["pgrep", "-f", daemon_tag],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        for line in out.splitlines():
            pid = int(line.strip())
            if pid != os.getpid():
                return pid
    except Exception:
        pass
    return None


def ensure_sync_daemon(local_root: Path, daemon_tag: str) -> int | None:
    """Ensure the 30s GDrive sync daemon is running; restart via colab_sync.sh if absent."""
    pid = get_sync_daemon_pid(daemon_tag)
    if pid is not None:
        return pid

    sync_script = local_root / "colab_sync.sh"
    if sync_script.exists():
        try:
            subprocess.run(
                ["bash", str(sync_script), "--daemon"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
            time.sleep(0.5)
            return get_sync_daemon_pid(daemon_tag)
        except Exception:
            pass
    return None


def get_ws_keepalive_pid() -> int | None:
    """Return PID of local Jupyter WebSocket keepalive client if running."""
    try:
        out = subprocess.check_output(
            ["pgrep", "-f", "src/jupyter_ws_keepalive\\.py"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        for line in out.splitlines():
            pid = int(line.strip())
            if pid != os.getpid():
                return pid
    except Exception:
        pass
    return None


def ensure_ws_keepalive(local_root: Path, kernels_count: int | None = None) -> tuple[int | None, bool]:
    """Ensure jupyter_ws_keepalive.py is running; auto-restart if missing or kernels==0."""
    ws_script = local_root / "src" / "jupyter_ws_keepalive.py"
    if not ws_script.is_file():
        return None, False
    pid = get_ws_keepalive_pid()
    if pid is not None and kernels_count != 0:
        return pid, False
    if pid is not None and kernels_count == 0:
        try:
            os.kill(pid, signal.SIGTERM)
            time.sleep(0.3)
        except OSError:
            pass
    logs_dir = local_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    cmd = f"cd '{local_root}' && python3 -u '{ws_script}' >> '{logs_dir}/jupyter_ws_keepalive.log' 2>&1"
    try:
        subprocess.run(
            ["setsid", "-f", "bash", "-c", cmd],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        time.sleep(0.5)
        return get_ws_keepalive_pid(), True
    except Exception:
        return pid, False


def cleanup_stale_tmp(root: Path, max_age_sec: int = 900) -> int:
    """Remove orphaned *.tmp* files older than max_age_sec under checkpoints/logs/outputs."""
    now = time.time()
    removed = 0
    for subdir in ("checkpoints", "logs", "outputs"):
        base = root / subdir
        if not base.exists():
            continue
        try:
            for p in base.rglob("*.tmp*"):
                if p.is_file() and (now - p.stat().st_mtime) > max_age_sec:
                    p.unlink(missing_ok=True)
                    removed += 1
        except OSError:
            pass
    return removed


def rotate_log_if_needed(log_path: Path, max_bytes: int = 5 * 1024 * 1024) -> None:
    """Rotate keepalive log if it exceeds max_bytes."""
    if log_path.exists() and log_path.stat().st_size > max_bytes:
        backup = log_path.with_suffix(".log.1")
        try:
            os.replace(log_path, backup)
        except OSError:
            pass


def read_mem_avail_gb() -> float | None:
    """Read MemAvailable from /proc/meminfo in GiB."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024 * 1024), 2)
    except Exception:
        pass
    return None


def read_uptime_sec() -> float | None:
    try:
        with open("/proc/uptime", "r", encoding="utf-8") as f:
            return round(float(f.read().split()[0]), 1)
    except Exception:
        return None


def run_heartbeat_cycle(
    local_root: Path,
    project_name: str,
    enable_gpu_pulse: bool = True,
    sync_to_gdrive: bool = True,
) -> dict:
    """Execute one keepalive + watchdog cycle and persist heartbeat JSON + log."""
    logs_dir = local_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    daemon_tag = f"{project_name}_gdrive_sync_daemon"
    sync_pid = ensure_sync_daemon(local_root, daemon_tag)
    pipeline_pid, pipeline_state = ensure_pipeline_alive(local_root)
    gpu = query_gpu_status()

    gpu_pulse = "disabled"
    if enable_gpu_pulse and gpu.get("available"):
        if gpu.get("util_pct", 100) == 0 and gpu.get("mem_used_mb", 99999) < 256:
            gpu_pulse = run_ephemeral_gpu_pulse()
        else:
            gpu_pulse = "active_workload_skip"

    jupyter_status, jupyter_detail = query_local_jupyter()
    ws_pid, ws_restarted = ensure_ws_keepalive(local_root, jupyter_detail.get("kernels"))
    if ws_restarted:
        time.sleep(0.5)
        jupyter_status, jupyter_detail = query_local_jupyter()
    session_risk = (
        "WARN: jupyter kernels=0 & connections=0 (Colab ~2h idle-reclaim risk unless a Notebook cell/tab stays active)"
        if jupyter_detail.get("kernels") == 0 and jupyter_detail.get("connections") == 0
        else "ok"
    )
    cleaned_tmp = cleanup_stale_tmp(local_root)
    disk_usage = shutil.disk_usage(local_root)
    disk_avail_gb = round(disk_usage.free / (1024**3), 2)
    mem_avail_gb = read_mem_avail_gb()
    uptime_sec = read_uptime_sec()
    pre_24h_sync = maybe_run_pre_24h_sync(local_root, project_name, uptime_sec)

    gdrive_root = resolve_gdrive_root(project_name)
    gdrive_ok = bool(gdrive_root and gdrive_root.exists())

    heartbeat = {
        "project": project_name,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "keepalive_pid": os.getpid(),
        "sync_daemon_pid": sync_pid,
        "ws_keepalive_pid": ws_pid,
        "pipeline_pid": pipeline_pid,
        "pipeline_state": pipeline_state,
        "uptime_sec": uptime_sec,
        "disk_avail_gb": disk_avail_gb,
        "mem_avail_gb": mem_avail_gb,
        "gpu": gpu,
        "gpu_pulse": gpu_pulse,
        "jupyter_ping": jupyter_status,
        "jupyter_detail": jupyter_detail,
        "session_risk": session_risk,
        "pre_24h_sync": pre_24h_sync,
        "gdrive_connected": gdrive_ok,
        "gdrive_root": str(gdrive_root) if gdrive_root else None,
        "cleaned_stale_tmp": cleaned_tmp,
    }

    hb_rel = "logs/keepalive_heartbeat.json"
    atomic_write_json(local_root / hb_rel, heartbeat)

    log_path = logs_dir / "keepalive.log"
    rotate_log_if_needed(log_path)
    risk_tag = "KERNELS_0" if session_risk != "ok" else "ok"
    line = (
        f"[{heartbeat['timestamp_utc']}] pid={os.getpid()} sync_pid={sync_pid} "
        f"pipe={pipeline_state}({pipeline_pid}) gpu={gpu.get('util_pct', '?')}%/{gpu.get('mem_used_mb', '?')}MB "
        f"pulse={gpu_pulse} jupyter={jupyter_status} risk={risk_tag} pre24h={pre_24h_sync} "
        f"gdrive={gdrive_ok} disk_free={disk_avail_gb}GB ram_free={mem_avail_gb}GB\n"
    )
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()

    if sync_to_gdrive and gdrive_ok:
        sync_files_to_gdrive(
            gdrive_root,
            [
                (local_root / hb_rel, hb_rel),
                (log_path, "logs/keepalive.log"),
            ],
            do_os_sync=True,
        )

    return heartbeat


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab keepalive & watchdog daemon")
    parser.add_argument("--project", default=DEFAULT_PROJECT_NAME)
    parser.add_argument("--local-root", type=Path, default=None)
    parser.add_argument("--interval", type=int, default=45, help="Heartbeat interval in seconds")
    parser.add_argument("--no-gpu-pulse", action="store_true", help="Disable idle CUDA pulse")
    parser.add_argument("--once", action="store_true", help="Run one cycle and exit")
    parser.add_argument(
        "--print-snippets",
        action="store_true",
        help="Print Colab notebook cell & browser console keepalive snippets",
    )
    args = parser.parse_args()

    if args.print_snippets:
        print(COLAB_NOTEBOOK_CELL_SNIPPET)
        print(BROWSER_CONSOLE_JS_SNIPPET)
        return

    local_root = args.local_root or Path(f"/root/workspace/{args.project}")
    logs_dir = local_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    pid_file = logs_dir / "keepalive.pid"

    if args.once:
        hb = run_heartbeat_cycle(
            local_root=local_root,
            project_name=args.project,
            enable_gpu_pulse=not args.no_gpu_pulse,
            sync_to_gdrive=True,
        )
        print(json.dumps(hb, ensure_ascii=False, indent=2))
        return

    # Guard against duplicate keepalive daemons
    if pid_file.exists():
        try:
            old_pid = int(pid_file.read_text().strip())
            if old_pid != os.getpid():
                os.kill(old_pid, 0)
                print(f"[Keepalive] Already running (PID={old_pid}), exiting.")
                return
        except (ValueError, ProcessLookupError, PermissionError):
            pass

    pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")

    running = True

    def _handle_stop(signum, frame):  # noqa: ARG001
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    cycle = 0
    try:
        while running:
            try:
                # Sync heartbeat to GDrive on cycle 0 and every 2nd cycle (~90s)
                run_heartbeat_cycle(
                    local_root=local_root,
                    project_name=args.project,
                    enable_gpu_pulse=not args.no_gpu_pulse,
                    sync_to_gdrive=(cycle % 2 == 0),
                )
            except Exception as exc:
                err_path = logs_dir / "keepalive.log"
                with open(err_path, "a", encoding="utf-8") as f:
                    f.write(f"[WARN] cycle={cycle} error={exc}\n")
            cycle += 1
            for _ in range(max(1, args.interval)):
                if not running:
                    break
                time.sleep(1)
    finally:
        if pid_file.exists():
            try:
                if pid_file.read_text().strip() == str(os.getpid()):
                    pid_file.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    main()
