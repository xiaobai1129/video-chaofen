"""Google Drive atomic synchronization utilities for Colab long-running tasks.

Implements Layer 1 persistence from agent-colab.md:
- Resolve Google Drive mount path (/content/gdrive/MyDrive or /content/drive/MyDrive).
- Atomic file copy via temporary file + os.replace() + os.sync() to prevent partial/corrupt files on disconnect.
- Epoch-level sync helper for checkpoints, CSV metrics, logs, and evaluation outputs.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Iterable


DEFAULT_PROJECT_NAME = os.environ.get("GDRIVE_PROJECT_NAME", "video-chaofen-2")
DEFAULT_LOCAL_ROOT = Path("/root/workspace/video-chaofen")


def resolve_gdrive_base() -> Path | None:
    """Locate the mounted Google Drive MyDrive root and ensure /content/gdrive/MyDrive compatibility."""
    gdrive_my = Path("/content/gdrive/MyDrive")
    drive_my = Path("/content/drive/MyDrive")

    if gdrive_my.exists() and gdrive_my.is_dir():
        return gdrive_my

    if drive_my.exists() and drive_my.is_dir():
        try:
            gdrive_my.parent.mkdir(parents=True, exist_ok=True)
            if not gdrive_my.exists():
                gdrive_my.symlink_to(drive_my)
            return gdrive_my
        except OSError:
            return drive_my

    return None


def resolve_gdrive_root(project_name: str = DEFAULT_PROJECT_NAME) -> Path | None:
    """Resolve the project's Google Drive directory (/content/gdrive/MyDrive/colab/<project_name>)."""
    base = resolve_gdrive_base()
    if base is None:
        return None
    return base / "colab" / project_name


def atomic_copy(src: Path, dst: Path, fsync_file: bool = False) -> bool:
    """Copy src to dst atomically using a temporary file and os.replace().

    Returns True if copied, False if src does not exist.
    """
    src = Path(src)
    dst = Path(dst)
    if not src.exists() or not src.is_file():
        return False

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    try:
        shutil.copy2(src, tmp_dst)
        if fsync_file:
            with open(tmp_dst, "rb") as f:
                os.fsync(f.fileno())
        os.replace(tmp_dst, dst)
        return True
    except Exception:
        if tmp_dst.exists():
            try:
                tmp_dst.unlink()
            except OSError:
                pass
        raise


def atomic_write_text(dst: Path, content: str, encoding: str = "utf-8") -> None:
    """Atomically write text content to dst using .tmp + fsync + os.replace()."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_dst, "w", encoding=encoding) as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_dst, dst)
    except Exception:
        if tmp_dst.exists():
            try:
                tmp_dst.unlink()
            except OSError:
                pass
        raise


def atomic_write_json(dst: Path, payload: dict, indent: int = 2) -> None:
    """Atomically write a JSON payload to dst."""
    atomic_write_text(dst, json.dumps(payload, ensure_ascii=False, indent=indent) + "\n")


def atomic_torch_save(payload: Any, dst: Path) -> None:
    """Atomically save a PyTorch checkpoint locally via .tmp.<pid> + os.replace()."""
    import torch

    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    try:
        torch.save(payload, tmp_dst)
        os.replace(tmp_dst, dst)
    except Exception:
        if tmp_dst.exists():
            try:
                tmp_dst.unlink()
            except OSError:
                pass
        raise


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, and PyTorch CPU/CUDA RNG states for exact resume."""
    import numpy as np
    import torch

    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    """Restore Python, NumPy, and PyTorch CPU/CUDA RNG states if present."""
    if not state:
        return
    import numpy as np
    import torch

    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].cpu().to(torch.uint8))
    if "torch_cuda" in state and torch.cuda.is_available():
        try:
            cuda_states = [s.cpu().to(torch.uint8) for s in state["torch_cuda"]]
            torch.cuda.set_rng_state_all(cuda_states)
        except Exception:
            pass


def sync_files_to_gdrive(
    gdrive_root: Path | None,
    files_to_sync: Iterable[tuple[Path, str]],
    do_os_sync: bool = True,
) -> list[str]:
    """Atomically sync a list of (src_path, relative_dst_path) pairs to Google Drive."""
    if gdrive_root is None or not gdrive_root.exists():
        return []

    synced: list[str] = []
    for src_path, rel_dst in files_to_sync:
        src = Path(src_path)
        if atomic_copy(src, gdrive_root / rel_dst):
            synced.append(rel_dst)

    if synced and do_os_sync:
        os.sync()
    return synced


def sync_epoch_to_gdrive(
    local_root: Path = DEFAULT_LOCAL_ROOT,
    gdrive_root: Path | None = None,
    extra_rel_paths: Iterable[str] = (),
) -> list[str]:
    """Convenience helper to call at the end of every training epoch.

    Syncs standard checkpoints, logs, and any extra relative paths atomically, then calls os.sync().
    """
    if gdrive_root is None:
        gdrive_root = resolve_gdrive_root(DEFAULT_PROJECT_NAME)
    if gdrive_root is None:
        return []
    gdrive_root.mkdir(parents=True, exist_ok=True)

    candidate_rels = [
        "checkpoints/latest.pt",
        "checkpoints/best.pt",
        "logs/training_metrics.csv",
        "logs/run.log",
        "outputs/metrics.json",
        "outputs/report.md",
        *extra_rel_paths,
    ]
    pairs = [(local_root / rel, rel) for rel in candidate_rels]
    return sync_files_to_gdrive(gdrive_root, pairs, do_os_sync=True)


def run_self_test(local_root: Path = DEFAULT_LOCAL_ROOT) -> None:
    """Verify atomic write + atomic copy + os.sync() end-to-end against Google Drive."""
    gdrive_root = resolve_gdrive_root(DEFAULT_PROJECT_NAME)
    if gdrive_root is None or not gdrive_root.exists():
        raise RuntimeError("Google Drive root not mounted or unreachable.")

    probe_rel = "logs/_sync_selftest.json"
    local_probe = local_root / probe_rel
    gdrive_probe = gdrive_root / probe_rel
    payload = {
        "test": "atomic_sync_selftest",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pid": os.getpid(),
    }

    atomic_write_json(local_probe, payload)
    synced = sync_files_to_gdrive(gdrive_root, [(local_probe, probe_rel)], do_os_sync=True)
    if probe_rel not in synced or not gdrive_probe.exists():
        raise RuntimeError(f"Failed to sync {probe_rel} to {gdrive_probe}")

    loaded = json.loads(gdrive_probe.read_text(encoding="utf-8"))
    if loaded != payload:
        raise RuntimeError(f"Checksum/content mismatch after GDrive sync: {loaded} != {payload}")

    # Clean up temporary self-test probes both locally and on GDrive
    local_probe.unlink(missing_ok=True)
    gdrive_probe.unlink(missing_ok=True)
    os.sync()
    print(f"[OK] GDrive atomic sync self-test passed: {local_root} <-> {gdrive_root}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Google Drive atomic sync utility")
    parser.add_argument("--project", default=DEFAULT_PROJECT_NAME)
    parser.add_argument("--local-root", type=Path, default=None)
    parser.add_argument("--test", action="store_true", help="Run atomic sync self-test")
    args = parser.parse_args()

    local_root = args.local_root or Path(f"/root/workspace/{args.project}")
    if args.test:
        run_self_test(local_root)
    else:
        synced = sync_epoch_to_gdrive(local_root=local_root)
        print(f"Synced {len(synced)} files: {synced}")


if __name__ == "__main__":
    main()
