"""Continuous background daemon that packs local compact dataset clips into
atomic 25-clip tar shards on Google Drive without touching DriveFS until ready,
while never blocking local NVMe ingestion or training.

Shards are stored under:
  <gdrive_root>/dataset/compact_shards/
    - val_y_cache.tar
    - shard_0000.tar, shard_0001.tar, ...
    - shard_index.json
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/root/workspace/video-chaofen")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gdrive_sync import atomic_copy, atomic_write_json, resolve_gdrive_root


DEFAULT_PROJECT_NAME = "video-chaofen"


def _local_free_gb(local_root: Path) -> float:
    return shutil.disk_usage(local_root).free / (1024**3)


def _is_valid_local_file(p: Path, min_bytes: int = 1024) -> bool:
    try:
        return p.exists() and not p.is_symlink() and p.is_file() and p.stat().st_size > min_bytes
    except OSError:
        return False


def _is_ingest_running() -> bool:
    res = subprocess.run(["pgrep", "-f", "ingest_full_lake.py"], capture_output=True, text=True)
    return res.returncode == 0 and bool(res.stdout.strip())


def _pid_is_this_daemon(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    cmdline_path = Path(f"/proc/{pid}/cmdline")
    try:
        cmdline = cmdline_path.read_bytes().decode("utf-8", errors="ignore")
        return "compact_shard_sync_daemon.py" in cmdline
    except OSError:
        return False


def _log(log_path: Path, msg: str, echo: bool = False) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = f"[{ts}] {msg}"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists() and log_path.stat().st_size > 5 * 1024 * 1024:
        try:
            os.replace(log_path, log_path.with_suffix(".log.1"))
        except OSError:
            pass
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
    if echo:
        print(line, flush=True)


def _sync_root_scripts_if_changed(local_root: Path, gdrive_root: Path) -> None:
    for name in ("colab_sync.sh", "resume_on_new_instance.sh", "README.md"):
        src = local_root / name
        if not src.exists() or not src.is_file():
            continue
        dst = gdrive_root / name
        try:
            if dst.exists():
                s_st = src.stat()
                d_st = dst.stat()
                if s_st.st_size == d_st.st_size and s_st.st_mtime <= d_st.st_mtime + 1.0:
                    continue
            atomic_copy(src, dst)
        except OSError:
            pass


def _load_shard_state(gdrive_index: Path, local_index: Path) -> dict[str, Any]:
    for p in (gdrive_index, local_index):
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data.setdefault("val_y_cache_synced", False)
                    data.setdefault("next_shard_id", 0)
                    data.setdefault("synced_cids", [])
                    data.setdefault("shards", [])
                    return data
            except Exception:
                pass
    return {
        "val_y_cache_synced": False,
        "next_shard_id": 0,
        "synced_cids": [],
        "shards": [],
    }


def _save_shard_state(state: dict[str, Any], gdrive_index: Path, local_index: Path) -> None:
    atomic_write_json(local_index, state)
    atomic_write_json(gdrive_index, state)


def _pack_and_upload_tar(local_root: Path, rel_paths: list[str], dst_tar: Path) -> int:
    pid = os.getpid()
    tmp_tar = Path(f"/tmp/shard_stage_{pid}.tar")
    list_file = Path(f"/tmp/shard_stage_{pid}.files")
    dst_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp_gdrive_tar = dst_tar.with_name(f"{dst_tar.name}.tmp.{pid}")
    try:
        list_file.write_text("\n".join(rel_paths) + "\n", encoding="utf-8")
        subprocess.run(
            ["tar", "-cf", str(tmp_tar), "-C", str(local_root), "--files-from", str(list_file)],
            check=True,
        )
        shutil.copy2(tmp_tar, tmp_gdrive_tar)
        try:
            with open(tmp_gdrive_tar, "rb") as f:
                os.fsync(f.fileno())
        except OSError:
            pass
        os.replace(tmp_gdrive_tar, dst_tar)
        os.sync()
        return int(dst_tar.stat().st_size)
    except Exception:
        tmp_gdrive_tar.unlink(missing_ok=True)
        raise
    finally:
        tmp_tar.unlink(missing_ok=True)
        list_file.unlink(missing_ok=True)


def _group_streams_by_cid(local_root: Path) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    seen_keys: set[tuple] = set()
    for rel in ("manifests/encoded_streams.jsonl", "manifests/streams.jsonl"):
        p = local_root / rel
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (
                rec.get("split"),
                rec.get("source_content_id"),
                rec.get("res_label"),
                rec.get("codec"),
                rec.get("mode"),
                rec.get("crf"),
            )
            if key in seen_keys:
                continue
            seen_keys.add(key)
            cid = rec.get("source_content_id")
            if cid:
                grouped.setdefault(cid, []).append(rec)
    return grouped


def _collect_ready_clips(local_root: Path, synced_cids_set: set[str]) -> list[tuple[str, list[str]]]:
    manifest_path = local_root / "manifests" / "dataset_manifest.json"
    if not manifest_path.exists():
        return []
    try:
        manifest_list = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return []

    streams_by_cid = _group_streams_by_cid(local_root)
    ready: list[tuple[str, list[str]]] = []

    for m in manifest_list:
        cid = m.get("source_content_id")
        if not cid or cid in synced_cids_set:
            continue
        split = m.get("split")

        raft_p = local_root / "dataset" / "raft_flow" / f"{cid}_raft.pt"
        if split == "val":
            if _is_valid_local_file(raft_p):
                ready.append((cid, [f"dataset/raft_flow/{cid}_raft.pt"]))
            continue

        gt_mp4 = local_root / "dataset" / "gt_compact" / f"gt_{cid}_120.mp4"
        if split == "test" and not gt_mp4.exists():
            # Initial Xiph test clips have raw Y4Ms stored under GDrive raw_y4m/
            continue

        if not (_is_valid_local_file(gt_mp4) and _is_valid_local_file(raft_p)):
            continue

        cid_streams = streams_by_cid.get(cid, [])
        streams_540 = [s for s in cid_streams if s.get("res_label") == "540p"]
        if len(streams_540) < 5:
            continue

        enc_rels: list[str] = []
        all_ok = True
        for s in cid_streams:
            enc_p = Path(s["encoded_path"])
            if not _is_valid_local_file(enc_p):
                all_ok = False
                break
            try:
                rel_p = str(enc_p.relative_to(local_root))
            except ValueError:
                all_ok = False
                break
            enc_rels.append(rel_p)

        if not all_ok:
            continue

        rel_files = list(dict.fromkeys([
            f"dataset/gt_compact/gt_{cid}_120.mp4",
            f"dataset/raft_flow/{cid}_raft.pt",
            *enc_rels,
        ]))
        ready.append((cid, rel_files))

    return ready


def run_cycle(
    local_root: Path,
    gdrive_root: Path,
    batch_size: int,
    min_local_free_gb: float,
    flush_remainder: bool,
    last_shard_time: float,
    log_path: Path,
    echo: bool,
) -> float:
    _sync_root_scripts_if_changed(local_root, gdrive_root)

    shards_dir = gdrive_root / "dataset" / "compact_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    gdrive_index = shards_dir / "shard_index.json"
    local_index = local_root / "dataset" / ".compact_shard_index.json"

    state = _load_shard_state(gdrive_index, local_index)
    synced_cids_set = set(state.get("synced_cids", []))

    free_gb = _local_free_gb(local_root)
    if free_gb < min_local_free_gb:
        _log(log_path, f"[ShardSync-Wait] local free {free_gb:.1f} GB < {min_local_free_gb:.1f} GB; deferring cycle.", echo=echo)
        return last_shard_time

    # 1. Base val cache tar
    val_tar = shards_dir / "val_y_cache.tar"
    if (not state.get("val_y_cache_synced")) or (not val_tar.exists()) or (val_tar.stat().st_size < 1_000_000):
        val_rels: list[str] = []
        for sub in ("dataset/y_cache", "dataset/encoded/val"):
            base = local_root / sub
            if not base.exists():
                continue
            for p in sorted(base.rglob("*")):
                if p.is_file() and not p.is_symlink() and ".tmp" not in p.name:
                    val_rels.append(str(p.relative_to(local_root)))
        if val_rels:
            size_b = _pack_and_upload_tar(local_root, val_rels, val_tar)
            state["val_y_cache_synced"] = True
            _save_shard_state(state, gdrive_index, local_index)
            _log(log_path, f"[ShardSync] Uploaded val_y_cache.tar ({len(val_rels)} files, {size_b / (1024**2):.1f} MB)", echo=echo)

    # 2. Incremental clip shards
    ready = _collect_ready_clips(local_root, synced_cids_set)
    idx = 0
    while len(ready) - idx >= batch_size:
        free_gb = _local_free_gb(local_root)
        if free_gb < min_local_free_gb:
            _log(log_path, f"[ShardSync-Pause] local free {free_gb:.1f} GB < {min_local_free_gb:.1f} GB after batch.", echo=echo)
            return last_shard_time

        chunk = ready[idx : idx + batch_size]
        idx += batch_size
        shard_id = int(state["next_shard_id"])
        shard_name = f"shard_{shard_id:04d}.tar"
        shard_tar = shards_dir / shard_name
        rel_files = [rp for _, files in chunk for rp in files]
        cids_in_chunk = [cid for cid, _ in chunk]

        size_b = _pack_and_upload_tar(local_root, rel_files, shard_tar)
        synced_cids_set.update(cids_in_chunk)
        state["synced_cids"].extend(cids_in_chunk)
        state["next_shard_id"] = shard_id + 1
        state["shards"].append({
            "shard": shard_name,
            "num_clips": len(cids_in_chunk),
            "size_bytes": size_b,
            "cids": cids_in_chunk,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        _save_shard_state(state, gdrive_index, local_index)
        last_shard_time = time.time()
        _log(
            log_path,
            f"[ShardSync] Uploaded {shard_name} ({len(cids_in_chunk)} clips, {len(rel_files)} files, "
            f"{size_b / (1024**2):.1f} MB) | total_synced={len(synced_cids_set)} | free={_local_free_gb(local_root):.1f} GB",
            echo=echo,
        )

    rem = ready[idx:]
    if rem:
        should_flush_rem = (
            flush_remainder
            or (not _is_ingest_running())
            or (time.time() - last_shard_time >= 300.0)
        )
        if should_flush_rem and _local_free_gb(local_root) >= min_local_free_gb:
            shard_id = int(state["next_shard_id"])
            shard_name = f"shard_{shard_id:04d}.tar"
            shard_tar = shards_dir / shard_name
            rel_files = [rp for _, files in rem for rp in files]
            cids_in_chunk = [cid for cid, _ in rem]

            size_b = _pack_and_upload_tar(local_root, rel_files, shard_tar)
            synced_cids_set.update(cids_in_chunk)
            state["synced_cids"].extend(cids_in_chunk)
            state["next_shard_id"] = shard_id + 1
            state["shards"].append({
                "shard": shard_name,
                "num_clips": len(cids_in_chunk),
                "size_bytes": size_b,
                "cids": cids_in_chunk,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            })
            _save_shard_state(state, gdrive_index, local_index)
            last_shard_time = time.time()
            _log(
                log_path,
                f"[ShardSync-Flush] Uploaded {shard_name} ({len(cids_in_chunk)} clips, {len(rel_files)} files, "
                f"{size_b / (1024**2):.1f} MB) | total_synced={len(synced_cids_set)}",
                echo=echo,
            )

    # 3. Clean obsolete pre-migration archives once val + first shard exist on GDrive
    shard0 = shards_dir / "shard_0000.tar"
    if (
        val_tar.exists() and val_tar.stat().st_size > 1_000_000
        and shard0.exists() and shard0.stat().st_size > 1_000_000
    ):
        for old_name in ("encoded.tar.gz", "raft_flow.tar.gz"):
            old_p = gdrive_root / "dataset" / old_name
            if old_p.exists():
                try:
                    old_p.unlink(missing_ok=True)
                    _log(log_path, f"[ShardSync-GC] Removed obsolete archive {old_p.name}", echo=echo)
                except OSError:
                    pass

    return last_shard_time


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuous compact dataset shard sync daemon")
    parser.add_argument("--local-root", type=Path, default=ROOT)
    parser.add_argument("--interval", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--min-local-free-gb", type=float, default=35.0)
    parser.add_argument("--once", action="store_true", help="Run a single sync cycle and exit")
    parser.add_argument("--flush", action="store_true", help="Run a single cycle flushing all ready clips and exit")
    args = parser.parse_args()

    local_root = args.local_root.resolve()
    logs_dir = local_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "compact_shard_sync.log"
    pid_file = logs_dir / "compact_shard_sync.pid"
    lock_file = logs_dir / "compact_shard_sync.lock"

    is_oneshot = args.once or args.flush
    if not is_oneshot and pid_file.exists():
        try:
            old_pid = int(pid_file.read_text(encoding="utf-8").strip())
            if old_pid != os.getpid() and _pid_is_this_daemon(old_pid):
                print(f"[ShardSync] Already running (PID={old_pid}), exiting.", flush=True)
                return
        except (ValueError, OSError):
            pass

    if not is_oneshot:
        pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")

    stop_requested = False

    def _handle_sig(signum: int, frame: Any) -> None:
        nonlocal stop_requested
        del signum, frame
        stop_requested = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    last_shard_time = time.time()
    try:
        while not stop_requested:
            gdrive_root = resolve_gdrive_root(DEFAULT_PROJECT_NAME)
            if gdrive_root is None or not gdrive_root.exists():
                _log(log_path, "[ShardSync-WARN] Google Drive not mounted; waiting...", echo=is_oneshot)
                if is_oneshot:
                    break
                time.sleep(args.interval)
                continue

            with open(lock_file, "w", encoding="utf-8") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    last_shard_time = run_cycle(
                        local_root=local_root,
                        gdrive_root=gdrive_root,
                        batch_size=args.batch_size,
                        min_local_free_gb=args.min_local_free_gb,
                        flush_remainder=args.flush,
                        last_shard_time=last_shard_time,
                        log_path=log_path,
                        echo=is_oneshot,
                    )
                except Exception as exc:
                    _log(log_path, f"[ShardSync-WARN] Cycle error: {exc}", echo=is_oneshot)
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

            if is_oneshot:
                break
            time.sleep(args.interval)
    finally:
        if not is_oneshot:
            try:
                if pid_file.exists() and pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
                    pid_file.unlink(missing_ok=True)
            except OSError:
                pass


if __name__ == "__main__":
    main()
