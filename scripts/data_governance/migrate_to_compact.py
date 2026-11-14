"""One-time migration script to convert existing hybrid local/GDrive caches
into Option 1 pure-local compact NVMe storage without losing already-ingested clips.

Order of operations (critical for 45 GB free disk headroom):
1. Phase 1: Unlink train lr_*.pt files/symlinks, convert local train gt_*.pt -> gt_compact/*.mp4,
   and compress local *_raft.pt -> compact_int8_v1 (frees ~150 GB locally).
2. Phase 2: Copy symlinked encoded/*.mp4 to local SSD, convert symlinked train gt_*.pt ->
   local gt_compact/*.mp4, and compress symlinked *_raft.pt -> local compact_int8_v1.
3. Phase 3: Clean orphaned caches/symlinks (preserving val lossless .pt files),
   atomically save dataset_manifest.json & streams.jsonl, verify 0 symlinks in dataset/,
   and remove GDrive dataset/full_cache/.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import threading
from pathlib import Path

import torch

from research_core.compact_storage import (
    RAFT_COMPACT_FORMAT,
    encode_gt_y_tensor_to_mp4,
    save_compact_raft,
)
from src.gdrive_sync import atomic_write_text, resolve_gdrive_root

ROOT = Path("/root/workspace/video-chaofen")
MANIFEST_PATH = ROOT / "manifests" / "dataset_manifest.json"
ENCODED_STREAMS_PATH = ROOT / "manifests" / "encoded_streams.jsonl"
STREAMS_PATH = ROOT / "manifests" / "streams.jsonl"
Y_CACHE_DIR = ROOT / "dataset" / "y_cache"
GT_COMPACT_DIR = ROOT / "dataset" / "gt_compact"
RAFT_DIR = ROOT / "dataset" / "raft_flow"
ENCODED_DIR = ROOT / "dataset" / "encoded"


def _local_free_gb() -> float:
    return shutil.disk_usage(ROOT).free / (1024**3)


def _target_exists_nonempty(p: Path) -> bool:
    try:
        return p.exists() and p.is_file() and p.stat().st_size > 1024
    except OSError:
        return False


def _convert_gt_pt_to_mp4(cid: str, pt_path: Path, mp4_path: Path, fps: float) -> str:
    if _target_exists_nonempty(mp4_path):
        if pt_path.exists() or pt_path.is_symlink():
            pt_path.unlink(missing_ok=True)
        return f"cached:{cid}"
    y_u8 = torch.load(pt_path, map_location="cpu", weights_only=True)
    encode_gt_y_tensor_to_mp4(y_u8, mp4_path, fps=fps, crf=10, keyint=8)
    if not _target_exists_nonempty(mp4_path):
        raise RuntimeError(f"Converted GT MP4 missing or empty: {mp4_path}")
    pt_path.unlink(missing_ok=True)
    return f"converted:{cid}"


def _compress_raft_file(cid: str, raft_path: Path) -> str:
    if raft_path.is_symlink():
        real_target = raft_path.resolve()
        data = torch.load(real_target, map_location="cpu", weights_only=True)
        if data.get("format") == RAFT_COMPACT_FORMAT:
            tmp_dst = raft_path.with_name(f"{raft_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
            shutil.copy2(real_target, tmp_dst)
            raft_path.unlink()
            os.replace(tmp_dst, raft_path)
            return f"copied_compact:{cid}"
        tmp_dst = raft_path.with_name(f"{raft_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        save_compact_raft(data["flow"], data["valid_mask"], tmp_dst)
        raft_path.unlink()
        os.replace(tmp_dst, raft_path)
        return f"compressed_symlink:{cid}"

    data = torch.load(raft_path, map_location="cpu", weights_only=True)
    if data.get("format") == RAFT_COMPACT_FORMAT:
        return f"already_compact:{cid}"
    save_compact_raft(data["flow"], data["valid_mask"], raft_path)
    return f"compressed_local:{cid}"


def _delink_encoded_mp4(enc_path: Path) -> bool:
    if not enc_path.is_symlink():
        return False
    real_target = enc_path.resolve()
    if not real_target.exists() or real_target.stat().st_size < 100:
        raise FileNotFoundError(f"Broken encoded symlink target: {enc_path} -> {real_target}")
    tmp_dst = enc_path.with_name(f"{enc_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        shutil.copy2(real_target, tmp_dst)
        enc_path.unlink()
        os.replace(tmp_dst, enc_path)
    except Exception:
        tmp_dst.unlink(missing_ok=True)
        raise
    return True


def main() -> None:
    print(f"[Migrate] Start (local free: {_local_free_gb():.2f} GB)", flush=True)
    GT_COMPACT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_list: list[dict] = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else []
    encoded_streams: list[dict] = (
        [json.loads(l) for l in ENCODED_STREAMS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        if ENCODED_STREAMS_PATH.exists()
        else []
    )
    ingest_streams_raw: list[dict] = (
        [json.loads(l) for l in STREAMS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        if STREAMS_PATH.exists()
        else []
    )

    # Deduplicate streams.jsonl records
    ingest_streams: list[dict] = []
    seen_keys: set[tuple] = set()
    for rec in ingest_streams_raw:
        k = (rec.get("split"), rec.get("source_content_id"), rec.get("res_label"), rec.get("codec"), rec.get("mode"), rec.get("crf"))
        if k not in seen_keys:
            seen_keys.add(k)
            ingest_streams.append(rec)

    # Group all streams by source_content_id
    streams_by_cid: dict[str, list[dict]] = {}
    for rec in encoded_streams + ingest_streams:
        streams_by_cid.setdefault(rec["source_content_id"], []).append(rec)

    # Identify val lossless files to preserve
    val_cids = {m["source_content_id"] for m in manifest_list if m.get("split") == "val"}
    preserve_y_cache_names: set[str] = set()
    for cid in val_cids:
        preserve_y_cache_names.add(f"gt_{cid}_120.pt")
        for s in streams_by_cid.get(cid, []):
            preserve_y_cache_names.add(f"lr_{Path(s['encoded_path']).stem}_120.pt")

    # Validate completeness of every clip in manifest
    valid_manifest: list[dict] = []
    dropped_cids: list[str] = []
    for m in manifest_list:
        cid = m["source_content_id"]
        split = m.get("split")
        if split in ("val", "test"):
            valid_manifest.append(m)
            continue

        cid_streams = streams_by_cid.get(cid, [])
        streams_540 = [s for s in cid_streams if s.get("res_label") == "540p"]
        gt_pt = Y_CACHE_DIR / f"gt_{cid}_120.pt"
        gt_mp4 = GT_COMPACT_DIR / f"gt_{cid}_120.mp4"
        raft_p = RAFT_DIR / f"{cid}_raft.pt"

        has_gt = _target_exists_nonempty(gt_mp4) or _target_exists_nonempty(gt_pt)
        has_raft = _target_exists_nonempty(raft_p)
        all_enc_ok = len(streams_540) >= 5 and all(_target_exists_nonempty(Path(s["encoded_path"])) for s in cid_streams)

        if has_gt and has_raft and all_enc_ok:
            valid_manifest.append(m)
        else:
            dropped_cids.append(cid)
            print(f"[Migrate-DropIncomplete] {cid} (gt={has_gt}, raft={has_raft}, enc_ok={all_enc_ok}, n_streams={len(cid_streams)})", flush=True)

    valid_cids = {m["source_content_id"] for m in valid_manifest}
    valid_train_items = [m for m in valid_manifest if m.get("split") == "train"]
    valid_ingest_streams = [s for s in ingest_streams if s["source_content_id"] in valid_cids]
    print(
        f"[Migrate] Valid clips: {len(valid_manifest)} (train={len(valid_train_items)}, val={len(val_cids)}), "
        f"dropped={len(dropped_cids)}, ingest_streams={len(valid_ingest_streams)}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # PHASE 1: Free local SSD FIRST!
    # 1) Unlink ALL train lr_*.pt (files & symlinks)
    # 2) Convert local (non-symlink) train gt_*.pt -> gt_compact/*.mp4 and unlink
    # 3) Compress local (non-symlink) *_raft.pt in place
    # -------------------------------------------------------------------------
    unlinked_lr = 0
    if Y_CACHE_DIR.exists():
        for p in Y_CACHE_DIR.iterdir():
            if p.name.startswith("lr_") and p.name not in preserve_y_cache_names:
                p.unlink(missing_ok=True)
                unlinked_lr += 1
    print(f"[Phase 1] Unlinked {unlinked_lr} train lr_*.pt files/symlinks (local free: {_local_free_gb():.2f} GB)", flush=True)

    local_gt_tasks = []
    symlink_gt_tasks = []
    for m in valid_train_items:
        cid = m["source_content_id"]
        fps = float(m.get("native_fps", 30.0))
        gt_pt = Y_CACHE_DIR / f"gt_{cid}_120.pt"
        gt_mp4 = GT_COMPACT_DIR / f"gt_{cid}_120.mp4"
        if gt_pt.is_symlink():
            symlink_gt_tasks.append((cid, gt_pt, gt_mp4, fps))
        elif gt_pt.exists():
            local_gt_tasks.append((cid, gt_pt, gt_mp4, fps))

    print(f"[Phase 1] Converting {len(local_gt_tasks)} local train gt_*.pt -> compact MP4 ...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_convert_gt_pt_to_mp4, *t) for t in local_gt_tasks]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            fut.result()
            if idx % 25 == 0 or idx == len(futs):
                print(f"[Phase 1-GT] {idx}/{len(futs)} | free={_local_free_gb():.2f} GB", flush=True)

    local_raft_tasks = []
    symlink_raft_tasks = []
    for m in valid_manifest:
        if m.get("split") == "test":
            continue
        cid = m["source_content_id"]
        rp = RAFT_DIR / f"{cid}_raft.pt"
        if rp.is_symlink():
            symlink_raft_tasks.append((cid, rp))
        elif rp.exists():
            local_raft_tasks.append((cid, rp))

    print(f"[Phase 1] Compressing {len(local_raft_tasks)} local *_raft.pt files ...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_compress_raft_file, cid, rp) for cid, rp in local_raft_tasks]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            fut.result()
            if idx % 25 == 0 or idx == len(futs):
                print(f"[Phase 1-RAFT] {idx}/{len(futs)} | free={_local_free_gb():.2f} GB", flush=True)

    print(f"[Phase 1 Done] Local free disk space: {_local_free_gb():.2f} GB", flush=True)

    # -------------------------------------------------------------------------
    # PHASE 2: Pull & convert symlinked files from GDrive full_cache onto SSD
    # -------------------------------------------------------------------------
    enc_symlinks = [Path(s["encoded_path"]) for s in valid_ingest_streams if Path(s["encoded_path"]).is_symlink()]
    print(f"[Phase 2] Delinking {len(enc_symlinks)} encoded MP4 symlinks -> local SSD ...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_delink_encoded_mp4, p) for p in enc_symlinks]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            fut.result()
            if idx % 200 == 0 or idx == len(futs):
                print(f"[Phase 2-Enc] {idx}/{len(futs)} | free={_local_free_gb():.2f} GB", flush=True)

    print(f"[Phase 2] Converting {len(symlink_gt_tasks)} symlinked train gt_*.pt -> local compact MP4 ...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_convert_gt_pt_to_mp4, *t) for t in symlink_gt_tasks]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            fut.result()
            if idx % 25 == 0 or idx == len(futs):
                print(f"[Phase 2-GT] {idx}/{len(futs)} | free={_local_free_gb():.2f} GB", flush=True)

    print(f"[Phase 2] Compressing {len(symlink_raft_tasks)} symlinked *_raft.pt -> local compact_int8_v1 ...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_compress_raft_file, cid, rp) for cid, rp in symlink_raft_tasks]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            fut.result()
            if idx % 25 == 0 or idx == len(futs):
                print(f"[Phase 2-RAFT] {idx}/{len(futs)} | free={_local_free_gb():.2f} GB", flush=True)

    # -------------------------------------------------------------------------
    # PHASE 3: Clean orphans, save manifests atomically, purge GDrive full_cache
    # -------------------------------------------------------------------------
    removed_orphans = 0
    if Y_CACHE_DIR.exists():
        for p in Y_CACHE_DIR.iterdir():
            if p.name not in preserve_y_cache_names:
                p.unlink(missing_ok=True)
                removed_orphans += 1
    if RAFT_DIR.exists():
        valid_raft_names = {f"{cid}_raft.pt" for cid in valid_cids}
        for p in RAFT_DIR.iterdir():
            if p.name not in valid_raft_names:
                p.unlink(missing_ok=True)
                removed_orphans += 1
    if ENCODED_DIR.exists():
        valid_enc_paths = {Path(s["encoded_path"]) for s in (encoded_streams + valid_ingest_streams)}
        for p in list(ENCODED_DIR.rglob("*")):
            if (p.is_file() or p.is_symlink()) and p not in valid_enc_paths:
                p.unlink(missing_ok=True)
                removed_orphans += 1
    if GT_COMPACT_DIR.exists():
        valid_gt_names = {f"gt_{m['source_content_id']}_120.mp4" for m in valid_train_items}
        for p in GT_COMPACT_DIR.iterdir():
            if p.name not in valid_gt_names:
                p.unlink(missing_ok=True)
                removed_orphans += 1

    atomic_write_text(MANIFEST_PATH, json.dumps(valid_manifest, indent=2, ensure_ascii=False) + "\n")
    streams_body = "\n".join(json.dumps(s, ensure_ascii=False) for s in valid_ingest_streams)
    if streams_body:
        streams_body += "\n"
    atomic_write_text(STREAMS_PATH, streams_body)

    # Verify zero symlinks under dataset/
    symlinks_left = [p for p in (ROOT / "dataset").rglob("*") if p.is_symlink()]
    if symlinks_left:
        raise RuntimeError(f"Unexpected symlinks still exist in dataset/: {symlinks_left[:10]}")

    gd_root = resolve_gdrive_root("video-chaofen")
    if gd_root is not None:
        gd_full_cache = gd_root / "dataset" / "full_cache"
        if gd_full_cache.exists():
            print(f"[Phase 3] Removing GDrive full_cache: {gd_full_cache} ...", flush=True)
            shutil.rmtree(gd_full_cache, ignore_errors=True)

    print(
        f"[Migrate-DONE] preserved_clips={len(valid_manifest)}, removed_orphans={removed_orphans}, "
        f"symlinks_left=0, local_free={_local_free_gb():.2f} GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
