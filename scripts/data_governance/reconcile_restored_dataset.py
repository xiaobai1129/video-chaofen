"""Reconcile manifests and local dataset files after cross-instance restore.

Ensures every entry in manifests/dataset_manifest.json and manifests/streams.jsonl
has intact local files (gt_compact/y_cache, raft_flow, encoded MP4s) so that:
- Incomplete tail clips interrupted during pre-shutdown ingestion are cleanly pruned
- ingest_full_lake.py will seamlessly re-ingest any pruned tail clips
- CodecSRClipDataset starts with skipped_missing=0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path("/root/workspace/video-chaofen")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gdrive_sync import atomic_write_text


def _file_ok(p: Path, min_bytes: int = 1024) -> bool:
    try:
        return p.exists() and p.is_file() and p.stat().st_size > min_bytes
    except OSError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconcile restored dataset files against manifests")
    parser.add_argument("--local-root", type=Path, default=ROOT)
    parser.add_argument("--dry-run", action="store_true", help="Inspect and report without modifying files")
    args = parser.parse_args()

    local_root = args.local_root.resolve()
    manifest_path = local_root / "manifests" / "dataset_manifest.json"
    encoded_streams_path = local_root / "manifests" / "encoded_streams.jsonl"
    streams_path = local_root / "manifests" / "streams.jsonl"

    if not manifest_path.exists():
        print(f"[Reconcile] No dataset_manifest.json found at {manifest_path}; skipping.", flush=True)
        return

    manifest_list: list[dict] = json.loads(manifest_path.read_text(encoding="utf-8"))
    encoded_streams: list[dict] = (
        [json.loads(l) for l in encoded_streams_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if encoded_streams_path.exists()
        else []
    )
    ingest_raw: list[dict] = (
        [json.loads(l) for l in streams_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if streams_path.exists()
        else []
    )

    ingest_streams: list[dict] = []
    seen_keys: set[tuple] = set()
    for rec in ingest_raw:
        k = (rec.get("split"), rec.get("source_content_id"), rec.get("res_label"), rec.get("codec"), rec.get("mode"), rec.get("crf"))
        if k not in seen_keys:
            seen_keys.add(k)
            ingest_streams.append(rec)

    streams_by_cid: dict[str, list[dict]] = {}
    for rec in encoded_streams + ingest_streams:
        streams_by_cid.setdefault(rec["source_content_id"], []).append(rec)

    valid_manifest: list[dict] = []
    pruned_cids: list[str] = []

    for m in manifest_list:
        cid = m["source_content_id"]
        split = m.get("split")

        gt_pt = local_root / "dataset" / "y_cache" / f"gt_{cid}_120.pt"
        gt_mp4 = local_root / "dataset" / "gt_compact" / f"gt_{cid}_120.mp4"
        raft_p = local_root / "dataset" / "raft_flow" / f"{cid}_raft.pt"

        if split == "val":
            ok = (_file_ok(gt_pt) or _file_ok(gt_mp4)) and _file_ok(raft_p)
            if ok:
                valid_manifest.append(m)
            else:
                pruned_cids.append(cid)
            continue

        if split == "test" and cid.startswith("xiph_"):
            valid_manifest.append(m)
            continue

        cid_streams = streams_by_cid.get(cid, [])
        streams_540 = [s for s in cid_streams if s.get("res_label") == "540p"]
        has_gt = _file_ok(gt_mp4) or _file_ok(gt_pt)
        has_raft = _file_ok(raft_p)
        all_enc_ok = len(streams_540) >= 5 and all(_file_ok(Path(s["encoded_path"])) for s in cid_streams)
        if has_gt and has_raft and all_enc_ok:
            valid_manifest.append(m)
        else:
            pruned_cids.append(cid)

    valid_cids = {m["source_content_id"] for m in valid_manifest}
    valid_ingest_streams = [s for s in ingest_streams if s["source_content_id"] in valid_cids]

    print(
        f"[Reconcile] total_manifest={len(manifest_list)}, valid_clips={len(valid_manifest)}, "
        f"pruned_cids={len(pruned_cids)}, valid_ingest_streams={len(valid_ingest_streams)}",
        flush=True,
    )
    if pruned_cids:
        print(f"[Reconcile] Incomplete clips: {pruned_cids[:20]}", flush=True)

    if args.dry_run:
        return

    if pruned_cids or len(valid_ingest_streams) != len(ingest_raw):
        pruned_set = set(pruned_cids)
        for cid in pruned_cids:
            (local_root / "dataset" / "gt_compact" / f"gt_{cid}_120.mp4").unlink(missing_ok=True)
            (local_root / "dataset" / "y_cache" / f"gt_{cid}_120.pt").unlink(missing_ok=True)
            (local_root / "dataset" / "raft_flow" / f"{cid}_raft.pt").unlink(missing_ok=True)
            for s in streams_by_cid.get(cid, []):
                if s.get("source_content_id") in pruned_set:
                    enc_p = Path(s["encoded_path"])
                    if enc_p.exists() or enc_p.is_symlink():
                        enc_p.unlink(missing_ok=True)

        atomic_write_text(manifest_path, json.dumps(valid_manifest, indent=2, ensure_ascii=False) + "\n")
        body = "\n".join(json.dumps(s, ensure_ascii=False) for s in valid_ingest_streams)
        if body:
            body += "\n"
        atomic_write_text(streams_path, body)
        print(f"[Reconcile-DONE] Rewrote manifests atomically (pruned={len(pruned_cids)})", flush=True)


if __name__ == "__main__":
    main()
