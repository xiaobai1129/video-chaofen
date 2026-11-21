"""Build V3.5 Anchor Endpoint Streams (CRF 18 at 540p/720p/1080p & CRF 42 at 1080p, Idea #368.1).

Strictly defaults to `--split val` and refuses `split == "test"` unless `--allow-blind-test`
is explicitly passed (matching the frozen-test academic integrity rule).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path("/root/workspace/video-chaofen")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data_governance.encode_multimode import encode_single_job
from src.gdrive_sync import resolve_gdrive_root

_GDRIVE_ROOT = resolve_gdrive_root()
GDRIVE_RAW_Y4M = (
    (_GDRIVE_ROOT / "dataset" / "raw_y4m")
    if _GDRIVE_ROOT is not None
    else Path("/content/drive/MyDrive/colab/video-chaofen/dataset/raw_y4m")
)

ANCHOR_SPECS: list[tuple[int, tuple[str, ...], tuple[str, ...]]] = [
    (18, ("540p", "720p", "1080p"), ("vod", "live")),
    (42, ("1080p",), ("vod",)),
]


def _resolve_src_y4m(file_path_str: str) -> Path | None:
    p = Path(file_path_str)
    if p.is_file():
        return p
    gd = GDRIVE_RAW_Y4M / p.name
    if gd.is_file():
        return gd
    return None


def _write_meta_atomic(meta_path: Path, payload: dict[str, Any]) -> None:
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = meta_path.with_name(f"{meta_path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, meta_path)


def build_anchors(
    split: str = "val",
    workers: int = 12,
    allow_blind_test: bool = False,
) -> dict[str, Any]:
    if split == "test" and not allow_blind_test:
        raise RuntimeError("Refusing to encode split='test' without explicit --allow-blind-test!")

    manifest = json.loads((ROOT / "manifests" / "dataset_manifest.json").read_text(encoding="utf-8"))
    items = [m for m in manifest if m.get("split") == split]
    if not items:
        raise RuntimeError(f"No manifest entries found for split={split}")

    jobs: list[dict[str, Any]] = []
    skipped_ready = 0
    skipped_missing_src: list[str] = []
    for item in items:
        cid = str(item["source_content_id"])
        src_p = _resolve_src_y4m(str(item["file_path"]))
        if src_p is None:
            if split == "val":
                raise FileNotFoundError(f"Val raw video missing locally and on GDrive: {item['file_path']}")
            skipped_missing_src.append(cid)
            print(f"[AnchorBuild][WARN] Skipping {cid}: raw source not found ({item['file_path']})", flush=True)
            continue
        for crf, res_list, modes in ANCHOR_SPECS:
            for res_label in res_list:
                for codec in ("libx264", "libx265"):
                    for mode in modes:
                        out_p = ROOT / "dataset" / "encoded" / split / cid / f"{cid}_{res_label}_{codec}_{mode}_crf{crf}.mp4"
                        meta_p = out_p.with_name(out_p.name + ".meta.json")
                        if out_p.is_file() and out_p.stat().st_size > 0 and meta_p.is_file():
                            skipped_ready += 1
                            continue
                        jobs.append({
                            "source_content_id": cid,
                            "split": split,
                            "is_screen_content": bool(item.get("is_screen_content", False)),
                            "src_path": str(src_p),
                            "src_w": int(item["width"]),
                            "src_h": int(item["height"]),
                            "native_fps": float(item["native_fps"]),
                            "src_frames": int(item["frame_count"]),
                            "out_path": str(out_p),
                            "res_label": res_label,
                            "codec": codec,
                            "mode": mode,
                            "crf": int(crf),
                        })

    print(
        f"[AnchorBuild] split={split}: total_missing_or_unmeta={len(jobs)}, already_ready={skipped_ready} (workers={workers})",
        flush=True,
    )

    def _run_one(job: dict[str, Any]) -> dict[str, Any]:
        rec = encode_single_job(job)
        out_p = Path(job["out_path"])
        meta_p = out_p.with_name(out_p.name + ".meta.json")
        _write_meta_atomic(meta_p, rec)
        return rec

    done_recs: list[dict[str, Any]] = []
    if jobs:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(_run_one, j) for j in jobs]
            for idx, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                done_recs.append(rec)
                if idx % 10 == 0 or idx == len(jobs):
                    print(
                        f"[AnchorBuild] {idx}/{len(jobs)} ({rec['source_content_id']} {rec['res_label']} "
                        f"{rec['codec']} {rec['mode']} crf={rec['crf']} -> {rec['es_bitrate_kbps']} kbps, qp={rec['segment_qp_mean']})",
                        flush=True,
                    )

    summary = {
        "split": split,
        "already_ready": skipped_ready,
        "encoded_or_indexed": len(done_recs),
        "total_anchors": skipped_ready + len(done_recs),
    }
    print(f"[AnchorBuild] Done: {json.dumps(summary)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build V3.5 CRF18 / 1080p CRF42 Anchor Streams (Idea #368.1)")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--allow-blind-test", action="store_true")
    args = parser.parse_args()
    build_anchors(split=args.split, workers=args.workers, allow_blind_test=args.allow_blind_test)


if __name__ == "__main__":
    main()
