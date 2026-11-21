"""Build full multi-CRF VOD BD-rate evaluation grid for the 6 UVG test sequences.

Streams only the first 120 frames from each UVG .7z archive on Google Drive,
encodes 540p/720p (CRF 18,22,26,30,34,38) and 1080p (CRF 18,22,26,30,34,38,42)
for both libx264 & libx265 VOD using the exact encode_single_job() protocol,
writes manifests/uvg_test_bdrate_streams.jsonl, and cleans up temporary YUV/Y4M files.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path("/root/workspace/video-chaofen")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data_governance.encode_multimode import encode_single_job
from src.gdrive_sync import resolve_gdrive_root


UVG_CLIPS = [
    ("uvg_beauty", "Beauty_1920x1080_120fps_420_8bit_YUV_RAW.7z"),
    ("uvg_bosphorus", "Bosphorus_1920x1080_120fps_420_8bit_YUV_RAW.7z"),
    ("uvg_honeybee", "HoneyBee_1920x1080_120fps_420_8bit_YUV_RAW.7z"),
    ("uvg_jockey", "Jockey_1920x1080_120fps_420_8bit_YUV_RAW.7z"),
    ("uvg_shakendry", "ShakeNDry_1920x1080_120fps_420_8bit_YUV_RAW.7z"),
    ("uvg_yachtride", "YachtRide_1920x1080_120fps_420_8bit_YUV_RAW.7z"),
]

CRF_GRID: dict[str, tuple[int, ...]] = {
    "540p": (18, 22, 26, 30, 34, 38),
    "720p": (18, 22, 26, 30, 34, 38),
    "1080p": (18, 22, 26, 30, 34, 38, 42),
}


def extract_uvg_120f_y4m(archive_path: Path, out_y4m: Path, max_frames: int = 120) -> Path:
    """Stream first max_frames raw 1080p yuv420p frames from .7z directly into a .y4m file."""
    out_y4m.parent.mkdir(parents=True, exist_ok=True)
    tmp_yuv = out_y4m.with_suffix(".yuv.tmp")
    max_bytes = 1920 * 1080 * 3 // 2 * max_frames

    proc = subprocess.Popen(
        ["7z", "e", "-so", str(archive_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdout is not None
    written = 0
    try:
        with open(tmp_yuv, "wb") as dst:
            while written < max_bytes:
                chunk = proc.stdout.read(min(4 * 1024 * 1024, max_bytes - written))
                if not chunk:
                    break
                dst.write(chunk)
                written += len(chunk)
    finally:
        proc.stdout.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    if written < max_bytes:
        tmp_yuv.unlink(missing_ok=True)
        raise RuntimeError(f"Short read from {archive_path}: got {written}/{max_bytes} bytes")

    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "1920x1080", "-r", "120",
            "-i", str(tmp_yuv),
            "-frames:v", str(max_frames),
            "-f", "yuv4mpegpipe",
            str(out_y4m),
        ],
        check=True,
    )
    tmp_yuv.unlink(missing_ok=True)
    return out_y4m


def main() -> None:
    parser = argparse.ArgumentParser(description="Build UVG 6-clip multi-CRF VOD BD-rate grid")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument(
        "--out-jsonl",
        type=Path,
        default=ROOT / "manifests" / "uvg_test_bdrate_streams.jsonl",
    )
    args = parser.parse_args()

    gd_root = resolve_gdrive_root()
    if gd_root is None:
        gd_root = Path("/content/drive/MyDrive/colab/video-chaofen")
    uvg_dir = gd_root / "dataset" / "full_lake" / "uvg"
    out_base = ROOT / "dataset" / "encoded" / "test_bdrate"
    tmp_dir = Path(f"/tmp/uvg_bdrate_y4m_{os.getpid()}")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[dict[str, Any]] = []
    try:
        for cid, archive_name in UVG_CLIPS:
            archive_p = uvg_dir / archive_name
            if not archive_p.is_file():
                raise FileNotFoundError(f"UVG archive missing: {archive_p}")

            # Check which jobs are still missing
            pending_jobs: list[dict[str, Any]] = []
            ready_recs: list[dict[str, Any]] = []
            y4m_p = tmp_dir / f"{cid}.y4m"

            for res_label, crfs in CRF_GRID.items():
                for codec in ("libx264", "libx265"):
                    for crf in crfs:
                        out_p = out_base / cid / f"{cid}_{res_label}_{codec}_vod_crf{crf}.mp4"
                        meta_p = out_p.with_name(out_p.name + ".meta.json")
                        if out_p.is_file() and out_p.stat().st_size > 0 and meta_p.is_file():
                            ready_recs.append(json.loads(meta_p.read_text(encoding="utf-8")))
                        else:
                            pending_jobs.append({
                                "source_content_id": cid,
                                "split": "test",
                                "is_screen_content": False,
                                "src_path": str(y4m_p),
                                "src_w": 1920,
                                "src_h": 1080,
                                "native_fps": 120.0,
                                "src_frames": args.max_frames,
                                "out_path": str(out_p),
                                "res_label": res_label,
                                "codec": codec,
                                "mode": "vod",
                                "crf": int(crf),
                            })

            print(
                f"[UVG-Grid] {cid}: ready={len(ready_recs)}, pending={len(pending_jobs)}",
                flush=True,
            )
            all_records.extend(ready_recs)

            if pending_jobs:
                print(f"[UVG-Grid] Extracting 120f Y4M for {cid} from {archive_p.name} ...", flush=True)
                extract_uvg_120f_y4m(archive_p, y4m_p, max_frames=args.max_frames)

                def _run_one(job: dict[str, Any]) -> dict[str, Any]:
                    rec = encode_single_job(job)
                    out_p = Path(job["out_path"])
                    meta_p = out_p.with_name(out_p.name + ".meta.json")
                    meta_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                    return rec

                with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
                    futs = [ex.submit(_run_one, j) for j in pending_jobs]
                    for idx, fut in enumerate(as_completed(futs), 1):
                        rec = fut.result()
                        all_records.append(rec)
                        if idx % 10 == 0 or idx == len(pending_jobs):
                            print(
                                f"  -> [{cid}] {idx}/{len(pending_jobs)} "
                                f"{rec['res_label']} {rec['codec']} crf={rec['crf']} -> {rec['es_bitrate_kbps']} kbps",
                                flush=True,
                            )
                y4m_p.unlink(missing_ok=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Sort deterministically and write manifest
    all_records.sort(key=lambda r: (r["source_content_id"], r["res_label"], r["codec"], r["mode"], int(r["crf"])))
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out_jsonl.with_suffix(".jsonl.tmp")
    tmp_out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_records) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_out, args.out_jsonl)
    print(f"[UVG-Grid] Done! Wrote {len(all_records)} streams -> {args.out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
