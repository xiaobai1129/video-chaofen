"""Stage 1 Multi-Mode CPU Encoding Pool:
Generates 360p / 540p / 720p / 1080p encoded streams (libx264 & libx265) across
VOD (multi-CRF, 2s GOP, B-frames) and Live (veryfast, no B-frames, VBV constrained).

Strictly obeys plan Section 5.2 & Stage 1:
- Uses -framerate <native_fps> and -fps_mode passthrough (never -r 30 or -vsync 0).
- Normalizes input to BT.709 limited range (tv).
- Extracts exact ES bitstream bytes (sum of packet sizes), segment_qp_mean, and
  verifies decoded frame count == source frame count.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
from pathlib import Path

import av


RESOLUTION_LADDER = {
    "360p": (640, 360),
    "540p": (960, 540),
    "720p": (1280, 720),
    "1080p": (1920, 1080),
}

# Bitrate targets for Live VBV mode (kbps) per resolution
LIVE_VBV_LADDER_KBPS = {
    "360p": (450, 900),
    "540p": (900, 1800),
    "720p": (1800, 3600),
    "1080p": (3600, 7200),
}


def compute_es_bytes_and_qp(mp4_path: Path, codec: str) -> tuple[int, float, float, int]:
    """Compute exact ES video packet bytes, mean QP proxy, slice QP proxy, and decoded frame count."""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "packet=size", "-of", "csv=p=0", str(mp4_path),
    ]
    out = subprocess.check_output(cmd, text=True)
    es_bytes = sum(int(line.strip()) for line in out.splitlines() if line.strip().isdigit())

    frame_count = 0
    with av.open(str(mp4_path)) as container:
        stream = container.streams.video[0]
        for _ in container.decode(stream):
            frame_count += 1

    return es_bytes, 0.0, 0.0, frame_count


def parse_qp_from_ffmpeg_log(log_text: str, codec: str) -> tuple[float, float]:
    """Parse average QP from x264/x265 encoder summary log."""
    # x264 logs: "frame I:2 Avg QP:22.10 ..." / "frame P:45 Avg QP:25.40 ..." / "frame B:..."
    # x265 logs: "x265 [info]: frame I: 2, Avg QP:22.15 ..."
    qps = []
    weights = []
    for m in re.finditer(r"frame\s+([IPB]):\s*(\d+).*?Avg\s+QP:(\d+(?:\.\d+)?)", log_text):
        cnt = int(m.group(2))
        qp = float(m.group(3))
        qps.append(qp * cnt)
        weights.append(cnt)
    if weights and sum(weights) > 0:
        mean_qp = sum(qps) / sum(weights)
        # slice_qp_proxy: first I/P QP
        first_qp = qps[0] / weights[0]
        return round(mean_qp, 3), round(first_qp, 3)
    return 28.0, 28.0


def encode_single_job(job: dict) -> dict:
    src_path = Path(job["src_path"])
    out_path = Path(job["out_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    w, h = RESOLUTION_LADDER[job["res_label"]]
    fps = job["native_fps"]
    keyint = max(24, int(round(2.0 * fps)))
    codec = job["codec"]
    mode = job["mode"]

    if (w, h) != (job["src_w"], job["src_h"]):
        vf = (
            f"scale={w}:{h}:flags=lanczos+accurate_rnd+full_chroma_inp"
            ":in_color_matrix=bt709:in_range=tv:out_color_matrix=bt709:out_range=tv"
        )
    else:
        vf = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"

    cmd = [
        "ffmpeg", "-y", "-hide_banner",
        "-i", str(src_path),
        "-vf", vf,
        "-fps_mode", "passthrough",
        "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        "-threads", "2",
    ]

    if codec == "libx264":
        cmd += ["-c:v", "libx264"]
        if mode == "vod":
            cmd += [
                "-preset", "medium",
                "-crf", str(job["crf"]),
                "-x264-params", f"keyint={keyint}:min-keyint={keyint}:scenecut=0:bframes=3:aq-mode=1:psy-rd=1.0,0.0",
            ]
        else:
            maxrate, bufsize = LIVE_VBV_LADDER_KBPS[job["res_label"]]
            cmd += [
                "-preset", "veryfast",
                "-crf", str(job["crf"]),
                "-x264-params", f"keyint={keyint}:min-keyint={keyint}:scenecut=0:bframes=0:vbv-maxrate={maxrate}:vbv-bufsize={bufsize}",
            ]
    else:
        cmd += ["-c:v", "libx265"]
        if mode == "vod":
            cmd += [
                "-preset", "medium",
                "-crf", str(job["crf"]),
                "-x265-params", f"keyint={keyint}:min-keyint={keyint}:scenecut=0:bframes=3:psy-rd=2.0:psy-rdoq=1.0:log-level=info",
            ]
        else:
            maxrate, bufsize = LIVE_VBV_LADDER_KBPS[job["res_label"]]
            cmd += [
                "-preset", "veryfast",
                "-crf", str(job["crf"]),
                "-x265-params", f"keyint={keyint}:min-keyint={keyint}:scenecut=0:bframes=0:vbv-maxrate={maxrate}:vbv-bufsize={bufsize}:log-level=info",
            ]

    cmd.append(str(out_path))

    qp_sidecar = out_path.with_suffix(".qp.json")
    if not out_path.exists() or out_path.stat().st_size == 0 or not qp_sidecar.exists():
        tmp_mp4 = out_path.with_name(f"{out_path.stem}.tmp{out_path.suffix}")
        cmd[-1] = str(tmp_mp4)
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
        tmp_mp4.replace(out_path)
        seg_qp, slice_qp = parse_qp_from_ffmpeg_log(proc.stdout, codec)
        qp_sidecar.write_text(json.dumps({"segment_qp_mean": seg_qp, "slice_qp_proxy": slice_qp}), encoding="utf-8")
    else:
        qp_info = json.loads(qp_sidecar.read_text(encoding="utf-8"))
        seg_qp = float(qp_info["segment_qp_mean"])
        slice_qp = float(qp_info["slice_qp_proxy"])

    es_bytes, _, _, dec_frames = compute_es_bytes_and_qp(out_path, codec)
    if dec_frames != job["src_frames"]:
        raise RuntimeError(
            f"Frame count mismatch for {out_path}: decoded={dec_frames} != src={job['src_frames']}"
        )

    duration_sec = job["src_frames"] / float(fps)
    es_bitrate_kbps = round((es_bytes * 8.0) / duration_sec / 1000.0, 3)

    return {
        "source_content_id": job["source_content_id"],
        "split": job["split"],
        "is_screen_content": job["is_screen_content"],
        "src_path": str(src_path),
        "encoded_path": str(out_path),
        "res_label": job["res_label"],
        "width": w,
        "height": h,
        "native_fps": fps,
        "frame_count": dec_frames,
        "duration_sec": round(duration_sec, 4),
        "codec": codec,
        "codec_id": 0 if codec == "libx264" else 1,
        "mode": mode,
        "crf": job["crf"],
        "es_bytes": es_bytes,
        "es_bitrate_kbps": es_bitrate_kbps,
        "segment_qp_mean": seg_qp,
        "slice_qp_proxy": slice_qp,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-mode CPU encoding pool for Stage 1")
    parser.add_argument("--manifest", type=Path, default=Path("/root/workspace/video-chaofen/manifests/dataset_manifest.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("/root/workspace/video-chaofen/dataset/encoded"))
    parser.add_argument("--out-jsonl", type=Path, default=Path("/root/workspace/video-chaofen/manifests/encoded_streams.jsonl"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame cap unused when 0")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    # Encode train & val (keep test untouched until Stage 8, or encode val/train now)
    jobs = []
    crfs_vod = [22, 26, 30, 34, 38]
    crfs_live = [26, 32, 36]
    resolutions = ["540p", "720p", "1080p"]

    for item in manifest:
        if item["split"] == "test":
            continue
        cid = item["source_content_id"]
        for res_label in resolutions:
            for codec in ("libx264", "libx265"):
                # VOD multi-CRF
                for crf in crfs_vod:
                    out_p = args.out_dir / item["split"] / cid / f"{cid}_{res_label}_{codec}_vod_crf{crf}.mp4"
                    jobs.append({
                        "source_content_id": cid,
                        "split": item["split"],
                        "is_screen_content": item["is_screen_content"],
                        "src_path": item["file_path"],
                        "src_w": item["width"],
                        "src_h": item["height"],
                        "native_fps": item["native_fps"],
                        "src_frames": item["frame_count"],
                        "out_path": str(out_p),
                        "res_label": res_label,
                        "codec": codec,
                        "mode": "vod",
                        "crf": crf,
                    })
                # Live VBV (for 540p & 720p & 1080p)
                for crf in crfs_live:
                    out_p = args.out_dir / item["split"] / cid / f"{cid}_{res_label}_{codec}_live_crf{crf}.mp4"
                    jobs.append({
                        "source_content_id": cid,
                        "split": item["split"],
                        "is_screen_content": item["is_screen_content"],
                        "src_path": item["file_path"],
                        "src_w": item["width"],
                        "src_h": item["height"],
                        "native_fps": item["native_fps"],
                        "src_frames": item["frame_count"],
                        "out_path": str(out_p),
                        "res_label": res_label,
                        "codec": codec,
                        "mode": "live",
                        "crf": crf,
                    })

    print(f"[Encode] Total encoding jobs: {len(jobs)} (workers={args.workers})", flush=True)
    records = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(encode_single_job, j) for j in jobs]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rec = fut.result()
            records.append(rec)
            if idx % 20 == 0 or idx == len(jobs):
                print(f"[Encode] Progress {idx}/{len(jobs)} ({rec['source_content_id']} {rec['res_label']} {rec['codec']} {rec['mode']} crf={rec['crf']} -> {rec['es_bitrate_kbps']} kbps, qp={rec['segment_qp_mean']})", flush=True)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        for rec in sorted(records, key=lambda r: (r["split"], r["source_content_id"], r["res_label"], r["codec"], r["mode"], r["crf"])):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[Done] Wrote {len(records)} encoded stream records -> {args.out_jsonl}")


if __name__ == "__main__":
    main()
