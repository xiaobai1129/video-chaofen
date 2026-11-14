"""Download curated lossless 1080p Y4M sequences from Xiph Derf and generate
synthetic screen-content/subtitle/dark-gradient sequences for CodecSR-Client.

All sequences are assigned a unique source_content_id and strictly partitioned
into train / val / test before any derived encoding or cropping.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

XIPH_BASE = "https://media.xiph.org/video/derf/y4m"

CURATED_XIPH_SEQUENCES = [
    # Train (9 diverse natural/motion/detail scenes)
    {"id": "xiph_blue_sky", "file": "blue_sky_1080p25.y4m", "split": "train", "category": "foliage_sky"},
    {"id": "xiph_pedestrian_area", "file": "pedestrian_area_1080p25.y4m", "split": "train", "category": "people_urban"},
    {"id": "xiph_riverbed", "file": "riverbed_1080p25.y4m", "split": "train", "category": "water_texture"},
    {"id": "xiph_rush_hour", "file": "rush_hour_1080p25.y4m", "split": "train", "category": "traffic_motion"},
    {"id": "xiph_station2", "file": "station2_1080p25.y4m", "split": "train", "category": "railway_text"},
    {"id": "xiph_sunflower", "file": "sunflower_1080p25.y4m", "split": "train", "category": "macro_detail"},
    {"id": "xiph_crowd_run", "file": "crowd_run_1080p50.y4m", "split": "train", "category": "high_motion_crowd"},
    {"id": "xiph_ducks_take_off", "file": "ducks_take_off_1080p50.y4m", "split": "train", "category": "water_ripples"},
    {"id": "xiph_aspen", "file": "aspen_1080p.y4m", "split": "train", "category": "trees_pan"},
    # Val (3 strictly disjoint scenes)
    {"id": "xiph_tractor", "file": "tractor_1080p25.y4m", "split": "val", "category": "field_camera_pan"},
    {"id": "xiph_park_joy", "file": "park_joy_1080p50.y4m", "split": "val", "category": "foliage_runners"},
    {"id": "xiph_life", "file": "life_1080p30.y4m", "split": "val", "category": "people_indoor"},
    # Held-out Test (2 strictly disjoint scenes)
    {"id": "xiph_old_town_cross", "file": "old_town_cross_1080p50.y4m", "split": "test", "category": "aerial_city"},
    {"id": "xiph_in_to_tree", "file": "in_to_tree_1080p50.y4m", "split": "test", "category": "zoom_foliage"},
]


def download_one(item: dict, out_dir: Path) -> dict:
    url = f"{XIPH_BASE}/{item['file']}"
    dst = out_dir / item["file"]
    tmp = out_dir / f"{item['file']}.part"

    # Check remote Content-Length
    head = subprocess.check_output(["curl", "-sI", url], text=True, timeout=15)
    remote_len = 0
    for line in head.splitlines():
        if line.lower().startswith("content-length:"):
            remote_len = int(line.split(":", 1)[1].strip())
            break

    if dst.exists() and remote_len > 0 and dst.stat().st_size == remote_len:
        return {**item, "path": str(dst), "bytes": dst.stat().st_size, "status": "cached"}

    print(f"[Download] {item['file']} ({remote_len / (1024**2):.1f} MB) -> {dst}", flush=True)
    subprocess.run(
        ["curl", "-sL", "-C", "-", "-o", str(tmp), url],
        check=True,
        timeout=600,
    )
    if remote_len > 0 and tmp.stat().st_size != remote_len:
        raise RuntimeError(f"Size mismatch for {item['file']}: {tmp.stat().st_size} != {remote_len}")
    tmp.replace(dst)
    return {**item, "path": str(dst), "bytes": dst.stat().st_size, "status": "downloaded"}


def generate_screen_content_y4m(out_path: Path, seed: int, num_frames: int = 60, fps: int = 30) -> None:
    """Generate a deterministic 1080p BT.709 YUV420p synthetic screen-content + barrage + dark-gradient Y4M."""
    if out_path.exists() and out_path.stat().st_size > 10_000_000:
        return
    rng = np.random.default_rng(seed)
    w, h = 1920, 1080

    # Pipe raw BGR24 frames into ffmpeg to write exact BT.709 limited-range yuv420p Y4M
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv",
        "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-color_range", "tv", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    # Precompute distinct background & layout by seed
    grad_x = np.linspace(18, 64, w, dtype=np.float32)[None, :]
    grad_y = np.linspace(16, 48, h, dtype=np.float32)[:, None]
    if seed % 2 == 0:
        bg_base = np.stack(
            [grad_y * 1.4 + grad_x * 0.2, grad_x * 0.9 + grad_y * 0.3, grad_x * 0.3 + grad_y * 0.8],
            axis=-1,
        )
    else:
        bg_base = np.stack(
            [grad_x * 0.8 + grad_y * 0.4, grad_x * 0.4 + grad_y * 0.6, grad_y * 0.9 + grad_x * 0.0],
            axis=-1,
        )
    bg_base = np.clip(bg_base, 0, 255).astype(np.uint8)

    barrage_texts = [
        ("66666666 CodecSR-Client", (255, 255, 255)),
        ("BT.709 Sharpness Check!", (80, 230, 255)),
        ("UI Text 1080p @ 30fps", (255, 180, 60)),
        ("Red-Blue Chroma Test", (60, 80, 255)),
    ]
    y_rows = [160 + i * 180 for i in range(len(barrage_texts))]
    speeds = [int(rng.integers(10, 20)) for _ in barrage_texts]

    for t in range(num_frames):
        frame = bg_base.copy()
        if seed % 2 == 0:
            # Right-hand dashboard + geometric circles for val
            cv2.rectangle(frame, (1120, 80), (1840, 980), (48, 38, 32), -1)
            cv2.rectangle(frame, (1120, 80), (1840, 980), (255, 190, 90), 3)
            cv2.circle(frame, (520, 540), 220, (40, 140, 220), 4)
            cv2.circle(frame, (520, 540), 140, (220, 90, 160), -1)
            for row in range(10):
                cv2.putText(
                    frame,
                    f"Metric[{row:02d}] = {(t * 17 + row * 31) % 997}",
                    (1150, 150 + row * 75),
                    cv2.FONT_HERSHEY_DUPLEX,
                    0.85,
                    (245, 225, 180),
                    2,
                    cv2.LINE_AA,
                )
        else:
            # Crisp UI panel on left for train
            cv2.rectangle(frame, (80, 120), (680, 960), (32, 36, 48), -1)
            cv2.rectangle(frame, (80, 120), (680, 960), (90, 180, 255), 2)
            for row in range(12):
                cv2.putText(
                    frame,
                    f"def block_{row:02d}(x): return x * {t + row}",
                    (105, 180 + row * 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (220, 235, 245) if row % 2 == 0 else (140, 230, 160),
                    2,
                    cv2.LINE_AA,
                )
        # Moving colorful barrage text
        for idx, (txt, color) in enumerate(barrage_texts):
            x_pos = (w - (t * speeds[idx] + idx * 350)) % (w + 600) - 300
            cv2.putText(frame, txt, (int(x_pos), y_rows[idx]), cv2.FONT_HERSHEY_DUPLEX, 1.3, color, 2, cv2.LINE_AA)

        proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed generating {out_path} with code {ret}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download curated 1080p Y4M datasets")
    parser.add_argument("--out-dir", type=Path, default=Path("/root/workspace/video-chaofen/dataset/raw_y4m"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--subset", choices=["all", "quick"], default="all", help="quick downloads 4 train + 2 val + 1 test")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    items = CURATED_XIPH_SEQUENCES
    if args.subset == "quick":
        items = [
            x for x in CURATED_XIPH_SEQUENCES
            if x["id"] in {
                "xiph_blue_sky", "xiph_riverbed", "xiph_station2", "xiph_pedestrian_area",
                "xiph_tractor", "xiph_park_joy", "xiph_old_town_cross",
            }
        ]

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(download_one, item, args.out_dir) for item in items]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)
            print(f"[OK] {res['id']} ({res['split']}): {res['status']} ({res['bytes'] / (1024**2):.1f} MB)", flush=True)

    # Generate synthetic screen-content / barrage / dark-gradient sequences (train & val)
    sc_train = args.out_dir / "synth_screen_barrage_train_1080p30.y4m"
    sc_val = args.out_dir / "synth_screen_barrage_val_1080p30.y4m"
    generate_screen_content_y4m(sc_train, seed=101, num_frames=60, fps=30)
    generate_screen_content_y4m(sc_val, seed=202, num_frames=60, fps=30)
    print(f"[OK] Generated synthetic screen-content train/val Y4Ms.", flush=True)

    meta_path = args.out_dir / "download_summary.json"
    meta_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Done] Saved download summary to {meta_path}")


if __name__ == "__main__":
    main()
