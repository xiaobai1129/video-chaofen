"""Download full-scale public video datasets directly into the 30TB Google Drive data lake:
- Xiph Derf (all 24 x 1080p lossless Y4M sequences)
- UVG (all 7 x 1080p 120fps raw YUV 7z archives from ultravideo.fi)
- Inter4K (1,000 x 4K 60fps MP4s from HuggingFace Shilin-LU/Inter4k)
- MCL-JCV (30 x 1080p sequences from HuggingFace uscmcl/MCL-JCV_Dataset)

Supports resumable curl (-C -) and atomic .part -> final rename.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import urllib.request
from pathlib import Path


GDRIVE_LAKE = Path("/content/gdrive/MyDrive/colab/video-chaofen/dataset/full_lake")

XIPH_ALL_1080P = [
    "aspen_1080p.y4m",
    "blue_sky_1080p25.y4m",
    "controlled_burn_1080p.y4m",
    "crowd_run_1080p50.y4m",
    "dinner_1080p30.y4m",
    "ducks_take_off_1080p50.y4m",
    "factory_1080p30.y4m",
    "in_to_tree_1080p50.y4m",
    "life_1080p30.y4m",
    "old_town_cross_1080p50.y4m",
    "park_joy_1080p50.y4m",
    "pedestrian_area_1080p25.y4m",
    "red_kayak_1080p.y4m",
    "riverbed_1080p25.y4m",
    "rush_field_cuts_1080p.y4m",
    "rush_hour_1080p25.y4m",
    "sintel_trailer_2k_1080p24.y4m",
    "snow_mnt_1080p.y4m",
    "speed_bag_1080p.y4m",
    "station2_1080p25.y4m",
    "sunflower_1080p25.y4m",
    "touchdown_pass_1080p.y4m",
    "tractor_1080p25.y4m",
    "west_wind_easy_1080p.y4m",
]

UVG_1080P_7Z = [
    "Beauty_1920x1080_120fps_420_8bit_YUV_RAW.7z",
    "Bosphorus_1920x1080_120fps_420_8bit_YUV_RAW.7z",
    "HoneyBee_1920x1080_120fps_420_8bit_YUV_RAW.7z",
    "Jockey_1920x1080_120fps_420_8bit_YUV_RAW.7z",
    "ReadySteadyGo_1920x1080_120fps_420_8bit_YUV_RAW.7z",
    "ShakeNDry_1920x1080_120fps_420_8bit_YUV_RAW.7z",
    "YachtRide_1920x1080_120fps_420_8bit_YUV_RAW.7z",
]


def download_url(url: str, dst: Path, existing_alt: Path | None = None) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024:
        return f"cached:{dst.name}"
    if existing_alt and existing_alt.exists() and existing_alt.stat().st_size > 1024:
        return f"cached_alt:{dst.name}"

    stage_dir = Path("/tmp/dl_stage")
    stage_dir.mkdir(parents=True, exist_ok=True)
    tmp = stage_dir / f"{dst.name}.part"
    print(f"[DL] {url} -> {dst}", flush=True)
    subprocess.run(["curl", "-sL", "-C", "-", "-o", str(tmp), url], check=True, timeout=3600)
    tmp_dst = dst.with_name(f"{dst.name}.tmp")
    subprocess.run(["mv", "-f", str(tmp), str(tmp_dst)], check=True)
    tmp_dst.replace(dst)
    size_mb = dst.stat().st_size / (1024 * 1024)
    print(f"[OK] {dst.name} ({size_mb:.1f} MB)", flush=True)
    return f"downloaded:{dst.name}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download full datasets into 30TB Google Drive lake")
    parser.add_argument("--lake-dir", type=Path, default=GDRIVE_LAKE)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    xiph_existing = Path("/content/gdrive/MyDrive/colab/video-chaofen/dataset/raw_y4m")
    tasks: list[tuple[str, Path, Path | None]] = []

    # 1. Xiph 1080p Y4Ms
    for name in XIPH_ALL_1080P:
        tasks.append((
            f"https://media.xiph.org/video/derf/y4m/{name}",
            args.lake_dir / "xiph" / name,
            xiph_existing / name,
        ))

    # 2. UVG 1080p 120fps raw YUV 7z archives
    for name in UVG_1080P_7Z:
        tasks.append((
            f"https://ultravideo.fi/video/{name}",
            args.lake_dir / "uvg" / name,
            None,
        ))

    # 3. Inter4K.zip (1,000 x 4K 60fps MP4s)
    tasks.append((
        "https://huggingface.co/datasets/Shilin-LU/Inter4k/resolve/main/Inter4K.zip",
        args.lake_dir / "inter4k" / "Inter4K.zip",
        None,
    ))

    # 4. MCL-JCV zips from HuggingFace
    try:
        api_data = json.loads(
            urllib.request.urlopen("https://huggingface.co/api/datasets/uscmcl/MCL-JCV_Dataset", timeout=15).read()
        )
        for sib in api_data.get("siblings", []):
            fn = sib["rfilename"]
            if fn.endswith(".zip"):
                tasks.append((
                    f"https://huggingface.co/datasets/uscmcl/MCL-JCV_Dataset/resolve/main/{fn}",
                    args.lake_dir / "mcl_jcv" / fn,
                    None,
                ))
    except Exception as exc:
        print(f"[WARN] Could not query MCL-JCV list: {exc}", flush=True)

    print(f"[Lake] Total download tasks: {len(tasks)} (workers={args.workers})", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(download_url, u, d, alt) for u, d, alt in tasks]
        for fut in concurrent.futures.as_completed(futs):
            try:
                res = fut.result()
                print(f"[Status] {res}", flush=True)
            except Exception as exc:
                print(f"[ERR] {exc}", flush=True)

    print("[Done] Full data lake download batch finished!", flush=True)


if __name__ == "__main__":
    main()
