"""Stage 1 Data Governance: Build content-level dataset_manifest.json and run
cross-split pHash + SSIM deduplication audit to guarantee zero source leakage.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import av
import imagehash
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim


SEQUENCE_CATALOG = {
    "blue_sky_1080p25.y4m": ("xiph_blue_sky", "xiph_derf", "BSD/Xiph_public", "train", False),
    "pedestrian_area_1080p25.y4m": ("xiph_pedestrian_area", "xiph_derf", "BSD/Xiph_public", "train", False),
    "riverbed_1080p25.y4m": ("xiph_riverbed", "xiph_derf", "BSD/Xiph_public", "train", False),
    "rush_hour_1080p25.y4m": ("xiph_rush_hour", "xiph_derf", "BSD/Xiph_public", "train", False),
    "station2_1080p25.y4m": ("xiph_station2", "xiph_derf", "BSD/Xiph_public", "train", False),
    "sunflower_1080p25.y4m": ("xiph_sunflower", "xiph_derf", "BSD/Xiph_public", "train", False),
    "crowd_run_1080p50.y4m": ("xiph_crowd_run", "xiph_derf", "BSD/Xiph_public", "train", False),
    "ducks_take_off_1080p50.y4m": ("xiph_ducks_take_off", "xiph_derf", "BSD/Xiph_public", "train", False),
    "aspen_1080p.y4m": ("xiph_aspen", "xiph_derf", "BSD/Xiph_public", "train", False),
    "tractor_1080p25.y4m": ("xiph_tractor", "xiph_derf", "BSD/Xiph_public", "val", False),
    "park_joy_1080p50.y4m": ("xiph_park_joy", "xiph_derf", "BSD/Xiph_public", "val", False),
    "life_1080p30.y4m": ("xiph_life", "xiph_derf", "BSD/Xiph_public", "val", False),
    "old_town_cross_1080p50.y4m": ("xiph_old_town_cross", "xiph_derf", "BSD/Xiph_public", "test", False),
    "in_to_tree_1080p50.y4m": ("xiph_in_to_tree", "xiph_derf", "BSD/Xiph_public", "test", False),
    "synth_screen_barrage_train_1080p30.y4m": ("synth_screen_train", "synthetic_ui", "MIT/Internal", "train", True),
    "synth_screen_barrage_val_1080p30.y4m": ("synth_screen_val", "synthetic_ui", "MIT/Internal", "val", True),
}


def probe_video_metadata(path: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,pix_fmt,nb_frames,color_space,color_primaries,color_transfer,color_range",
        "-of", "json", str(path),
    ]
    info = json.loads(subprocess.check_output(cmd, text=True))["streams"][0]
    num, den = info["r_frame_rate"].split("/")
    fps = round(float(num) / float(den), 4)

    # Count exact frames via PyAV (Y4M headers sometimes omit nb_frames)
    frame_count = 0
    keyframes_gray = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for idx, frame in enumerate(container.decode(stream)):
            if idx in (0, 25, 50):
                img = frame.to_ndarray(format="gray")
                keyframes_gray.append(img)
            frame_count += 1

    phashes = [str(imagehash.phash(Image.fromarray(g))) for g in keyframes_gray]
    thumbs = [np.asarray(Image.fromarray(g).resize((128, 72), Image.Resampling.BILINEAR), dtype=np.uint8) for g in keyframes_gray]

    return {
        "native_resolution": f"{info['width']}x{info['height']}",
        "width": int(info["width"]),
        "height": int(info["height"]),
        "native_fps": fps,
        "r_frame_rate": info["r_frame_rate"],
        "pix_fmt": info.get("pix_fmt", "yuv420p"),
        "bit_depth": 8,
        "frame_count": frame_count,
        "color_space": info.get("color_space", "unknown"),
        "color_range": info.get("color_range", "unknown"),
        "perceptual_hash_keyframes": phashes,
        "_thumbs": thumbs,
    }


def run_dedup_audit(records: list[dict], phash_thresh: int = 8, ssim_thresh: float = 0.85) -> dict:
    """Compare train/val/test keyframe pHash Hamming distances and thumbnail SSIM."""
    pairs = []
    flagged = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            a, b = records[i], records[j]
            if a["split"] == b["split"]:
                continue
            min_hamming = 64
            for ha in a["perceptual_hash_keyframes"]:
                for hb in b["perceptual_hash_keyframes"]:
                    d = imagehash.hex_to_hash(ha) - imagehash.hex_to_hash(hb)
                    min_hamming = min(min_hamming, int(d))

            max_ssim = 0.0
            for ta in a["_thumbs"]:
                for tb in b["_thumbs"]:
                    s = float(ssim(ta, tb, data_range=255))
                    max_ssim = max(max_ssim, s)

            entry = {
                "seq_a": a["source_content_id"],
                "split_a": a["split"],
                "seq_b": b["source_content_id"],
                "split_b": b["split"],
                "min_phash_hamming": min_hamming,
                "max_keyframe_ssim": round(max_ssim, 4),
            }
            pairs.append(entry)
            if min_hamming <= phash_thresh or max_ssim >= ssim_thresh:
                flagged.append(entry)

    return {
        "total_cross_split_pairs": len(pairs),
        "phash_threshold": phash_thresh,
        "ssim_threshold": ssim_thresh,
        "flagged_count": len(flagged),
        "flagged_pairs": flagged,
        "passed": len(flagged) == 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build dataset_manifest.json & run cross-split dedup audit")
    parser.add_argument("--raw-dir", type=Path, default=Path("/root/workspace/video-chaofen/dataset/raw_y4m"))
    parser.add_argument("--manifests-dir", type=Path, default=Path("/root/workspace/video-chaofen/manifests"))
    args = parser.parse_args()

    args.manifests_dir.mkdir(parents=True, exist_ok=True)
    y4m_files = sorted(args.raw_dir.glob("*.y4m"))
    if not y4m_files:
        raise RuntimeError(f"No .y4m files found in {args.raw_dir}")

    records = []
    for p in y4m_files:
        if p.name not in SEQUENCE_CATALOG:
            print(f"[SKIP] Uncatalogued file: {p.name}")
            continue
        cid, src_ds, lic, split, is_sc = SEQUENCE_CATALOG[p.name]
        print(f"[Probe] {p.name} ({split}) ...", flush=True)
        meta = probe_video_metadata(p)
        records.append({
            "source_content_id": cid,
            "source_dataset": src_ds,
            "license_type": lic,
            "split": split,
            "is_screen_content": is_sc,
            "file_path": str(p),
            **meta,
        })

    audit = run_dedup_audit(records)
    for r in records:
        r.pop("_thumbs", None)

    manifest_path = args.manifests_dir / "dataset_manifest.json"
    audit_path = args.manifests_dir / "dedup_audit.json"
    manifest_path.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"[Manifest] Wrote {len(records)} entries -> {manifest_path}")
    print(f"[Dedup Audit] Cross-split pairs={audit['total_cross_split_pairs']}, flagged={audit['flagged_count']}, passed={audit['passed']}")
    if not audit["passed"]:
        raise RuntimeError(f"Deduplication audit FAILED! Flagged pairs: {audit['flagged_pairs']}")


if __name__ == "__main__":
    main()
