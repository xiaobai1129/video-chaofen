#!/usr/bin/env python3
"""EXP-INF-01: Prepare >=24 Blind Test Sequences, Cross-Split Dedup Audit, Multi-Mode Grid & RAFT Flow.

Zero-training data preparation for expanding the frozen blind test split to 26 public sequences:
  - 2 Xiph Derf test clips (in_to_tree, old_town_cross)
  - 6 existing UVG 1080p clips (Beauty, Bosphorus, HoneyBee, Jockey, ShakeNDry, YachtRide)
  - 10 additional UVG clips (ReadySetGo 1080p + 9 4K->1080p Lanczos downscaled clips)
  - 5 HEVC CTC Class B 1080p clips (Kimono, ParkScene, Cactus, BasketballDrive, BQTerrace)
  - 3 JCT-VC Class F Screen Content clips (SlideEditing, SlideShow, ChinaSpeed)

Runs pHash + SSIM cross-split deduplication against all train+val clips (flagged_count == 0),
encodes {540p, 720p, 1080p} x {libx264, libx265} x {VOD 18,22,26,30,34,38(+1080p 42), Live 26,32,36}
for 120 frames, writes `manifests/test_full24_streams.jsonl`, and precomputes RAFT flows.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim

ROOT = Path("/root/workspace/video-chaofen")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data_governance.build_manifest_and_dedup import probe_video_metadata
from scripts.data_governance.encode_multimode import encode_single_job
from src.gdrive_sync import resolve_gdrive_root


TEST_CATALOG: list[dict[str, Any]] = [
    # 1. Existing 2 Xiph Test Clips
    {"cid": "xiph_in_to_tree", "kind": "gdrive_y4m", "src": "in_to_tree_1080p50.y4m", "fps": 50.0, "ds": "xiph_derf", "lic": "BSD/Xiph_public", "sc": False},
    {"cid": "xiph_old_town_cross", "kind": "gdrive_y4m", "src": "old_town_cross_1080p50.y4m", "fps": 50.0, "ds": "xiph_derf", "lic": "BSD/Xiph_public", "sc": False},
    # 2. Existing 6 UVG Test Clips (archives already on GDrive full_lake/uvg/)
    {"cid": "uvg_beauty", "kind": "uvg_7z", "src": "Beauty_1920x1080_120fps_420_8bit_YUV_RAW.7z", "w": 1920, "h": 1080, "fps": 120.0, "ds": "uvg", "lic": "CC-BY-NC", "sc": False},
    {"cid": "uvg_bosphorus", "kind": "uvg_7z", "src": "Bosphorus_1920x1080_120fps_420_8bit_YUV_RAW.7z", "w": 1920, "h": 1080, "fps": 120.0, "ds": "uvg", "lic": "CC-BY-NC", "sc": False},
    {"cid": "uvg_honeybee", "kind": "uvg_7z", "src": "HoneyBee_1920x1080_120fps_420_8bit_YUV_RAW.7z", "w": 1920, "h": 1080, "fps": 120.0, "ds": "uvg", "lic": "CC-BY-NC", "sc": False},
    {"cid": "uvg_jockey", "kind": "uvg_7z", "src": "Jockey_1920x1080_120fps_420_8bit_YUV_RAW.7z", "w": 1920, "h": 1080, "fps": 120.0, "ds": "uvg", "lic": "CC-BY-NC", "sc": False},
    {"cid": "uvg_shakendry", "kind": "uvg_7z", "src": "ShakeNDry_1920x1080_120fps_420_8bit_YUV_RAW.7z", "w": 1920, "h": 1080, "fps": 120.0, "ds": "uvg", "lic": "CC-BY-NC", "sc": False},
    {"cid": "uvg_yachtride", "kind": "uvg_7z", "src": "YachtRide_1920x1080_120fps_420_8bit_YUV_RAW.7z", "w": 1920, "h": 1080, "fps": 120.0, "ds": "uvg", "lic": "CC-BY-NC", "sc": False},
    # 3. 10 Additional UVG Sequences (https://ultravideo.fi/video/)
    {"cid": "uvg_readysetgo", "kind": "uvg_http_7z", "src": "ReadySetGo_1920x1080_120fps_420_8bit_YUV_RAW.7z", "w": 1920, "h": 1080, "fps": 120.0, "ds": "uvg", "lic": "CC-BY-NC", "sc": False},
    {"cid": "uvg_cityalley", "kind": "uvg_http_7z", "src": "CityAlley_3840x2160_50fps_420_8bit_YUV_RAW.7z", "w": 3840, "h": 2160, "fps": 50.0, "ds": "uvg", "lic": "CC-BY-NC", "sc": False},
    {"cid": "uvg_flowerfocus", "kind": "uvg_http_7z", "src": "FlowerFocus_3840x2160_50fps_420_8bit_YUV_RAW.7z", "w": 3840, "h": 2160, "fps": 50.0, "ds": "uvg", "lic": "CC-BY-NC", "sc": False},
    {"cid": "uvg_flowerkids", "kind": "uvg_http_7z", "src": "FlowerKids_3840x2160_50fps_420_8bit_YUV_RAW.7z", "w": 3840, "h": 2160, "fps": 50.0, "ds": "uvg", "lic": "CC-BY-NC", "sc": False},
    {"cid": "uvg_flowerpan", "kind": "uvg_http_7z", "src": "FlowerPan_3840x2160_50fps_420_8bit_YUV_RAW.7z", "w": 3840, "h": 2160, "fps": 50.0, "ds": "uvg", "lic": "CC-BY-NC", "sc": False},
    {"cid": "uvg_lips", "kind": "uvg_http_7z", "src": "Lips_3840x2160_120fps_420_8bit_YUV_RAW.7z", "w": 3840, "h": 2160, "fps": 120.0, "ds": "uvg", "lic": "CC-BY-NC", "sc": False},
    {"cid": "uvg_racenight", "kind": "uvg_http_7z", "src": "RaceNight_3840x2160_50fps_420_8bit_YUV_RAW.7z", "w": 3840, "h": 2160, "fps": 50.0, "ds": "uvg", "lic": "CC-BY-NC", "sc": False},
    {"cid": "uvg_riverbank", "kind": "uvg_http_7z", "src": "RiverBank_3840x2160_50fps_420_8bit_YUV_RAW.7z", "w": 3840, "h": 2160, "fps": 50.0, "ds": "uvg", "lic": "CC-BY-NC", "sc": False},
    {"cid": "uvg_sunbath", "kind": "uvg_http_7z", "src": "SunBath_3840x2160_50fps_420_8bit_YUV_RAW.7z", "w": 3840, "h": 2160, "fps": 50.0, "ds": "uvg", "lic": "CC-BY-NC", "sc": False},
    {"cid": "uvg_twilight", "kind": "uvg_http_7z", "src": "Twilight_3840x2160_50fps_420_8bit_YUV_RAW.7z", "w": 3840, "h": 2160, "fps": 50.0, "ds": "uvg", "lic": "CC-BY-NC", "sc": False},
    # 4. 4 HEVC CTC Class B (1080p raw YUV via HTTP Range; note Kimono1 excluded due to MCL-JCV videosrc17 collision)
    {"cid": "hevc_parkscene", "kind": "hf_yuv", "url": "https://huggingface.co/datasets/sjcalan/HEVC/resolve/main/ClassB/ParkScene_1920x1080_24.yuv", "w": 1920, "h": 1080, "fps": 24.0, "ds": "hevc_class_b", "lic": "JCT-VC_CTC", "sc": False},
    {"cid": "hevc_cactus", "kind": "hf_yuv", "url": "https://huggingface.co/datasets/sjcalan/HEVC/resolve/main/ClassB/Cactus_1920x1080_50.yuv", "w": 1920, "h": 1080, "fps": 50.0, "ds": "hevc_class_b", "lic": "JCT-VC_CTC", "sc": False},
    {"cid": "hevc_basketballdrive", "kind": "hf_yuv", "url": "https://huggingface.co/datasets/sjcalan/HEVC/resolve/main/ClassB/BasketballDrive_1920x1080_50.yuv", "w": 1920, "h": 1080, "fps": 50.0, "ds": "hevc_class_b", "lic": "JCT-VC_CTC", "sc": False},
    {"cid": "hevc_bqterrace", "kind": "hf_yuv", "url": "https://huggingface.co/datasets/sjcalan/HEVC/resolve/main/ClassB/BQTerrace_1920x1080_60.yuv", "w": 1920, "h": 1080, "fps": 60.0, "ds": "hevc_class_b", "lic": "JCT-VC_CTC", "sc": False},
    # 5. 3 JCT-VC Class F Screen Content Coding Sequences
    {"cid": "scc_slide_editing", "kind": "hf_yuv", "url": "https://huggingface.co/datasets/sjcalan/HEVC/resolve/main/ClassF/SlideEditing_1280x720_30.yuv", "w": 1280, "h": 720, "fps": 30.0, "ds": "jctvc_class_f_scc", "lic": "JCT-VC_CTC", "sc": True},
    {"cid": "scc_slide_show", "kind": "hf_yuv", "url": "https://huggingface.co/datasets/sjcalan/HEVC/resolve/main/ClassF/SlideShow_1280x720_20.yuv", "w": 1280, "h": 720, "fps": 20.0, "ds": "jctvc_class_f_scc", "lic": "JCT-VC_CTC", "sc": True},
    {"cid": "scc_china_speed", "kind": "hf_yuv", "url": "https://huggingface.co/datasets/sjcalan/HEVC/resolve/main/ClassF/ChinaSpeed_1024x768_30.yuv", "w": 1024, "h": 768, "fps": 30.0, "ds": "jctvc_class_f_scc", "lic": "JCT-VC_CTC", "sc": True, "pad_4_3": True},
]

VOD_CRFS = (18, 22, 26, 30, 34, 38)
VOD_CRFS_1080P = (18, 22, 26, 30, 34, 38, 42)
LIVE_CRFS = (26, 32, 36)


def _yuv_to_1080p_y4m(tmp_yuv: Path, w: int, h: int, fps: float, out_y4m: Path, max_frames: int, pad_4_3: bool = False) -> None:
    out_y4m.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_y4m.with_suffix(".y4m.tmp")
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", f"{fps:g}",
        "-i", str(tmp_yuv),
        "-frames:v", str(max_frames),
    ]
    if pad_4_3:
        cmd += ["-vf", "scale=1440:1080:flags=lanczos+accurate_rnd,pad=1920:1080:240:0:black"]
    elif (w, h) != (1920, 1080):
        cmd += ["-vf", "scale=1920:1080:flags=lanczos+accurate_rnd"]
    cmd += ["-pix_fmt", "yuv420p", "-f", "yuv4mpegpipe", str(tmp_out)]
    subprocess.run(cmd, check=True)
    tmp_out.replace(out_y4m)


def _stream_first_frames_from_7z(archive_p: Path, w: int, h: int, fps: float, out_y4m: Path, max_frames: int) -> None:
    tmp_yuv = out_y4m.with_suffix(".yuv.tmp")
    need_bytes = w * h * 3 // 2 * max_frames
    proc = subprocess.Popen(["7z", "e", "-so", str(archive_p)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None
    written = 0
    try:
        with open(tmp_yuv, "wb") as dst:
            while written < need_bytes:
                chunk = proc.stdout.read(min(4 * 1024 * 1024, need_bytes - written))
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
    if written < need_bytes:
        tmp_yuv.unlink(missing_ok=True)
        raise RuntimeError(f"Short read from {archive_p}: {written}/{need_bytes}")
    _yuv_to_1080p_y4m(tmp_yuv, w, h, fps, out_y4m, max_frames)
    tmp_yuv.unlink(missing_ok=True)


def prepare_raw_y4m(item: dict[str, Any], raw_dir: Path, gd_root: Path, max_frames: int = 120) -> Path:
    cid = item["cid"]
    out_y4m = raw_dir / f"{cid}_1080p.y4m"
    if out_y4m.is_file() and out_y4m.stat().st_size > 1024 * 1024:
        return out_y4m

    kind = item["kind"]
    print(f"[Prep] Fetching {cid} ({kind}) ...", flush=True)
    if kind == "gdrive_y4m":
        src_p = gd_root / "dataset" / "raw_y4m" / item["src"]
        if not src_p.is_file():
            raise FileNotFoundError(f"Missing GDrive raw_y4m: {src_p}")
        tmp_out = out_y4m.with_suffix(".y4m.tmp")
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src_p), "-frames:v", str(max_frames), "-pix_fmt", "yuv420p", "-f", "yuv4mpegpipe", str(tmp_out)],
            check=True,
        )
        tmp_out.replace(out_y4m)
        return out_y4m

    if kind == "uvg_7z":
        arch_p = gd_root / "dataset" / "full_lake" / "uvg" / item["src"]
        if not arch_p.is_file():
            raise FileNotFoundError(f"Missing GDrive UVG archive: {arch_p}")
        _stream_first_frames_from_7z(arch_p, item["w"], item["h"], item["fps"], out_y4m, max_frames)
        return out_y4m

    if kind == "uvg_http_7z":
        tmp_7z = Path(f"/tmp/{item['src']}")
        url = f"https://ultravideo.fi/video/{item['src']}"
        subprocess.run(
            ["curl", "-fsSL", "--retry", "10", "--retry-delay", "5", "--retry-all-errors", "--connect-timeout", "30", "-C", "-", "-o", str(tmp_7z), url],
            check=True,
            timeout=3600,
        )
        try:
            _stream_first_frames_from_7z(tmp_7z, item["w"], item["h"], item["fps"], out_y4m, max_frames)
        finally:
            tmp_7z.unlink(missing_ok=True)
        return out_y4m

    if kind == "hf_yuv":
        need_bytes = item["w"] * item["h"] * 3 // 2 * max_frames
        tmp_yuv = out_y4m.with_suffix(".yuv.tmp")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "10", "--retry-delay", "5", "--retry-all-errors", "--connect-timeout", "30", "-r", f"0-{need_bytes - 1}", "-o", str(tmp_yuv), item["url"]],
            check=True,
            timeout=1800,
        )
        got = tmp_yuv.stat().st_size
        if got < need_bytes:
            tmp_yuv.unlink(missing_ok=True)
            raise RuntimeError(f"Short range download for {cid}: {got}/{need_bytes}")
        _yuv_to_1080p_y4m(tmp_yuv, item["w"], item["h"], item["fps"], out_y4m, max_frames, pad_4_3=bool(item.get("pad_4_3", False)))
        tmp_yuv.unlink(missing_ok=True)
        return out_y4m

    raise ValueError(f"Unknown kind: {kind}")


def run_test_dedup_against_manifest(
    manifest_path: Path,
    new_test_records: list[dict[str, Any]],
    audit_out: Path,
    phash_thresh: int = 8,
    ssim_thresh: float = 0.85,
) -> list[dict[str, Any]]:
    existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    non_test = [r for r in existing if r.get("split") != "test"]

    # Load thumbnails for val clips if y_cache exists (for SSIM cross-check on val)
    val_thumbs: dict[str, list[np.ndarray]] = {}
    for r in non_test:
        if r.get("split") == "val":
            pt_p = ROOT / "dataset" / "y_cache" / f"gt_{r['source_content_id']}_120.pt"
            if pt_p.is_file():
                import torch
                y_u8 = torch.load(pt_p, map_location="cpu", weights_only=True)
                val_thumbs[r["source_content_id"]] = [
                    np.asarray(Image.fromarray(y_u8[idx].numpy()).resize((128, 72), Image.Resampling.BILINEAR), dtype=np.uint8)
                    for idx in (0, 25, 50)
                    if idx < y_u8.shape[0]
                ]

    pairs = 0
    flagged = []
    for tr in new_test_records:
        t_phashes = tr["perceptual_hash_keyframes"]
        t_thumbs = tr.get("_thumbs", [])
        for er in non_test:
            pairs += 1
            min_h = 64
            for ha in t_phashes:
                for hb in er.get("perceptual_hash_keyframes", []):
                    d = int(imagehash.hex_to_hash(ha) - imagehash.hex_to_hash(hb))
                    min_h = min(min_h, d)
            max_s = 0.0
            e_thumbs = val_thumbs.get(er["source_content_id"], [])
            for ta in t_thumbs:
                for tb in e_thumbs:
                    max_s = max(max_s, float(ssim(ta, tb, data_range=255)))
            if min_h <= phash_thresh or max_s >= ssim_thresh:
                flagged.append({
                    "seq_test": tr["source_content_id"],
                    "seq_other": er["source_content_id"],
                    "split_other": er["split"],
                    "min_phash_hamming": min_h,
                    "max_keyframe_ssim": round(max_s, 4),
                })

    audit = {
        "num_test_sequences": len(new_test_records),
        "num_train_val_sequences": len(non_test),
        "total_cross_split_pairs": pairs,
        "phash_threshold": phash_thresh,
        "ssim_threshold": ssim_thresh,
        "flagged_count": len(flagged),
        "flagged_pairs": flagged,
        "passed": len(flagged) == 0,
    }
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    audit_out.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Dedup-v2] test={len(new_test_records)}, train+val={len(non_test)}, pairs={pairs}, flagged={len(flagged)}, passed={audit['passed']}", flush=True)
    if not audit["passed"]:
        raise RuntimeError(f"Dedup FAILED: {flagged}")

    cleaned_test = []
    for tr in new_test_records:
        c = dict(tr)
        c.pop("_thumbs", None)
        cleaned_test.append(c)

    merged = non_test + cleaned_test
    manifest_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Manifest] Updated {manifest_path} ({len(non_test)} train+val + {len(cleaned_test)} test = {len(merged)})", flush=True)
    return cleaned_test


def _find_existing_stream(cid: str, res: str, codec: str, mode: str, crf: int) -> Path | None:
    cands = [
        ROOT / "dataset" / "encoded" / "test_full24" / cid / f"{cid}_{res}_{codec}_{mode}_crf{crf}.mp4",
        ROOT / "dataset" / "encoded" / "test_bdrate" / cid / f"{cid}_{res}_{codec}_{mode}_crf{crf}.mp4",
        ROOT / "dataset" / "encoded" / "test" / cid / f"{cid}_{res}_{codec}_{mode}_crf{crf}.mp4",
    ]
    for p in cands:
        if p.is_file() and p.stat().st_size > 0 and p.with_suffix(".qp.json").is_file():
            return p
    return None


def _encode_job_with_meta(job: dict[str, Any]) -> dict[str, Any]:
    rec = encode_single_job(job)
    out_p = Path(job["out_path"])
    meta_p = out_p.with_name(out_p.name + ".meta.json")
    meta_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare >=24 blind test sequences + multi-mode encoding + RAFT")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--prep-only", action="store_true", help="Only download/prepare y4m & dedup audit")
    args = parser.parse_args()

    gd_root = resolve_gdrive_root() or Path("/content/drive/MyDrive/colab/video-chaofen")
    raw_dir = ROOT / "dataset" / "raw_y4m"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Prepare all 26 raw 1080p 120-frame y4m files
    test_records: list[dict[str, Any]] = []
    for item in TEST_CATALOG:
        y4m_p = prepare_raw_y4m(item, raw_dir, gd_root, max_frames=args.max_frames)
        meta = probe_video_metadata(y4m_p)
        test_records.append({
            "source_content_id": item["cid"],
            "source_dataset": item["ds"],
            "license_type": item["lic"],
            "split": "test",
            "is_screen_content": item["sc"],
            "file_path": str(y4m_p),
            **meta,
        })
        print(f"  [Ready] {item['cid']}: {meta['native_resolution']} @ {meta['native_fps']}fps ({meta['frame_count']}f)", flush=True)

    # Step 2: Cross-split dedup & manifest update
    cleaned_test = run_test_dedup_against_manifest(
        ROOT / "manifests" / "dataset_manifest.json",
        test_records,
        ROOT / "manifests" / "dedup_audit_test_v2.json",
    )
    if args.prep_only:
        return

    # Step 3: Encode full multi-mode grid for all 26 test clips
    pending_jobs: list[dict[str, Any]] = []
    all_recs: list[dict[str, Any]] = []
    out_base = ROOT / "dataset" / "encoded" / "test_full24"
    for tr in cleaned_test:
        cid = tr["source_content_id"]
        for res_label in ("540p", "720p", "1080p"):
            vod_crfs = VOD_CRFS_1080P if res_label == "1080p" else VOD_CRFS
            for codec in ("libx264", "libx265"):
                for mode, crfs in (("vod", vod_crfs), ("live", LIVE_CRFS)):
                    for crf in crfs:
                        existing_p = _find_existing_stream(cid, res_label, codec, mode, crf)
                        meta_p = existing_p.with_name(existing_p.name + ".meta.json") if existing_p else None
                        if existing_p and meta_p and meta_p.is_file():
                            rec = json.loads(meta_p.read_text(encoding="utf-8"))
                            rec["is_screen_content"] = tr["is_screen_content"]
                            all_recs.append(rec)
                            continue
                        target_p = existing_p or (out_base / cid / f"{cid}_{res_label}_{codec}_{mode}_crf{crf}.mp4")
                        pending_jobs.append({
                            "source_content_id": cid,
                            "split": "test",
                            "is_screen_content": tr["is_screen_content"],
                            "src_path": tr["file_path"],
                            "src_w": tr["width"],
                            "src_h": tr["height"],
                            "native_fps": tr["native_fps"],
                            "src_frames": tr["frame_count"],
                            "out_path": str(target_p),
                            "res_label": res_label,
                            "codec": codec,
                            "mode": mode,
                            "crf": int(crf),
                        })

    print(f"[Encode-Test26] Reused={len(all_recs)}, Pending={len(pending_jobs)} (workers={args.workers})", flush=True)
    if pending_jobs:
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [pool.submit(_encode_job_with_meta, j) for j in pending_jobs]
            for idx, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                all_recs.append(rec)
                if idx % 25 == 0 or idx == len(pending_jobs):
                    print(f"  [Encode-Test26] {idx}/{len(pending_jobs)} done (latest: {rec['source_content_id']} {rec['res_label']} {rec['codec']} {rec['mode']} crf{rec['crf']})", flush=True)

    all_recs.sort(key=lambda r: (r["source_content_id"], r["res_label"], r["codec"], r["mode"], int(r["crf"])))
    out_jsonl = ROOT / "manifests" / "test_full24_streams.jsonl"
    tmp_jsonl = out_jsonl.with_suffix(".jsonl.tmp")
    tmp_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_recs) + "\n", encoding="utf-8")
    os.replace(tmp_jsonl, out_jsonl)
    print(f"[Manifest] Wrote {len(all_recs)} test streams -> {out_jsonl}", flush=True)

    # Step 4: Precompute RAFT optical flow for all test clips missing _raft.pt
    import torch
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
    from scripts.offline_raft.precompute_raft import precompute_sequence_raft

    raft_dir = ROOT / "dataset" / "raft_flow"
    missing_raft = [tr for tr in cleaned_test if not (raft_dir / f"{tr['source_content_id']}_raft.pt").is_file()]
    if missing_raft:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[RAFT-Test26] Computing RAFT flow for {len(missing_raft)} test clips on {device} ...", flush=True)
        raft_model = raft_large(weights=Raft_Large_Weights.DEFAULT).to(device).eval()
        for tr in missing_raft:
            cid = tr["source_content_id"]
            res = precompute_sequence_raft(
                model=raft_model,
                y4m_path=Path(tr["file_path"]),
                out_path=raft_dir / f"{cid}_raft.pt",
                max_frames=args.max_frames,
                batch_size=12,
                device=device,
            )
            print(f"  [RAFT] {cid}: {res['status']} ({res['pairs']} pairs)", flush=True)
    else:
        print("[RAFT-Test26] All 26 test RAFT flows already cached.", flush=True)


if __name__ == "__main__":
    main()
