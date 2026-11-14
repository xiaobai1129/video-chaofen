"""Resumable, pure-local compact full-lake ingestion pipeline.

Reads downloaded archives/sequences from the Google Drive lake:
  /content/gdrive/MyDrive/colab/video-chaofen/dataset/full_lake/{xiph,uvg,mcl_jcv,inter4k}
Processes clips in streaming fashion with a strict local-disk free-space guard (>= 20 GB):
- Extracts/normalizes each clip (1080p BT.709 limited Y4M, <= max_frames) in /tmp/lake_ingest_*/
- Runs cross-split pHash + SSIM dedup against existing val/test records
- Computes compact_int8_v1 RAFT optical flow + M_valid directly to dataset/raft_flow/
- Encodes compact pc-range x264 crf=10 keyint=8 GT Y MP4 to dataset/gt_compact/
- Encodes 8 LR streams (5x 540p + 3x 720p, x264/x265 VOD CRF + Live VBV) to dataset/encoded/{split}/
- Writes ZERO gt_*.pt / lr_*.pt caches and ZERO GDrive full_cache spillover
- Deletes all temporary extracted/encoded files immediately after each clip
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import av
import imagehash
import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

ROOT = Path("/root/workspace/video-chaofen")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_core.compact_storage import decode_y_planes_uint8, encode_gt_y_tensor_to_mp4
from scripts.data_governance.encode_multimode import encode_single_job
from scripts.offline_raft.precompute_raft import precompute_sequence_raft
from src.gdrive_sync import atomic_write_text


GDRIVE_ROOT = Path("/content/gdrive/MyDrive/colab/video-chaofen")
LAKE_DIR = GDRIVE_ROOT / "dataset" / "full_lake"
MIN_LOCAL_FREE_GB = 20.0
MIN_UVG_ARCHIVE_BYTES = 1_000_000


def local_free_gb() -> float:
    return shutil.disk_usage(ROOT).free / (1024 ** 3)


def _atomic_move_file(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(dst.name + ".tmp")
    shutil.move(str(src), str(tmp_dst))
    os.replace(tmp_dst, dst)
    return dst


def _copy_bounded(src_stream: Any, dst_path: Path, max_bytes: int) -> int:
    written = 0
    chunk_size = 4 * 1024 * 1024
    with open(dst_path, "wb") as dst:
        while written < max_bytes:
            chunk = src_stream.read(min(chunk_size, max_bytes - written))
            if not chunk:
                break
            dst.write(chunk)
            written += len(chunk)
    return written


def normalize_clip_to_1080p_y4m(src_path: Path, out_y4m: Path, max_frames: int = 120) -> dict | None:
    """Transcode any source video (4K/1080p MP4 or Y4M) to 1080p BT.709 limited Y4M (<=max_frames)."""
    out_y4m.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src_path),
        "-frames:v", str(max_frames),
        "-vf", "scale=1920:1080:flags=lanczos+accurate_rnd+full_chroma_inp:out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-fps_mode", "passthrough",
        "-f", "yuv4mpegpipe",
        str(out_y4m),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not out_y4m.exists() or out_y4m.stat().st_size < 10240:
        return None

    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate", "-of", "json", str(out_y4m),
    ], text=True))["streams"][0]
    num, den = probe["r_frame_rate"].split("/")
    fps = round(float(num) / float(den), 4)

    frame_count = 0
    keyframes_gray = []
    with av.open(str(out_y4m)) as container:
        stream = container.streams.video[0]
        for idx, frame in enumerate(container.decode(stream)):
            if idx in (0, 25, 50):
                keyframes_gray.append(frame.to_ndarray(format="gray"))
            frame_count += 1

    if frame_count < 16 or not keyframes_gray:
        return None

    phashes = [str(imagehash.phash(Image.fromarray(g))) for g in keyframes_gray]
    thumbs = [np.asarray(Image.fromarray(g).resize((128, 72), Image.Resampling.BILINEAR), dtype=np.uint8) for g in keyframes_gray]
    return {
        "width": int(probe["width"]),
        "height": int(probe["height"]),
        "native_fps": fps,
        "frame_count": frame_count,
        "perceptual_hash_keyframes": phashes,
        "thumbs": thumbs,
    }


def _extract_thumbs_from_y_tensor(y_u8: torch.Tensor) -> list[np.ndarray]:
    if y_u8.ndim == 4:
        y_u8 = y_u8.squeeze(1)
    thumbs: list[np.ndarray] = []
    for idx in (0, 25, 50):
        if idx < y_u8.shape[0]:
            arr = y_u8[idx].numpy()
            thumbs.append(np.asarray(Image.fromarray(arr).resize((128, 72), Image.Resampling.BILINEAR), dtype=np.uint8))
    return thumbs


def _load_eval_records(existing_manifest: list[dict], max_frames: int) -> list[dict]:
    eval_records: list[dict] = []
    for m in existing_manifest:
        if m.get("split") not in ("val", "test"):
            continue
        m_copy = dict(m)
        cid = m["source_content_id"]
        thumbs: list[np.ndarray] = []

        gt_pt = ROOT / "dataset" / "y_cache" / f"gt_{cid}_{max_frames}.pt"
        gt_mp4 = ROOT / "dataset" / "gt_compact" / f"gt_{cid}_{max_frames}.mp4"
        file_name = Path(m.get("file_path", f"{cid}.y4m")).name
        raw_candidates = [
            GDRIVE_ROOT / "dataset" / "raw_y4m" / file_name,
            ROOT / "dataset" / "raw_y4m" / file_name,
            Path(m["file_path"]) if m.get("file_path") else None,
        ]

        if gt_pt.exists():
            y_u8 = torch.load(gt_pt, map_location="cpu", weights_only=True)
            thumbs = _extract_thumbs_from_y_tensor(y_u8)
        elif gt_mp4.exists():
            y_u8 = decode_y_planes_uint8(gt_mp4, max_frames=51, threads=2)
            thumbs = _extract_thumbs_from_y_tensor(y_u8)
        else:
            for cand in raw_candidates:
                if cand is not None and cand.exists():
                    y_u8 = decode_y_planes_uint8(cand, max_frames=51, threads=2)
                    thumbs = _extract_thumbs_from_y_tensor(y_u8)
                    break

        m_copy["_thumbs"] = thumbs
        eval_records.append(m_copy)
    return eval_records


def is_duplicate_of_eval(meta: dict, eval_records: list[dict], phash_thresh: int = 8, ssim_thresh: float = 0.85) -> bool:
    for ev in eval_records:
        for ha in meta["perceptual_hash_keyframes"]:
            for hb in ev.get("perceptual_hash_keyframes", []):
                if int(imagehash.hex_to_hash(ha) - imagehash.hex_to_hash(hb)) <= phash_thresh:
                    return True
        for ta in meta["thumbs"]:
            for tb in ev.get("_thumbs", []):
                if float(ssim(ta, tb, data_range=255)) >= ssim_thresh:
                    return True
    return False


def iter_lake_sources(tmp_extract_dir: Path, max_inter4k: int) -> list[tuple[str, str, Any]]:
    """Enumerate (cid, split, descriptor) from full_lake across Xiph, Inter4K, MCL-JCV, and UVG."""
    del tmp_extract_dir  # Kept in signature for caller compatibility.
    items: list[tuple[str, str, Any]] = []

    # 1. Xiph 1080p Y4Ms
    xiph_dir = LAKE_DIR / "xiph"
    if xiph_dir.exists():
        for p in sorted(xiph_dir.glob("*.y4m")):
            cid = f"xiph_{p.stem.replace('_1080p', '').replace('25', '').replace('30', '').replace('50', '').replace('24', '')}"
            items.append((cid, "train", ("y4m", p)))

    # 2. Inter4K.zip (up to max_inter4k x 4K MP4s)
    inter4k_zip = LAKE_DIR / "inter4k" / "Inter4K.zip"
    if inter4k_zip.exists():
        with zipfile.ZipFile(inter4k_zip) as zf:
            mp4s = [m for m in sorted(zf.namelist()) if m.lower().endswith(".mp4") and "__MACOSX" not in m]
            for member in mp4s[:max_inter4k]:
                stem = Path(member).stem
                items.append((f"inter4k_{stem}", "train", ("inter4k_zip", inter4k_zip, member)))

    # 3. MCL-JCV 1080p YUVs inside MCL_JCV-*.zip
    mcl_dir = LAKE_DIR / "mcl_jcv"
    if mcl_dir.exists():
        for zp in sorted(mcl_dir.glob("MCL_JCV-*.zip")):
            with zipfile.ZipFile(zp) as zf:
                yuvs = [
                    m for m in sorted(zf.namelist())
                    if "1080P/YUV_source/videoSRC" in m and m.lower().endswith(".yuv") and "__MACOSX" not in m
                ]
                for member in yuvs:
                    parts = Path(member).stem.split("_")
                    cid = f"mcl_jcv_{parts[0].lower()}"
                    fps = int(parts[-1])
                    items.append((cid, "train", ("mcl_jcv_zip", zp, member, fps)))

    # 4. UVG 7z raw 1080p 120fps YUVs (skip truncated/404 HTML files < 1 MB)
    uvg_dir = LAKE_DIR / "uvg"
    if uvg_dir.exists() and shutil.which("7z"):
        for p in sorted(uvg_dir.glob("*.7z")):
            if p.stat().st_size < MIN_UVG_ARCHIVE_BYTES:
                continue
            cid = f"uvg_{p.stem.split('_')[0].lower()}"
            items.append((cid, "test", ("uvg_7z", p)))

    return items


def _prepare_source_file(cid: str, src_desc: Any, tmp_dir: Path, max_frames: int) -> tuple[Path, list[Path]]:
    """Extract/convert a lake source into a temporary video path in tmp_dir and return cleanup paths."""
    cleanup_paths: list[Path] = []
    if not isinstance(src_desc, tuple):
        return Path(src_desc), cleanup_paths

    kind = src_desc[0]
    if kind == "y4m":
        return Path(src_desc[1]), cleanup_paths

    if kind == "inter4k_zip":
        _, zip_path, member = src_desc
        temp_mp4 = tmp_dir / f"{cid}_{Path(member).name}"
        cleanup_paths.append(temp_mp4)
        with zipfile.ZipFile(zip_path) as zf, zf.open(member) as zsrc, open(temp_mp4, "wb") as dst:
            shutil.copyfileobj(zsrc, dst)
        return temp_mp4, cleanup_paths

    if kind == "mcl_jcv_zip":
        _, zip_path, member, fps = src_desc
        raw_yuv = tmp_dir / f"{cid}_raw.yuv"
        out_y4m = tmp_dir / f"{cid}_raw.y4m"
        cleanup_paths.extend([raw_yuv, out_y4m])
        needed_bytes = max_frames * 1920 * 1080 * 3 // 2
        with zipfile.ZipFile(zip_path) as zf, zf.open(member) as zsrc:
            _copy_bounded(zsrc, raw_yuv, needed_bytes)
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "1920x1080", "-framerate", str(fps),
            "-i", str(raw_yuv), "-frames:v", str(max_frames),
            "-f", "yuv4mpegpipe", str(out_y4m),
        ], check=True)
        raw_yuv.unlink(missing_ok=True)
        return out_y4m, cleanup_paths

    if kind == "uvg_7z":
        _, archive_path = src_desc
        sub_dir = tmp_dir / f"uvg_{cid}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        cleanup_paths.append(sub_dir)
        out_y4m = tmp_dir / f"{cid}_raw.y4m"
        cleanup_paths.append(out_y4m)
        subprocess.run(["7z", "e", "-y", f"-o{sub_dir}", str(archive_path)], check=True, stdout=subprocess.DEVNULL)
        yuv_files = list(sub_dir.glob("*.yuv"))
        if not yuv_files:
            raise RuntimeError(f"No .yuv found after extracting {archive_path.name}")
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "1920x1080", "-framerate", "120",
            "-i", str(yuv_files[0]), "-frames:v", str(max_frames),
            "-f", "yuv4mpegpipe", str(out_y4m),
        ], check=True)
        shutil.rmtree(sub_dir, ignore_errors=True)
        return out_y4m, cleanup_paths

    raise ValueError(f"Unknown lake source kind: {kind}")


def _stream_key(rec: dict) -> tuple:
    return (
        rec.get("split"),
        rec.get("source_content_id"),
        rec.get("res_label"),
        rec.get("codec"),
        rec.get("mode"),
        rec.get("crf"),
    )


def ingest_one_clip(
    cid: str,
    split: str,
    src_path: Path,
    raft_model: torch.nn.Module,
    eval_records: list[dict],
    manifest_map: dict[str, dict],
    streams_out: list[dict],
    tmp_dir: Path,
    max_frames: int = 120,
) -> dict | None:
    if cid in manifest_map:
        return None

    norm_y4m = tmp_dir / f"{cid}_1080p.y4m"
    try:
        meta = normalize_clip_to_1080p_y4m(src_path, norm_y4m, max_frames=max_frames)
        if meta is None:
            return None

        if split == "train" and is_duplicate_of_eval(meta, eval_records):
            print(f"[Dedup-Skip] {cid} too close to val/test", flush=True)
            return None

        # Decode GT Y tensor once for compact GT MP4 encoding
        y_gt = decode_y_planes_uint8(norm_y4m, max_frames=max_frames, threads=2)

        # Compute compact_int8_v1 RAFT optical flow + M_valid directly on local NVMe SSD
        raft_local = ROOT / "dataset" / "raft_flow" / f"{cid}_raft.pt"
        if not raft_local.exists() or raft_local.is_symlink():
            tmp_raft = tmp_dir / f"{cid}_raft.pt"
            try:
                precompute_sequence_raft(
                    raft_model, norm_y4m, tmp_raft, max_frames=max_frames, batch_size=16, compact=True
                )
                _atomic_move_file(tmp_raft, raft_local)
            finally:
                tmp_raft.unlink(missing_ok=True)

        gt_compact_local = ROOT / "dataset" / "gt_compact" / f"gt_{cid}_{max_frames}.mp4"
        job_specs = [
            ("540p", "libx264", "vod", 26),
            ("540p", "libx264", "vod", 32),
            ("540p", "libx265", "vod", 28),
            ("540p", "libx264", "live", 25),
            ("540p", "libx265", "live", 27),
            ("720p", "libx264", "vod", 26),
            ("720p", "libx265", "vod", 28),
            ("720p", "libx264", "live", 25),
        ]

        def _run_gt_compact() -> None:
            if gt_compact_local.exists() and not gt_compact_local.is_symlink() and gt_compact_local.stat().st_size > 10240:
                return
            tmp_gt_mp4 = tmp_dir / f"gt_{cid}_{max_frames}.mp4"
            try:
                encode_gt_y_tensor_to_mp4(y_gt, tmp_gt_mp4, fps=meta["native_fps"], crf=10, keyint=8)
                _atomic_move_file(tmp_gt_mp4, gt_compact_local)
            finally:
                tmp_gt_mp4.unlink(missing_ok=True)

        def _run_encode_only(spec: tuple[str, str, str, int]) -> dict:
            res_label, codec, mode, crf = spec
            stream_id = f"{cid}_{res_label}_{codec}_{mode}_crf{crf}"
            tmp_mp4 = tmp_dir / f"{stream_id}.mp4"
            tmp_qp = tmp_mp4.with_suffix(".qp.json")
            job = {
                "stream_id": stream_id,
                "source_content_id": cid,
                "split": split,
                "is_screen_content": False,
                "res_label": res_label,
                "codec": codec,
                "mode": mode,
                "native_fps": meta["native_fps"],
                "src_w": meta["width"],
                "src_h": meta["height"],
                "src_path": str(norm_y4m),
                "out_path": str(tmp_mp4),
                "src_frames": meta["frame_count"],
                "crf": crf,
            }
            try:
                rec = encode_single_job(job)
                enc_local = ROOT / "dataset" / "encoded" / split / f"{stream_id}.mp4"
                _atomic_move_file(tmp_mp4, enc_local)
                rec["encoded_path"] = str(enc_local)
                return rec
            finally:
                tmp_mp4.unlink(missing_ok=True)
                tmp_qp.unlink(missing_ok=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=9) as enc_pool:
            gt_future = enc_pool.submit(_run_gt_compact)
            enc_futures = [enc_pool.submit(_run_encode_only, spec) for spec in job_specs]
            gt_future.result()
            enc_records = [fut.result() for fut in enc_futures]

        del y_gt
        streams_out.extend(enc_records)
        return {
            "source_content_id": cid,
            "dataset": cid.split("_")[0],
            "split": split,
            "file_path": str(ROOT / "dataset" / "raw_y4m" / f"{cid}.y4m"),
            "native_resolution": f"{meta['width']}x{meta['height']}",
            "width": meta["width"],
            "height": meta["height"],
            "native_fps": meta["native_fps"],
            "frame_count": meta["frame_count"],
            "perceptual_hash_keyframes": meta["perceptual_hash_keyframes"],
        }
    finally:
        norm_y4m.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest full GDrive lake into pure-local compact NVMe storage")
    parser.add_argument("--max-inter4k", type=int, default=1000, help="Max Inter4K clips to ingest")
    parser.add_argument("--max-frames", type=int, default=120)
    args = parser.parse_args()

    manifest_path = ROOT / "manifests" / "dataset_manifest.json"
    streams_path = ROOT / "manifests" / "streams.jsonl"
    existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    manifest_map = {m["source_content_id"]: m for m in existing_manifest}

    raw_streams = (
        [json.loads(l) for l in streams_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if streams_path.exists()
        else []
    )
    streams_by_key: dict[tuple, dict] = {_stream_key(s): s for s in raw_streams}
    initial_stream_count = len(streams_by_key)

    def _flush_manifests() -> None:
        if len(streams_by_key) < initial_stream_count:
            raise RuntimeError(
                f"Refusing to flush streams.jsonl: {len(streams_by_key)} < initial {initial_stream_count}"
            )
        atomic_write_text(manifest_path, json.dumps(list(manifest_map.values()), indent=2))
        ordered_streams = list(streams_by_key.values())
        payload = "\n".join(json.dumps(s) for s in ordered_streams) + ("\n" if ordered_streams else "")
        atomic_write_text(streams_path, payload)

    eval_records = _load_eval_records(existing_manifest, max_frames=args.max_frames)
    thumbs_loaded = sum(1 for r in eval_records if r.get("_thumbs"))
    print(f"[Ingest] Loaded {len(eval_records)} eval records ({thumbs_loaded} with thumbs) for cross-split dedup", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raft_model = raft_large(weights=Raft_Large_Weights.DEFAULT, progress=False).to(device).eval()

    tmp_dir = Path(tempfile.mkdtemp(prefix="lake_ingest_", dir="/tmp"))
    try:
        items = iter_lake_sources(tmp_dir, max_inter4k=args.max_inter4k)
        print(f"[Ingest] Found {len(items)} lake candidates (local free: {local_free_gb():.1f} GB)", flush=True)
        added = 0
        for idx, (cid, split, src_desc) in enumerate(items, 1):
            if cid in manifest_map:
                continue
            new_streams: list[dict] = []
            clip_tmp = tmp_dir / f"clip_{cid}"
            clip_tmp.mkdir(parents=True, exist_ok=True)
            try:
                src_file, _ = _prepare_source_file(cid, src_desc, clip_tmp, max_frames=args.max_frames)
                entry = ingest_one_clip(
                    cid=cid,
                    split=split,
                    src_path=src_file,
                    raft_model=raft_model,
                    eval_records=eval_records,
                    manifest_map=manifest_map,
                    streams_out=new_streams,
                    tmp_dir=clip_tmp,
                    max_frames=args.max_frames,
                )
                if entry is not None:
                    for rec in new_streams:
                        streams_by_key[_stream_key(rec)] = rec
                    manifest_map[cid] = entry
                    added += 1
                    if added % 10 == 0:
                        _flush_manifests()
                    free_gb = local_free_gb()
                    print(
                        f"[Ingest] ({idx}/{len(items)}) +{cid} | total clips={len(manifest_map)} | free={free_gb:.1f} GB",
                        flush=True,
                    )
                    if free_gb < MIN_LOCAL_FREE_GB:
                        _flush_manifests()
                        raise RuntimeError(f"Local disk free {free_gb:.2f} GB dropped below {MIN_LOCAL_FREE_GB:.1f} GB guard")
            except Exception as exc:
                print(f"[Ingest-WARN] {cid}: {exc}", flush=True)
                if "Local disk free" in str(exc):
                    raise
            finally:
                shutil.rmtree(clip_tmp, ignore_errors=True)

        _flush_manifests()
        print(
            f"[Ingest-Done] Added {added} new clips. Total manifest clips={len(manifest_map)}, streams={len(streams_by_key)}",
            flush=True,
        )
    finally:
        try:
            _flush_manifests()
        except Exception as flush_exc:
            print(f"[Ingest-WARN] Failed to flush manifests in cleanup: {flush_exc}", flush=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
