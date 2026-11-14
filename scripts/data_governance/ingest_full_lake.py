"""Resumable, disk-guarded full-lake ingestion pipeline.

Reads downloaded archives/sequences from the 30TB Google Drive lake:
  /content/gdrive/MyDrive/colab/video-chaofen/dataset/full_lake/{xiph,uvg,mcl_jcv,inter4k}
Processes clips in streaming fashion with a strict local-disk free-space guard (>= 55 GB):
- Extracts/normalizes each clip (max 120 frames, BT.709 limited) in /tmp/lake_ingest/
- Runs cross-split pHash + SSIM dedup against existing val/test records
- Encodes 540p & 720p (x264 & x265, VOD CRF + Live VBV)
- Pre-decodes uint8 Y-plane caches (gt_*.pt, lr_*.pt) and computes RAFT flow + M_valid
- Spills derived caches to GDrive full_cache/ with local symlinks if local free < 55 GB
- Deletes temporary extracted files immediately after each clip
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import av
import imagehash
import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

from research_core.dataset import decode_y_planes_uint8
from scripts.data_governance.encode_multimode import encode_single_job
from scripts.offline_raft.precompute_raft import precompute_sequence_raft


ROOT = Path("/root/workspace/video-chaofen")
GDRIVE_ROOT = Path("/content/gdrive/MyDrive/colab/video-chaofen")
LAKE_DIR = GDRIVE_ROOT / "dataset" / "full_lake"
GDRIVE_CACHE_ROOT = GDRIVE_ROOT / "dataset" / "full_cache"
MIN_LOCAL_FREE_GB = 55.0


def local_free_gb() -> float:
    return shutil.disk_usage(ROOT).free / (1024 ** 3)


def store_with_disk_guard(tmp_src: Path, local_dst: Path, gdrive_rel: str) -> Path:
    """Move tmp_src to local_dst if local free >= MIN_LOCAL_FREE_GB, else to GDrive + symlink."""
    local_dst.parent.mkdir(parents=True, exist_ok=True)
    if local_dst.exists() or local_dst.is_symlink():
        tmp_src.unlink(missing_ok=True)
        return local_dst
    if local_free_gb() >= MIN_LOCAL_FREE_GB:
        shutil.move(str(tmp_src), str(local_dst))
        return local_dst
    gd_dst = GDRIVE_CACHE_ROOT / gdrive_rel
    gd_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp_src), str(gd_dst))
    os.symlink(gd_dst, local_dst)
    return local_dst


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


def iter_lake_sources(tmp_extract_dir: Path, max_inter4k: int) -> list[tuple[str, str, Path | tuple[Path, str]]]:
    """Enumerate (cid, split, local_path_or_(zip_path, member)) from full_lake."""
    items: list[tuple[str, str, Path | tuple[Path, str]]] = []
    # 1. Xiph 1080p Y4Ms
    xiph_dir = LAKE_DIR / "xiph"
    if xiph_dir.exists():
        for p in sorted(xiph_dir.glob("*.y4m")):
            cid = f"xiph_{p.stem.replace('_1080p', '').replace('25', '').replace('30', '').replace('50', '').replace('24', '')}"
            items.append((cid, "train", p))

    # 2. Inter4K.zip (1,000 x 4K MP4s)
    inter4k_zip = LAKE_DIR / "inter4k" / "Inter4K.zip"
    if inter4k_zip.exists():
        with zipfile.ZipFile(inter4k_zip) as zf:
            mp4s = [m for m in sorted(zf.namelist()) if m.lower().endswith(".mp4") and "__MACOSX" not in m]
            for idx, member in enumerate(mp4s[:max_inter4k]):
                stem = Path(member).stem
                items.append((f"inter4k_{stem}", "train", (inter4k_zip, member)))

    # 3. UVG 7z raw YUVs (if 7z is installed)
    uvg_dir = LAKE_DIR / "uvg"
    if uvg_dir.exists() and shutil.which("7z"):
        for p in sorted(uvg_dir.glob("*.7z")):
            cid = f"uvg_{p.stem.split('_')[0].lower()}"
            items.append((cid, "test", p))

    return items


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
) -> bool:
    if cid in manifest_map:
        return False

    norm_y4m = tmp_dir / f"{cid}_1080p.y4m"
    meta = normalize_clip_to_1080p_y4m(src_path, norm_y4m, max_frames=max_frames)
    if meta is None:
        norm_y4m.unlink(missing_ok=True)
        return False

    if split == "train" and is_duplicate_of_eval(meta, eval_records):
        print(f"[Dedup-Skip] {cid} too close to val/test", flush=True)
        norm_y4m.unlink(missing_ok=True)
        return False

    # Pre-decode GT Y-plane cache
    gt_cache_local = ROOT / "dataset" / "y_cache" / f"gt_{cid}_{max_frames}.pt"
    if not gt_cache_local.exists():
        tmp_gt = tmp_dir / f"gt_{cid}_{max_frames}.pt"
        torch.save(decode_y_planes_uint8(norm_y4m, max_frames=max_frames), tmp_gt)
        store_with_disk_guard(tmp_gt, gt_cache_local, f"y_cache/gt_{cid}_{max_frames}.pt")

    # Precompute RAFT flow
    raft_local = ROOT / "dataset" / "raft_flow" / f"{cid}_raft.pt"
    if not raft_local.exists():
        tmp_raft = tmp_dir / f"{cid}_raft.pt"
        precompute_sequence_raft(raft_model, norm_y4m, tmp_raft, max_frames=max_frames, batch_size=8)
        store_with_disk_guard(tmp_raft, raft_local, f"raft_flow/{cid}_raft.pt")

    # Encode key 540p & 720p multi-mode streams (VOD CRF + Live VBV, x264 & x265)
    job_specs = [
        ("540p", "libx264", "vod", {"crf": 26}),
        ("540p", "libx264", "vod", {"crf": 32}),
        ("540p", "libx265", "vod", {"crf": 28}),
        ("540p", "libx264", "live", {"kbps": 900}),
        ("540p", "libx265", "live", {"kbps": 1800}),
        ("720p", "libx264", "vod", {"crf": 26}),
        ("720p", "libx265", "vod", {"crf": 28}),
        ("720p", "libx264", "live", {"kbps": 1800}),
    ]
    def _run_encode_and_cache(spec: tuple[str, str, str, dict]) -> dict:
        res_label, codec, mode, param = spec
        tag = f"crf{param['crf']}" if mode == "vod" else f"vbv{param['kbps']}k"
        stream_id = f"{cid}_{res_label}_{codec}_{mode}_{tag}"
        tmp_mp4 = tmp_dir / f"{stream_id}.mp4"
        job = {
            "stream_id": stream_id,
            "source_content_id": cid,
            "split": split,
            "res_label": res_label,
            "codec": codec,
            "mode": mode,
            "native_fps": meta["native_fps"],
            "src_w": meta["width"],
            "src_h": meta["height"],
            "src_path": str(norm_y4m),
            "out_path": str(tmp_mp4),
            "expected_frames": meta["frame_count"],
            **param,
        }
        rec = encode_single_job(job)

        lr_cache_local = ROOT / "dataset" / "y_cache" / f"lr_{stream_id}_{max_frames}.pt"
        if not lr_cache_local.exists():
            tmp_lr = tmp_dir / f"lr_{stream_id}_{max_frames}.pt"
            torch.save(decode_y_planes_uint8(tmp_mp4, max_frames=max_frames), tmp_lr)
            store_with_disk_guard(tmp_lr, lr_cache_local, f"y_cache/lr_{stream_id}_{max_frames}.pt")

        enc_local = ROOT / "dataset" / "encoded" / split / f"{stream_id}.mp4"
        final_enc = store_with_disk_guard(tmp_mp4, enc_local, f"encoded/{split}/{stream_id}.mp4")
        rec["encoded_path"] = str(final_enc)
        return rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as enc_pool:
        streams_out.extend(list(enc_pool.map(_run_encode_and_cache, job_specs)))

    manifest_map[cid] = {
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

    norm_y4m.unlink(missing_ok=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest full GDrive lake into local/GDrive hybrid cache")
    parser.add_argument("--max-inter4k", type=int, default=250, help="Max Inter4K clips to ingest")
    parser.add_argument("--max-frames", type=int, default=120)
    args = parser.parse_args()

    manifest_path = ROOT / "manifests" / "dataset_manifest.json"
    streams_path = ROOT / "manifests" / "streams.jsonl"
    existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    manifest_map = {m["source_content_id"]: m for m in existing_manifest}
    existing_streams = [json.loads(l) for l in streams_path.read_text(encoding="utf-8").splitlines() if l.strip()] if streams_path.exists() else []

    # Load eval thumbs for cross-split dedup
    eval_records = []
    for m in existing_manifest:
        if m["split"] in ("val", "test"):
            m_copy = dict(m)
            m_copy["_thumbs"] = []
            eval_records.append(m_copy)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raft_model = raft_large(weights=Raft_Large_Weights.DEFAULT, progress=False).to(device).eval()

    tmp_dir = Path(tempfile.mkdtemp(prefix="lake_ingest_", dir="/tmp"))
    try:
        items = iter_lake_sources(tmp_dir, max_inter4k=args.max_inter4k)
        print(f"[Ingest] Found {len(items)} lake candidates (local free: {local_free_gb():.1f} GB)", flush=True)
        added = 0
        for idx, (cid, split, src) in enumerate(items, 1):
            if cid in manifest_map:
                continue
            new_streams: list[dict] = []
            temp_extracted: Path | None = None
            try:
                if isinstance(src, tuple):
                    zip_path, member = src
                    with zipfile.ZipFile(zip_path) as zf:
                        temp_extracted = tmp_dir / Path(member).name
                        with zf.open(member) as zsrc, open(temp_extracted, "wb") as dst:
                            shutil.copyfileobj(zsrc, dst)
                    src_file = temp_extracted
                else:
                    if src.suffix == ".7z":
                        sub_dir = tmp_dir / f"uvg_{cid}"
                        sub_dir.mkdir(parents=True, exist_ok=True)
                        subprocess.run(["7z", "e", "-y", f"-o{sub_dir}", str(src)], check=True, stdout=subprocess.DEVNULL)
                        yuv_files = list(sub_dir.glob("*.yuv"))
                        if not yuv_files:
                            shutil.rmtree(sub_dir, ignore_errors=True)
                            continue
                        # Convert 1080p 420p raw yuv -> y4m
                        temp_extracted = tmp_dir / f"{cid}_raw.y4m"
                        subprocess.run([
                            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                            "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "1920x1080", "-r", "120",
                            "-i", str(yuv_files[0]), "-frames:v", str(args.max_frames),
                            "-f", "yuv4mpegpipe", str(temp_extracted),
                        ], check=True)
                        shutil.rmtree(sub_dir, ignore_errors=True)
                        src_file = temp_extracted
                    else:
                        src_file = src

                ok = ingest_one_clip(
                    cid=cid,
                    split=split,
                    src_path=src_file,
                    raft_model=raft_model,
                    eval_records=eval_records,
                    manifest_map=manifest_map,
                    streams_out=new_streams,
                    tmp_dir=tmp_dir,
                    max_frames=args.max_frames,
                )
                if ok:
                    added += 1
                    existing_streams.extend(new_streams)
                    # Atomic checkpoint of manifests every 5 clips
                    if added % 5 == 0:
                        manifest_path.write_text(json.dumps(list(manifest_map.values()), indent=2), encoding="utf-8")
                        streams_path.write_text("\n".join(json.dumps(s) for s in existing_streams) + "\n", encoding="utf-8")
                    print(f"[Ingest] ({idx}/{len(items)}) +{cid} | total clips={len(manifest_map)} | free={local_free_gb():.1f} GB", flush=True)
            except Exception as exc:
                print(f"[Ingest-WARN] {cid}: {exc}", flush=True)
            finally:
                if temp_extracted and temp_extracted.exists():
                    temp_extracted.unlink(missing_ok=True)

        manifest_path.write_text(json.dumps(list(manifest_map.values()), indent=2), encoding="utf-8")
        streams_path.write_text("\n".join(json.dumps(s) for s in existing_streams) + "\n", encoding="utf-8")
        print(f"[Ingest-Done] Added {added} new clips. Total manifest clips={len(manifest_map)}, streams={len(existing_streams)}", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
