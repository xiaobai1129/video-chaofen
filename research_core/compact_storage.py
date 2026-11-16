"""Compact local storage utilities for full-lake training on NVMe SSD + /dev/shm pool.

Provides:
- Lossless-range (pc->pc) short-GOP H.264 encoding/decoding for 1080p GT luma planes (~19.5 MB/clip, ~49 dB PSNR)
- Fast slice-threaded PyAV window decoding (~16 ms LR / ~31 ms GT for 3-frame windows)
- Compact RAFT compression (270x480 per-frame int8 flow + 1-bit packbits occlusion mask, ~36.8 MB/clip)
- Non-evicting concurrency-safe /dev/shm hot Y-plane cache pool with strict free-space floors
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import threading
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F

SHM_POOL_DIR = Path("/dev/shm/chaofen_y_pool")
SHM_GT_MIN_FREE_BYTES = int(72 * 1024**3)
SHM_LR_MIN_FREE_BYTES = int(20 * 1024**3)
RAFT_COMPACT_FORMAT = "compact_int8_v1"


def encode_gt_y_tensor_to_mp4(
    y_u8: torch.Tensor,
    out_mp4: Path,
    fps: float = 30.0,
    crf: int = 10,
    keyint: int = 8,
) -> Path:
    """Encode (N, H, W) uint8 luma tensor into compact full-range short-GOP MP4 atomically."""
    y_cpu = y_u8.detach().cpu().to(torch.uint8).contiguous()
    if y_cpu.ndim != 3 or y_cpu.shape[0] < 1:
        raise ValueError(f"Expected (N, H, W) uint8 tensor, got shape={tuple(y_cpu.shape)}")
    _, h, w = y_cpu.shape

    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_name(f"{out_mp4.name}.tmp.{os.getpid()}.{threading.get_ident()}")

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "gray", "-color_range", "pc",
        "-s", f"{w}x{h}", "-framerate", f"{max(float(fps), 1.0):.4f}", "-i", "-",
        "-vf", "scale=in_range=pc:out_range=pc,format=yuvj420p",
        "-c:v", "libx264", "-preset", "veryfast", "-tune", "fastdecode",
        "-crf", str(crf),
        "-x264-params", f"keyint={keyint}:min-keyint={keyint}:scenecut=0:bframes=0:psy=0:aq-mode=1:slices=4",
        "-color_range", "pc", "-threads", "4",
        "-f", "mp4", str(tmp_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        proc.stdin.write(y_cpu.numpy().tobytes())
        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
        ret = proc.wait()
        if ret != 0 or not tmp_mp4.exists() or tmp_mp4.stat().st_size < 1024:
            err_msg = stderr_bytes.decode("utf-8", errors="ignore").strip()
            raise RuntimeError(f"ffmpeg failed encoding GT MP4 {out_mp4} (rc={ret}): {err_msg}")
        os.replace(tmp_mp4, out_mp4)
        return out_mp4
    except Exception:
        if tmp_mp4.exists():
            try:
                tmp_mp4.unlink()
            except OSError:
                pass
        raise


def decode_y_planes_uint8(video_path: Path, max_frames: int = 120, threads: int = 2) -> torch.Tensor:
    """Decode display-ordered Y-plane frames as uint8 tensor of shape (N, H, W)."""
    frames: list[torch.Tensor] = []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if threads > 0:
            stream.thread_count = threads
        for idx, frame in enumerate(container.decode(stream)):
            if idx >= max_frames:
                break
            y = frame.to_ndarray(format="gray")
            frames.append(torch.from_numpy(y.copy()))
    if not frames:
        raise RuntimeError(f"No video frames decoded from {video_path}")
    return torch.stack(frames, dim=0)


def _open_av_source(video_source: Path | str | bytes | bytearray | memoryview):
    if isinstance(video_source, (bytes, bytearray, memoryview)):
        return av.open(io.BytesIO(video_source))
    return av.open(str(video_source))


def decode_y_window_uint8(
    video_path: Path | str | bytes | bytearray | memoryview,
    t0: int,
    count: int = 3,
    threads: int = 2,
) -> torch.Tensor:
    """Decode a contiguous window of `count` Y-plane frames starting at `t0` using SLICE threading."""
    t0 = max(0, int(t0))
    count = max(1, int(count))

    if t0 > 8:
        with _open_av_source(video_path) as container:
            stream = container.streams.video[0]
            stream.thread_type = "SLICE"
            if threads > 0:
                stream.thread_count = threads
            st = int(stream.start_time) if stream.start_time is not None else 0
            tb = float(stream.time_base) if stream.time_base is not None else 0.0
            fps = float(stream.average_rate or stream.guessed_rate or 0.0)
            if tb > 0.0 and fps > 0.0:
                target_ts = st + int(round(((max(0, t0 - 1)) / fps) / tb))
                container.seek(target_ts, stream=stream, backward=True, any_frame=False)
                out: list[torch.Tensor] = []
                first_idx: int | None = None
                for frame in container.decode(stream):
                    if frame.pts is None:
                        break
                    idx = int(round((frame.pts - st) * tb * fps))
                    if first_idx is None:
                        first_idx = idx
                        if first_idx > t0:
                            break
                    if idx >= t0:
                        out.append(torch.from_numpy(frame.to_ndarray(format="gray").copy()))
                        if len(out) >= count:
                            return torch.stack(out, dim=0)

    # Sequential decode path for t0 <= 8 or seek fallback
    seq_out: list[torch.Tensor] = []
    last_frame: torch.Tensor | None = None
    with _open_av_source(video_path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "SLICE"
        if threads > 0:
            stream.thread_count = threads
        for idx, frame in enumerate(container.decode(stream)):
            if idx < t0:
                if idx >= max(0, t0 - count):
                    last_frame = torch.from_numpy(frame.to_ndarray(format="gray").copy())
                continue
            t_frame = torch.from_numpy(frame.to_ndarray(format="gray").copy())
            seq_out.append(t_frame)
            last_frame = t_frame
            if len(seq_out) >= count:
                break

    if not seq_out:
        if last_frame is not None:
            seq_out.append(last_frame)
        else:
            src_desc = f"bytes({len(video_path)})" if isinstance(video_path, (bytes, bytearray, memoryview)) else str(video_path)
            raise RuntimeError(f"Failed to decode window t0={t0}, count={count} from {src_desc}")
    while len(seq_out) < count:
        seq_out.append(seq_out[-1])
    return torch.stack(seq_out, dim=0)


def compress_raft_tensors(flow_540: torch.Tensor, valid_mask_540: torch.Tensor) -> dict:
    """Compress 540x960 RAFT flow + binary valid_mask into compact_int8_v1 (~36.8 MB/clip)."""
    fl_270 = F.interpolate(flow_540.float().cpu(), size=(270, 480), mode="bilinear", align_corners=False)
    max_abs = fl_270.abs().amax(dim=(2, 3), keepdim=True).clamp(min=1e-4)
    flow_q = (fl_270 / max_abs * 127.0).round().clamp(-127, 127).to(torch.int8).contiguous()
    flow_scale = (max_abs / 127.0).to(torch.float16).contiguous()
    mask_u8 = valid_mask_540.detach().cpu().numpy().astype(np.uint8)
    mask_packed = torch.from_numpy(np.packbits(mask_u8, axis=-1)).contiguous()
    return {
        "format": RAFT_COMPACT_FORMAT,
        "flow_q": flow_q,
        "flow_scale": flow_scale,
        "mask_packed": mask_packed,
        "mask_shape": tuple(valid_mask_540.shape),
        "base_size": (540, 960),
    }


def save_compact_raft(flow_540: torch.Tensor, valid_mask_540: torch.Tensor, out_path: Path) -> None:
    """Compress and atomically save RAFT tensors to out_path."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = compress_raft_tensors(flow_540, valid_mask_540)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def raft_num_pairs(raft_dict: dict) -> int:
    """Return number of temporal frame pairs stored in a compact or legacy RAFT dict."""
    if raft_dict.get("format") == RAFT_COMPACT_FORMAT:
        return int(raft_dict["flow_q"].shape[0])
    return int(raft_dict["flow"].shape[0])


def extract_raft_window(
    raft_dict: dict,
    t0: int,
    num_pairs: int,
    out_size: tuple[int, int],
    crop_540: tuple[int, int, int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice [t0:t0+num_pairs] from compact or legacy RAFT dict and scale to 1080p out_size."""
    if raft_dict.get("format") == RAFT_COMPACT_FORMAT:
        fq = raft_dict["flow_q"][t0 : t0 + num_pairs].float() * raft_dict["flow_scale"][t0 : t0 + num_pairs].float()
        flow_540 = F.interpolate(fq, size=(540, 960), mode="bilinear", align_corners=False)
        if crop_540 is not None:
            fy0, fx0, fh, fw = crop_540
            flow_sub = flow_540[:, :, fy0 : fy0 + fh, fx0 : fx0 + fw]
            mp = raft_dict["mask_packed"][t0 : t0 + num_pairs, :, fy0 : fy0 + fh, :].numpy()
            mask_sub = torch.from_numpy(np.unpackbits(mp, axis=-1)[..., fx0 : fx0 + fw].copy()).float()
        else:
            flow_sub = flow_540
            mp = raft_dict["mask_packed"][t0 : t0 + num_pairs].numpy()
            mask_w = int(raft_dict.get("mask_shape", (0, 1, 540, 960))[-1])
            mask_sub = torch.from_numpy(np.unpackbits(mp, axis=-1)[..., :mask_w].copy()).float()
    else:
        if crop_540 is not None:
            fy0, fx0, fh, fw = crop_540
            flow_sub = raft_dict["flow"][t0 : t0 + num_pairs, :, fy0 : fy0 + fh, fx0 : fx0 + fw].float()
            mask_sub = raft_dict["valid_mask"][t0 : t0 + num_pairs, :, fy0 : fy0 + fh, fx0 : fx0 + fw].float()
        else:
            flow_sub = raft_dict["flow"][t0 : t0 + num_pairs].float()
            mask_sub = raft_dict["valid_mask"][t0 : t0 + num_pairs].float()

    flow_hr = F.interpolate(flow_sub, size=out_size, mode="bilinear", align_corners=False) * 2.0
    mask_hr = F.interpolate(mask_sub, size=out_size, mode="nearest")
    return flow_hr, mask_hr


def maybe_cache_y_in_shm(
    video_path: Path,
    shm_file: Path,
    max_frames: int,
    min_free_bytes: int,
) -> Path | None:
    """Populate a non-evicting /dev/shm .pt tensor cache if free shm exceeds min_free_bytes."""
    if shm_file.exists():
        return shm_file
    try:
        shm_file.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(shm_file.parent).free < min_free_bytes:
            return None
        tensor = decode_y_planes_uint8(video_path, max_frames=max_frames, threads=2)
        if shutil.disk_usage(shm_file.parent).free - tensor.numel() < min_free_bytes:
            return None
        tmp_path = shm_file.with_name(f"{shm_file.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        try:
            torch.save(tensor, tmp_path)
            os.replace(tmp_path, shm_file)
            return shm_file
        except OSError:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            return None
    except OSError:
        return None


_BIT_SHIFTS_CUDA: dict[int, torch.Tensor] = {}


def _get_bit_shifts(device: torch.device) -> torch.Tensor:
    """Return cached MSB-first uint8 bit shift vector matching np.unpackbits."""
    dev_idx = device.index if device.index is not None else -1
    t = _BIT_SHIFTS_CUDA.get(dev_idx)
    if t is None or t.device != device:
        t = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.uint8, device=device)
        _BIT_SHIFTS_CUDA[dev_idx] = t
    return t


def extract_raft_batch_gpu(
    raft_cache: dict[str, dict],
    cids: list[str] | tuple[str, ...],
    t0s: torch.Tensor | list[int],
    fy0s: torch.Tensor | list[int],
    fx0s: torch.Tensor | list[int],
    crop_540_hw: tuple[int, int],
    num_pairs: int,
    out_size: tuple[int, int],
    device: torch.device,
    chunk_size: int = 112,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched GPU extraction for compact RAFT dicts matching extract_raft_window."""
    bsz = len(cids)
    fh, fw = int(crop_540_hw[0]), int(crop_540_hw[1])
    oh, ow = int(out_size[0]), int(out_size[1])
    flow_out = torch.zeros((bsz, num_pairs, 2, oh, ow), dtype=torch.float32, device=device)
    mask_out = torch.ones((bsz, num_pairs, 1, oh, ow), dtype=torch.float32, device=device)

    t0_list = t0s.tolist() if isinstance(t0s, torch.Tensor) else [int(v) for v in t0s]
    fy0_t = fy0s.to(device=device, dtype=torch.long) if isinstance(fy0s, torch.Tensor) else torch.tensor(fy0s, dtype=torch.long, device=device)
    fx0_t = fx0s.to(device=device, dtype=torch.long) if isinstance(fx0s, torch.Tensor) else torch.tensor(fx0s, dtype=torch.long, device=device)
    fy0_list = fy0_t.tolist()
    fx0_list = fx0_t.tolist()

    compact_indices: list[int] = []
    for idx, cid in enumerate(cids):
        rd = raft_cache.get(cid)
        if rd is None:
            continue
        t0 = t0_list[idx]
        if rd.get("format") == RAFT_COMPACT_FORMAT:
            if t0 + num_pairs <= int(rd["flow_q"].shape[0]):
                compact_indices.append(idx)
        else:
            if t0 + num_pairs <= int(rd["flow"].shape[0]):
                fy0, fx0 = fy0_list[idx], fx0_list[idx]
                f_hr, m_hr = extract_raft_window(
                    rd,
                    t0=t0,
                    num_pairs=num_pairs,
                    out_size=out_size,
                    crop_540=(fy0, fx0, fh, fw),
                )
                flow_out[idx] = f_hr.to(device=device, non_blocking=True)
                mask_out[idx] = m_hr.to(device=device, non_blocking=True)

    if not compact_indices:
        return flow_out, mask_out

    shifts = _get_bit_shifts(device)
    fy_off = torch.arange(fh, dtype=torch.long, device=device)
    fx_off = torch.arange(fw, dtype=torch.long, device=device)

    for start in range(0, len(compact_indices), max(1, chunk_size)):
        sub_ids = compact_indices[start : start + max(1, chunk_size)]
        m = len(sub_ids)
        fq_list = []
        fs_list = []
        mp_list = []
        for b_i in sub_ids:
            rd = raft_cache[cids[b_i]]
            t0 = t0_list[b_i]
            fy0 = fy0_list[b_i]
            fq_list.append(rd["flow_q"][t0 : t0 + num_pairs])
            fs_list.append(rd["flow_scale"][t0 : t0 + num_pairs])
            mp_list.append(rd["mask_packed"][t0 : t0 + num_pairs, :, fy0 : fy0 + fh, :])

        fq_c = torch.stack(fq_list, dim=0)
        fs_c = torch.stack(fs_list, dim=0)
        fq_flat = fq_c.reshape(m * num_pairs, *fq_c.shape[2:]).float() * fs_c.reshape(m * num_pairs, *fs_c.shape[2:]).float()
        flow_540 = F.interpolate(fq_flat, size=(540, 960), mode="bilinear", align_corners=False).view(m, num_pairs, 2, 540, 960)

        idx_t = torch.tensor(sub_ids, dtype=torch.long, device=device)
        m_idx = torch.arange(m, dtype=torch.long, device=device)[:, None, None]
        iy = fy0_t[idx_t][:, None, None] + fy_off[None, :, None]
        ix = fx0_t[idx_t][:, None, None] + fx_off[None, None, :]
        flow_sub = flow_540[m_idx, :, :, iy, ix].permute(0, 3, 4, 1, 2).contiguous().reshape(m * num_pairs, 2, fh, fw)
        flow_hr = F.interpolate(flow_sub, size=out_size, mode="bilinear", align_corners=False) * 2.0
        flow_out[idx_t] = flow_hr.view(m, num_pairs, 2, oh, ow)

        mp_c = torch.stack(mp_list, dim=0)
        unpacked = ((mp_c.unsqueeze(-1) >> shifts) & 1).reshape(m, num_pairs, 1, fh, mp_c.shape[-1] * 8)
        m_1d = torch.arange(m, dtype=torch.long, device=device)[:, None]
        ix_m = fx0_t[idx_t][:, None] + fx_off[None, :]
        mask_sub = unpacked[m_1d, :, :, :, ix_m].permute(0, 2, 3, 4, 1).contiguous().reshape(m * num_pairs, 1, fh, fw).float()
        mask_hr = F.interpolate(mask_sub, size=out_size, mode="nearest")
        mask_out[idx_t] = mask_hr.view(m, num_pairs, 1, oh, ow)

    return flow_out, mask_out
