"""High-speed PyTorch Dataset for CodecSR-Client (VOD + Live VBV, x2 & x1.5).

Supports compact local NVMe storage (encoded LR MP4 + full-range short-GOP GT MP4 +
compact_int8_v1 RAFT) accelerated by a non-evicting /dev/shm mmap tensor pool, as well
as legacy lossless uint8 .pt caches (e.g., for val evaluation).
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from research_core.compact_storage import (
    SHM_GT_MIN_FREE_BYTES,
    SHM_LR_MIN_FREE_BYTES,
    SHM_POOL_DIR,
    decode_y_planes_uint8,
    decode_y_window_uint8,
    extract_raft_window,
    maybe_cache_y_in_shm,
    raft_num_pairs,
)

__all__ = ["CodecSRClipDataset", "decode_y_planes_uint8", "encode_stream_prior_5d", "worker_init_fn"]


def encode_stream_prior_5d(s: dict[str, Any], drop: bool = False) -> list[float]:
    """Build collision-free 5D segment prior [qp_norm, codec_id, is_live_vbv, log_bpp_norm, has_prior]."""
    w = max(1, int(s.get("width", 960)))
    h = max(1, int(s.get("height", 540)))
    fps = max(1.0, float(s.get("native_fps", 30.0)))
    kbps = max(1.0, float(s.get("es_bitrate_kbps", 800.0)))
    bpp = (kbps * 1000.0) / (w * h * fps)
    log_bpp_norm = float(min(1.0, max(0.0, (math.log10(max(bpp, 1e-4)) + 2.5) / 2.0)))
    if drop:
        return [0.0, 0.0, 0.0, log_bpp_norm, 0.0]
    qp_norm = float(s["segment_qp_mean"]) / 51.0
    codec_id = float(s["codec_id"])
    is_live_vbv = 1.0 if s.get("mode") == "live" else 0.0
    return [qp_norm, codec_id, is_live_vbv, log_bpp_norm, 1.0]


def worker_init_fn(worker_id: int) -> None:
    """Seed Python and NumPy RNGs independently per DataLoader worker."""
    seed = int(torch.initial_seed() % (2**32))
    random.seed(seed)
    np.random.seed(seed)


class CodecSRClipDataset(Dataset):
    """Random/sequential clip dataset returning T-frame LR/HR Y-plane crops, prior, and RAFT flow."""

    def __init__(
        self,
        streams_jsonl: Path | Sequence[Path],
        manifest_json: Path,
        raft_dir: Path,
        split: str = "train",
        res_label: str = "540p",
        clip_len: int = 3,
        lr_patch: int = 128,
        max_frames: int = 120,
        samples_per_epoch: int = 2000,
        prior_dropout: float = 0.15,
        cache_dir: Path | None = None,
        prefer_local_cache: bool = True,
        gt_compact_dir: Path | None = None,
        shm_pool_dir: Path | None = SHM_POOL_DIR,
        return_uint8_compact: bool = False,
        skip_raft: bool = False,
        skip_gt_cids: set[str] | None = None,
        decode_threads: int = 2,
        prior_dim: int = 5,
    ):
        super().__init__()
        self.split = split
        self.res_label = res_label
        self.scale = 2.0 if res_label == "540p" else 1.5
        self.clip_len = clip_len
        self.lr_patch = lr_patch
        self.hr_patch = int(round(lr_patch * self.scale))
        self.max_frames = max_frames
        self.samples_per_epoch = samples_per_epoch
        self.prior_dropout = prior_dropout if split == "train" else 0.0
        self.return_uint8_compact = bool(return_uint8_compact)
        self.skip_raft = bool(skip_raft)
        self.skip_gt_cids = set(skip_gt_cids) if skip_gt_cids is not None else set()
        self.decode_threads = max(1, int(decode_threads))
        self.prior_dim = int(prior_dim)

        manifest = {m["source_content_id"]: m for m in json.loads(manifest_json.read_text(encoding="utf-8"))}
        jsonl_paths = [streams_jsonl] if isinstance(streams_jsonl, (str, Path)) else list(streams_jsonl)
        all_streams: list[dict] = []
        seen_keys: set[tuple] = set()
        for jp in jsonl_paths:
            jp = Path(jp)
            if not jp.exists():
                continue
            for line in jp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                dedup_key = (
                    rec.get("split"),
                    rec.get("source_content_id"),
                    rec.get("res_label"),
                    rec.get("codec"),
                    rec.get("mode"),
                    rec.get("crf"),
                )
                if dedup_key not in seen_keys:
                    seen_keys.add(dedup_key)
                    all_streams.append(rec)

        candidate_streams = [
            s for s in all_streams
            if s["split"] == split and s["res_label"] == res_label
        ]
        if not candidate_streams:
            raise RuntimeError(f"No streams found for split={split}, res={res_label}")

        if cache_dir is None:
            cache_dir = Path("/root/workspace/video-chaofen/dataset/y_cache")
        if gt_compact_dir is None:
            gt_compact_dir = cache_dir.parent / "gt_compact"
        self.shm_pool_dir = Path(shm_pool_dir) if shm_pool_dir is not None else None

        self.gt_sources: dict[str, tuple[str, Path]] = {}
        self.lr_sources: dict[str, tuple[str, Path]] = {}
        self.raft_paths: dict[str, Path] = {}
        self.stream_max_frames: dict[str, int] = {}
        self._mmap_cache: dict[str, torch.Tensor | dict] = {}

        missing_cids: set[str] = set()
        local_streams: list[dict] = []
        valid_streams: list[dict] = []
        skipped_missing = 0

        for s in candidate_streams:
            cid = s["source_content_id"]
            if cid in missing_cids:
                skipped_missing += 1
                continue

            if cid not in self.gt_sources:
                pt_gt = cache_dir / f"gt_{cid}_{max_frames}.pt"
                mp4_gt = gt_compact_dir / f"gt_{cid}_{max_frames}.mp4"
                raw_gt = Path(manifest[cid]["file_path"]) if cid in manifest else None

                if pt_gt.exists():
                    self.gt_sources[cid] = ("pt", pt_gt)
                elif mp4_gt.exists():
                    self.gt_sources[cid] = ("video", mp4_gt)
                elif raw_gt is not None and raw_gt.exists():
                    self.gt_sources[cid] = ("video", raw_gt)
                else:
                    missing_cids.add(cid)
                    skipped_missing += 1
                    continue

                raft_p = raft_dir / f"{cid}_raft.pt"
                if raft_p.exists():
                    self.raft_paths[cid] = raft_p

            enc_p = Path(s["encoded_path"])
            key = str(enc_p)
            if key not in self.lr_sources:
                pt_lr = cache_dir / f"lr_{enc_p.stem}_{max_frames}.pt"
                if pt_lr.exists():
                    self.lr_sources[key] = ("pt", pt_lr)
                elif enc_p.exists():
                    self.lr_sources[key] = ("video", enc_p)
                else:
                    skipped_missing += 1
                    continue

            m_frames = int(manifest[cid]["frame_count"]) if cid in manifest and "frame_count" in manifest[cid] else max_frames
            s_frames = int(s.get("frame_count", m_frames))
            self.stream_max_frames[key] = max(self.clip_len, min(s_frames, m_frames, max_frames))

            _, gt_p = self.gt_sources[cid]
            _, lr_p = self.lr_sources[key]
            raft_p = self.raft_paths.get(cid)
            is_local = (
                not gt_p.is_symlink()
                and not lr_p.is_symlink()
                and (raft_p is None or not raft_p.is_symlink())
            )
            valid_streams.append(s)
            if is_local:
                local_streams.append(s)

        if not valid_streams:
            raise RuntimeError(f"No valid cached streams found for split={split}, res={res_label}")

        if prefer_local_cache and split == "train" and local_streams:
            self.streams = local_streams
        else:
            self.streams = valid_streams

        n_cids = len({s["source_content_id"] for s in self.streams})
        tot_cids = len({s["source_content_id"] for s in valid_streams})
        print(
            f"[Dataset] split={split} res={res_label}: selected {len(self.streams)}/{len(valid_streams)} streams "
            f"({n_cids}/{tot_cids} clips, local_only={prefer_local_cache and split == 'train' and bool(local_streams)}, "
            f"skipped_missing={skipped_missing})",
            flush=True,
        )

    def _get_mmap(self, path: Path) -> torch.Tensor | dict:
        k = str(path)
        if k not in self._mmap_cache:
            # mmap=True shares OS page cache across all MPS processes & DataLoader workers (near-zero RSS)
            self._mmap_cache[k] = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        return self._mmap_cache[k]

    def _read_clip_window(
        self,
        kind: str,
        path: Path,
        shm_name: str,
        t0: int,
        count: int,
        min_free_bytes: int,
        allow_shm_write: bool = True,
    ) -> torch.Tensor:
        pt_path: Path | None = None
        if kind == "pt":
            pt_path = path
        elif self.shm_pool_dir is not None:
            shm_file = self.shm_pool_dir / shm_name
            if shm_file.exists():
                pt_path = shm_file
            elif self.split == "train" and allow_shm_write:
                pt_path = maybe_cache_y_in_shm(
                    path,
                    shm_file,
                    max_frames=self.max_frames,
                    min_free_bytes=min_free_bytes,
                )

        if pt_path is not None:
            vid = self._get_mmap(pt_path)
            eff_t0 = min(t0, max(0, int(vid.shape[0]) - count))
            win = vid[eff_t0 : eff_t0 + count]
            if win.shape[0] < count:
                pad = win[-1:].repeat(count - win.shape[0], 1, 1)
                win = torch.cat([win, pad], dim=0)
            return win

        return decode_y_window_uint8(path, t0=t0, count=count, threads=self.decode_threads)

    def __len__(self) -> int:
        return self.samples_per_epoch if self.split == "train" else len(self.streams)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self.split == "train":
            s = self.streams[idx % len(self.streams)]
        else:
            s = self.streams[idx]

        cid = s["source_content_id"]
        enc_key = s["encoded_path"]
        lr_kind, lr_path = self.lr_sources[enc_key]
        gt_kind, gt_path = self.gt_sources[cid]
        n_frames = self.stream_max_frames[enc_key]

        if self.split == "train":
            t0 = random.randint(0, max(0, n_frames - self.clip_len))
        else:
            t0 = min(10, max(0, n_frames - self.clip_len))

        lr_win = self._read_clip_window(
            lr_kind,
            lr_path,
            f"lr_{Path(enc_key).stem}_{self.max_frames}.pt",
            t0=t0,
            count=self.clip_len,
            min_free_bytes=SHM_LR_MIN_FREE_BYTES,
        )
        gt_in_vram = (self.split == "train") and (cid in self.skip_gt_cids)
        if not gt_in_vram:
            gt_win = self._read_clip_window(
                gt_kind,
                gt_path,
                f"gt_{cid}_{self.max_frames}.pt",
                t0=t0,
                count=self.clip_len,
                min_free_bytes=SHM_GT_MIN_FREE_BYTES,
                allow_shm_write=(len(self.skip_gt_cids) == 0),
            )
        else:
            gt_win = None

        num_pairs = self.clip_len - 1
        raft = None
        if not self.skip_raft and cid in self.raft_paths:
            raft = self._get_mmap(self.raft_paths[cid])

        if self.split == "train":
            lr_h, lr_w = lr_win.shape[-2:]
            # Align crop coordinates to Modulo-8 coding macroblock grid (Idea #014)
            step = 8
            y0 = random.randrange(0, max(1, lr_h - self.lr_patch + 1), step)
            x0 = random.randrange(0, max(1, lr_w - self.lr_patch + 1), step)
            hy0 = int(round(y0 * self.scale))
            hx0 = int(round(x0 * self.scale))

            lr_u8 = lr_win[:, y0 : y0 + self.lr_patch, x0 : x0 + self.lr_patch].unsqueeze(1).contiguous()
            if gt_win is not None:
                gt_u8 = gt_win[:, hy0 : hy0 + self.hr_patch, hx0 : hx0 + self.hr_patch].unsqueeze(1).contiguous()
            else:
                gt_u8 = torch.zeros((self.clip_len, 1, self.hr_patch, self.hr_patch), dtype=torch.uint8)

            # Segment-level prior with collision-free dropout (Idea #003)
            dropped = random.random() < self.prior_dropout
            if self.prior_dim <= 2:
                if dropped:
                    prior = torch.tensor([0.5, 0.0], dtype=torch.float32)
                else:
                    prior = torch.tensor([float(s["segment_qp_mean"]) / 51.0, float(s["codec_id"])], dtype=torch.float32)
            else:
                prior = torch.tensor(encode_stream_prior_5d(s, drop=dropped), dtype=torch.float32)

            if self.return_uint8_compact:
                out_compact: dict[str, torch.Tensor | str | int | bool] = {
                    "lr_u8": lr_u8,
                    "gt_u8": gt_u8,
                    "gt_in_vram": gt_in_vram,
                    "t0": int(t0),
                    "hy0": int(hy0),
                    "hx0": int(hx0),
                    "cid": cid,
                    "prior": prior,
                }
                if not self.skip_raft:
                    if raft is not None and t0 + num_pairs <= raft_num_pairs(raft):
                        crop_540 = (hy0 // 2, hx0 // 2, self.hr_patch // 2, self.hr_patch // 2)
                        flow_hr, mask_hr = extract_raft_window(
                            raft,
                            t0=t0,
                            num_pairs=num_pairs,
                            out_size=(self.hr_patch, self.hr_patch),
                            crop_540=crop_540,
                        )
                    else:
                        flow_hr = torch.zeros(num_pairs, 2, self.hr_patch, self.hr_patch)
                        mask_hr = torch.ones(num_pairs, 1, self.hr_patch, self.hr_patch)
                    out_compact["flow"] = flow_hr
                    out_compact["valid_mask"] = mask_hr
                return out_compact

            lr_clip = lr_u8.float() / 255.0
            gt_clip = gt_u8.float() / 255.0
            crop_540 = (hy0 // 2, hx0 // 2, self.hr_patch // 2, self.hr_patch // 2)
            out_hw = (self.hr_patch, self.hr_patch)
        else:
            lr_clip = lr_win.unsqueeze(1).float() / 255.0
            gt_clip = gt_win.unsqueeze(1).float() / 255.0
            crop_540 = None
            out_hw = (int(gt_clip.shape[-2]), int(gt_clip.shape[-1]))

            # Segment-level prior with collision-free dropout (Idea #003)
            dropped = random.random() < self.prior_dropout
            if self.prior_dim <= 2:
                if dropped:
                    prior = torch.tensor([0.5, 0.0], dtype=torch.float32)
                else:
                    prior = torch.tensor([float(s["segment_qp_mean"]) / 51.0, float(s["codec_id"])], dtype=torch.float32)
            else:
                prior = torch.tensor(encode_stream_prior_5d(s, drop=dropped), dtype=torch.float32)

        if not self.skip_raft and raft is not None and t0 + num_pairs <= raft_num_pairs(raft):
            flow_hr, mask_hr = extract_raft_window(
                raft,
                t0=t0,
                num_pairs=num_pairs,
                out_size=out_hw,
                crop_540=crop_540,
            )
        else:
            flow_hr = torch.zeros(num_pairs, 2, *out_hw)
            mask_hr = torch.ones(num_pairs, 1, *out_hw)

        return {
            "lr": lr_clip,
            "gt": gt_clip,
            "flow": flow_hr,
            "valid_mask": mask_hr,
            "prior": prior,
            "cid": cid,
            "crf": s["crf"],
            "mode": s["mode"],
            "codec": s["codec"],
            "es_bitrate_kbps": s["es_bitrate_kbps"],
        }
