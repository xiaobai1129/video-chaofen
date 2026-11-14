"""High-speed PyTorch Dataset for CodecSR-Client (VOD + Live VBV, x2 & x1.5).

Pre-decodes or caches display-ordered (PTS-ordered) Y-planes in uint8 to local RAM/disk
so RTX PRO 6000 training is never bottlenecked by software video decoding.
Supports:
- Short temporal windows (T=3) for occlusion-masked L_temporal
- Precomputed RAFT flow & M_valid (scaled cleanly from 540p base_size to 1080p)
- Segment-level QP + codec_id prior with 15% training dropout (Section 4.3)
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import av
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def decode_y_planes_uint8(video_path: Path, max_frames: int = 120) -> torch.Tensor:
    """Decode display-ordered Y-plane frames as uint8 tensor of shape (N, H, W)."""
    frames = []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        for idx, frame in enumerate(container.decode(stream)):
            if idx >= max_frames:
                break
            y = frame.to_ndarray(format="gray")
            frames.append(torch.from_numpy(y.copy()))
    return torch.stack(frames, dim=0)


class CodecSRClipDataset(Dataset):
    """Random/sequential clip dataset returning T-frame LR/HR Y-plane crops, prior, and RAFT flow."""

    def __init__(
        self,
        streams_jsonl: Path,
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

        manifest = {m["source_content_id"]: m for m in json.loads(manifest_json.read_text(encoding="utf-8"))}
        all_streams = [json.loads(line) for line in streams_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.streams = [
            s for s in all_streams
            if s["split"] == split and s["res_label"] == res_label
        ]
        if not self.streams:
            raise RuntimeError(f"No streams found for split={split}, res={res_label}")

        self.gt_paths: dict[str, Path] = {}
        self.lr_paths: dict[str, Path] = {}
        self.raft_paths: dict[str, Path] = {}
        self._mmap_cache: dict[str, torch.Tensor | dict] = {}

        if cache_dir is None:
            cache_dir = Path("/root/workspace/video-chaofen/dataset/y_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)

        # Build .pt Y-plane caches on disk if missing, but store only Paths (mmap-loaded on demand)
        cids = sorted({s["source_content_id"] for s in self.streams})
        for cid in cids:
            gt_cache_file = cache_dir / f"gt_{cid}_{max_frames}.pt"
            if not gt_cache_file.exists():
                y_gt = decode_y_planes_uint8(Path(manifest[cid]["file_path"]), max_frames=max_frames)
                tmp_f = gt_cache_file.with_suffix(".pt.tmp")
                torch.save(y_gt, tmp_f)
                tmp_f.replace(gt_cache_file)
            self.gt_paths[cid] = gt_cache_file

            raft_p = raft_dir / f"{cid}_raft.pt"
            if raft_p.exists():
                self.raft_paths[cid] = raft_p

        for s in self.streams:
            enc_p = Path(s["encoded_path"])
            key = str(enc_p)
            lr_cache_file = cache_dir / f"lr_{enc_p.stem}_{max_frames}.pt"
            if not lr_cache_file.exists():
                y_lr = decode_y_planes_uint8(enc_p, max_frames=max_frames)
                tmp_f = lr_cache_file.with_suffix(".pt.tmp")
                torch.save(y_lr, tmp_f)
                tmp_f.replace(lr_cache_file)
            self.lr_paths[key] = lr_cache_file

    def _get_mmap(self, path: Path) -> torch.Tensor | dict:
        k = str(path)
        if k not in self._mmap_cache:
            # mmap=True shares OS page cache across all MPS processes & DataLoader workers (near-zero RSS)
            self._mmap_cache[k] = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        return self._mmap_cache[k]

    def __len__(self) -> int:
        return self.samples_per_epoch if self.split == "train" else len(self.streams)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self.split == "train":
            s = self.streams[idx % len(self.streams)]
        else:
            s = self.streams[idx]

        cid = s["source_content_id"]
        lr_vid = self._get_mmap(self.lr_paths[s["encoded_path"]])
        gt_vid = self._get_mmap(self.gt_paths[cid])
        n_frames = min(lr_vid.shape[0], gt_vid.shape[0])

        if self.split == "train":
            t0 = random.randint(0, max(0, n_frames - self.clip_len))
            lr_h, lr_w = lr_vid.shape[-2:]
            # Align crop coordinates cleanly so HR coords are always even (matching 540p RAFT grid)
            step = 4 if abs(self.scale - 1.5) < 1e-4 else 2
            y0 = random.randrange(0, max(1, lr_h - self.lr_patch + 1), step)
            x0 = random.randrange(0, max(1, lr_w - self.lr_patch + 1), step)
            hy0 = int(round(y0 * self.scale))
            hx0 = int(round(x0 * self.scale))

            lr_clip = lr_vid[t0 : t0 + self.clip_len, y0 : y0 + self.lr_patch, x0 : x0 + self.lr_patch].unsqueeze(1).float() / 255.0
            gt_clip = gt_vid[t0 : t0 + self.clip_len, hy0 : hy0 + self.hr_patch, hx0 : hx0 + self.hr_patch].unsqueeze(1).float() / 255.0

            raft = self._get_mmap(self.raft_paths[cid]) if cid in self.raft_paths else None
            if raft is not None and t0 + self.clip_len - 1 <= raft["flow"].shape[0]:
                # RAFT stored at 540x960 -> scale to 1080p (x2) and crop HR region
                fy0, fx0 = hy0 // 2, hx0 // 2
                fh, fw = self.hr_patch // 2, self.hr_patch // 2
                flow_sub = raft["flow"][t0 : t0 + self.clip_len - 1, :, fy0 : fy0 + fh, fx0 : fx0 + fw].float()
                mask_sub = raft["valid_mask"][t0 : t0 + self.clip_len - 1, :, fy0 : fy0 + fh, fx0 : fx0 + fw].float()
                flow_hr = F.interpolate(flow_sub, size=(self.hr_patch, self.hr_patch), mode="bilinear", align_corners=False) * 2.0
                mask_hr = F.interpolate(mask_sub, size=(self.hr_patch, self.hr_patch), mode="nearest")
            else:
                flow_hr = torch.zeros(self.clip_len - 1, 2, self.hr_patch, self.hr_patch)
                mask_hr = torch.ones(self.clip_len - 1, 1, self.hr_patch, self.hr_patch)
        else:
            # Validation: evaluate fixed central clip of length clip_len on full frame
            t0 = min(10, max(0, n_frames - self.clip_len))
            lr_clip = lr_vid[t0 : t0 + self.clip_len].unsqueeze(1).float() / 255.0
            gt_clip = gt_vid[t0 : t0 + self.clip_len].unsqueeze(1).float() / 255.0
            raft = self._get_mmap(self.raft_paths[cid]) if cid in self.raft_paths else None
            if raft is not None and t0 + self.clip_len - 1 <= raft["flow"].shape[0]:
                flow_sub = raft["flow"][t0 : t0 + self.clip_len - 1].float()
                mask_sub = raft["valid_mask"][t0 : t0 + self.clip_len - 1].float()
                flow_hr = F.interpolate(flow_sub, size=gt_clip.shape[-2:], mode="bilinear", align_corners=False) * 2.0
                mask_hr = F.interpolate(mask_sub, size=gt_clip.shape[-2:], mode="nearest")
            else:
                flow_hr = torch.zeros(self.clip_len - 1, 2, *gt_clip.shape[-2:])
                mask_hr = torch.ones(self.clip_len - 1, 1, *gt_clip.shape[-2:])

        # Segment-level prior: [segment_qp_mean / 51.0, codec_id] with 15% random dropout
        if random.random() < self.prior_dropout:
            prior = torch.tensor([0.5, 0.0], dtype=torch.float32)
        else:
            prior = torch.tensor([float(s["segment_qp_mean"]) / 51.0, float(s["codec_id"])], dtype=torch.float32)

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
