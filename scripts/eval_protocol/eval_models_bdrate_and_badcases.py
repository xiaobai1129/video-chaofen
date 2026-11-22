"""Empirical Full-Validation BD-Rate, Badcase Audit, and 3-Bucket Dynamic ABR Ladder Export.

Supports Round-1 (V1), Round-2 (V2), and Round-3 (V3) client checkpoints across 540p and 720p
validation streams (VOD + Live VBV, libx264 + libx265, CRF 22..38), reporting:
- PSNR-Y, VMAF v0.6.1, VMAF v0.6.1 NEG, and VMAF Phone (`enable_transform=true`)
- Occlusion-masked E_temporal, halo overshoot, flat MSE
- Mean, median (P50), and P90 aggregates + subgroup breakdowns
- Strict PCHIP and Akima BD-rates vs A0_native1080p & A1_lanczos3 (zero extrapolation)
- 3-bucket (Easy / Medium / Hard) x (Client-L / S / P) ABR ladder JSON, built from the
  measured per-VOD (es_bitrate_kbps, vmaf_neg) RD curves with PCHIP interpolation at the
  540p=1100 / 720p=2200 / 1080p=4500 kbps rungs (Idea #367, no static VMAF base)
- Idea #368.1: on-disk CRF 18 (540/720/1080p) and 1080p CRF 42 anchor streams are folded into
  the evaluated grid when the encoded files already exist; missing anchors are skipped.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import re
import subprocess
import sys
from collections import OrderedDict, defaultdict, deque
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

try:  # PCHIP monotone shape-preserving interpolation is the Idea #367 default.
    from scipy.interpolate import PchipInterpolator as _PchipInterpolator
except Exception:  # pragma: no cover - scipy is present in this project env, numpy fallback kept for safety
    _PchipInterpolator = None

ROOT = Path("/root/workspace/video-chaofen")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from client_sdk.baselines.fsr1 import FSR1Baseline, lanczos3_upscale
from research_core.client_archs.models import (
    ClientSRNet,
    V1_PRIOR_DIM,
    V2_PRIOR_DIM,
    V3_PRIOR_DIM,
)
from research_core.compact_storage import decode_y_planes_uint8, extract_raft_window, raft_num_pairs
from research_core.dataset import encode_stream_prior
from scripts.eval_protocol.metrics import (
    compute_akima_bdrate,
    compute_e_temporal,
    compute_pchip_bdrate,
    compute_psnr,
    run_vmaf_y4m,
    warp_tensor,
)


CONTENT_BUCKETS = {
    "Easy": ("synth_screen_val",),
    "Medium": ("xiph_life", "xiph_tractor"),
    "Hard": ("xiph_park_joy",),
}
BUCKET_TRAFFIC_WEIGHTS = {"Easy": 0.35, "Medium": 0.45, "Hard": 0.20}

# --- Idea #367: measured-RD PCHIP ladder constants -------------------------------------------
RUNG_BITRATES_KBPS = {"360p": 500.0, "540p": 1100.0, "720p": 2200.0, "1080p": 4500.0}
DIFFICULTY_BUCKETS = ("Easy", "Medium", "Hard")
# Idea #368.1 anchor grid additions. Files are only consumed when they already exist on disk.
ANCHOR_CRF_SPECS: dict[int, tuple[str, ...]] = {18: ("540p", "720p", "1080p"), 42: ("1080p",)}
_RES_DIMS = {"360p": (640, 360), "540p": (960, 540), "720p": (1280, 720), "1080p": (1920, 1080)}
_ANCHOR_FILE_RE = re.compile(
    r"^(?P<cid>.+)_(?P<res>360p|540p|720p|1080p)_(?P<codec>libx264|libx265)_"
    r"(?P<mode>vod|live)_crf(?P<crf>\d+)\.mp4$"
)


def build_prior_tensor(stream: dict[str, Any], prior_dim: int, device: torch.device) -> torch.Tensor:
    vec = encode_stream_prior(stream, prior_dim, drop=False)
    return torch.tensor([vec], dtype=torch.float32, device=device)


def instantiate_model_from_ckpt(state: dict[str, Any], device: torch.device) -> tuple[ClientSRNet, str, int]:
    tier = state.get("tier", "S")
    scale = float(state.get("scale", 2.0))
    use_prior = bool(state.get("use_prior", True))
    arch_version = str(state.get("arch_version", "v1"))
    default_pdim = V1_PRIOR_DIM if arch_version == "v1" else (V2_PRIOR_DIM if arch_version == "v2" else V3_PRIOR_DIM)
    prior_dim = int(state.get("prior_dim", default_pdim))

    sig = inspect.signature(ClientSRNet.__init__)
    kwargs: dict[str, Any] = dict(tier=tier, scale=scale, use_prior=use_prior, use_rep=True, deploy=False)
    if "arch_version" in sig.parameters:
        kwargs["arch_version"] = arch_version
    model = ClientSRNet(**kwargs).to(device)
    weights = state.get("ema", state["model"])
    model.load_state_dict(weights)
    model.eval()
    return model, arch_version, prior_dim


class _BoundedLazyCache(Mapping):
    """Thread-safe LRU lazy loader so 468-stream x 120f evaluations stay far below 52GB host RAM."""

    def __init__(self, specs: dict[str, Any], loader: Any, max_items: int):
        self._specs = specs
        self._loader = loader
        self._max_items = max(1, int(max_items))
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.RLock()

    def __contains__(self, key: object) -> bool:
        return key in self._specs

    def __iter__(self):
        return iter(self._specs)

    def __len__(self) -> int:
        return len(self._specs)

    def __getitem__(self, key: str) -> Any:
        if key not in self._specs:
            raise KeyError(key)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        val = self._loader(key, self._specs[key])
        with self._lock:
            self._cache[key] = val
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_items:
                self._cache.popitem(last=False)
        return val


def load_val_y_and_raft(val_streams: list[dict[str, Any]], max_frames: int) -> tuple[dict, Mapping, Mapping]:
    y_cache_dir = ROOT / "dataset" / "y_cache"
    raft_dir = ROOT / "dataset" / "raft_flow"
    manifest = {m["source_content_id"]: m for m in json.loads((ROOT / "manifests" / "dataset_manifest.json").read_text())}

    gt_u8_map: dict[str, torch.Tensor] = {}
    lr_specs: dict[str, Path] = {}
    raft_specs: dict[str, tuple[Path, int, int, int]] = {}

    for s in val_streams:
        cid = s["source_content_id"]
        if cid not in gt_u8_map:
            pt_gt = y_cache_dir / f"gt_{cid}_120.pt"
            mp4_gt = ROOT / "dataset" / "gt_compact" / f"gt_{cid}_120.mp4"
            raw_gt = Path(manifest[cid]["file_path"]) if cid in manifest and manifest[cid].get("file_path") else None
            gd_raw_gt = (
                Path("/content/drive/MyDrive/colab/video-chaofen/dataset/raw_y4m") / raw_gt.name
                if raw_gt is not None
                else None
            )
            if pt_gt.is_file():
                gt_u8_map[cid] = torch.load(pt_gt, map_location="cpu", weights_only=True)[:max_frames]
            elif mp4_gt.is_file():
                gt_u8_map[cid] = decode_y_planes_uint8(mp4_gt, max_frames=max_frames)
            elif raw_gt is not None and raw_gt.is_file():
                gt_u8_map[cid] = decode_y_planes_uint8(raw_gt, max_frames=max_frames)
            elif gd_raw_gt is not None and gd_raw_gt.is_file():
                gt_u8_map[cid] = decode_y_planes_uint8(gd_raw_gt, max_frames=max_frames)
            else:
                raise FileNotFoundError(f"No GT source found for {cid}")
            raft_p = raft_dir / f"{cid}_raft.pt"
            if raft_p.is_file():
                nf_gt = int(gt_u8_map[cid].shape[0])
                h, w = int(gt_u8_map[cid].shape[-2]), int(gt_u8_map[cid].shape[-1])
                raft_specs[cid] = (raft_p, nf_gt, h, w)

        enc_p = Path(s["encoded_path"])
        lr_specs[s["encoded_path"]] = enc_p

    def _load_lr(_k: str, enc_p: Path) -> torch.Tensor:
        pt_lr = y_cache_dir / f"lr_{enc_p.stem}_120.pt"
        if pt_lr.is_file():
            return torch.load(pt_lr, map_location="cpu", weights_only=True)[:max_frames]
        return decode_y_planes_uint8(enc_p, max_frames=max_frames)

    def _load_raft(_k: str, spec: tuple[Path, int, int, int]) -> tuple[torch.Tensor, torch.Tensor] | None:
        raft_p, nf_gt, h, w = spec
        rd = torch.load(raft_p, map_location="cpu", weights_only=True)
        n_pairs = min(nf_gt - 1, raft_num_pairs(rd))
        if n_pairs <= 0:
            return None
        return extract_raft_window(rd, t0=0, num_pairs=n_pairs, out_size=(h, w))

    # Keep LR LRU bounded (~96 streams <= 10GB) & RAFT LRU bounded (2 clips <= 6GB)
    lr_u8_map = _BoundedLazyCache(lr_specs, _load_lr, max_items=96)
    raft_map = _BoundedLazyCache(raft_specs, _load_raft, max_items=2)
    return gt_u8_map, lr_u8_map, raft_map


def grad_mag(t: torch.Tensor) -> torch.Tensor:
    dx = F.pad((t[..., :, 1:] - t[..., :, :-1]).abs(), (0, 1, 0, 0))
    dy = F.pad((t[..., 1:, :] - t[..., :-1, :]).abs(), (0, 0, 0, 1))
    return 0.5 * (dx + dy)


def compute_spatial_diagnostics(pred: torch.Tensor, gt: torch.Tensor) -> tuple[float, float]:
    gp = grad_mag(pred)
    gg = grad_mag(gt)
    overshoot = torch.clamp(gp - gg - 0.008, min=0.0).mean() / gg.mean().clamp(min=1e-4)
    flat_mask = (gg < 0.02).float()
    flat_mse = (((pred - gt) ** 2) * flat_mask).sum() / flat_mask.sum().clamp(min=1.0)
    return float(overshoot.item()), float(flat_mse.item())


def compute_native_1080p_rd(
    all_streams: list[dict[str, Any]],
    gt_u8_map: dict[str, torch.Tensor],
    split: str,
    max_frames: int,
    vmaf_workers: int = 8,
) -> dict[tuple[str, str], list[dict[str, float]]]:
    """Compute native 1080p VOD RD curves at the exact same max_frames horizon as SR eval."""
    cands = [
        s for s in all_streams
        if s.get("split") == split
        and s.get("res_label") == "1080p"
        and s.get("mode") == "vod"
        and s.get("source_content_id") in gt_u8_map
        and Path(s.get("encoded_path", "")).is_file()
    ]
    if not cands:
        return defaultdict(list)

    sig = [[str(s["encoded_path"]), int(Path(s["encoded_path"]).stat().st_size)] for s in sorted(cands, key=lambda x: str(x["encoded_path"]))]
    cache_p = ROOT / "dataset" / f".cache_native_1080p_rd_{split}_{max_frames}.json"
    if cache_p.is_file():
        try:
            cached = json.loads(cache_p.read_text(encoding="utf-8"))
            if cached.get("sig") == sig:
                return _deserialize_native_rd(cached.get("data"))
        except Exception:
            pass

    def _eval_one(s: dict[str, Any]) -> tuple[tuple[str, str], dict[str, float]]:
        cid = s["source_content_id"]
        gt_u8 = gt_u8_map[cid]
        dec_u8 = decode_y_planes_uint8(Path(s["encoded_path"]), max_frames=max_frames)
        nf = min(int(gt_u8.shape[0]), int(dec_u8.shape[0]))
        gt_np = gt_u8[:nf].numpy()
        dec_np = dec_u8[:nf].numpy()
        psnr_y = compute_psnr(dec_np, gt_np)
        vm = run_vmaf_y4m(gt_np, dec_np, int(gt_np.shape[2]), int(gt_np.shape[1]), threads=2)
        return (cid, s["codec"]), {
            "es_bitrate_kbps": float(s["es_bitrate_kbps"]),
            "psnr_y": float(psnr_y),
            "vmaf_neg": float(vm["vmaf_neg"]),
        }

    grouped: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    print(f"[Native1080pRD] Computing RD for {len(cands)} 1080p VOD streams (split={split}, max_frames={max_frames}) ...", flush=True)
    with ThreadPoolExecutor(max_workers=vmaf_workers) as ex:
        for done_i, (key, pt) in enumerate(ex.map(_eval_one, cands), start=1):
            grouped[key].append(pt)
            if done_i % 50 == 0 or done_i == len(cands):
                print(f"  [Native1080pRD] {done_i}/{len(cands)} done", flush=True)
    try:
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        cache_p.write_text(json.dumps({"sig": sig, "data": _serialize_native_rd(grouped)}), encoding="utf-8")
    except Exception:
        pass
    return grouped


def _has_local_gt(cid: str, manifest: dict[str, dict[str, Any]]) -> bool:
    if (ROOT / "dataset" / "y_cache" / f"gt_{cid}_120.pt").is_file():
        return True
    if (ROOT / "dataset" / "gt_compact" / f"gt_{cid}_120.mp4").is_file():
        return True
    raw_p = manifest.get(cid, {}).get("file_path", "")
    return bool(raw_p and Path(raw_p).is_file())


def _stream_dedupe_key(r: dict[str, Any]) -> tuple[Any, ...]:
    return (
        r.get("split"),
        r.get("source_content_id"),
        r.get("res_label"),
        r.get("codec"),
        r.get("mode"),
        r.get("crf"),
        r.get("variant", ""),
    )


def _ffprobe_duration_s(path: Path) -> float | None:
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=nw=1:nk=1", str(path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        return float(proc.stdout.strip())
    except Exception:
        return None


def discover_anchor_crf_streams(
    all_streams: list[dict[str, Any]], split: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Idea #368.1: extend the evaluated grid with CRF 18 (540/720/1080p) and 1080p CRF 42.

    The grid is *discovered from disk*, so it is a strict no-op until the encoder stage has
    actually written those anchor files. Missing files are reported and skipped gracefully.
    """
    enc_root = ROOT / "dataset" / "encoded" / split
    info: dict[str, Any] = {
        "enabled": enc_root.is_dir(),
        "split": split,
        "root": str(enc_root),
        "specs": {f"crf{crf}": list(res) for crf, res in ANCHOR_CRF_SPECS.items()},
        "discovered_count": 0,
        "discovered": [],
        "skipped_existing": 0,
        "skipped_no_duration": [],
        "missing_by_spec": {},
    }
    if not enc_root.is_dir():
        info["reason"] = f"encoded dir for split={split} does not exist"
        return all_streams, info

    existing = {_stream_dedupe_key(r) for r in all_streams}
    rows_by_cid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_streams:
        if r.get("split") == split:
            rows_by_cid[str(r.get("source_content_id"))].append(r)
    cids = sorted(rows_by_cid)
    found_specs: dict[str, set[str]] = defaultdict(set)

    for pattern in ("*_crf18.mp4", "*_crf42.mp4"):
        for path in sorted(enc_root.glob(f"*/{pattern}")):
            match = _ANCHOR_FILE_RE.match(path.name)
            if not match:
                continue
            crf = int(match.group("crf"))
            res_label = match.group("res")
            if crf not in ANCHOR_CRF_SPECS or res_label not in ANCHOR_CRF_SPECS[crf]:
                continue
            cid = match.group("cid")
            codec = match.group("codec")
            mode = match.group("mode")
            spec_key = f"crf{crf}_{res_label}"
            key = (split, cid, res_label, codec, mode, crf, "")
            if key in existing:
                info["skipped_existing"] += 1
                found_specs[spec_key].add(cid)
                continue

            meta_p = path.with_name(path.name + ".meta.json")
            qp_p = path.with_suffix(".qp.json")
            meta_rec: dict[str, Any] = {}
            if meta_p.is_file():
                try:
                    meta_rec = json.loads(meta_p.read_text(encoding="utf-8"))
                except Exception:
                    meta_rec = {}
            qp_rec: dict[str, Any] = {}
            if not meta_rec and qp_p.is_file():
                try:
                    qp_rec = json.loads(qp_p.read_text(encoding="utf-8"))
                except Exception:
                    qp_rec = {}

            sibling = next(
                (
                    s for s in rows_by_cid.get(cid, [])
                    if s.get("res_label") == res_label and s.get("mode") == mode
                ),
                None,
            )
            duration = float(meta_rec.get("duration_sec", 0.0)) if meta_rec else 0.0
            if duration <= 0.0:
                duration = float(sibling.get("duration_sec", 0.0)) if sibling else 0.0
            if duration <= 0.0:
                probed = _ffprobe_duration_s(path)
                duration = float(probed) if probed else 0.0
            if duration <= 0.0:
                info["skipped_no_duration"].append(str(path))
                continue

            if meta_rec and float(meta_rec.get("es_bitrate_kbps", 0.0)) > 0.0:
                size_bytes = int(meta_rec.get("es_bytes", path.stat().st_size))
                es_kbps = float(meta_rec["es_bitrate_kbps"])
                seg_qp = float(meta_rec.get("segment_qp_mean", float(crf) + (4.0 if codec == "libx264" else 2.0)))
                slice_qp = float(meta_rec.get("slice_qp_proxy", float(crf)))
                frame_cnt = int(meta_rec.get("frame_count", round(duration * float((sibling or {}).get("native_fps", 30.0) or 30.0))))
                fps = float(meta_rec.get("native_fps", (sibling or {}).get("native_fps", 30.0))) or 30.0
                bitrate_src = "es_packet_bytes_meta"
            else:
                size_bytes = int(path.stat().st_size)
                es_kbps = round(size_bytes * 8.0 / duration / 1000.0, 3)
                fps = float((sibling or {}).get("native_fps", 30.0)) or 30.0
                frame_cnt = int(round(duration * fps))
                seg_qp = float(qp_rec.get("segment_qp_mean", float(crf) + (4.0 if codec == "libx264" else 2.0)))
                slice_qp = float(qp_rec.get("slice_qp_proxy", float(crf)))
                bitrate_src = "container_bytes_over_duration"

            width, height = _RES_DIMS.get(res_label, (1920, 1080))
            rec: dict[str, Any] = {
                "source_content_id": cid,
                "split": split,
                "is_screen_content": bool(
                    (sibling or {}).get("is_screen_content", "screen" in cid.lower())
                ),
                "src_path": (sibling or {}).get("src_path", ""),
                "encoded_path": str(path),
                "res_label": res_label,
                "width": width,
                "height": height,
                "native_fps": fps,
                "frame_count": frame_cnt,
                "duration_sec": duration,
                "codec": codec,
                "codec_id": 0 if codec == "libx264" else 1,
                "mode": mode,
                "crf": crf,
                "es_bytes": size_bytes,
                "es_bitrate_kbps": es_kbps,
                "segment_qp_mean": seg_qp,
                "slice_qp_proxy": slice_qp,
                "variant": "",
                "anchor_discovered": True,
                "bitrate_source": bitrate_src,
            }
            all_streams.append(rec)
            existing.add(key)
            found_specs[spec_key].add(cid)
            info["discovered"].append(
                {
                    "cid": cid,
                    "res_label": res_label,
                    "codec": codec,
                    "mode": mode,
                    "crf": crf,
                    "es_bitrate_kbps": es_kbps,
                    "path": str(path),
                }
            )

    info["discovered_count"] = len(info["discovered"])
    info["missing_by_spec"] = {
        f"crf{crf}_{res_label}": sorted(set(cids) - found_specs.get(f"crf{crf}_{res_label}", set()))
        for crf, res_labels in ANCHOR_CRF_SPECS.items()
        for res_label in res_labels
    }
    return all_streams, info


def load_eval_streams(
    split: str, res_label: str, max_streams: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    manifest = {m["source_content_id"]: m for m in json.loads((ROOT / "manifests" / "dataset_manifest.json").read_text())}
    full24_p = ROOT / "manifests" / "test_full24_streams.jsonl"
    use_full24 = (split == "test" and full24_p.is_file())
    if use_full24:
        sources = [full24_p]
    else:
        sources = [ROOT / "manifests" / "encoded_streams.jsonl"]
        if split == "test":
            uvg_grid = ROOT / "manifests" / "uvg_test_bdrate_streams.jsonl"
            if uvg_grid.is_file():
                sources.append(uvg_grid)
            sources.append(ROOT / "manifests" / "streams.jsonl")
    all_streams: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for jp in sources:
        if not jp.is_file():
            continue
        for l in jp.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            k = (r.get("split"), r.get("source_content_id"), r.get("res_label"), r.get("codec"), r.get("mode"), r.get("crf"), r.get("variant", ""))
            if k not in seen:
                seen.add(k)
                all_streams.append(r)

    if split == "val":
        all_streams, anchor_info = discover_anchor_crf_streams(all_streams, split)
        val_streams = [s for s in all_streams if s["split"] == "val" and s["res_label"] == res_label]
        return all_streams, _select_stratified_val_subset(val_streams, max_streams), anchor_info

    if use_full24:
        anchor_info = {"enabled": True, "split": "test", "source": str(full24_p), "discovered_count": 0}
    else:
        all_streams, anchor_info = discover_anchor_crf_streams(all_streams, split)
    test_streams = [
        s for s in all_streams
        if s.get("split") == "test"
        and s.get("res_label") == res_label
        and Path(s.get("encoded_path", "")).is_file()
        and _has_local_gt(s["source_content_id"], manifest)
    ]
    if max_streams > 0 and len(test_streams) > max_streams:
        test_streams = test_streams[:max_streams]
    return all_streams, test_streams, anchor_info


def load_native_1080p_rd(baselines_csv: Path) -> dict[tuple[str, str], list[dict[str, float]]]:
    grouped: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    if not baselines_csv.exists():
        return grouped
    with open(baselines_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("method") == "A0_native1080p" and row.get("mode") == "vod":
                grouped[(row["source_content_id"], row["codec"])].append({
                    "es_bitrate_kbps": float(row["es_bitrate_kbps"]),
                    "psnr_y": float(row["psnr_y"]),
                    "vmaf_neg": float(row["vmaf_neg"]),
                })
    return grouped


def discover_checkpoints(ckpt_dir: Path, res_label: str) -> list[Path]:
    selected: dict[str, Path] = {}
    for p in sorted(ckpt_dir.glob("client_*_latest.pt")):
        selected[p.name[: -len("_latest.pt")]] = p
    for p in sorted(ckpt_dir.glob("client_*_best.pt")):
        selected[p.name[: -len("_best.pt")]] = p
    res_filtered = {k: v for k, v in selected.items() if f"_{res_label}_" in k}
    chosen = res_filtered if res_filtered else selected
    return [chosen[k] for k in sorted(chosen)]


def _select_stratified_val_subset(val_streams: list[dict[str, Any]], max_streams: int) -> list[dict[str, Any]]:
    """When max_streams > 0, pick complete 4-CRF VOD curves spanning Easy/Medium/Hard buckets."""
    if max_streams <= 0 or len(val_streams) <= max_streams:
        return val_streams

    selected: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    vod_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for s in val_streams:
        if s["mode"] == "vod":
            vod_by_key[(s["source_content_id"], s["codec"])].append(s)

    priority_curves = [
        ("synth_screen_val", "libx264"),
        ("xiph_tractor", "libx264"),
        ("xiph_park_joy", "libx264"),
        ("xiph_tractor", "libx265"),
        ("synth_screen_val", "libx265"),
        ("xiph_life", "libx264"),
        ("xiph_park_joy", "libx265"),
        ("xiph_life", "libx265"),
    ]
    for cid, codec in priority_curves:
        pts = sorted(vod_by_key.get((cid, codec), []), key=lambda x: int(x["crf"]))
        if len(pts) >= 4:
            pts = pts[:4]
        if len(selected) + len(pts) <= max_streams:
            for item in pts:
                selected.append(item)
                seen_paths.add(item["encoded_path"])

    for s in val_streams:
        if len(selected) >= max_streams:
            break
        if s["encoded_path"] not in seen_paths:
            selected.append(s)
            seen_paths.add(s["encoded_path"])
    return selected[:max_streams]


_CANONICAL_BASELINE_CACHE = {
    "A1_lanczos3": "keys_bicubic",
    "A1_keys_bicubic": "keys_bicubic",
    "bicubic": "keys_bicubic",
    "A1plus_fsr1": "fsr1",
    "fsr1": "fsr1",
    "A1_exact_lanczos3": "exact_lanczos3",
    "A1plus_ffmpeg_cas05": "ffmpeg_cas05",
}


@torch.no_grad()
def evaluate_method(
    name: str,
    model_or_fn: Any,
    prior_dim: int,
    use_prior: bool,
    val_streams: list[dict[str, Any]],
    gt_u8_map: dict[str, torch.Tensor],
    lr_u8_map: Mapping[str, torch.Tensor],
    raft_map: Mapping[str, Any],
    device: torch.device,
    vmaf_workers: int = 8,
    baked_fp16: bool = False,
) -> list[dict[str, Any]]:
    canon_key = _CANONICAL_BASELINE_CACHE.get(name)
    cache_path: Path | None = None
    if canon_key is not None and val_streams:
        sig_payload = [
            [
                s.get("split", ""),
                s["source_content_id"],
                s["res_label"],
                s["codec"],
                s["mode"],
                int(s["crf"]),
                float(s["es_bitrate_kbps"]),
                int(gt_u8_map[s["source_content_id"]].shape[0]),
            ]
            for s in val_streams
        ]
        sig_hash = hashlib.sha256(json.dumps(sig_payload).encode("utf-8")).hexdigest()[:12]
        split_tag = str(val_streams[0].get("split", "unk"))
        res_tag = str(val_streams[0].get("res_label", "unk"))
        cache_path = ROOT / "dataset" / f".cache_eval_{canon_key}_{split_tag}_{res_tag}_{len(val_streams)}_{sig_hash}.json"
        if cache_path.is_file():
            try:
                cached_recs = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(cached_recs, list) and len(cached_recs) == len(val_streams):
                    print(f"  [{name}] loaded exact cached records ({len(cached_recs)} streams) <- {cache_path.name}", flush=True)
                    return cached_recs
            except Exception:
                pass

    records: list[dict[str, Any]] = [{} for _ in range(len(val_streams))]
    max_in_flight = max(2, int(vmaf_workers) * 2)
    in_flight: deque[tuple[int, Any]] = deque()

    def _run_vmaf_one(ref_np: np.ndarray, dist_np: np.ndarray, w: int, h: int) -> dict[str, float]:
        return run_vmaf_y4m(ref_np, dist_np, w, h, threads=2)

    def _drain_one() -> None:
        j_idx, fut = in_flight.popleft()
        vm = fut.result()
        records[j_idx]["vmaf"] = round(vm["vmaf"], 3)
        records[j_idx]["vmaf_neg"] = round(vm["vmaf_neg"], 3)
        records[j_idx]["vmaf_phone"] = round(vm.get("vmaf_phone", vm["vmaf"]), 3)

    is_temporal_mod = bool(getattr(model_or_fn, "is_temporal", False))
    single_shot_cpu = bool(getattr(model_or_fn, "single_shot_cpu", False))
    gt_gpu_cid: str | None = None
    gt_gpu_u8: torch.Tensor | None = None
    gt_gpu_f: torch.Tensor | None = None

    with ThreadPoolExecutor(max_workers=max(1, int(vmaf_workers))) as ex:
        for idx, s in enumerate(val_streams):
            cid = s["source_content_id"]
            gt_u8 = gt_u8_map[cid]
            lr_u8 = lr_u8_map[s["encoded_path"]]
            n_f = min(int(gt_u8.shape[0]), int(lr_u8.shape[0]))
            lr_t = lr_u8[:n_f].unsqueeze(1).to(device=device, dtype=torch.float32) / 255.0

            prior = build_prior_tensor(s, prior_dim, device) if use_prior else None
            if is_temporal_mod:
                pred_t = (model_or_fn(lr_t, prior) if isinstance(model_or_fn, torch.nn.Module) else model_or_fn(lr_t)).to(device)
            elif single_shot_cpu:
                pred_t = model_or_fn(lr_t.cpu()).to(device)
            elif isinstance(model_or_fn, torch.nn.Module):
                preds = []
                for start in range(0, n_f, 12):
                    batch_lr = lr_t[start : start + 12]
                    pr_b = prior.expand(batch_lr.shape[0], -1) if prior is not None else None
                    if baked_fp16 and hasattr(model_or_fn, "forward_baked_fp16"):
                        preds.append(model_or_fn.forward_baked_fp16(batch_lr, pr_b))
                    else:
                        preds.append(model_or_fn(batch_lr, pr_b))
                pred_t = torch.cat(preds, dim=0)
            else:
                preds = []
                for start in range(0, n_f, 24):
                    preds.append(model_or_fn(lr_t[start : start + 24]))
                pred_t = torch.cat(preds, dim=0)
            del lr_t

            if gt_gpu_cid != cid or gt_gpu_u8 is None or int(gt_gpu_u8.shape[0]) != int(gt_u8.shape[0]):
                gt_gpu_u8 = gt_u8.to(device=device)
                gt_gpu_f = gt_gpu_u8.unsqueeze(1).float() / 255.0
                gt_gpu_cid = cid
            assert gt_gpu_u8 is not None and gt_gpu_f is not None

            pred_u8_gpu = (pred_t[:, 0] * 255.0).round().clamp(0, 255).to(torch.uint8)
            mse_sum = 0.0
            for start in range(0, n_f, 24):
                d_u8 = pred_u8_gpu[start : start + 24].float() - gt_gpu_u8[start : start + 24].float()
                mse_sum += float((d_u8 * d_u8).sum().item())
            mse_val = mse_sum / max(float(n_f * int(gt_u8.shape[1]) * int(gt_u8.shape[2])), 1.0)
            psnr_y = 100.0 if mse_val <= 1e-12 else float(10.0 * math.log10((255.0 * 255.0) / mse_val))

            pred_u8 = pred_u8_gpu.cpu().numpy()
            del pred_u8_gpu
            gt_np = gt_u8[:n_f].numpy()

            # Chunked spatial diagnostics directly on GPU (zero CPU<->GPU ping-pong)
            over_num = 0.0
            over_den = 0.0
            flat_num = 0.0
            flat_den = 0.0
            for start in range(0, n_f, 24):
                p_c = pred_t[start : start + 24]
                g_c = gt_gpu_f[start : start + 24]
                gp = grad_mag(p_c)
                gg = grad_mag(g_c)
                over_num += float(torch.clamp(gp - gg - 0.008, min=0.0).sum().item())
                over_den += float(gg.sum().item())
                fm = (gg < 0.02).float()
                flat_num += float((((p_c - g_c) ** 2) * fm).sum().item())
                flat_den += float(fm.sum().item())
            overshoot = over_num / max(over_den, 1e-4 * float(n_f * int(gt_u8.shape[1]) * int(gt_u8.shape[2])))
            flat_mse = flat_num / max(flat_den, 1.0)

            etemp = None
            raft_item = raft_map[cid] if cid in raft_map else None
            if raft_item is not None:
                fl, mk = raft_item
                npairs = min(n_f - 1, int(fl.shape[0]))
                if npairs > 0:
                    num_e = 0.0
                    den_e = 0.0
                    for start in range(0, npairs, 24):
                        end = min(start + 24, npairs)
                        fl_c = fl[start:end].to(device)
                        mk_c = mk[start:end].to(device)
                        wp_p = warp_tensor(pred_t[start:end], fl_c)
                        wp_g = warp_tensor(gt_gpu_f[start:end], fl_c)
                        diff = (pred_t[start + 1 : end + 1] - wp_p) - (gt_gpu_f[start + 1 : end + 1] - wp_g)
                        num_e += float((mk_c * diff.abs()).sum().item())
                        den_e += float(mk_c.sum().item())
                    etemp = num_e / max(den_e, 1.0)
            del pred_t

            records[idx] = {
                "source_content_id": cid,
                "res_label": s["res_label"],
                "codec": s["codec"],
                "mode": s["mode"],
                "crf": int(s["crf"]),
                "es_bitrate_kbps": float(s["es_bitrate_kbps"]),
                "psnr_y": round(psnr_y, 4),
                "e_temporal": round(etemp, 6) if etemp is not None else None,
                "halo_overshoot": round(overshoot, 5),
                "flat_mse_1e4": round(flat_mse * 1e4, 4),
            }
            fut = ex.submit(_run_vmaf_one, gt_np, pred_u8, int(gt_np.shape[2]), int(gt_np.shape[1]))
            del pred_u8
            in_flight.append((idx, fut))
            while len(in_flight) >= max_in_flight:
                _drain_one()
            if (idx + 1) % 40 == 0 or (idx + 1) == len(val_streams):
                print(f"  [{name}] evaluated {idx + 1}/{len(val_streams)} streams", flush=True)

        while in_flight:
            _drain_one()
    del gt_gpu_u8, gt_gpu_f

    if cache_path is not None:
        try:
            tmp_c = cache_path.with_suffix(".json.tmp")
            tmp_c.write_text(json.dumps(records), encoding="utf-8")
            tmp_c.replace(cache_path)
        except Exception:
            pass

    return records


def summarize_records(
    records: list[dict[str, Any]],
    lanc_records: list[dict[str, Any]],
    fsr_records: list[dict[str, Any]],
    native1080_rd: dict[tuple[str, str], list[dict[str, float]]],
) -> dict[str, Any]:
    paired = []
    for r, rl, rf in zip(records, lanc_records, fsr_records):
        item = dict(r)
        item["d_psnr_vs_lanc"] = round(r["psnr_y"] - rl["psnr_y"], 4)
        item["d_vmaf_neg_vs_lanc"] = round(r["vmaf_neg"] - rl["vmaf_neg"], 3)
        item["d_vmaf_phone_vs_lanc"] = round(r["vmaf_phone"] - rl["vmaf_phone"], 3)
        item["d_psnr_vs_fsr1"] = round(r["psnr_y"] - rf["psnr_y"], 4)
        item["d_vmaf_neg_vs_fsr1"] = round(r["vmaf_neg"] - rf["vmaf_neg"], 3)
        paired.append(item)

    etemps = [p["e_temporal"] for p in paired if p["e_temporal"] is not None]
    d_psnr_arr = [p["d_psnr_vs_lanc"] for p in paired]
    d_vneg_arr = [p["d_vmaf_neg_vs_lanc"] for p in paired]
    overall = {
        "num_streams": len(paired),
        "psnr_y": round(float(np.mean([p["psnr_y"] for p in paired])), 4),
        "vmaf_neg": round(float(np.mean([p["vmaf_neg"] for p in paired])), 3),
        "vmaf_phone": round(float(np.mean([p["vmaf_phone"] for p in paired])), 3),
        "vmaf": round(float(np.mean([p["vmaf"] for p in paired])), 3),
        "e_temporal": round(float(np.mean(etemps)), 6) if etemps else None,
        "halo_overshoot": round(float(np.mean([p["halo_overshoot"] for p in paired])), 5),
        "flat_mse_1e4": round(float(np.mean([p["flat_mse_1e4"] for p in paired])), 4),
        "d_psnr_vs_lanc": round(float(np.mean(d_psnr_arr)), 4),
        "d_psnr_vs_lanc_p50": round(float(np.median(d_psnr_arr)), 4),
        "d_psnr_vs_lanc_p90": round(float(np.percentile(d_psnr_arr, 90)), 4),
        "d_vmaf_neg_vs_lanc": round(float(np.mean(d_vneg_arr)), 3),
        "d_vmaf_neg_vs_lanc_p50": round(float(np.median(d_vneg_arr)), 3),
        "d_vmaf_neg_vs_lanc_p90": round(float(np.percentile(d_vneg_arr, 90)), 3),
        "d_vmaf_phone_vs_lanc": round(float(np.mean([p["d_vmaf_phone_vs_lanc"] for p in paired])), 3),
        "d_psnr_vs_fsr1": round(float(np.mean([p["d_psnr_vs_fsr1"] for p in paired])), 4),
        "d_vmaf_neg_vs_fsr1": round(float(np.mean([p["d_vmaf_neg_vs_fsr1"] for p in paired])), 3),
    }

    def _agg(group_key: str) -> dict[str, dict[str, Any]]:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p in paired:
            buckets[str(p[group_key])].append(p)
        out = {}
        for k in sorted(buckets):
            rows = buckets[k]
            out[k] = {
                "n": len(rows),
                "psnr_y": round(float(np.mean([x["psnr_y"] for x in rows])), 4),
                "vmaf_neg": round(float(np.mean([x["vmaf_neg"] for x in rows])), 3),
                "vmaf_phone": round(float(np.mean([x["vmaf_phone"] for x in rows])), 3),
                "d_psnr_vs_lanc": round(float(np.mean([x["d_psnr_vs_lanc"] for x in rows])), 4),
                "d_vmaf_neg_vs_lanc": round(float(np.mean([x["d_vmaf_neg_vs_lanc"] for x in rows])), 3),
            }
        return out

    sr_vod = defaultdict(list)
    lanc_vod = defaultdict(list)
    for p, rl in zip(paired, lanc_records):
        if p["mode"] == "vod":
            sr_vod[(p["source_content_id"], p["codec"])].append(p)
            lanc_vod[(rl["source_content_id"], rl["codec"])].append(rl)

    bd_vs_1080 = []
    bd_vs_lanc = []
    for key, pts in sorted(sr_vod.items()):
        cid, codec = key
        anc_1080 = native1080_rd.get(key, [])
        if anc_1080:
            bd_v = compute_pchip_bdrate(
                [a["es_bitrate_kbps"] for a in anc_1080],
                [a["vmaf_neg"] for a in anc_1080],
                [a["es_bitrate_kbps"] for a in pts],
                [a["vmaf_neg"] for a in pts],
            )
            bd_v_ak = compute_akima_bdrate(
                [a["es_bitrate_kbps"] for a in anc_1080],
                [a["vmaf_neg"] for a in anc_1080],
                [a["es_bitrate_kbps"] for a in pts],
                [a["vmaf_neg"] for a in pts],
            )
            bd_p = compute_pchip_bdrate(
                [a["es_bitrate_kbps"] for a in anc_1080],
                [a["psnr_y"] for a in anc_1080],
                [a["es_bitrate_kbps"] for a in pts],
                [a["psnr_y"] for a in pts],
            )
            bd_vs_1080.append({"cid": cid, "codec": codec, "vmaf_neg": bd_v, "vmaf_neg_akima": bd_v_ak, "psnr_y": bd_p})

        anc_l = lanc_vod.get(key, [])
        if anc_l:
            bd_lv = compute_pchip_bdrate(
                [a["es_bitrate_kbps"] for a in anc_l],
                [a["vmaf_neg"] for a in anc_l],
                [a["es_bitrate_kbps"] for a in pts],
                [a["vmaf_neg"] for a in pts],
            )
            bd_lv_ak = compute_akima_bdrate(
                [a["es_bitrate_kbps"] for a in anc_l],
                [a["vmaf_neg"] for a in anc_l],
                [a["es_bitrate_kbps"] for a in pts],
                [a["vmaf_neg"] for a in pts],
            )
            bd_lp = compute_pchip_bdrate(
                [a["es_bitrate_kbps"] for a in anc_l],
                [a["psnr_y"] for a in anc_l],
                [a["es_bitrate_kbps"] for a in pts],
                [a["psnr_y"] for a in pts],
            )
            bd_vs_lanc.append({"cid": cid, "codec": codec, "vmaf_neg": bd_lv, "vmaf_neg_akima": bd_lv_ak, "psnr_y": bd_lp})

    valid_1080_v = [b["vmaf_neg"]["bd_rate_pct"] for b in bd_vs_1080 if b["vmaf_neg"]["valid"]]
    valid_1080_v_ak = [b["vmaf_neg_akima"]["bd_rate_pct"] for b in bd_vs_1080 if b["vmaf_neg_akima"]["valid"]]
    valid_lanc_v = [b["vmaf_neg"]["bd_rate_pct"] for b in bd_vs_lanc if b["vmaf_neg"]["valid"]]
    valid_lanc_v_ak = [b["vmaf_neg_akima"]["bd_rate_pct"] for b in bd_vs_lanc if b["vmaf_neg_akima"]["valid"]]
    valid_lanc_p = [b["psnr_y"]["bd_rate_pct"] for b in bd_vs_lanc if b["psnr_y"]["valid"]]

    worst_vmaf_delta = sorted(paired, key=lambda x: x["d_vmaf_neg_vs_lanc"])[:8]
    worst_psnr_delta = sorted(paired, key=lambda x: x["d_psnr_vs_lanc"])[:8]
    worst_etemp = sorted([p for p in paired if p["e_temporal"] is not None], key=lambda x: -x["e_temporal"])[:8]

    return {
        "overall": overall,
        "mean_bdrate_vmaf_neg_vs_1080p_pct": round(float(np.mean(valid_1080_v)), 3) if valid_1080_v else None,
        "p50_bdrate_vmaf_neg_vs_1080p_pct": round(float(np.median(valid_1080_v)), 3) if valid_1080_v else None,
        "mean_bdrate_vmaf_neg_vs_1080p_akima_pct": round(float(np.mean(valid_1080_v_ak)), 3) if valid_1080_v_ak else None,
        "bdrate_valid_pairs_vs_1080p": f"{len(valid_1080_v)}/{len(bd_vs_1080)}",
        "mean_bdrate_vmaf_neg_vs_lanczos_pct": round(float(np.mean(valid_lanc_v)), 3) if valid_lanc_v else None,
        "mean_bdrate_vmaf_neg_vs_lanczos_akima_pct": round(float(np.mean(valid_lanc_v_ak)), 3) if valid_lanc_v_ak else None,
        "mean_bdrate_psnr_vs_lanczos_pct": round(float(np.mean(valid_lanc_p)), 3) if valid_lanc_p else None,
        "by_codec": _agg("codec"),
        "by_mode": _agg("mode"),
        "by_crf": _agg("crf"),
        "by_clip": _agg("source_content_id"),
        "bdrate_vs_1080p_detail": bd_vs_1080,
        "bdrate_vs_lanczos_detail": bd_vs_lanc,
        "worst_badcases_vmaf_delta": worst_vmaf_delta,
        "worst_badcases_psnr_delta": worst_psnr_delta,
        "worst_badcases_etemp": worst_etemp,
    }


def _pick_tier_key(models_map: dict[str, Any], tier: str, res_label: str) -> str | None:
    for suffix in (f"client_{tier}_{res_label}_prior", f"client_{tier}_{res_label}_noprior"):
        if suffix in models_map:
            return suffix
    for k in sorted(models_map):
        if f"client_{tier}_" in k:
            return k
    return sorted(models_map)[0] if models_map else None


# ---------------------------------------------------------------------------------------------
# Idea #367: build the ABR ladder from the measured per-stream RD curves (PCHIP, log-bitrate).
# There is deliberately NO hardcoded static VMAF base in this path.
# ---------------------------------------------------------------------------------------------


def _serialize_native_rd(native_rd: dict[tuple[str, str], list[dict[str, float]]] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not native_rd:
        return out
    for (cid, codec), pts in sorted(native_rd.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        rows = []
        for p in pts or []:
            try:
                rows.append(
                    {
                        "es_bitrate_kbps": round(float(p["es_bitrate_kbps"]), 3),
                        "vmaf_neg": round(float(p["vmaf_neg"]), 3),
                        "psnr_y": round(float(p.get("psnr_y", 0.0)), 4),
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue
        if rows:
            out.append({"cid": cid, "codec": codec, "points": rows})
    return out


def _deserialize_native_rd(payload: Any) -> dict[tuple[str, str], list[dict[str, float]]]:
    grouped: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    if not isinstance(payload, list):
        return grouped
    for item in payload:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("cid", ""))
        codec = str(item.get("codec", "unknown"))
        for p in item.get("points", []) or []:
            try:
                grouped[(cid, codec)].append(
                    {
                        "es_bitrate_kbps": float(p["es_bitrate_kbps"]),
                        "vmaf_neg": float(p["vmaf_neg"]),
                        "psnr_y": float(p.get("psnr_y", 0.0)),
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue
    return grouped


def _load_report_context(path: Path | None) -> dict[str, Any]:
    """Load embedded per-stream records / native RD from an existing evaluation report."""
    ctx: dict[str, Any] = {"models": {}, "lanczos": None, "lanczos_summary": {}, "native": {}}
    if not path:
        return ctx
    p = Path(path)
    if not p.is_file():
        return ctx
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return ctx
    for tag, m in (data.get("models") or {}).items():
        if isinstance(m, dict) and isinstance(m.get("per_stream_records"), list):
            ctx["models"][tag] = m["per_stream_records"]
    baselines = data.get("baselines") or {}
    lanc = (baselines.get("A1_lanczos3") or {})
    if isinstance(lanc.get("per_stream_records"), list):
        ctx["lanczos"] = lanc["per_stream_records"]
    ctx["lanczos_summary"] = {
        k: lanc.get(k) for k in ("vmaf_neg", "psnr_y", "vmaf_phone") if lanc.get(k) is not None
    }
    native = _deserialize_native_rd(data.get("native_1080p_rd"))
    if native:
        ctx["native"] = native
    return ctx


def _vod_curves(records: list[dict[str, Any]] | None) -> dict[str, dict[str, list[tuple[float, float]]]]:
    """(cid -> codec -> [(es_bitrate_kbps, vmaf_neg)]) for VOD measured streams only."""
    curves: dict[str, dict[str, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    for r in records or []:
        if not isinstance(r, dict) or r.get("mode") != "vod":
            continue
        try:
            bitrate = float(r["es_bitrate_kbps"])
            vmaf = float(r["vmaf_neg"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(bitrate) and math.isfinite(vmaf)) or bitrate <= 0.0:
            continue
        cid = str(r.get("source_content_id", ""))
        codec = str(r.get("codec", "unknown"))
        curves[cid][codec].append((bitrate, vmaf))
    return {cid: dict(codec_map) for cid, codec_map in curves.items()}


def _group_native_rd(
    native_rd: dict[tuple[str, str], list[dict[str, float]]] | None,
) -> dict[str, dict[str, list[tuple[float, float]]]]:
    curves: dict[str, dict[str, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    for (cid, codec), pts in (native_rd or {}).items():
        for p in pts or []:
            try:
                bitrate = float(p["es_bitrate_kbps"])
                vmaf = float(p["vmaf_neg"])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(bitrate) and math.isfinite(vmaf) and bitrate > 0.0:
                curves[str(cid)][str(codec)].append((bitrate, vmaf))
    return {cid: dict(codec_map) for cid, codec_map in curves.items()}


def _interp_measured_rd(points: list[tuple[float, float]], target_kbps: float) -> dict[str, Any]:
    """PCHIP (monotone shape-preserving) interpolation in log2 bitrate.

    Out-of-range rungs are *clamped* to the nearest measured endpoint instead of being
    extrapolated, so the ladder can never invent quality that was not measured. The rung is
    flagged ``extrapolated: true`` and keeps its measured bitrate range for auditability.
    """
    merged: list[tuple[float, float]] = []
    for bitrate, vmaf in sorted(points):
        if merged and abs(math.log2(bitrate) - math.log2(merged[-1][0])) < 1e-9:
            prev_b, prev_v = merged[-1]
            merged[-1] = ((prev_b + bitrate) / 2.0, (prev_v + vmaf) / 2.0)
        else:
            merged.append((bitrate, vmaf))

    xs = np.log2(np.asarray([b for b, _ in merged], dtype=np.float64))
    ys = np.asarray([v for _, v in merged], dtype=np.float64)
    lo, hi = float(xs[0]), float(xs[-1])
    xt = math.log2(float(target_kbps))
    info: dict[str, Any] = {
        "n_points": len(merged),
        "measured_range_kbps": [round(2.0**lo, 3), round(2.0**hi, 3)],
        "extrapolated": False,
        "extrapolation": "none",
        "interpolator": "pchip",
    }

    if xt < lo - 1e-9:
        value = float(ys[0])
        info.update(extrapolated=True, extrapolation="clamped_below", interpolator="clamp")
    elif xt > hi + 1e-9:
        value = float(ys[-1])
        info.update(extrapolated=True, extrapolation="clamped_above", interpolator="clamp")
    elif len(xs) >= 2:
        if _PchipInterpolator is not None:
            value = float(_PchipInterpolator(xs, ys)(xt))
            info["interpolator"] = "pchip"
        else:
            value = float(np.interp(xt, xs, ys))
            info["interpolator"] = "numpy_interp"
    else:
        value = float(ys[0])
        info.update(extrapolated=True, extrapolation="single_point", interpolator="single_point")

    value = float(min(100.0, max(0.0, value)))
    info["vmaf_neg"] = round(value, 3)
    return info


def _rung_from_measured(
    curves_by_clip: dict[str, dict[str, list[tuple[float, float]]]] | None,
    clips: list[str],
    clip_weights: dict[str, float],
    target_kbps: float,
) -> dict[str, Any] | None:
    if not curves_by_clip:
        return None
    clip_values: list[float] = []
    weights: list[float] = []
    detail: list[dict[str, Any]] = []
    for cid in clips:
        codec_map = curves_by_clip.get(cid) or {}
        if not codec_map:
            continue
        per_codec = []
        for codec, pts in codec_map.items():
            if not pts:
                continue
            interp = _interp_measured_rd(pts, target_kbps)
            per_codec.append(interp["vmaf_neg"])
            detail.append({"cid": cid, "codec": codec, **interp})
        if per_codec:
            clip_values.append(float(np.mean(per_codec)))
            weights.append(float(clip_weights.get(cid, 1.0)))
    if not clip_values:
        return None

    weight_sum = float(sum(weights)) or float(len(weights))
    value = sum(v * w for v, w in zip(clip_values, weights)) / weight_sum
    ranges = [d["measured_range_kbps"] for d in detail]
    interpolators = sorted({d["interpolator"] for d in detail})
    extrapolations = sorted({d["extrapolation"] for d in detail if d["extrapolated"]})
    return {
        "vmaf_neg": round(float(value), 3),
        "n_curves": len(detail),
        "measured_range_kbps": [
            round(min(r[0] for r in ranges), 3),
            round(max(r[1] for r in ranges), 3),
        ],
        "interpolator": interpolators[0] if len(interpolators) == 1 else "mixed:" + ",".join(interpolators),
        "extrapolated": bool(extrapolations),
        "extrapolation": extrapolations or ["none"],
    }


def _ladder_from_specs(
    specs: list[dict[str, Any]],
    clips: list[str],
    clip_weights: dict[str, float],
    warnings: list[str],
    label: str,
) -> list[dict[str, Any]]:
    rungs: list[dict[str, Any]] = []
    for spec in specs:
        rung = _rung_from_measured(spec.get("curves"), clips, clip_weights, float(spec["bitrate_kbps"]))
        if rung is None:
            warnings.append(f"{label}: no measured curve for rung {spec['name']}")
            continue
        rungs.append(
            {
                "name": spec["name"],
                "bitrate_kbps": float(spec["bitrate_kbps"]),
                "eff_vmaf_neg": rung["vmaf_neg"],
                "source": spec["source"],
                "proxy": bool(spec.get("proxy", False)),
                **{
                    k: rung[k]
                    for k in (
                        "n_curves",
                        "measured_range_kbps",
                        "interpolator",
                        "extrapolated",
                        "extrapolation",
                    )
                },
            }
        )
    rungs.sort(key=lambda r: r["bitrate_kbps"])
    # Isotonic projection: aggregated buckets can jitter by a few hundredths of a point.
    for i in range(1, len(rungs)):
        if rungs[i]["eff_vmaf_neg"] < rungs[i - 1]["eff_vmaf_neg"]:
            rungs[i]["eff_vmaf_neg"] = rungs[i - 1]["eff_vmaf_neg"]
            rungs[i]["monotone_projected"] = True
    return rungs


def _clip_difficulty_scores(
    curves: dict[str, dict[str, list[tuple[float, float]]]],
    native_curves: dict[str, dict[str, list[tuple[float, float]]]],
) -> tuple[dict[str, float], str]:
    """Measured content difficulty.

    Primary metric = inverse measured VMAF-NEG at the 540p 1100 kbps rung, i.e. content that
    looks worse at the same rung is harder. Fallbacks: Lanczos BD-rate vs native 1080p, then
    inverse measured RD slope. Higher score == harder content.
    """
    rung_values: dict[str, list[float]] = defaultdict(list)
    bd_by_clip: dict[str, list[float]] = defaultdict(list)
    slope_by_clip: dict[str, list[float]] = defaultdict(list)
    for cid, codec_map in curves.items():
        for codec, pts in codec_map.items():
            if len(pts) < 2:
                continue
            interp = _interp_measured_rd(pts, RUNG_BITRATES_KBPS["540p"])
            rung_values[cid].append(float(interp["vmaf_neg"]))
            bitrates = [b for b, _ in pts]
            vmafs = [v for _, v in pts]
            span = math.log2(max(bitrates) / min(bitrates))
            gain = max(vmafs) - min(vmafs)
            if span > 1e-9 and gain > 1e-9:
                slope_by_clip[cid].append(span / gain)  # doublings per VMAF point
            native = (native_curves.get(cid) or {}).get(codec) or []
            if len(native) >= 2:
                bd = compute_pchip_bdrate(
                    [b for b, _ in native],
                    [v for _, v in native],
                    [b for b, _ in pts],
                    [v for _, v in pts],
                )
                if bd.get("valid") and bd.get("bd_rate_pct") is not None:
                    bd_by_clip[cid].append(float(bd["bd_rate_pct"]))

    if rung_values:
        scores = {cid: round(100.0 - float(np.mean(v)), 4) for cid, v in rung_values.items()}
        return scores, "inverse_measured_vmaf_neg_at_540p_1100kbps"
    if bd_by_clip:
        return (
            {cid: round(float(np.mean(v)), 4) for cid, v in bd_by_clip.items()},
            "lanczos_bdrate_vs_native1080p_pct",
        )
    if slope_by_clip:
        return (
            {cid: round(float(np.mean(v)), 6) for cid, v in slope_by_clip.items()},
            "inverse_lanczos_rd_slope_log2_kbps_per_vmaf_point",
        )
    return {}, "unavailable"


def _assign_difficulty_buckets(
    scores: dict[str, float], traffic_weights: dict[str, float]
) -> tuple[dict[str, list[str]], list[str]]:
    """Rank clips by measured difficulty and cut them at the 35% / 80% traffic quantiles."""
    members: dict[str, list[str]] = {name: [] for name in DIFFICULTY_BUCKETS}
    warnings: list[str] = []
    ordered = sorted(scores, key=lambda cid: (scores[cid], cid))
    n = len(ordered)
    if n == 0:
        return members, warnings
    if n == 1:
        return {name: list(ordered) for name in DIFFICULTY_BUCKETS}, warnings

    easy_end = traffic_weights["Easy"]
    medium_end = traffic_weights["Easy"] + traffic_weights["Medium"]
    for idx, cid in enumerate(ordered):
        midpoint = (idx + 0.5) / n
        if midpoint < easy_end:
            members["Easy"].append(cid)
        elif midpoint < medium_end:
            members["Medium"].append(cid)
        else:
            members["Hard"].append(cid)

    fallback_index = {"Easy": 0, "Medium": n // 2, "Hard": n - 1}
    for name in DIFFICULTY_BUCKETS:
        if not members[name]:
            nearest = ordered[fallback_index[name]]
            members[name] = [nearest]
            warnings.append(f"bucket {name} was empty after quantile cut; reused nearest clip {nearest}")
    return members, warnings


def _clip_record_counts(records: list[dict[str, Any]] | None) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for r in records or []:
        if isinstance(r, dict) and r.get("mode") == "vod":
            counts[str(r.get("source_content_id", ""))] += 1
    return dict(counts)


def _resolve_curves(
    primary: dict[str, Any] | None,
    primary_label: str,
    fallbacks: list[tuple[str, dict[str, Any] | None]],
) -> tuple[dict[str, Any] | None, str]:
    if primary:
        return primary, primary_label
    for label, curves in fallbacks:
        if curves:
            return curves, label
    return None, "unavailable"


def _summary_mean_vmaf(summary: dict[str, Any] | None, clips: list[str]) -> float | None:
    if not summary:
        return None
    by_clip = summary.get("by_clip") or {}
    vals = [float(by_clip[c]["vmaf_neg"]) for c in clips if c in by_clip]
    if vals:
        return float(np.mean(vals))
    overall = summary.get("overall") or {}
    if overall.get("vmaf_neg") is not None:
        return float(overall["vmaf_neg"])
    return None


def _summary_fallback_ladder(
    members: list[str],
    models_540: dict[str, Any],
    models_720: dict[str, Any],
    lanczos_summary: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Last-resort degraded ladder when no per-stream RD curves are embedded in a report.

    Values stay summary-derived and are flat across rungs; they are explicitly flagged
    ``degraded`` so nobody mistakes them for measured PCHIP interpolation.
    """
    primary_540 = next(iter(models_540.values()), None)
    primary_720 = next(iter(models_720.values()), None)
    vmaf_std = lanczos_summary.get("vmaf_neg")
    if vmaf_std is None:
        vmaf_std = _summary_mean_vmaf(primary_540, members) or _summary_mean_vmaf(primary_720, members)
    vmaf_std = float(vmaf_std) if vmaf_std is not None else 0.0

    def _flat(names: list[str], vals: list[float], source: str) -> list[dict[str, Any]]:
        isotonic = np.maximum.accumulate(np.asarray(vals, dtype=np.float64)).tolist()
        return [
            {
                "name": name,
                "bitrate_kbps": RUNG_BITRATES_KBPS[name.split("+")[0]],
                "eff_vmaf_neg": round(v, 3),
                "source": f"{source}_summary_fallback",
                "n_curves": 0,
                "measured_range_kbps": None,
                "interpolator": "none",
                "extrapolated": True,
                "extrapolation": ["summary_fallback"],
                "proxy": True,
                "degraded": True,
            }
            for name, v in zip(names, isotonic)
        ]

    std_ladder = _flat(
        ["360p", "540p", "720p", "1080p"],
        [vmaf_std, vmaf_std, vmaf_std, vmaf_std],
        "lanczos",
    )
    tiers: dict[str, list[dict[str, Any]]] = {}
    for tier in ("L", "S", "P"):
        tag540 = _pick_tier_key(models_540, tier, "540p")
        tag720 = _pick_tier_key(models_720, tier, "720p")
        v540 = _summary_mean_vmaf(models_540.get(tag540) if tag540 else None, members)
        v720 = _summary_mean_vmaf(models_720.get(tag720) if tag720 else None, members)
        v540 = float(v540) if v540 is not None else vmaf_std
        v720 = float(v720) if v720 is not None else max(vmaf_std, v540)
        tiers[tier] = _flat(
            ["360p", "540p+SR", "720p+SR", "1080p"],
            [vmaf_std, v540, v720, max(v720, vmaf_std)],
            f"client_{tier}",
        )
    return std_ladder, tiers


def _pick_primary_bucket(bucket_ladders: dict[str, Any]) -> str | None:
    for name in ("Medium", "Easy", "Hard"):
        if name in bucket_ladders and bucket_ladders[name].get("std_ladder"):
            return name
    for name in bucket_ladders:
        if bucket_ladders[name].get("std_ladder"):
            return name
    return None


def build_three_bucket_ladder(
    models_540: dict[str, Any],
    models_720: dict[str, Any],
    report_540_path: Path,
    report_720_path: Path | None,
    *,
    lanczos_540: list[dict[str, Any]] | None = None,
    lanczos_720: list[dict[str, Any]] | None = None,
    native_1080p_rd: dict[tuple[str, str], list[dict[str, float]]] | None = None,
) -> dict[str, Any]:
    """Build the 3-bucket x L/S/P ABR ladder from measured per-stream RD curves.

    Every rung is the PCHIP-interpolated VMAF-NEG at 540p=1100 kbps, 720p=2200 kbps and
    native 1080p=4500 kbps (360p=500 kbps is a conservative low-end proxy). Buckets are
    assigned from measured Lanczos difficulty at the 35% / 45% / 20% traffic split.
    """
    warnings: list[str] = []
    ctx_main = _load_report_context(report_540_path)
    ctx_companion = _load_report_context(report_720_path)

    def _is_540_map(models_map: dict[str, Any]) -> bool:
        return any("_540p_" in k for k in models_map)

    def _is_720_map(models_map: dict[str, Any]) -> bool:
        return any("_720p_" in k for k in models_map)

    if _is_540_map(models_540) or not _is_720_map(models_720):
        ctx_540, ctx_720 = ctx_main, ctx_companion
    else:
        ctx_540, ctx_720 = ctx_companion, ctx_main

    rec540: dict[str, list[dict[str, Any]]] = {
        tag: m["per_stream_records"]
        for tag, m in models_540.items()
        if isinstance(m, dict) and isinstance(m.get("per_stream_records"), list)
    }
    rec720: dict[str, list[dict[str, Any]]] = {
        tag: m["per_stream_records"]
        for tag, m in models_720.items()
        if isinstance(m, dict) and isinstance(m.get("per_stream_records"), list)
    }
    if not rec540:
        rec540 = ctx_540.get("models", {})
    if not rec720:
        rec720 = ctx_720.get("models", {})

    lanc540_recs = lanczos_540 or ctx_540.get("lanczos")
    lanc720_recs = lanczos_720 or ctx_720.get("lanczos")
    if lanczos_540 is None and lanc720_recs and not lanc540_recs and rec540:
        # Current report is the 720p run: its raw records are keyed to 720p models.
        warnings.append("no 540p Lanczos raw records; 540p rungs use 720p measured proxy")
    if lanczos_720 is None and lanc540_recs and not lanc720_recs and rec720:
        warnings.append("no 720p Lanczos raw records; 720p rungs use 540p measured proxy")

    if native_1080p_rd:
        native_rd = native_1080p_rd
    elif ctx_540.get("native"):
        native_rd = ctx_540["native"]
    elif ctx_720.get("native"):
        native_rd = ctx_720["native"]
    else:
        native_rd = {}
        warnings.append("no native 1080p RD curve; 1080p rungs fall back to measured SR proxies")

    lanc540 = _vod_curves(lanc540_recs)
    lanc720 = _vod_curves(lanc720_recs)
    native_curves = _group_native_rd(native_rd)

    tier_keys_540 = {tier: _pick_tier_key(models_540, tier, "540p") for tier in ("L", "S", "P")}
    tier_keys_720 = {tier: _pick_tier_key(models_720, tier, "720p") for tier in ("L", "S", "P")}
    model540_curves = {
        tier: _vod_curves(rec540.get(tag)) if tag else {} for tier, tag in tier_keys_540.items()
    }
    model720_curves = {
        tier: _vod_curves(rec720.get(tag)) if tag else {} for tier, tag in tier_keys_720.items()
    }

    difficulty_curves = (
        lanc540
        or lanc720
        or next((c for c in model540_curves.values() if c), {})
        or next((c for c in model720_curves.values() if c), {})
        or native_curves
    )
    difficulty_scores, difficulty_metric = _clip_difficulty_scores(difficulty_curves, native_curves)
    members_map, bucket_warnings = _assign_difficulty_buckets(
        difficulty_scores if difficulty_scores else {
            cid: float(idx) for idx, cid in enumerate(sorted(lanc540 or lanc720))
        },
        BUCKET_TRAFFIC_WEIGHTS,
    )
    warnings.extend(bucket_warnings)
    if not difficulty_scores:
        # No measured curves at all: keep the legacy content->bucket mapping as a degraded fallback.
        members_map = {name: list(cids) for name, cids in CONTENT_BUCKETS.items()}
        warnings.append("no measured curves found; degraded content bucket mapping used")

    weight_records = (
        lanc540_recs
        or lanc720_recs
        or next((v for v in rec540.values() if v), None)
        or next((v for v in rec720.values() if v), None)
    )
    clip_weights = _clip_record_counts(weight_records)
    all_known_clips = set().union(*[set(m) for m in members_map.values()]) if members_map else set()
    for cid in all_known_clips:
        clip_weights.setdefault(cid, 1.0)

    bucket_ladders: dict[str, Any] = {}
    for bucket_name in DIFFICULTY_BUCKETS:
        members = [c for c in members_map.get(bucket_name, []) if c]
        if not members:
            warnings.append(f"bucket {bucket_name} has no measured clip; skipped")
            continue

        std_specs: list[dict[str, Any]] = []
        std_540, src_540 = _resolve_curves(
            lanc540, "lanczos_540p", [("lanczos_720p_proxy", lanc720)]
        )
        std_720, src_720 = _resolve_curves(
            lanc720, "lanczos_720p", [("lanczos_540p_proxy", lanc540)]
        )
        std_1080, src_1080 = _resolve_curves(
            native_curves, "native_1080p", [("lanczos_720p_proxy", lanc720), ("lanczos_540p_proxy", lanc540)]
        )
        std_specs.extend(
            [
                {"name": "360p", "bitrate_kbps": RUNG_BITRATES_KBPS["360p"], "curves": std_540, "source": "lanczos_540p_low_end_proxy@360p", "proxy": True},
                {"name": "540p", "bitrate_kbps": RUNG_BITRATES_KBPS["540p"], "curves": std_540, "source": src_540, "proxy": "proxy" in src_540},
                {"name": "720p", "bitrate_kbps": RUNG_BITRATES_KBPS["720p"], "curves": std_720, "source": src_720, "proxy": "proxy" in src_720},
                {"name": "1080p", "bitrate_kbps": RUNG_BITRATES_KBPS["1080p"], "curves": std_1080, "source": src_1080, "proxy": "proxy" in src_1080},
            ]
        )
        std_ladder = _ladder_from_specs(std_specs, members, clip_weights, warnings, f"{bucket_name}/std")

        tiers_ladders: dict[str, list[dict[str, Any]]] = {}
        for tier in ("L", "S", "P"):
            m540 = model540_curves.get(tier) or {}
            m720 = model720_curves.get(tier) or {}
            sr_540, src_sr540 = _resolve_curves(
                m540,
                f"client_{tier}_540p",
                [("client_%s_540p_proxy_from_720p" % tier, m720), ("lanczos_540p", std_540)],
            )
            sr_720, src_sr720 = _resolve_curves(
                m720,
                f"client_{tier}_720p",
                [("client_%s_720p_proxy_from_540p" % tier, m540), ("lanczos_720p", std_720)],
            )
            sr_1080, src_sr1080 = _resolve_curves(
                native_curves,
                "native_1080p",
                [("lanczos_720p_proxy", std_720), ("client_%s_540p_proxy" % tier, m540)],
            )
            tier_specs = [
                {"name": "360p", "bitrate_kbps": RUNG_BITRATES_KBPS["360p"], "curves": std_540, "source": "lanczos_540p_low_end_proxy@360p", "proxy": True},
                {"name": "540p+SR", "bitrate_kbps": RUNG_BITRATES_KBPS["540p"], "curves": sr_540, "source": src_sr540, "proxy": "proxy" in src_sr540},
                {"name": "720p+SR", "bitrate_kbps": RUNG_BITRATES_KBPS["720p"], "curves": sr_720, "source": src_sr720, "proxy": "proxy" in src_sr720},
                {"name": "1080p", "bitrate_kbps": RUNG_BITRATES_KBPS["1080p"], "curves": sr_1080, "source": src_sr1080, "proxy": "proxy" in src_sr1080},
            ]
            tiers_ladders[tier] = _ladder_from_specs(
                tier_specs, members, clip_weights, warnings, f"{bucket_name}/{tier}"
            )
            if not tiers_ladders[tier]:
                warnings.append(f"{bucket_name}/{tier}: empty SR ladder")

        if not std_ladder:
            fallback_std, fallback_tiers = _summary_fallback_ladder(
                members, models_540, models_720, ctx_540.get("lanczos_summary", {})
            )
            std_ladder = fallback_std
            tiers_ladders = {tier: tiers_ladders.get(tier) or fallback_tiers[tier] for tier in ("L", "S", "P")}
            warnings.append(f"{bucket_name}: degraded summary fallback ladder (no measured curves)")

        bucket_ladders[bucket_name] = {
            "traffic_weight": BUCKET_TRAFFIC_WEIGHTS[bucket_name],
            "clips": members,
            "difficulty_score": round(float(np.mean([difficulty_scores[c] for c in members if c in difficulty_scores])), 4)
            if any(c in difficulty_scores for c in members)
            else None,
            "std_ladder": std_ladder,
            "tiers": tiers_ladders,
        }

    primary_bucket = _pick_primary_bucket(bucket_ladders)
    if primary_bucket is None:
        raise RuntimeError("Unable to build any measured ABR ladder bucket (no streams/curves available)")

    ref_models = models_540 if models_540 else models_720
    pref_key = _pick_tier_key(ref_models, "S", "540p") if ref_models else None
    chosen_m = ref_models.get(pref_key) if (ref_models and pref_key) else None
    delta_540_all = (
        float(chosen_m["overall"]["d_vmaf_neg_vs_lanc"])
        if chosen_m and chosen_m.get("overall", {}).get("d_vmaf_neg_vs_lanc") is not None
        else None
    )
    crf22 = chosen_m.get("by_crf", {}).get("22", {}).get("vmaf_neg") if chosen_m else None
    crf26 = chosen_m.get("by_crf", {}).get("26", {}).get("vmaf_neg") if chosen_m else None

    return {
        "builder_version": "idea367_measured_pchip_v1",
        "method": "per_vod_measured_rd_pchip_log2_bitrate",
        "interpolation": {
            "scheme": "PchipInterpolator" if _PchipInterpolator is not None else "numpy.interp",
            "domain": "log2(es_bitrate_kbps)",
            "out_of_range": "clamp_to_nearest_measured_endpoint",
            "aggregation": "mean_over_codecs_then_stream_count_weighted_mean_over_clips",
        },
        "rung_bitrates_kbps": dict(RUNG_BITRATES_KBPS),
        "bucket_policy": {
            "traffic_weights": dict(BUCKET_TRAFFIC_WEIGHTS),
            "assignment": "measured_content_difficulty_traffic_quantiles",
            "difficulty_metric": difficulty_metric,
            "difficulty_by_clip": {cid: round(float(v), 4) for cid, v in sorted(difficulty_scores.items())},
            "bucket_members": {name: list(members_map.get(name, [])) for name in DIFFICULTY_BUCKETS},
        },
        "degraded": any(
            rung.get("n_curves", 0) in (0, None)
            for b_data in bucket_ladders.values()
            for rung in b_data.get("std_ladder", [])
        ),
        "warnings": warnings,
        "source_report": str(report_540_path),
        "companion_720p_report": str(report_720_path) if report_720_path else None,
        "primary_model_540p": pref_key,
        "measured_540p_vmaf_neg_all": chosen_m["overall"]["vmaf_neg"] if chosen_m else None,
        "measured_540p_delta_vs_lanczos_all": delta_540_all,
        "measured_540p_crf22_vmaf_neg": crf22,
        "measured_540p_crf26_vmaf_neg": crf26,
        "std_ladder": bucket_ladders[primary_bucket]["std_ladder"],
        "sr_ladder": bucket_ladders[primary_bucket]["tiers"].get("S")
        or next(iter(bucket_ladders[primary_bucket]["tiers"].values())),
        "bucket_ladders": bucket_ladders,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Empirical full-val BD-rate, badcase audit, and 3-bucket ABR ladder builder")
    parser.add_argument("--ckpt-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--res", default="540p", choices=["540p", "720p"])
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument("--max-streams", type=int, default=0, help=">0 picks stratified VOD curves for fast pilot audit")
    parser.add_argument("--baked-fp16", action="store_true", help="Evaluate V3 models using exact folded+baked FP16 path")
    parser.add_argument("--vmaf-workers", type=int, default=8)
    parser.add_argument("--companion-720p-report", type=Path, default=None)
    parser.add_argument("--report-out", type=Path, default=ROOT / "reports" / "eval_models_bdrate_and_badcases.json")
    parser.add_argument("--ladder-out", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scale = 2.0 if args.res == "540p" else 1.5
    all_streams, val_streams, anchor_info = load_eval_streams(args.split, args.res, args.max_streams)
    if not val_streams:
        raise RuntimeError(f"No evaluation streams found for split={args.split}, res={args.res}")
    if anchor_info.get("discovered_count"):
        print(
            f"[AnchorGrid] discovered {anchor_info['discovered_count']} CRF18/CRF42 anchor stream(s) "
            f"for split={args.split}",
            flush=True,
        )

    gt_u8_map, lr_u8_map, raft_map = load_val_y_and_raft(val_streams, max_frames=args.max_frames)
    if args.split == "val" and args.max_frames == 30:
        native1080_rd = load_native_1080p_rd(ROOT / "reports" / "baselines_val.csv")
    else:
        native1080_rd = compute_native_1080p_rd(all_streams, gt_u8_map, split=args.split, max_frames=args.max_frames, vmaf_workers=args.vmaf_workers)
        if not native1080_rd and args.split == "val":
            native1080_rd = load_native_1080p_rd(ROOT / "reports" / "baselines_val.csv")

    fsr_mod = FSR1Baseline(scale=scale).to(device)
    lanc_recs = evaluate_method(
        "A1_lanczos3", lambda x: lanczos3_upscale(x, scale), 2, False,
        val_streams, gt_u8_map, lr_u8_map, raft_map, device, vmaf_workers=args.vmaf_workers,
    )
    fsr_recs = evaluate_method(
        "A1plus_fsr1", lambda x: fsr_mod(x), 2, False,
        val_streams, gt_u8_map, lr_u8_map, raft_map, device, vmaf_workers=args.vmaf_workers,
    )

    ckpt_paths = discover_checkpoints(args.ckpt_dir, res_label=args.res)
    if not ckpt_paths:
        raise FileNotFoundError(f"No client checkpoints found in {args.ckpt_dir} for res={args.res}")

    models_report: dict[str, Any] = {}
    for ckpt_p in ckpt_paths:
        state = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model, arch_v, p_dim = instantiate_model_from_ckpt(state, device)
        tag = ckpt_p.name.replace("_best.pt", "").replace("_latest.pt", "")
        ckpt_sz = int(ckpt_p.stat().st_size)
        m_cache = ROOT / "dataset" / f".cache_eval_ckpt_{tag}_{args.split}_{args.res}_{len(val_streams)}_{args.max_frames}_fp16{int(args.baked_fp16)}_{ckpt_sz}.json"
        recs = None
        if m_cache.is_file():
            try:
                loaded_r = json.loads(m_cache.read_text(encoding="utf-8"))
                if isinstance(loaded_r, list) and len(loaded_r) == len(val_streams):
                    recs = loaded_r
                    print(f"  [{tag}] loaded cached checkpoint eval ({len(recs)} streams) <- {m_cache.name}", flush=True)
            except Exception:
                recs = None
        if recs is None:
            recs = evaluate_method(
                tag,
                model,
                p_dim,
                bool(state.get("use_prior", True)),
                val_streams,
                gt_u8_map,
                lr_u8_map,
                raft_map,
                device,
                vmaf_workers=args.vmaf_workers,
                baked_fp16=args.baked_fp16,
            )
            try:
                m_cache.write_text(json.dumps(recs), encoding="utf-8")
            except Exception:
                pass
        summary = summarize_records(recs, lanc_recs, fsr_recs, native1080_rd)
        summary["ckpt_path"] = str(ckpt_p)
        summary["epoch"] = int(state.get("epoch", 0))
        summary["arch_version"] = arch_v
        summary["prior_dim"] = p_dim
        summary["baked_fp16"] = bool(args.baked_fp16)
        # Idea #367: persist raw per-stream RD points so the ladder builder (and any later
        # report-only rebuild) can run true PCHIP interpolation instead of a global mean.
        summary["per_stream_records"] = recs
        models_report[tag] = summary
        ov = summary["overall"]
        print(
            f"[Audit] {tag} ({arch_v}, ep={summary['epoch']}, fp16={args.baked_fp16}): "
            f"PSNR={ov['psnr_y']:.3f}dB (dLanc={ov['d_psnr_vs_lanc']:+.3f}) | "
            f"VMAF-NEG={ov['vmaf_neg']:.2f} (dLanc={ov['d_vmaf_neg_vs_lanc']:+.2f}) | "
            f"VMAF-Phone={ov['vmaf_phone']:.2f} | Etemp={ov['e_temporal']} | "
            f"BD-rate(vsLanc PCHIP/Akima)={summary['mean_bdrate_vmaf_neg_vs_lanczos_pct']}%/{summary['mean_bdrate_vmaf_neg_vs_lanczos_akima_pct']}% | "
            f"BD-rate(vs1080 PCHIP/Akima)={summary['mean_bdrate_vmaf_neg_vs_1080p_pct']}%/{summary['mean_bdrate_vmaf_neg_vs_1080p_akima_pct']}%",
            flush=True,
        )

    payload = {
        "ckpt_dir": str(args.ckpt_dir),
        "split": args.split,
        "res_label": args.res,
        "max_frames": args.max_frames,
        "baked_fp16": bool(args.baked_fp16),
        "num_val_streams": len(val_streams),
        "anchor_grid": anchor_info,
        "native_1080p_rd": _serialize_native_rd(native1080_rd),
        "baselines": {
            "A1_lanczos3": {
                "psnr_y": round(float(np.mean([r["psnr_y"] for r in lanc_recs])), 4),
                "vmaf_neg": round(float(np.mean([r["vmaf_neg"] for r in lanc_recs])), 3),
                "vmaf_phone": round(float(np.mean([r["vmaf_phone"] for r in lanc_recs])), 3),
                "e_temporal": round(float(np.mean([r["e_temporal"] for r in lanc_recs if r["e_temporal"] is not None])), 6),
                "per_stream_records": lanc_recs,
            },
            "A1plus_fsr1": {
                "psnr_y": round(float(np.mean([r["psnr_y"] for r in fsr_recs])), 4),
                "vmaf_neg": round(float(np.mean([r["vmaf_neg"] for r in fsr_recs])), 3),
                "vmaf_phone": round(float(np.mean([r["vmaf_phone"] for r in fsr_recs])), 3),
                "e_temporal": round(float(np.mean([r["e_temporal"] for r in fsr_recs if r["e_temporal"] is not None])), 6),
                "per_stream_records": fsr_recs,
            },
        },
        "models": models_report,
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Saved] Empirical audit report -> {args.report_out}", flush=True)

    ladder_out = args.ladder_out
    if ladder_out is None and args.split == "val":
        ladder_out = ROOT / "reports" / "empirical_sr_ladder.json"
    if ladder_out is not None:
        models_720: dict[str, Any] = {}
        if args.companion_720p_report is not None and args.companion_720p_report.is_file():
            models_720 = json.loads(args.companion_720p_report.read_text(encoding="utf-8")).get("models", {})

        ladder_payload = build_three_bucket_ladder(
            models_540=models_report if args.res == "540p" else models_720,
            models_720=models_720 if args.res == "540p" else models_report,
            report_540_path=args.report_out,
            report_720_path=args.companion_720p_report,
            lanczos_540=lanc_recs if args.res == "540p" else None,
            lanczos_720=lanc_recs if args.res == "720p" else None,
            native_1080p_rd=native1080_rd,
        )
        ladder_out.parent.mkdir(parents=True, exist_ok=True)
        ladder_out.write_text(json.dumps(ladder_payload, indent=2), encoding="utf-8")
        print(f"[Saved] Calibrated 3-bucket ABR ladder -> {ladder_out}", flush=True)


if __name__ == "__main__":
    main()
