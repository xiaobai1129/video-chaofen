"""Stage 2 Unbiased Rate-Distortion Evaluation Protocol:
- PSNR-Y, PSNR-U, PSNR-V (limited-range [0, 255] uint8 / float32)
- Official Netflix VMAF v0.6.1 & VMAF v0.6.1 NEG via locked JSON models
- Occlusion-masked Temporal Warping Error (E_temporal)
- Strict PCHIP BD-rate with non-empty common quality interval check (zero extrapolation)
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import Akima1DInterpolator, PchipInterpolator


PROJECT_ROOT = Path("/root/workspace/video-chaofen")
VMAF_BIN = PROJECT_ROOT / "tools" / "vmaf"
VMAF_MODEL_STD = PROJECT_ROOT / "tools" / "vmaf_models" / "vmaf_v0.6.1.json"
VMAF_MODEL_NEG = PROJECT_ROOT / "tools" / "vmaf_models" / "vmaf_v0.6.1neg.json"


def compute_psnr(pred: np.ndarray, target: np.ndarray, data_range: float = 255.0) -> float:
    """Compute PSNR between two arrays in [0, data_range]."""
    if pred.ndim >= 3 and pred.shape[0] > 16:
        sq_sum = 0.0
        for s0 in range(0, int(pred.shape[0]), 12):
            d = pred[s0 : s0 + 12].astype(np.float32) - target[s0 : s0 + 12].astype(np.float32)
            sq_sum += float(np.sum(d * d, dtype=np.float64))
        mse = sq_sum / float(pred.size)
    else:
        diff = pred.astype(np.float64) - target.astype(np.float64)
        mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * np.log10((data_range * data_range) / mse))


def run_vmaf_y4m(
    ref_y_frames: np.ndarray,
    dist_y_frames: np.ndarray,
    width: int,
    height: int,
    threads: int = 8,
) -> dict[str, float]:
    """Run official Netflix VMAF binary on uint8 Y-plane stacks (T, H, W) via raw YUV420p files.

    Neutral U/V planes (128) are supplied when evaluating Y-only SR outputs so Y-plane
    VMAF v0.6.1 and VMAF v0.6.1 NEG scores are exact and reproducible.
    """
    t, h, w = ref_y_frames.shape
    assert dist_y_frames.shape == (t, h, w)
    uv_2_bytes = bytes([128]) * (2 * (w // 2) * (h // 2))

    tmp_base = None
    try:
        if Path("/dev/shm").is_dir() and shutil.disk_usage("/dev/shm").free > 4 * 1024**3:
            tmp_base = "/dev/shm"
    except OSError:
        tmp_base = None

    with tempfile.TemporaryDirectory(dir=tmp_base) as tmpdir:
        tmp = Path(tmpdir)
        ref_yuv = tmp / "ref.yuv"
        dist_yuv = tmp / "dist.yuv"
        out_json = tmp / "vmaf.json"

        with open(ref_yuv, "wb") as fr, open(dist_yuv, "wb") as fd:
            for i in range(t):
                fr.write(ref_y_frames[i].tobytes())
                fr.write(uv_2_bytes)
                fd.write(dist_y_frames[i].tobytes())
                fd.write(uv_2_bytes)

        cmd = [
            str(VMAF_BIN),
            "-r", str(ref_yuv),
            "-d", str(dist_yuv),
            "-w", str(w),
            "-h", str(h),
            "-p", "420",
            "-b", "8",
            "--model", f"path={VMAF_MODEL_STD}:name=vmaf",
            "--model", f"path={VMAF_MODEL_NEG}:name=vmaf_neg",
            "--model", f"path={VMAF_MODEL_STD}:name=vmaf_phone:enable_transform=true",
            "--threads", str(threads),
            "--json",
            "-o", str(out_json),
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        data = json.loads(out_json.read_text(encoding="utf-8"))
        pooled = data.get("pooled_metrics", {})
        return {
            "vmaf": float(pooled.get("vmaf", {}).get("mean", 0.0)),
            "vmaf_neg": float(pooled.get("vmaf_neg", {}).get("mean", 0.0)),
            "vmaf_phone": float(pooled.get("vmaf_phone", {}).get("mean", 0.0)),
        }


def warp_tensor(img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Warp (B, C, H, W) using pixel-displacement optical flow (B, 2, H, W) where flow is (dx, dy)."""
    b, _, h, w = img.shape
    yy, xx = torch.meshgrid(
        torch.arange(h, device=img.device, dtype=img.dtype),
        torch.arange(w, device=img.device, dtype=img.dtype),
        indexing="ij",
    )
    grid_x = 2.0 * (xx[None, :, :] + flow[:, 0]) / max(w - 1, 1) - 1.0
    grid_y = 2.0 * (yy[None, :, :] + flow[:, 1]) / max(h - 1, 1) - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)


def compute_e_temporal(
    pred_curr: torch.Tensor,
    pred_prev: torch.Tensor,
    gt_curr: torch.Tensor,
    gt_prev: torch.Tensor,
    flow_curr_to_prev: torch.Tensor,
    valid_mask: torch.Tensor,
) -> float:
    """Compute occlusion-masked relative temporal warping error E_temporal (Eq. in Section 4.3)."""
    warped_pred = warp_tensor(pred_prev, flow_curr_to_prev)
    warped_gt = warp_tensor(gt_prev, flow_curr_to_prev)
    diff = (pred_curr - warped_pred) - (gt_curr - warped_gt)
    denom = valid_mask.sum().clamp(min=1.0)
    err = (valid_mask * diff.abs()).sum() / denom
    return float(err.item())


def _compute_bdrate_impl(
    rate_anchor: Sequence[float],
    qual_anchor: Sequence[float],
    rate_test: Sequence[float],
    qual_test: Sequence[float],
    use_akima: bool,
) -> dict[str, float | bool | None]:
    """Compute BD-rate (%) over the strict common quality interval without extrapolation."""
    ra = np.asarray(rate_anchor, dtype=np.float64)
    qa = np.asarray(qual_anchor, dtype=np.float64)
    rt = np.asarray(rate_test, dtype=np.float64)
    qt = np.asarray(qual_test, dtype=np.float64)

    ord_a = np.argsort(qa)
    qa, ra = qa[ord_a], ra[ord_a]
    ord_t = np.argsort(qt)
    qt, rt = qt[ord_t], rt[ord_t]

    keep_a = np.concatenate(([True], np.diff(qa) > 1e-6))
    qa, ra = qa[keep_a], ra[keep_a]
    keep_t = np.concatenate(([True], np.diff(qt) > 1e-6))
    qt, rt = qt[keep_t], rt[keep_t]

    if len(qa) < 2 or len(qt) < 2 or np.any(ra <= 0) or np.any(rt <= 0):
        return {"valid": False, "bd_rate_pct": None, "q_min": None, "q_max": None}

    q_min = float(max(qa.min(), qt.min()))
    q_max = float(min(qa.max(), qt.max()))
    if q_max <= q_min + 1e-6:
        return {"valid": False, "bd_rate_pct": None, "q_min": q_min, "q_max": q_max}

    grid = np.linspace(q_min, q_max, 500)
    if use_akima:
        interp_a = Akima1DInterpolator(qa, np.log(ra), extrapolate=False)(grid) if len(qa) >= 3 else np.interp(grid, qa, np.log(ra))
        interp_t = Akima1DInterpolator(qt, np.log(rt), extrapolate=False)(grid) if len(qt) >= 3 else np.interp(grid, qt, np.log(rt))
    else:
        interp_a = PchipInterpolator(qa, np.log(ra), extrapolate=False)(grid)
        interp_t = PchipInterpolator(qt, np.log(rt), extrapolate=False)(grid)

    avg_diff = (np.trapezoid(interp_t, grid) - np.trapezoid(interp_a, grid)) / (q_max - q_min)
    bd_rate = float((np.exp(avg_diff) - 1.0) * 100.0)
    return {
        "valid": True,
        "bd_rate_pct": round(bd_rate, 3),
        "q_min": round(q_min, 4),
        "q_max": round(q_max, 4),
    }


def compute_pchip_bdrate(
    rate_anchor: Sequence[float],
    qual_anchor: Sequence[float],
    rate_test: Sequence[float],
    qual_test: Sequence[float],
) -> dict[str, float | bool | None]:
    """Compute BD-rate (%) using PCHIP interpolation over the strict common quality interval."""
    return _compute_bdrate_impl(rate_anchor, qual_anchor, rate_test, qual_test, use_akima=False)


def compute_akima_bdrate(
    rate_anchor: Sequence[float],
    qual_anchor: Sequence[float],
    rate_test: Sequence[float],
    qual_test: Sequence[float],
) -> dict[str, float | bool | None]:
    """Compute Akima-interpolated BD-rate (%) over the strict common quality interval (linear if len==2)."""
    return _compute_bdrate_impl(rate_anchor, qual_anchor, rate_test, qual_test, use_akima=True)
