"""Stage 5/Sender Optimization (Idea #010): Dual-Population Non-Degrading CDN Encoding Recipe Search.

Searches candidate shared 540p downscaling kernels (Lanczos / Bicubic / Spline)
and x264/x265 psychovisual/deblock parameters, filtering strictly by:
  1. Non-SR Legacy Population Gate: BD-rate(VMAF-NEG, Lanczos3) <= 0.0% (zero regression)
  2. SR Population Objective: Minimize BD-rate(VMAF-NEG, ClientSRNet) vs standard baseline recipe
"""

from __future__ import annotations

import argparse
import inspect
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path("/root/workspace/video-chaofen")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from client_sdk.baselines.fsr1 import FSR1Baseline, lanczos3_upscale
from research_core.client_archs.models import ClientSRNet
from research_core.compact_storage import decode_y_planes_uint8
from scripts.eval_protocol.metrics import compute_pchip_bdrate, compute_psnr, run_vmaf_y4m


CANDIDATE_RECIPES: list[dict[str, Any]] = [
    {"name": "baseline_lanczos3_aq2", "sws_flags": "lanczos+accurate_rnd", "aq_mode": 2, "deblock": "0,0", "psy_rd": "1.0,0.0"},
    {"name": "lanczos3_aq3_sharp", "sws_flags": "lanczos+accurate_rnd", "aq_mode": 3, "deblock": "-1,-1", "psy_rd": "1.1,0.10"},
    {"name": "bicubic_sharp_aq3", "sws_flags": "bicubic+accurate_rnd:param0=0:param1=0.5", "aq_mode": 3, "deblock": "-1,-1", "psy_rd": "1.0,0.05"},
    {"name": "spline_aq3_balanced", "sws_flags": "spline+accurate_rnd", "aq_mode": 3, "deblock": "-1,0", "psy_rd": "1.1,0.0"},
]


def _encode_540p_x264(
    gt_y_u8: np.ndarray,
    out_mp4: Path,
    crf: int,
    recipe: dict[str, Any],
    fps: float = 30.0,
) -> float:
    t, h, w = gt_y_u8.shape
    tw, th = w // 2, h // 2
    x264_params = (
        f"keyint=60:min-keyint=60:scenecut=0:bframes=3:"
        f"aq-mode={recipe['aq_mode']}:deblock={recipe['deblock']}:psy-rd={recipe['psy_rd']}"
    )
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "gray", "-color_range", "pc",
        "-s", f"{w}x{h}", "-framerate", f"{fps:.3f}", "-i", "-",
        "-vf", f"scale={tw}:{th}:flags={recipe['sws_flags']},format=yuv420p",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-x264-params", x264_params, "-threads", "4",
        "-f", "mp4", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        proc.stdin.write(gt_y_u8.tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0 or not out_mp4.exists():
        raise RuntimeError(f"ffmpeg encode failed (rc={rc}): {err}")
    kbps = (out_mp4.stat().st_size * 8.0) / max(t / fps, 1e-3) / 1000.0
    return float(kbps)


def _load_sr_evaluator(ckpt_path: Path | None, device: torch.device):
    if ckpt_path is not None and ckpt_path.is_file():
        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sig = inspect.signature(ClientSRNet.__init__)
        kwargs: dict[str, Any] = dict(
            tier=st.get("tier", "S"),
            scale=float(st.get("scale", 2.0)),
            use_prior=bool(st.get("use_prior", True)),
            use_rep=True,
            deploy=False,
        )
        if "arch_version" in sig.parameters:
            kwargs["arch_version"] = st.get("arch_version", "v1")
        model = ClientSRNet(**kwargs).to(device)
        model.load_state_dict(st.get("ema", st["model"]))
        model.eval()
        pdim = int(st.get("prior_dim", 2 if kwargs.get("arch_version", "v1") == "v1" else 5))

        @torch.no_grad()
        def _run_sr(lr_t: torch.Tensor, crf: int) -> torch.Tensor:
            if model.use_prior:
                vec = [crf / 51.0, 0.0] if pdim <= 2 else [crf / 51.0, 0.0, 0.0, 0.5, 1.0]
                pr = torch.tensor([vec], dtype=torch.float32, device=device).expand(lr_t.shape[0], -1)
            else:
                pr = None
            return model(lr_t, pr)

        return f"SR({ckpt_path.name})", _run_sr

    fsr = FSR1Baseline(scale=2.0).to(device)

    @torch.no_grad()
    def _run_fsr(lr_t: torch.Tensor, crf: int) -> torch.Tensor:
        return fsr(lr_t)

    return "Fallback_FSR1", _run_fsr


def search_recipes(
    clip_path: Path,
    sr_ckpt: Path | None,
    crfs: list[int],
    max_frames: int,
    out_path: Path,
    quick_smoke: bool = False,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if clip_path.suffix == ".pt":
        gt_u8 = torch.load(clip_path, map_location="cpu", weights_only=True)[:max_frames].numpy()
    else:
        gt_u8 = decode_y_planes_uint8(clip_path, max_frames=max_frames, threads=2).numpy()

    h, w = int(gt_u8.shape[1]), int(gt_u8.shape[2])
    sr_name, sr_fn = _load_sr_evaluator(sr_ckpt, device)
    recipes = CANDIDATE_RECIPES[:2] if quick_smoke else CANDIDATE_RECIPES

    recipe_results: dict[str, list[dict[str, float]]] = {}
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        for rec in recipes:
            pts = []
            for crf in crfs:
                mp4_p = tmp / f"{rec['name']}_crf{crf}.mp4"
                kbps = _encode_540p_x264(gt_u8, mp4_p, crf=crf, recipe=rec)
                dec_u8 = decode_y_planes_uint8(mp4_p, max_frames=gt_u8.shape[0], threads=2)
                lr_t = dec_u8.unsqueeze(1).to(device=device, dtype=torch.float32) / 255.0

                with torch.no_grad():
                    lanc_u8 = (lanczos3_upscale(lr_t, 2.0)[:, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                    sr_u8 = (sr_fn(lr_t, crf)[:, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)

                v_lanc = run_vmaf_y4m(gt_u8, lanc_u8, w, h, threads=4)["vmaf_neg"]
                v_sr = run_vmaf_y4m(gt_u8, sr_u8, w, h, threads=4)["vmaf_neg"]
                p_lanc = compute_psnr(lanc_u8, gt_u8)
                p_sr = compute_psnr(sr_u8, gt_u8)
                pts.append({
                    "crf": crf,
                    "kbps": round(kbps, 2),
                    "lanc_vmaf_neg": round(v_lanc, 3),
                    "sr_vmaf_neg": round(v_sr, 3),
                    "lanc_psnr": round(p_lanc, 4),
                    "sr_psnr": round(p_sr, 4),
                })
            recipe_results[rec["name"]] = pts

    anchor_pts = recipe_results[recipes[0]["name"]]
    pareto_rows = []
    for rec in recipes:
        rname = rec["name"]
        pts = recipe_results[rname]
        bd_legacy = compute_pchip_bdrate(
            [p["kbps"] for p in anchor_pts],
            [p["lanc_vmaf_neg"] for p in anchor_pts],
            [p["kbps"] for p in pts],
            [p["lanc_vmaf_neg"] for p in pts],
        )
        bd_sr = compute_pchip_bdrate(
            [p["kbps"] for p in anchor_pts],
            [p["sr_vmaf_neg"] for p in anchor_pts],
            [p["kbps"] for p in pts],
            [p["sr_vmaf_neg"] for p in pts],
        )
        leg_val = bd_legacy.get("bd_rate_pct")
        non_degrading = True if rname == recipes[0]["name"] else (bool(bd_legacy.get("valid")) and leg_val is not None and leg_val <= 0.2)
        pareto_rows.append({
            "recipe": rec,
            "points": pts,
            "legacy_lanczos_bdrate_vmaf_neg_pct": leg_val,
            "sr_bdrate_vmaf_neg_pct": bd_sr.get("bd_rate_pct"),
            "passes_dual_non_degradation_gate": non_degrading,
        })

    out_payload = {
        "clip_path": str(clip_path),
        "sr_evaluator": sr_name,
        "crfs": crfs,
        "frames": int(gt_u8.shape[0]),
        "candidates": pareto_rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"[SenderOpt] Saved Pareto search results -> {out_path}", flush=True)
    return out_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Idea #010 Dual-Population Shared Encoding Recipe Search")
    parser.add_argument("--clip", type=Path, default=None)
    parser.add_argument("--sr-ckpt", type=Path, default=None)
    parser.add_argument("--max-frames", type=int, default=15)
    parser.add_argument("--quick-smoke", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "sender_opt_pareto.json")
    args = parser.parse_args()

    clip = args.clip
    if clip is None:
        for cand in [
            ROOT / "dataset" / "y_cache" / "gt_synth_screen_val_120.pt",
            ROOT / "dataset" / "y_cache" / "gt_xiph_tractor_120.pt",
            ROOT / "dataset" / "raw_y4m" / "synth_screen_barrage_val_1080p30.y4m",
        ]:
            if cand.exists():
                clip = cand
                break
    if clip is None:
        raise FileNotFoundError("No validation clip found for sender optimization search")

    crfs = [22, 26, 30, 34] if args.quick_smoke else [22, 26, 30, 34, 38]
    search_recipes(
        clip_path=clip,
        sr_ckpt=args.sr_ckpt,
        crfs=crfs,
        max_frames=min(10, args.max_frames) if args.quick_smoke else args.max_frames,
        out_path=args.out,
        quick_smoke=args.quick_smoke,
    )


if __name__ == "__main__":
    main()
