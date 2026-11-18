"""Stage 5/Sender Optimization (Idea #010): Dual-Population Non-Degrading CDN Encoding Recipe Search.

Searches candidate shared downscaling kernels (Lanczos / Bicubic / Spline)
and libx264/libx265 psychovisual/SAO/deblock parameters, filtering strictly by:
  1. Non-SR Legacy Population Gate: BD-rate(VMAF-NEG, Lanczos3) <= 0.2% (non-degrading)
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
from research_core.client_archs.models import (
    ClientSRNet,
    V1_PRIOR_DIM,
    V2_PRIOR_DIM,
    V3_PRIOR_DIM,
)
from research_core.compact_storage import decode_y_planes_uint8
from research_core.dataset import encode_stream_prior
from scripts.data_governance.encode_multimode import parse_qp_from_ffmpeg_log
from scripts.eval_protocol.metrics import compute_pchip_bdrate, compute_psnr, run_vmaf_y4m


CANDIDATE_RECIPES_X264: list[dict[str, Any]] = [
    {"name": "baseline_lanczos3_aq2", "codec": "libx264", "sws_flags": "lanczos+accurate_rnd", "aq_mode": 2, "deblock": "0,0", "psy_rd": "1.0,0.0"},
    {"name": "lanczos3_aq3_sharp", "codec": "libx264", "sws_flags": "lanczos+accurate_rnd", "aq_mode": 3, "deblock": "-1,-1", "psy_rd": "1.1,0.10"},
    {"name": "bicubic_sharp_aq3", "codec": "libx264", "sws_flags": "bicubic+accurate_rnd:param0=0:param1=0.5", "aq_mode": 3, "deblock": "-1,-1", "psy_rd": "1.0,0.05"},
    {"name": "spline_aq3_balanced", "codec": "libx264", "sws_flags": "spline+accurate_rnd", "aq_mode": 3, "deblock": "-1,0", "psy_rd": "1.1,0.0"},
]

CANDIDATE_RECIPES_X265: list[dict[str, Any]] = [
    {"name": "baseline_lanczos3_sao", "codec": "libx265", "sws_flags": "lanczos+accurate_rnd", "aq_mode": 2, "deblock": "0,0", "sao": 1, "limit_sao": 0, "psy_rd": 1.0, "psy_rdoq": 0.0},
    {"name": "lanczos3_limit_sao_aq3", "codec": "libx265", "sws_flags": "lanczos+accurate_rnd", "aq_mode": 3, "deblock": "-1,-1", "sao": 1, "limit_sao": 1, "psy_rd": 1.1, "psy_rdoq": 0.15},
    {"name": "lanczos3_nosao_psy10", "codec": "libx265", "sws_flags": "lanczos+accurate_rnd", "aq_mode": 3, "deblock": "-1,-1", "sao": 0, "limit_sao": 0, "psy_rd": 1.0, "psy_rdoq": 0.20},
    {"name": "bicubic_sharp_limit_sao_aq3", "codec": "libx265", "sws_flags": "bicubic+accurate_rnd:param0=0:param1=0.5", "aq_mode": 3, "deblock": "-1,-1", "sao": 1, "limit_sao": 1, "psy_rd": 1.1, "psy_rdoq": 0.25},
]

# Legacy alias preserved for external imports
CANDIDATE_RECIPES = CANDIDATE_RECIPES_X264


def _measure_es_kbps(mp4_path: Path, dur_s: float) -> float:
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=size", "-of", "csv=p=0", str(mp4_path)],
            text=True,
        )
        es_bytes = sum(int(ln.strip()) for ln in out.splitlines() if ln.strip().isdigit())
        if es_bytes > 0:
            return float((es_bytes * 8.0) / max(dur_s, 1e-3) / 1000.0)
    except Exception:
        pass
    return float((mp4_path.stat().st_size * 8.0) / max(dur_s, 1e-3) / 1000.0)


def _encode_lr_stream(
    gt_y_u8: np.ndarray,
    out_mp4: Path,
    crf: int,
    recipe: dict[str, Any],
    tw: int = 960,
    th: int = 540,
    fps: float = 30.0,
) -> tuple[float, float]:
    """Encode PC-range uint8 Y stack -> BT.709 TV-range MP4, returning (es_kbps, qp_mean)."""
    t, h, w = gt_y_u8.shape
    codec = str(recipe.get("codec", "libx264"))
    vf = f"scale={tw}:{th}:flags={recipe['sws_flags']}:in_range=pc:out_range=tv,format=yuv420p"

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "info",
        "-f", "rawvideo", "-pix_fmt", "gray", "-color_range", "pc",
        "-s", f"{w}x{h}", "-framerate", f"{fps:.3f}", "-i", "-",
        "-vf", vf,
        "-c:v", codec,
        "-preset", "medium",
        "-crf", str(crf),
    ]
    if codec == "libx264":
        x264_params = (
            f"keyint=60:min-keyint=60:scenecut=0:bframes=3:"
            f"aq-mode={recipe['aq_mode']}:deblock={recipe['deblock']}:psy-rd={recipe['psy_rd']}"
        )
        cmd.extend(["-x264-params", x264_params])
    else:
        sao_flags = "sao=1" if int(recipe.get("sao", 1)) else "no-sao=1"
        lim_flags = ":limit-sao=1" if int(recipe.get("limit_sao", 0)) else ""
        x265_params = (
            f"keyint=60:min-keyint=60:scenecut=0:bframes=3:log-level=info:"
            f"{sao_flags}{lim_flags}:aq-mode={recipe['aq_mode']}:"
            f"deblock={recipe['deblock']}:psy-rd={recipe.get('psy_rd', 1.0)}:psy-rdoq={recipe.get('psy_rdoq', 0.0)}"
        )
        cmd.extend(["-x265-params", x265_params])

    cmd.extend([
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-colorspace", "bt709",
        "-color_range", "tv",
        "-threads", "4",
        "-f", "mp4", str(out_mp4),
    ])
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
        raise RuntimeError(f"ffmpeg {codec} encode failed (rc={rc}): {err[-500:]}")
    kbps = _measure_es_kbps(out_mp4, t / fps)
    qp_mean, _ = parse_qp_from_ffmpeg_log(err, codec)
    if qp_mean <= 0.0:
        qp_mean = float(crf)
    return float(kbps), float(qp_mean)


def _encode_540p_x264(
    gt_y_u8: np.ndarray,
    out_mp4: Path,
    crf: int,
    recipe: dict[str, Any],
    fps: float = 30.0,
) -> float:
    t, h, w = gt_y_u8.shape
    kbps, _ = _encode_lr_stream(gt_y_u8, out_mp4, crf=crf, recipe={**recipe, "codec": "libx264"}, tw=w // 2, th=h // 2, fps=fps)
    return kbps


def _load_sr_evaluator(ckpt_path: Path | None, scale: float, device: torch.device):
    if ckpt_path is not None and ckpt_path.is_file():
        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sig = inspect.signature(ClientSRNet.__init__)
        arch_v = str(st.get("arch_version", "v1"))
        default_pdim = V1_PRIOR_DIM if arch_v == "v1" else (V2_PRIOR_DIM if arch_v == "v2" else V3_PRIOR_DIM)
        ckpt_scale = float(st.get("scale", scale))
        kwargs: dict[str, Any] = dict(
            tier=st.get("tier", "S"),
            scale=ckpt_scale,
            use_prior=bool(st.get("use_prior", True)),
            use_rep=True,
            deploy=False,
        )
        if "arch_version" in sig.parameters:
            kwargs["arch_version"] = arch_v
        model = ClientSRNet(**kwargs).to(device)
        model.load_state_dict(st.get("ema", st["model"]))
        model.eval()
        pdim = int(st.get("prior_dim", default_pdim))

        @torch.no_grad()
        def _run_sr(lr_t: torch.Tensor, stream_meta: dict[str, Any]) -> torch.Tensor:
            if model.use_prior:
                vec = encode_stream_prior(stream_meta, pdim, drop=False)
                pr = torch.tensor([vec], dtype=torch.float32, device=device).expand(lr_t.shape[0], -1)
            else:
                pr = None
            if arch_v == "v3" and hasattr(model, "forward_baked_fp16"):
                return model.forward_baked_fp16(lr_t, pr)
            return model(lr_t, pr)

        return f"SR({ckpt_path.name},{arch_v})", ckpt_scale, _run_sr

    fsr = FSR1Baseline(scale=scale).to(device)

    @torch.no_grad()
    def _run_fsr(lr_t: torch.Tensor, stream_meta: dict[str, Any]) -> torch.Tensor:
        return fsr(lr_t)

    return "Fallback_FSR1", scale, _run_fsr


def search_recipes(
    clip_path: Path,
    sr_ckpt: Path | None,
    crfs: list[int],
    max_frames: int,
    out_path: Path,
    codec: str = "libx264",
    quick_smoke: bool = False,
    clip_paths: list[Path] | None = None,
) -> dict[str, Any]:
    clips = list(clip_paths) if clip_paths else [clip_path]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sr_name, scale, sr_fn = _load_sr_evaluator(sr_ckpt, scale=2.0, device=device)
    codecs_to_run = ["libx264", "libx265"] if codec == "both" else [codec]

    # Collect per-clip results across all clips
    per_clip_by_codec: dict[str, dict[str, list[dict[str, Any]]]] = {c: {} for c in codecs_to_run}
    first_frames = 0
    for cp in clips:
        if cp.suffix == ".pt":
            gt_u8 = torch.load(cp, map_location="cpu", weights_only=True)[:max_frames].numpy()
        else:
            gt_u8 = decode_y_planes_uint8(cp, max_frames=max_frames, threads=2).numpy()
        if first_frames == 0:
            first_frames = int(gt_u8.shape[0])

        h, w = int(gt_u8.shape[1]), int(gt_u8.shape[2])
        tw = int(round(w / scale))
        th = int(round(h / scale))

        with tempfile.TemporaryDirectory() as tmpd:
            tmp = Path(tmpd)
            for cur_codec in codecs_to_run:
                pool = CANDIDATE_RECIPES_X264 if cur_codec == "libx264" else CANDIDATE_RECIPES_X265
                recipes = pool[:2] if quick_smoke else pool
                recipe_results: dict[str, list[dict[str, Any]]] = {}

                for rec in recipes:
                    pts = []
                    for crf in crfs:
                        mp4_p = tmp / f"{cur_codec}_{rec['name']}_crf{crf}.mp4"
                        kbps, qp_mean = _encode_lr_stream(gt_u8, mp4_p, crf=crf, recipe=rec, tw=tw, th=th, fps=30.0)
                        dec_u8 = decode_y_planes_uint8(mp4_p, max_frames=gt_u8.shape[0], threads=2)
                        lr_t = dec_u8.unsqueeze(1).to(device=device, dtype=torch.float32) / 255.0

                        s_meta = {
                            "codec": cur_codec,
                            "codec_id": 0 if cur_codec == "libx264" else 1,
                            "mode": "vod",
                            "crf": crf,
                            "segment_qp_mean": qp_mean,
                            "width": tw,
                            "height": th,
                            "native_fps": 30.0,
                            "es_bitrate_kbps": kbps,
                            "res_label": "540p" if abs(scale - 2.0) < 1e-4 else "720p",
                        }
                        with torch.no_grad():
                            lanc_u8 = (lanczos3_upscale(lr_t, scale)[:, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                            sr_u8 = (sr_fn(lr_t, s_meta)[:, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)

                        v_lanc = run_vmaf_y4m(gt_u8, lanc_u8, w, h, threads=4)["vmaf_neg"]
                        v_sr = run_vmaf_y4m(gt_u8, sr_u8, w, h, threads=4)["vmaf_neg"]
                        p_lanc = compute_psnr(lanc_u8, gt_u8)
                        p_sr = compute_psnr(sr_u8, gt_u8)
                        pts.append({
                            "crf": crf,
                            "qp_mean": round(qp_mean, 3),
                            "kbps": round(kbps, 2),
                            "lanc_vmaf_neg": round(v_lanc, 3),
                            "sr_vmaf_neg": round(v_sr, 3),
                            "lanc_psnr": round(p_lanc, 4),
                            "sr_psnr": round(p_sr, 4),
                        })
                    recipe_results[rec["name"]] = pts

                anchor_pts = recipe_results[recipes[0]["name"]]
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
                    per_clip_by_codec[cur_codec].setdefault(rname, []).append({
                        "clip": cp.name,
                        "points": pts,
                        "legacy_bdrate": bd_legacy.get("bd_rate_pct") if bd_legacy.get("valid") else None,
                        "sr_bdrate": bd_sr.get("bd_rate_pct") if bd_sr.get("valid") else None,
                    })

    by_codec_rows: dict[str, list[dict[str, Any]]] = {}
    for cur_codec in codecs_to_run:
        pool = CANDIDATE_RECIPES_X264 if cur_codec == "libx264" else CANDIDATE_RECIPES_X265
        recipes = pool[:2] if quick_smoke else pool
        pareto_rows = []
        for rec in recipes:
            rname = rec["name"]
            c_rows = per_clip_by_codec[cur_codec][rname]
            leg_vals = [r["legacy_bdrate"] for r in c_rows if r["legacy_bdrate"] is not None]
            sr_vals = [r["sr_bdrate"] for r in c_rows if r["sr_bdrate"] is not None]
            leg_val = round(float(np.mean(leg_vals)), 3) if leg_vals else None
            sr_val = round(float(np.mean(sr_vals)), 3) if sr_vals else None
            non_degrading = True if rname == recipes[0]["name"] else (len(leg_vals) == len(clips) and all(v <= 0.2 for v in leg_vals))
            row = {
                "recipe": rec,
                "points": c_rows[0]["points"],
                "legacy_lanczos_bdrate_vmaf_neg_pct": leg_val,
                "sr_bdrate_vmaf_neg_pct": sr_val,
                "passes_dual_non_degradation_gate": non_degrading,
            }
            if len(clips) > 1:
                row["per_clip_bdrate"] = [
                    {"clip": r["clip"], "legacy_bdrate": r["legacy_bdrate"], "sr_bdrate": r["sr_bdrate"]}
                    for r in c_rows
                ]
            pareto_rows.append(row)
        by_codec_rows[cur_codec] = pareto_rows

    primary_codec = codecs_to_run[0]
    out_payload = {
        "clip_path": str(clips[0]),
        "clip_paths": [str(c) for c in clips],
        "sr_evaluator": sr_name,
        "scale": scale,
        "crfs": crfs,
        "frames": first_frames,
        "codec": codec,
        "candidates": by_codec_rows[primary_codec],
        "candidates_by_codec": by_codec_rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"[SenderOpt] Saved Pareto search results ({len(clips)} clip(s)) -> {out_path}", flush=True)
    return out_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Idea #010 Dual-Population Shared Encoding Recipe Search")
    parser.add_argument("--clip", type=Path, default=None)
    parser.add_argument("--sr-ckpt", type=Path, default=None)
    parser.add_argument("--codec", default="libx264", choices=["libx264", "libx265", "both"])
    parser.add_argument("--max-frames", type=int, default=15)
    parser.add_argument("--quick-smoke", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "sender_opt_pareto.json")
    args = parser.parse_args()

    clips: list[Path] = []
    if args.clip is not None:
        clips = [args.clip]
    else:
        cands = [
            ROOT / "dataset" / "y_cache" / "gt_synth_screen_val_120.pt",
            ROOT / "dataset" / "y_cache" / "gt_xiph_life_120.pt",
            ROOT / "dataset" / "y_cache" / "gt_xiph_tractor_120.pt",
            ROOT / "dataset" / "y_cache" / "gt_xiph_park_joy_120.pt",
            ROOT / "dataset" / "raw_y4m" / "synth_screen_barrage_val_1080p30.y4m",
        ]
        avail = [c for c in cands if c.is_file()]
        if avail:
            clips = [avail[0]] if args.quick_smoke else [c for c in avail if c.suffix == ".pt"] or [avail[0]]
    if not clips:
        raise FileNotFoundError("No validation clip found for sender optimization search")

    crfs = [22, 26, 30, 34] if args.quick_smoke else [22, 26, 30, 34, 38]
    search_recipes(
        clip_path=clips[0],
        sr_ckpt=args.sr_ckpt,
        crfs=crfs,
        max_frames=min(10, args.max_frames) if args.quick_smoke else args.max_frames,
        out_path=args.out,
        codec=args.codec,
        quick_smoke=args.quick_smoke,
        clip_paths=clips,
    )


if __name__ == "__main__":
    main()
