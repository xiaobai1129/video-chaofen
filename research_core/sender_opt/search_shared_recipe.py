"""Stage 5/Sender Optimization (Idea #365): Dual-Population Non-Degrading Shared Encoding Recipe Search.

Rebuilt search space after the Idea #010 pilot failure, where the aggressive
``aq-mode=3`` candidate inflated the legacy (Lanczos) bitrate on
``synth_screen_val`` by ``+5.727%`` and was rejected by the dual-population gate.

Idea #365 strict grid (``aq-mode=2`` steady variance adaptation is *locked*):
  * pre-upscaler: Lanczos / mild Bicubic (b=0.15, c=0.425)
  * x265: ``limit-sao=1`` or ``no-sao`` x psy-rd in {1.0, 1.25, 1.5}
    x psy-rdoq in {0.0, 0.15} x deblock in {"0,0", "-1,-1"}
  * x264: aq-strength in {0.85, 0.95, 1.0} x psy-rd in {"0.95,0.0", "1.05,0.05"}
    x deblock in {"0,0", "-1,-1"}

All BD-rates are still measured against the previous production baseline
(``ANCHOR_RECIPES``: Lanczos + aq-mode=2, x264 psi defaults / x265 SAO defaults),
so the non-regression gate is relative to what legacy clients receive today.

Filtering is strict:
  1. Legacy (VMAF-NEG) non-regression gate: a candidate is only accepted as the
     optimal shared recipe when ALL Val clips satisfy
     ``max(legacy_bdrate_vmaf_neg_pct) <= 0.0%``.
  2. SR population objective: minimize mean BD-rate(VMAF-NEG, ClientSRNet) among
     the gate-passing candidates.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import inspect
import json
import subprocess
import sys
import tempfile
import threading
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


# ---------------------------------------------------------------------------
# Idea #365 search space: aq-mode=2 is LOCKED (aq-mode=3 is forbidden here).
# ---------------------------------------------------------------------------
AQ_MODE_LOCKED = 2

PRE_UPSCALERS: list[dict[str, str]] = [
    {"tag": "lanczos", "sws_flags": "lanczos+accurate_rnd"},
    # Mild bicubic (b=0.15, c=0.425): softer than the spline/sharp bicubic
    # candidates that helped trigger the legacy bitrate inflation.
    {"tag": "bicubic015", "sws_flags": "bicubic+accurate_rnd:param0=0.15:param1=0.425"},
]

X264_AQ_STRENGTHS: tuple[float, ...] = (0.85, 0.95, 1.0)
X264_PSY_RD: tuple[str, ...] = ("0.95,0.0", "1.05,0.05")
X264_DEBLOCK: tuple[str, ...] = ("0,0", "-1,-1")

# ("tag", sao, limit_sao): Idea #365 asks for limit-sao=1 OR no-sao (never unlimited SAO).
X265_SAO_MODES: tuple[tuple[str, int, int], ...] = (
    ("limitsao", 1, 1),
    ("nosao", 0, 0),
)
X265_PSY_RD: tuple[float, ...] = (1.0, 1.25, 1.5)
X265_PSY_RDOQ: tuple[float, ...] = (0.0, 0.15)
X265_DEBLOCK: tuple[str, ...] = ("0,0", "-1,-1")


def _tag_num(v: float) -> str:
    """Filesystem-safe compact token for a numeric grid value (1.25 -> '1p25')."""
    return f"{float(v):g}".replace(".", "p").replace("-", "m")


def _tag_deblock(db: str) -> str:
    return "db" + db.replace(",", "-").replace("-1", "m1")


def _tag_psy_rd(psy: str) -> str:
    return "psy" + psy.replace(".", "p").replace(",", "_").replace("-", "m")


def _build_x264_grid() -> list[dict[str, Any]]:
    recipes: list[dict[str, Any]] = []
    for pre in PRE_UPSCALERS:
        for aq_strength in X264_AQ_STRENGTHS:
            for psy_rd in X264_PSY_RD:
                for deblock in X264_DEBLOCK:
                    name = (
                        f"x264_{pre['tag']}_aq2_aqs{_tag_num(aq_strength)}_"
                        f"{_tag_psy_rd(psy_rd)}_{_tag_deblock(deblock)}"
                    )
                    recipes.append({
                        "name": name,
                        "codec": "libx264",
                        "sws_flags": pre["sws_flags"],
                        "pre_upscaler": pre["tag"],
                        "aq_mode": AQ_MODE_LOCKED,
                        "aq_strength": float(aq_strength),
                        "deblock": deblock,
                        "psy_rd": psy_rd,
                    })
    return recipes


def _build_x265_grid() -> list[dict[str, Any]]:
    recipes: list[dict[str, Any]] = []
    for pre in PRE_UPSCALERS:
        for sao_tag, sao, limit_sao in X265_SAO_MODES:
            for psy_rd in X265_PSY_RD:
                for psy_rdoq in X265_PSY_RDOQ:
                    for deblock in X265_DEBLOCK:
                        name = (
                            f"x265_{pre['tag']}_aq2_{sao_tag}_"
                            f"psy{_tag_num(psy_rd)}_rdoq{_tag_num(psy_rdoq)}_{_tag_deblock(deblock)}"
                        )
                        recipes.append({
                            "name": name,
                            "codec": "libx265",
                            "sws_flags": pre["sws_flags"],
                            "pre_upscaler": pre["tag"],
                            "aq_mode": AQ_MODE_LOCKED,
                            "sao": int(sao),
                            "limit_sao": int(limit_sao),
                            "psy_rd": float(psy_rd),
                            "psy_rdoq": float(psy_rdoq),
                            "deblock": deblock,
                        })
    return recipes


CANDIDATE_RECIPES_X264: list[dict[str, Any]] = _build_x264_grid()
CANDIDATE_RECIPES_X265: list[dict[str, Any]] = _build_x265_grid()

# Legacy (non-SR) reference baseline: the previous production recipe. BD-rates stay
# anchored to it so the Idea #365 non-regression gate is measured against the
# encoder configuration real legacy clients get today (not against a grid member).
ANCHOR_RECIPES: dict[str, dict[str, Any]] = {
    "libx264": {
        "name": "baseline_lanczos3_aq2",
        "codec": "libx264",
        "sws_flags": "lanczos+accurate_rnd",
        "aq_mode": 2,
        "aq_strength": 1.0,
        "deblock": "0,0",
        "psy_rd": "1.0,0.0",
    },
    "libx265": {
        "name": "baseline_lanczos3_sao_aq2",
        "codec": "libx265",
        "sws_flags": "lanczos+accurate_rnd",
        "aq_mode": 2,
        "sao": 1,
        "limit_sao": 0,
        "deblock": "0,0",
        "psy_rd": 1.0,
        "psy_rdoq": 0.0,
    },
}

# Legacy alias preserved for external imports
CANDIDATE_RECIPES = CANDIDATE_RECIPES_X264

# Idea #365 legacy (VMAF-NEG) non-regression gate: ALL Val clips must satisfy
# max(legacy_bdrate) <= 0.0%. Keep a 1e-9 epsilon only to absorb float noise on
# the anchor candidate, whose BD-rate is identically 0.0.
LEGACY_GATE_MAX_BD_RATE_PCT = 0.0
LEGACY_GATE_EPS = 1e-9
EXPECTED_N_VAL_CLIPS = 4


def search_space_summary() -> dict[str, Any]:
    """Serializable description of the Idea #365 grid (written into the report)."""
    return {
        "idea": "Idea #365",
        "aq_mode_locked": AQ_MODE_LOCKED,
        "forbidden_aq_modes": [0, 1, 3],
        "pre_upscalers": [dict(p) for p in PRE_UPSCALERS],
        "x264": {
            "aq_strength": list(X264_AQ_STRENGTHS),
            "psy_rd": list(X264_PSY_RD),
            "deblock": list(X264_DEBLOCK),
            "n_candidates": len(CANDIDATE_RECIPES_X264),
        },
        "x265": {
            "sao_modes": [tag for tag, _, _ in X265_SAO_MODES],
            "psy_rd": list(X265_PSY_RD),
            "psy_rdoq": list(X265_PSY_RDOQ),
            "deblock": list(X265_DEBLOCK),
            "n_candidates": len(CANDIDATE_RECIPES_X265),
        },
        "anchor_recipes": {c: ANCHOR_RECIPES[c]["name"] for c in ANCHOR_RECIPES},
    }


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
        aq_strength = float(recipe.get("aq_strength", 1.0))
        x264_params = (
            f"keyint=60:min-keyint=60:scenecut=0:bframes=3:"
            f"aq-mode={int(recipe.get('aq_mode', AQ_MODE_LOCKED))}:aq-strength={aq_strength:g}:"
            f"deblock={recipe['deblock']}:psy-rd={recipe['psy_rd']}"
        )
        cmd.extend(["-x264-params", x264_params])
    else:
        sao_flags = "sao=1" if int(recipe.get("sao", 1)) else "no-sao=1"
        lim_flags = ":limit-sao=1" if int(recipe.get("limit_sao", 0)) else ""
        x265_params = (
            f"keyint=60:min-keyint=60:scenecut=0:bframes=3:log-level=info:"
            f"{sao_flags}{lim_flags}:aq-mode={int(recipe.get('aq_mode', AQ_MODE_LOCKED))}:"
            f"deblock={recipe['deblock']}:psy-rd={recipe.get('psy_rd', 1.0)}:psy-rdoq={recipe.get('psy_rdoq', 0.0)}"
        )
        cmd.extend(["-x265-params", x265_params])

    cmd.extend([
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-colorspace", "bt709",
        "-color_range", "tv",
        "-threads", "2",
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


def _select_recipe_pool(codec_name: str, quick_smoke: bool, max_candidates: int = 0) -> list[dict[str, Any]]:
    pool = CANDIDATE_RECIPES_X264 if codec_name == "libx264" else CANDIDATE_RECIPES_X265
    selected = list(pool[:2]) if quick_smoke else list(pool)
    if max_candidates and int(max_candidates) > 0:
        selected = selected[: int(max_candidates)]
    return selected


def _pick_optimal_row(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Best SR-population row among legacy-gate-passing candidates (min mean SR BD-rate)."""
    passing = [
        r
        for r in rows
        if r.get("passes_legacy_non_regression_gate")
        and r.get("sr_bdrate_vmaf_neg_pct") is not None
    ]
    if not passing:
        return None
    return min(
        passing,
        key=lambda r: (float(r["sr_bdrate_vmaf_neg_pct"]), float(r["legacy_bdrate_max_pct"])),
    )


def _optimal_summary(row: dict[str, Any] | None, coverage_ok: bool) -> dict[str, Any] | None:
    if row is None or not coverage_ok:
        return None
    rec = row["recipe"]
    return {
        "recipe": rec,
        "name": rec.get("name"),
        "codec": rec.get("codec"),
        "legacy_bdrate_max_pct": row["legacy_bdrate_max_pct"],
        "legacy_bdrate_mean_pct": row["legacy_lanczos_bdrate_vmaf_neg_pct"],
        "sr_bdrate_vmaf_neg_pct": row["sr_bdrate_vmaf_neg_pct"],
        "legacy_gate_pass": True,
        "n_val_clips": row["n_val_clips"],
    }


def search_recipes(
    clip_path: Path,
    sr_ckpt: Path | None,
    crfs: list[int],
    max_frames: int,
    out_path: Path,
    codec: str = "libx264",
    quick_smoke: bool = False,
    clip_paths: list[Path] | None = None,
    max_candidates: int = 0,
    legacy_gate_pct: float = LEGACY_GATE_MAX_BD_RATE_PCT,
) -> dict[str, Any]:
    clips = list(clip_paths) if clip_paths else [clip_path]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sr_name, scale, sr_fn = _load_sr_evaluator(sr_ckpt, scale=2.0, device=device)
    codecs_to_run = ["libx264", "libx265"] if codec == "both" else [codec]
    gate_pct = float(legacy_gate_pct)
    n_recipes = {c: len(_select_recipe_pool(c, quick_smoke, max_candidates)) for c in codecs_to_run}
    n_encodes = (sum(n_recipes.values()) + len(codecs_to_run)) * len(clips) * len(crfs)
    print(
        f"[SenderOpt] Idea #365 aq-mode=2 grid: candidates={n_recipes} (+1 legacy anchor/codec) "
        f"x clips={len(clips)} x crfs={len(crfs)} -> {n_encodes} encodes (+legacy/SR VMAF)",
        flush=True,
    )

    # Collect per-clip results across all clips
    per_clip_by_codec: dict[str, dict[str, list[dict[str, Any]]]] = {c: {} for c in codecs_to_run}
    # Per-clip legacy-anchor curves (the BD-rate reference for every candidate).
    anchor_points_by_codec: dict[str, list[dict[str, Any]]] = {c: [] for c in codecs_to_run}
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
            gpu_lock = threading.Lock()
            crf_order = {c_val: idx for idx, c_val in enumerate(crfs)}
            for cur_codec in codecs_to_run:
                recipes = _select_recipe_pool(cur_codec, quick_smoke, max_candidates)
                anchor_rec = ANCHOR_RECIPES[cur_codec]
                all_recs = [anchor_rec, *recipes]

                def _eval_point(task: tuple[dict[str, Any], int]) -> tuple[str, dict[str, Any]]:
                    rec, crf = task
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
                    with gpu_lock, torch.no_grad():
                        lanc_u8 = (lanczos3_upscale(lr_t, scale)[:, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                        sr_u8 = (sr_fn(lr_t, s_meta)[:, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)

                    v_lanc = run_vmaf_y4m(gt_u8, lanc_u8, w, h, threads=2)["vmaf_neg"]
                    v_sr = run_vmaf_y4m(gt_u8, sr_u8, w, h, threads=2)["vmaf_neg"]
                    p_lanc = compute_psnr(lanc_u8, gt_u8)
                    p_sr = compute_psnr(sr_u8, gt_u8)
                    return rec["name"], {
                        "crf": crf,
                        "qp_mean": round(qp_mean, 3),
                        "kbps": round(kbps, 2),
                        "lanc_vmaf_neg": round(v_lanc, 3),
                        "sr_vmaf_neg": round(v_sr, 3),
                        "lanc_psnr": round(p_lanc, 4),
                        "sr_psnr": round(p_sr, 4),
                    }

                tasks = [(rec, crf) for rec in all_recs for crf in crfs]
                pts_by_name: dict[str, list[dict[str, Any]]] = {rec["name"]: [] for rec in all_recs}
                with ThreadPoolExecutor(max_workers=12) as ex:
                    for rname, pt in ex.map(_eval_point, tasks):
                        pts_by_name[rname].append(pt)
                for rname in pts_by_name:
                    pts_by_name[rname].sort(key=lambda p: crf_order[int(p["crf"])])

                anchor_pts = pts_by_name[anchor_rec["name"]]
                anchor_points_by_codec[cur_codec].append({"clip": cp.name, "points": anchor_pts})
                recipe_results: dict[str, list[dict[str, Any]]] = {
                    rec["name"]: pts_by_name[rec["name"]] for rec in recipes
                }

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
                        "legacy_valid": bool(bd_legacy.get("valid")),
                        "sr_valid": bool(bd_sr.get("valid")),
                    })

    by_codec_rows: dict[str, list[dict[str, Any]]] = {}
    selected_by_codec: dict[str, str | None] = {}
    for cur_codec in codecs_to_run:
        recipes = _select_recipe_pool(cur_codec, quick_smoke, max_candidates)
        pareto_rows = []
        for rec in recipes:
            rname = rec["name"]
            c_rows = per_clip_by_codec[cur_codec][rname]
            leg_pairs = [(r["clip"], r["legacy_bdrate"]) for r in c_rows if r["legacy_bdrate"] is not None]
            leg_vals = [v for _, v in leg_pairs]
            sr_vals = [r["sr_bdrate"] for r in c_rows if r["sr_bdrate"] is not None]
            leg_val = round(float(np.mean(leg_vals)), 3) if leg_vals else None
            sr_val = round(float(np.mean(sr_vals)), 3) if sr_vals else None
            # Idea #365 strict gate: ALL Val clips must satisfy max(legacy_bdrate) <= 0.0%.
            gate_pass = (
                len(leg_vals) == len(clips)
                and len(clips) > 0
                and max(leg_vals) <= gate_pct + LEGACY_GATE_EPS
            )
            row = {
                "recipe": rec,
                "points": c_rows[0]["points"],
                "legacy_lanczos_bdrate_vmaf_neg_pct": leg_val,
                "legacy_bdrate_max_pct": round(float(max(leg_vals)), 3) if leg_vals else None,
                "legacy_bdrate_min_pct": round(float(min(leg_vals)), 3) if leg_vals else None,
                "n_val_clips": len(clips),
                "n_val_clips_with_valid_legacy_bdrate": len(leg_vals),
                "legacy_gate_threshold_pct": round(gate_pct, 6),
                "passes_legacy_non_regression_gate": bool(gate_pass),
                # Backward-compatible key; threshold is now the strict Idea #365 0.0%.
                "passes_dual_non_degradation_gate": bool(gate_pass),
                "sr_bdrate_vmaf_neg_pct": sr_val,
                "per_clip_legacy_bdrate_pct": [
                    {"clip": cname, "legacy_bdrate": v} for cname, v in leg_pairs
                ],
            }
            if len(clips) > 1:
                row["per_clip_bdrate"] = [
                    {
                        "clip": r["clip"],
                        "legacy_bdrate": r["legacy_bdrate"],
                        "sr_bdrate": r["sr_bdrate"],
                        "legacy_valid": r["legacy_valid"],
                        "sr_valid": r["sr_valid"],
                    }
                    for r in c_rows
                ]
            pareto_rows.append(row)
        by_codec_rows[cur_codec] = pareto_rows

        best_row = _pick_optimal_row(pareto_rows)
        selected_by_codec[cur_codec] = best_row["recipe"]["name"] if best_row is not None else None
        for row in pareto_rows:
            row["is_selected_optimal"] = bool(
                best_row is not None and row["recipe"]["name"] == best_row["recipe"]["name"]
            )

    # Full 4-clip Val coverage is required before a recipe is declared optimal
    # (quick smoke intentionally runs a single clip, so coverage is waived there).
    full_coverage = bool(quick_smoke) or len(clips) >= EXPECTED_N_VAL_CLIPS
    best_overall = _pick_optimal_row([row for rows in by_codec_rows.values() for row in rows])

    primary_codec = codecs_to_run[0]
    out_payload = {
        "idea": "Idea #365",
        "clip_path": str(clips[0]),
        "clip_paths": [str(c) for c in clips],
        "sr_evaluator": sr_name,
        "scale": scale,
        "crfs": crfs,
        "frames": first_frames,
        "codec": codec,
        "quick_smoke": bool(quick_smoke),
        "max_candidates": int(max_candidates),
        "search_space": search_space_summary(),
        "anchor_recipe_by_codec": {c: ANCHOR_RECIPES[c] for c in codecs_to_run},
        "anchor_points_by_codec": anchor_points_by_codec,
        "legacy_gate": {
            "metric": "legacy (Lanczos3) BD-rate on VMAF-NEG, %",
            "anchor": "legacy production baseline recipe (see anchor_recipe_by_codec)",
            "max_allowed_pct": round(gate_pct, 6),
            "require_all_val_clips": True,
            "n_val_clips_used": len(clips),
            "expected_n_val_clips": EXPECTED_N_VAL_CLIPS,
            "full_val_coverage": full_coverage,
            "rule": "max(per-clip legacy_bdrate) <= 0.0% for ALL Val clips",
        },
        "optimal_recipe": _optimal_summary(best_overall, full_coverage),
        "optimal_recipe_by_codec": {
            c: _optimal_summary(
                next((r for r in rows if r["recipe"]["name"] == selected_by_codec[c]), None)
                if selected_by_codec[c] is not None
                else None,
                full_coverage,
            )
            for c, rows in by_codec_rows.items()
        },
        "candidates": by_codec_rows[primary_codec],
        "candidates_by_codec": by_codec_rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    n_cand = {c: len(rows) for c, rows in by_codec_rows.items()}
    print(
        f"[SenderOpt] Saved Idea #365 Pareto search ({len(clips)} clip(s), candidates={n_cand}) -> {out_path}",
        flush=True,
    )
    if out_payload["optimal_recipe"] is not None:
        opt = out_payload["optimal_recipe"]
        print(
            f"[SenderOpt] Optimal shared recipe: {opt['name']} ({opt['codec']}) | "
            f"legacy_max={opt['legacy_bdrate_max_pct']}% <= {gate_pct}% | "
            f"SR BD-rate={opt['sr_bdrate_vmaf_neg_pct']}%",
            flush=True,
        )
    elif best_overall is None:
        print(
            "[SenderOpt] No recipe passed the strict legacy non-regression gate "
            f"(max legacy_bdrate <= {gate_pct}% on all Val clips).",
            flush=True,
        )
    else:
        print(
            "[SenderOpt] Legacy gate passed for at least one recipe, but the optimal "
            f"shared recipe stays withheld: {len(clips)}/{EXPECTED_N_VAL_CLIPS} Val clips "
            "covered (full 4-clip Val coverage required outside --quick-smoke).",
            flush=True,
        )
    return out_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Idea #365 aq-mode=2-locked Dual-Population Shared Encoding Recipe Search"
    )
    parser.add_argument("--clip", type=Path, default=None)
    parser.add_argument("--sr-ckpt", type=Path, default=None)
    parser.add_argument("--codec", default="libx264", choices=["libx264", "libx265", "both"])
    parser.add_argument("--max-frames", type=int, default=15)
    parser.add_argument("--quick-smoke", action="store_true")
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=0,
        help="Optional per-codec cap on the (already generated) grid; 0 = full cross-search.",
    )
    parser.add_argument(
        "--legacy-gate-pct",
        type=float,
        default=LEGACY_GATE_MAX_BD_RATE_PCT,
        help="Strict legacy non-regression gate on every Val clip (Idea #365 default: 0.0%%).",
    )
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
        max_candidates=args.max_candidates,
        legacy_gate_pct=args.legacy_gate_pct,
    )


if __name__ == "__main__":
    main()
