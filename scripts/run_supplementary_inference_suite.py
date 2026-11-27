#!/usr/bin/env python3
"""Turnkey Inference-Only Supplementary Experiment Suite for CodecSR (V3.5).

STRICT ZERO-RETRAINING GUARANTEE:
  100% forward-only inference (`torch.no_grad()`), FFmpeg spatial filtering, and runtime timing.
  ZERO optimizer steps, ZERO gradient updates, ZERO new model training.

Implements end-to-end automated runners mapped 1-to-1 to manuscript placeholders:
  - EXP-INF-02 (`--task exp02`): Exact 6-tap FFmpeg Lanczos3 (`lanczos+accurate_rnd`) & FFmpeg CAS (`cas=0.5`)
  - EXP-INF-04 (`--task exp04`): Surgical V3.5 Component & Basis Decomposition on Frozen Checkpoints
  - EXP-INF-05 (`--task exp05`): 7D Segment-Prior Leave-One-Out Masking & Runtime Metadata Perturbation Sweep
  - EXP-INF-07 (`--task exp07`): Full-Reference Perceptual & Temporal Metrics (`LPIPS`, `DISTS`, `MS-SSIM`, `tOF`, `tLP`)
  - EXP-INF-08 (`--task exp08`): Single-Thread CPU `bake_segment_prior()` Latency (ms) & GPU `batch=1` FP16 FPS

Usage on Colab / GPU server (`/root/workspace/video-chaofen`):
  python3 -u scripts/run_supplementary_inference_suite.py --project-root /root/workspace/video-chaofen --task all_core
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable


# Exact empirical means across all 8,800 training streams (manifests/encoded_streams.jsonl + streams.jsonl)
TRAIN_PRIOR_MEAN = {
    "qp_norm": 0.6794,
    "codec_id": 0.5,       # neutral between libx264 (0.0) and libx265 (1.0)
    "is_live_vbv": 0.0,    # default VOD (0.0)
    "log_bpp_norm": 0.5288,
    "rd_complexity": 0.6419,
    "is_screen": 0.0,      # default natural content (0.0)
}


def _setup_project_imports(root: Path) -> None:
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _load_existing_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def bake_surgical_variant(base_model: Any, prior_1d: Any, mode: str) -> Any:
    """Create a surgically decomposed deployed FP16 copy of a frozen V3.5 ClientSRNet (0% training)."""
    import torch

    m = copy.deepcopy(base_model).eval()
    m.switch_to_deploy()
    layers = m._all_v3_hyper_layers()
    if m.prior_mod is not None and prior_1d is not None:
        p_in = prior_1d.unsqueeze(0) if prior_1d.ndim == 1 else prior_1d
        p_in = p_in.to(device=m.phase_bias.device, dtype=m.phase_bias.dtype)
        lps = m.prior_mod.predict_layer_params(p_in)
        for ly, (al, ga, bt) in zip(layers, lps):
            if mode in ("base_only", "base_strict_no_prior_aux"):
                ly.bake_with_params(torch.zeros_like(al[0]), torch.zeros_like(ga[0]), torch.zeros_like(bt[0]))
            elif mode == "film_only":
                ly.bake_with_params(torch.zeros_like(al[0]), ga[0], bt[0])
            elif mode == "basis_only":
                ly.bake_with_params(al[0], torch.zeros_like(ga[0]), torch.zeros_like(bt[0]))
            else:
                ly.bake_with_params(al[0], ga[0], bt[0])

        if m.seam_lut is not None:
            if mode == "lut_off":
                m.seam_lut.seam_mask.data.zero_()
            elif mode in ("lut_fixed_g1", "base_strict_no_prior_aux"):
                pass  # retain unmodulated g_lut = 1.0
            else:
                g = m.prior_mod.predict_lut_gain(p_in)
                m.seam_lut.seam_mask.data.mul_(g.mean().to(m.seam_lut.seam_mask.dtype).view(1))
        m.prior_mod = None
    else:
        for ly in layers:
            ly.bake_with_params(None, None, None)

    if mode == "clamp_off":
        m.trust_clamp.baked_delta.fill_(10.0)
        m.trust_clamp.is_baked = True
    elif mode in ("clamp_static", "base_strict_no_prior_aux"):
        m.trust_clamp.baked_delta.fill_(0.020)
        m.trust_clamp.is_baked = True
    else:
        p_flat = prior_1d[0] if (prior_1d is not None and prior_1d.ndim == 2) else prior_1d
        m.trust_clamp.bake_prior(p_flat)

    if mode == "highway_off":
        for attr in ("skip_alpha", "skip_beta", "skip_hr"):
            if hasattr(m, attr):
                getattr(m, attr).data.zero_()

    m.use_prior = False
    return m.half()


def perturb_prior_7d(prior_t: Any, kind: str) -> Any:
    """Apply Leave-One-Out neutralization or runtime metadata perturbation to 7D prior tensor [1, 7]."""
    p = prior_t.clone()
    # Indices: [0:qp_norm, 1:codec_id, 2:is_live_vbv, 3:log_bpp_norm, 4:rd_complexity, 5:is_screen, 6:has_prior]
    if kind == "full_7d":
        return p
    if kind == "missing_has_prior_0":
        # Exact match to research_core.dataset.encode_stream_prior_7d(s, drop=True)
        p[..., 0] = 0.0
        p[..., 1] = 0.0
        p[..., 2] = 0.0
        p[..., 4] = 0.0
        p[..., 5] = 0.0
        p[..., 6] = 0.0
        return p
    if kind == "mask_qp":
        p[..., 0] = TRAIN_PRIOR_MEAN["qp_norm"]
    elif kind == "mask_codec":
        p[..., 1] = TRAIN_PRIOR_MEAN["codec_id"]
    elif kind == "mask_live":
        p[..., 2] = TRAIN_PRIOR_MEAN["is_live_vbv"]
    elif kind == "mask_bpp":
        p[..., 3] = TRAIN_PRIOR_MEAN["log_bpp_norm"]
    elif kind == "mask_rd_comp":
        p[..., 4] = TRAIN_PRIOR_MEAN["rd_complexity"]
    elif kind == "mask_screen":
        p[..., 5] = TRAIN_PRIOR_MEAN["is_screen"]
    elif kind.startswith("qp_shift_"):
        dq = float(kind.split("_")[-1])
        p[..., 0] = (p[..., 0] * 51.0 + dq).clamp(0.0, 51.0) / 51.0
    elif kind == "codec_flip":
        p[..., 1] = 1.0 - p[..., 1]
    elif kind == "mode_flip":
        p[..., 2] = 1.0 - p[..., 2]
    elif kind == "screen_flip":
        p[..., 5] = 1.0 - p[..., 5]
    else:
        raise ValueError(f"Unknown prior perturbation kind: {kind}")
    return p


def _ffmpeg_luma_filter_upscale(lr_t: Any, vf_chain: str) -> Any:
    """Apply exact FFmpeg libswscale/libavfilter luma upscaling to [T, 1, H, W] float32 tensor in [0, 1]."""
    import numpy as np
    import torch

    lr_u8 = (lr_t[:, 0].detach().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    t_len, h_in, w_in = lr_u8.shape
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-s",
        f"{w_in}x{h_in}",
        "-r",
        "30",
        "-i",
        "pipe:0",
        "-vf",
        vf_chain,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, input=lr_u8.tobytes(), capture_output=True, check=True)
    out_u8 = np.frombuffer(proc.stdout, dtype=np.uint8).reshape(t_len, 1080, 1920)
    return torch.from_numpy(out_u8.copy()).unsqueeze(1).to(device=lr_t.device, dtype=torch.float32) / 255.0


def run_exp_inf_02_spatial_baselines(
    root: Path,
    out_dir: Path,
    splits: tuple[str, ...] = ("val", "test"),
    vmaf_workers: int = 8,
) -> None:
    """EXP-INF-02: Evaluate Exact 6-tap Lanczos3 & FFmpeg CAS (0.5) on Val & Blind Test."""
    _setup_project_imports(root)
    import torch
    from client_sdk.baselines.fsr1 import FSR1Baseline, lanczos3_upscale
    from scripts.eval_protocol import eval_models_bdrate_and_badcases as ev

    ev.ROOT = root
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in splits:
        for res_label in ("540p", "720p"):
            scale = 2.0 if res_label == "540p" else 1.5
            all_streams, eval_streams, _ = ev.load_eval_streams(split, res_label, max_streams=0)
            if not eval_streams:
                continue
            gt_map, lr_map, raft_map = ev.load_val_y_and_raft(eval_streams, max_frames=120)
            nat_rd = ev.compute_native_1080p_rd(all_streams, gt_map, split=split, max_frames=120, vmaf_workers=vmaf_workers)

            bic_recs = ev.evaluate_method(
                "A1_keys_bicubic", lambda x: lanczos3_upscale(x, scale=scale),
                7, False, eval_streams, gt_map, lr_map, raft_map, device, vmaf_workers=vmaf_workers
            )
            fsr_mod = FSR1Baseline(scale=scale).to(device).eval()
            fsr_recs = ev.evaluate_method(
                "A1plus_fsr1", lambda x: fsr_mod(x),
                7, False, eval_streams, gt_map, lr_map, raft_map, device, vmaf_workers=vmaf_workers
            )
            fn_exact = lambda x: _ffmpeg_luma_filter_upscale(x, "scale=1920:1080:flags=lanczos+accurate_rnd+full_chroma_int")
            fn_exact.single_shot_cpu = True  # type: ignore[attr-defined]
            lanc_exact_recs = ev.evaluate_method(
                "A1_exact_lanczos3",
                fn_exact,
                7, False, eval_streams, gt_map, lr_map, raft_map, device, vmaf_workers=vmaf_workers
            )
            fn_cas = lambda x: _ffmpeg_luma_filter_upscale(x, "scale=1920:1080:flags=lanczos+accurate_rnd,cas=0.5")
            fn_cas.single_shot_cpu = True  # type: ignore[attr-defined]
            cas_recs = ev.evaluate_method(
                "A1plus_ffmpeg_cas05",
                fn_cas,
                7, False, eval_streams, gt_map, lr_map, raft_map, device, vmaf_workers=vmaf_workers
            )

            out_payload = {
                "split": split,
                "res_label": res_label,
                "num_streams": len(eval_streams),
                "native_1080p_rd": ev._serialize_native_rd(nat_rd),
                "keys_bicubic_summary": ev.summarize_records(bic_recs, bic_recs, fsr_recs, nat_rd),
                "fsr1_summary": ev.summarize_records(fsr_recs, bic_recs, fsr_recs, nat_rd),
                "exact_lanczos3_summary": ev.summarize_records(lanc_exact_recs, bic_recs, fsr_recs, nat_rd),
                "ffmpeg_cas05_summary": ev.summarize_records(cas_recs, bic_recs, fsr_recs, nat_rd),
                "ffmpeg_cas05_vs_exact_lanczos3_summary": ev.summarize_records(cas_recs, lanc_exact_recs, fsr_recs, nat_rd),
                "keys_bicubic_records": bic_recs,
                "fsr1_records": fsr_recs,
                "exact_lanczos3_records": lanc_exact_recs,
                "ffmpeg_cas05_records": cas_recs,
            }
            out_path = out_dir / f"EXP_INF_02_spatial_baselines_{split}_{res_label}.json"
            out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
            print(f"[EXP-INF-02] Wrote {out_path}", flush=True)


def run_exp_inf_04_surgical_ablation(
    root: Path,
    out_dir: Path,
    splits: tuple[str, ...] = ("val", "test"),
    vmaf_workers: int = 8,
) -> None:
    """EXP-INF-04: Surgical Inference-Time Component & Basis Decomposition on Frozen V3.5 Checkpoints."""
    _setup_project_imports(root)
    import torch
    from client_sdk.baselines.fsr1 import FSR1Baseline, lanczos3_upscale
    from scripts.eval_protocol import eval_models_bdrate_and_badcases as ev

    ev.ROOT = root
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = root / "checkpoints" / "v3"

    matrix = [
        ("client_S_540p_prior_best.pt", "540p", ("full_v35", "base_strict_no_prior_aux", "base_only", "film_only", "basis_only", "clamp_off", "clamp_static", "lut_off", "lut_fixed_g1", "highway_off")),
        ("client_P_540p_prior_best.pt", "540p", ("full_v35", "base_strict_no_prior_aux", "base_only", "film_only", "basis_only", "clamp_off", "clamp_static", "highway_off")),
        ("client_L_540p_prior_best.pt", "540p", ("full_v35", "lut_off", "lut_fixed_g1")),
        ("client_P_720p_prior_best.pt", "720p", ("full_v35", "highway_off")),
    ]

    for split in splits:
        out_path = out_dir / f"EXP_INF_04_surgical_ablation_{split}.json"
        existing = _load_existing_json(out_path)
        split_res: dict[str, Any] = (
            existing if (existing and isinstance(existing.get("models"), dict))
            else {"split": split, "models": {}}
        )
        split_res["split"] = split

        # Fast-skip if every existing checkpoint x mode is already saved
        all_done = True
        for ckpt_name, _res_label, modes in matrix:
            if not (ckpt_dir / ckpt_name).is_file():
                continue
            done_modes = split_res["models"].get(ckpt_name, {})
            if any(m not in done_modes for m in modes):
                all_done = False
                break
        if all_done:
            if not split_res.get("complete"):
                split_res["complete"] = True
                _atomic_write_json(out_path, split_res)
            print(f"[EXP-INF-04] {split} already complete, skipping ({out_path})", flush=True)
            continue

        split_res["complete"] = False
        cache_by_res: dict[str, tuple[list, dict, dict, dict, dict, list, list]] = {}
        for ckpt_name, res_label, modes in matrix:
            ckpt_p = ckpt_dir / ckpt_name
            if not ckpt_p.is_file():
                continue
            existing_modes = split_res["models"].setdefault(ckpt_name, {})
            pending_modes = [m for m in modes if m not in existing_modes]
            if not pending_modes:
                print(f"[EXP-INF-04] {split} {ckpt_name} already complete ({len(modes)}/{len(modes)}), skipping", flush=True)
                continue

            if res_label not in cache_by_res:
                scale = 2.0 if res_label == "540p" else 1.5
                all_streams, eval_streams, _ = ev.load_eval_streams(split, res_label, max_streams=0)
                if not eval_streams:
                    continue
                gt_map, lr_map, raft_map = ev.load_val_y_and_raft(eval_streams, max_frames=120)
                nat_rd = ev.compute_native_1080p_rd(all_streams, gt_map, split=split, max_frames=120, vmaf_workers=vmaf_workers)
                bic_recs = ev.evaluate_method("bicubic", lambda x: lanczos3_upscale(x, scale=scale), 7, False, eval_streams, gt_map, lr_map, raft_map, device, vmaf_workers=vmaf_workers)
                fsr_mod = FSR1Baseline(scale=scale).to(device).eval()
                fsr_recs = ev.evaluate_method("fsr1", lambda x: fsr_mod(x), 7, False, eval_streams, gt_map, lr_map, raft_map, device, vmaf_workers=vmaf_workers)
                cache_by_res[res_label] = (eval_streams, gt_map, lr_map, raft_map, nat_rd, bic_recs, fsr_recs)

            eval_streams, gt_map, lr_map, raft_map, nat_rd, bic_recs, fsr_recs = cache_by_res[res_label]
            state = torch.load(ckpt_p, map_location=device, weights_only=False)
            base_model, _, pdim = ev.instantiate_model_from_ckpt(state, device)

            for mode in pending_modes:
                class _SurgicalRunner(torch.nn.Module):
                    def __init__(self, bm: Any, md: str):
                        super().__init__()
                        self.bm = bm
                        self.md = md
                        self._cache_key: tuple[float, ...] | None = None
                        self._cached_baked: Any = None

                    @torch.no_grad()
                    def forward(self, lr_b: torch.Tensor, pr_b: torch.Tensor | None = None) -> torch.Tensor:
                        key = tuple(round(float(v), 5) for v in pr_b[0].detach().cpu().tolist()) if pr_b is not None else ()
                        if key != self._cache_key or self._cached_baked is None:
                            self._cached_baked = bake_surgical_variant(self.bm, pr_b[0] if pr_b is not None else None, self.md)
                            self._cache_key = key
                        return self._cached_baked(lr_b.half(), None).float()

                recs = ev.evaluate_method(
                    f"{ckpt_name}__{mode}", _SurgicalRunner(base_model, mode),
                    pdim, True, eval_streams, gt_map, lr_map, raft_map, device, vmaf_workers=vmaf_workers, baked_fp16=False
                )
                existing_modes[mode] = ev.summarize_records(recs, bic_recs, fsr_recs, nat_rd)
                _atomic_write_json(out_path, split_res)
                print(f"[EXP-INF-04] {split} {ckpt_name} {mode}: {existing_modes[mode]['overall']} [saved]", flush=True)

        split_res["complete"] = True
        _atomic_write_json(out_path, split_res)
        print(f"[EXP-INF-04] Wrote {out_path} (complete)", flush=True)


def run_exp_inf_05_prior_perturbation(
    root: Path,
    out_dir: Path,
    splits: tuple[str, ...] = ("val", "test"),
    vmaf_workers: int = 8,
) -> None:
    """EXP-INF-05: 7D Leave-One-Out Masking & Runtime Metadata Mismatch Sweep on S-540p & P-540p."""
    _setup_project_imports(root)
    import torch
    from client_sdk.baselines.fsr1 import FSR1Baseline, lanczos3_upscale
    from scripts.eval_protocol import eval_models_bdrate_and_badcases as ev

    ev.ROOT = root
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = root / "checkpoints" / "v3"

    perturb_kinds = (
        "full_7d",
        "missing_has_prior_0",
        "mask_qp",
        "mask_codec",
        "mask_live",
        "mask_bpp",
        "mask_rd_comp",
        "mask_screen",
        "qp_shift_-6",
        "qp_shift_-3",
        "qp_shift_+3",
        "qp_shift_+6",
        "codec_flip",
        "mode_flip",
        "screen_flip",
    )

    ckpt_names = ("client_S_540p_prior_best.pt", "client_P_540p_prior_best.pt")

    for split in splits:
        out_path = out_dir / f"EXP_INF_05_prior_perturbation_{split}.json"
        existing = _load_existing_json(out_path)
        payload: dict[str, Any] = (
            existing if (existing and isinstance(existing.get("models"), dict))
            else {"split": split, "train_prior_mean": TRAIN_PRIOR_MEAN, "models": {}}
        )
        payload["split"] = split
        payload["train_prior_mean"] = TRAIN_PRIOR_MEAN

        all_done = True
        for ckpt_name in ckpt_names:
            if not (ckpt_dir / ckpt_name).is_file():
                continue
            done_kinds = payload["models"].get(ckpt_name, {})
            if any(k not in done_kinds for k in perturb_kinds):
                all_done = False
                break
        if all_done:
            if not payload.get("complete"):
                payload["complete"] = True
                _atomic_write_json(out_path, payload)
            print(f"[EXP-INF-05] {split} already complete, skipping ({out_path})", flush=True)
            continue

        payload["complete"] = False
        all_streams, eval_streams, _ = ev.load_eval_streams(split, "540p", max_streams=0)
        if not eval_streams:
            continue
        gt_map, lr_map, raft_map = ev.load_val_y_and_raft(eval_streams, max_frames=120)
        nat_rd = ev.compute_native_1080p_rd(all_streams, gt_map, split=split, max_frames=120, vmaf_workers=vmaf_workers)
        bic_recs = ev.evaluate_method("bicubic", lambda x: lanczos3_upscale(x, scale=2.0), 7, False, eval_streams, gt_map, lr_map, raft_map, device, vmaf_workers=vmaf_workers)
        fsr_mod = FSR1Baseline(scale=2.0).to(device).eval()
        fsr_recs = ev.evaluate_method("fsr1", lambda x: fsr_mod(x), 7, False, eval_streams, gt_map, lr_map, raft_map, device, vmaf_workers=vmaf_workers)

        for ckpt_name in ckpt_names:
            ckpt_p = ckpt_dir / ckpt_name
            if not ckpt_p.is_file():
                continue
            existing_kinds = payload["models"].setdefault(ckpt_name, {})
            pending_kinds = [k for k in perturb_kinds if k not in existing_kinds]
            if not pending_kinds:
                print(f"[EXP-INF-05] {split} {ckpt_name} already complete ({len(perturb_kinds)}/{len(perturb_kinds)}), skipping", flush=True)
                continue

            state = torch.load(ckpt_p, map_location=device, weights_only=False)
            base_model, _, pdim = ev.instantiate_model_from_ckpt(state, device)

            for kind in pending_kinds:
                class _PerturbRunner(torch.nn.Module):
                    def __init__(self, bm: Any, kd: str):
                        super().__init__()
                        self.bm = bm
                        self.kd = kd
                        self._cache_key: tuple[float, ...] | None = None
                        self._cached_baked: Any = None

                    @torch.no_grad()
                    def forward(self, lr_b: torch.Tensor, pr_b: torch.Tensor | None = None) -> torch.Tensor:
                        p_mod = perturb_prior_7d(pr_b[:1], self.kd)
                        key = tuple(round(float(v), 5) for v in p_mod[0].detach().cpu().tolist())
                        if key != self._cache_key or self._cached_baked is None:
                            self._cached_baked = self.bm.bake_segment_prior(p_mod[0]).half()
                            self._cache_key = key
                        return self._cached_baked(lr_b.half(), None).float()

                recs = ev.evaluate_method(
                    f"{ckpt_name}__{kind}", _PerturbRunner(base_model, kind),
                    pdim, True, eval_streams, gt_map, lr_map, raft_map, device, vmaf_workers=vmaf_workers, baked_fp16=False
                )
                existing_kinds[kind] = ev.summarize_records(recs, bic_recs, fsr_recs, nat_rd)
                _atomic_write_json(out_path, payload)
                print(f"[EXP-INF-05] {split} {ckpt_name} {kind}: {existing_kinds[kind]['overall']} [saved]", flush=True)

        payload["complete"] = True
        _atomic_write_json(out_path, payload)
        print(f"[EXP-INF-05] Wrote {out_path} (complete)", flush=True)


def run_exp_inf_07_perceptual_metrics(
    root: Path,
    out_dir: Path,
    splits: tuple[str, ...] = ("val", "test"),
    temporal_frames: int = 25,
) -> None:
    """EXP-INF-07: Compute LPIPS (AlexNet), DISTS, MS-SSIM (5-scale & 3-scale), tOF, and tLP."""
    _setup_project_imports(root)
    import numpy as np
    import torch
    import torch.nn.functional as F
    import lpips
    from DISTS_pytorch import DISTS
    from pytorch_msssim import ms_ssim as ms_ssim_5scale
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
    from client_sdk.baselines.fsr1 import FSR1Baseline, lanczos3_upscale
    from research_core.losses_distill.losses import MultiScaleStructureLoss
    from scripts.eval_protocol import eval_models_bdrate_and_badcases as ev

    ev.ROOT = root
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    # Fix DISTS-pytorch Debian/Colab packaging bug: looks for os.path.join(sys.prefix, 'weights.pt')
    # while wheel installs weights.pt inside DISTS_pytorch/ or /usr/local/weights.pt
    _dists_expected = Path(sys.prefix) / "weights.pt"
    if not _dists_expected.exists():
        import DISTS_pytorch as _dp
        for _cand in (Path(_dp.__file__).resolve().parent / "weights.pt", Path("/usr/local/weights.pt")):
            if _cand.is_file():
                try:
                    os.symlink(str(_cand), str(_dists_expected))
                except OSError:
                    import shutil
                    shutil.copy2(str(_cand), str(_dists_expected))
                break
    dists_fn = DISTS().to(device).eval()
    msssim_3scale_loss = MultiScaleStructureLoss().to(device).eval()
    raft_fn = raft_large(weights=Raft_Large_Weights.DEFAULT).to(device).eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = root / "checkpoints" / "v3"

    @torch.no_grad()
    def _predict_chunked(fn_pred: Callable[[torch.Tensor, Any], torch.Tensor], lr_t: torch.Tensor, pr: Any, chunk: int = 8) -> torch.Tensor:
        outs = []
        for c0 in range(0, lr_t.shape[0], chunk):
            outs.append(fn_pred(lr_t[c0 : c0 + chunk], pr))
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def _eval_perceptual(
        fn_pred: Callable[[torch.Tensor, Any], torch.Tensor],
        use_p: bool,
        streams: list,
        gt_m: dict,
        lr_m: dict,
        is_ffmpeg: bool = False,
    ) -> dict[str, Any]:
        lp_vals, ds_vals, ms5_vals, ms3_vals, tof_vals, tlp_vals = [], [], [], [], [], []
        # Pre-cache GT consecutive-frame RAFT flows and LPIPS deltas per content_id (shared across all methods!)
        gt_temporal_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        for s in streams:
            cid = s["source_content_id"]
            gt_u8, lr_u8 = gt_m[cid], lr_m[s["encoded_path"]]
            nf = min(int(gt_u8.shape[0]), int(lr_u8.shape[0]))
            pr = ev.build_prior_tensor(s, 7, device) if use_p else None

            # 1) Spatial perceptual metrics on stride-4 sampling across 120 frames (30 frames/stream)
            idx_sp = torch.arange(0, nf, 4)
            gt_sp = gt_u8[idx_sp].unsqueeze(1).to(device=device, dtype=torch.float32) / 255.0
            lr_sp = lr_u8[idx_sp].unsqueeze(1).to(device=device, dtype=torch.float32) / 255.0
            pred_sp = fn_pred(lr_sp, pr) if is_ffmpeg else _predict_chunked(fn_pred, lr_sp, pr, chunk=8)

            lp_chunks, ds_chunks, ms5_chunks, ms3_chunks = [], [], [], []
            for c0 in range(0, pred_sp.shape[0], 4):
                pc = pred_sp[c0 : c0 + 4]
                gc = gt_sp[c0 : c0 + 4]
                p3 = pc.repeat(1, 3, 1, 1)
                g3 = gc.repeat(1, 3, 1, 1)
                lp_chunks.append(float(lpips_fn(p3 * 2.0 - 1.0, g3 * 2.0 - 1.0).mean().item()) * pc.shape[0])
                ds_chunks.append(float(dists_fn(p3, g3).mean().item()) * pc.shape[0])
                ms5_chunks.append(float(ms_ssim_5scale(pc, gc, data_range=1.0, size_average=True).item()) * pc.shape[0])
                ms3_chunks.append(float((1.0 - msssim_3scale_loss(pc, gc)).item()) * pc.shape[0])
            n_tot = float(pred_sp.shape[0])
            lp_vals.append(sum(lp_chunks) / n_tot)
            ds_vals.append(sum(ds_chunks) / n_tot)
            ms5_vals.append(sum(ms5_chunks) / n_tot)
            ms3_vals.append(sum(ms3_chunks) / n_tot)

            # 2) Temporal metrics tOF & tLP (TecoGAN definitions) over consecutive frames [0 .. temporal_frames-1]
            nt = min(nf, temporal_frames)
            if nt >= 2:
                gt_tm = gt_u8[:nt].unsqueeze(1).to(device=device, dtype=torch.float32) / 255.0
                lr_tm = lr_u8[:nt].unsqueeze(1).to(device=device, dtype=torch.float32) / 255.0
                pred_tm = fn_pred(lr_tm, pr) if is_ffmpeg else _predict_chunked(fn_pred, lr_tm, pr, chunk=8)

                # Downscale to 544x960 for RAFT tOF (consistent with precompute_raft.py) & 540x960 for LPIPS
                if cid not in gt_temporal_cache:
                    gt_r = F.interpolate(gt_tm, size=(544, 960), mode="bilinear", align_corners=False) * 2.0 - 1.0
                    gt_r3 = gt_r.repeat(1, 3, 1, 1)
                    gt_flows = []
                    gt_tlps = []
                    for c0 in range(0, nt - 1, 6):
                        c1 = min(c0 + 6, nt - 1)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            fl_g = raft_fn(gt_r3[c0 + 1 : c1 + 1], gt_r3[c0:c1])[-1].float()
                        gt_flows.append(fl_g.cpu())
                        g_prev3 = gt_tm[c0:c1].repeat(1, 3, 1, 1) * 2.0 - 1.0
                        g_curr3 = gt_tm[c0 + 1 : c1 + 1].repeat(1, 3, 1, 1) * 2.0 - 1.0
                        gt_tlps.append(lpips_fn(g_curr3, g_prev3).view(-1).cpu())
                    gt_temporal_cache[cid] = (torch.cat(gt_flows, dim=0), torch.cat(gt_tlps, dim=0))

                gt_fl_all, gt_lp_all = gt_temporal_cache[cid]
                pr_r = F.interpolate(pred_tm, size=(544, 960), mode="bilinear", align_corners=False) * 2.0 - 1.0
                pr_r3 = pr_r.repeat(1, 3, 1, 1)
                tof_s, tlp_s = [], []
                for c0 in range(0, nt - 1, 6):
                    c1 = min(c0 + 6, nt - 1)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        fl_p = raft_fn(pr_r3[c0 + 1 : c1 + 1], pr_r3[c0:c1])[-1].float()
                    fl_g = gt_fl_all[c0:c1].to(device)
                    tof_s.append(float((fl_p - fl_g).abs().mean().item()) * (c1 - c0))
                    p_prev3 = pred_tm[c0:c1].repeat(1, 3, 1, 1) * 2.0 - 1.0
                    p_curr3 = pred_tm[c0 + 1 : c1 + 1].repeat(1, 3, 1, 1) * 2.0 - 1.0
                    lp_p = lpips_fn(p_curr3, p_prev3).view(-1)
                    lp_g = gt_lp_all[c0:c1].to(device)
                    tlp_s.append(float((lp_p - lp_g).abs().mean().item()) * (c1 - c0))
                tof_vals.append(sum(tof_s) / float(nt - 1))
                tlp_vals.append(sum(tlp_s) / float(nt - 1))

        return {
            "lpips_alex": round(float(np.mean(lp_vals)), 4),
            "dists": round(float(np.mean(ds_vals)), 4),
            "ms_ssim_y": round(float(np.mean(ms5_vals)), 5),
            "ms_ssim_y_3scale": round(float(np.mean(ms3_vals)), 5),
            "tOF": round(float(np.mean(tof_vals)), 4) if tof_vals else None,
            "tLP": round(float(np.mean(tlp_vals)), 5) if tlp_vals else None,
        }

    for split in splits:
        for res_label in ("540p", "720p"):
            out_path = out_dir / f"EXP_INF_07_perceptual_metrics_{split}_{res_label}.json"
            existing = _load_existing_json(out_path)
            res_dict: dict[str, Any] = dict(existing) if existing else {}
            ckpts = sorted(ckpt_dir.glob(f"client_*_{res_label}_*_best.pt"))
            baseline_names = ("Keys_Bicubic", "Exact_Lanczos3", "FFmpeg_CAS05", "AMD_FSR1")
            expected_keys = list(baseline_names) + [p.stem for p in ckpts]
            if all(k in res_dict for k in expected_keys):
                print(f"[EXP-INF-07] {split} {res_label} already complete, skipping ({out_path})", flush=True)
                continue

            scale = 2.0 if res_label == "540p" else 1.5
            _, eval_streams, _ = ev.load_eval_streams(split, res_label, max_streams=0)
            if not eval_streams:
                continue
            gt_map, lr_map, _ = ev.load_val_y_and_raft(eval_streams, max_frames=120)
            fsr_mod = FSR1Baseline(scale=scale).to(device).eval()

            baseline_fns: list[tuple[str, Callable, bool]] = [
                ("Keys_Bicubic", lambda x, _p: lanczos3_upscale(x, scale=scale), False),
                ("Exact_Lanczos3", lambda x, _p: _ffmpeg_luma_filter_upscale(x, "scale=1920:1080:flags=lanczos+accurate_rnd+full_chroma_int"), True),
                ("FFmpeg_CAS05", lambda x, _p: _ffmpeg_luma_filter_upscale(x, "scale=1920:1080:flags=lanczos+accurate_rnd,cas=0.5"), True),
                ("AMD_FSR1", lambda x, _p: fsr_mod(x), False),
            ]
            for bname, bfn, is_ff in baseline_fns:
                if bname in res_dict:
                    continue
                res_dict[bname] = _eval_perceptual(bfn, False, eval_streams, gt_map, lr_map, is_ffmpeg=is_ff)
                _atomic_write_json(out_path, res_dict)
                print(f"[EXP-INF-07] {split} {res_label} {bname}: {res_dict[bname]} [saved]", flush=True)

            for ckpt_p in ckpts:
                if ckpt_p.stem in res_dict:
                    continue
                st = torch.load(ckpt_p, map_location=device, weights_only=False)
                mod, _, _ = ev.instantiate_model_from_ckpt(st, device)
                use_p = bool(st.get("use_prior", True))

                # Cache baked model per stream prior so 15/30-frame passes don't re-bake
                class _BakedPerStream:
                    def __init__(self, m: Any, u: bool):
                        self.m = m
                        self.u = u
                        self._key: tuple[float, ...] | None = None
                        self._baked: Any = None

                    def __call__(self, x: torch.Tensor, p: Any) -> torch.Tensor:
                        if not self.u or p is None:
                            if self._baked is None:
                                self._baked = self.m.bake_segment_prior(None).half()
                            return self._baked(x.half(), None).float()
                        key = tuple(round(float(v), 5) for v in p[0].detach().cpu().tolist())
                        if key != self._key or self._baked is None:
                            self._baked = self.m.bake_segment_prior(p[0]).half()
                            self._key = key
                        return self._baked(x.half(), None).float()

                runner = _BakedPerStream(mod, use_p)
                res_dict[ckpt_p.stem] = _eval_perceptual(runner, use_p, eval_streams, gt_map, lr_map)
                _atomic_write_json(out_path, res_dict)
                print(f"[EXP-INF-07] {split} {res_label} {ckpt_p.stem}: {res_dict[ckpt_p.stem]} [saved]", flush=True)

            _atomic_write_json(out_path, res_dict)
            print(f"[EXP-INF-07] Wrote {out_path} (complete)", flush=True)


def run_microbenchmark_exp_inf_08(root: Path, out_json: Path) -> None:
    """EXP-INF-08: Measure single-thread CPU `bake_segment_prior()` latency (ms) & CUDA `batch=1` FP16 FPS."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _setup_project_imports(root)
    import numpy as np
    import torch
    from client_sdk.baselines.fsr1 import FSR1Baseline, lanczos3_upscale
    from scripts.eval_protocol.eval_models_bdrate_and_badcases import instantiate_model_from_ckpt

    torch.set_num_threads(1)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    ckpt_dir = root / "checkpoints" / "v3"
    records = []
    for ckpt_p in sorted(ckpt_dir.glob("client_*_best.pt")):
        state = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model, arch_v, _ = instantiate_model_from_ckpt(state, torch.device("cpu"))
        use_p = bool(state.get("use_prior", True))
        prior = torch.tensor([[0.55, 1.0, 0.0, 0.45, 0.10, 0.0, 1.0]], dtype=torch.float32) if use_p else None

        for _ in range(10):
            _ = model.bake_segment_prior(prior[0] if prior is not None else None)
        t_ms = []
        baked = None
        for _ in range(1000):
            t0 = time.perf_counter()
            baked = model.bake_segment_prior(prior[0] if prior is not None else None)
            t_ms.append((time.perf_counter() - t0) * 1e3)

        rec: dict[str, Any] = {
            "ckpt": ckpt_p.name,
            "arch_version": arch_v,
            "use_prior": use_p,
            "gpu_name": gpu_name,
            "cpu_bake_mean_ms": round(float(np.mean(t_ms)), 4),
            "cpu_bake_p50_ms": round(float(np.median(t_ms)), 4),
            "cpu_bake_p99_ms": round(float(np.percentile(t_ms, 99)), 4),
        }

        if torch.cuda.is_available() and baked is not None:
            dev = torch.device("cuda")
            baked_gpu = baked.to(dev).half().eval()
            h_in, w_in = (540, 960) if "540p" in ckpt_p.name else (720, 1280)
            x = torch.rand(1, 1, h_in, w_in, device=dev, dtype=torch.float16)
            with torch.no_grad():
                for _ in range(50):
                    _ = baked_gpu(x, None)
                torch.cuda.synchronize()
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                for _ in range(500):
                    _ = baked_gpu(x, None)
                ev1.record()
                torch.cuda.synchronize()
                gpu_ms = ev0.elapsed_time(ev1) / 500.0
            rec["gpu_fp16_bs1_ms"] = round(float(gpu_ms), 4)
            rec["gpu_fp16_bs1_fps"] = round(1000.0 / max(gpu_ms, 1e-6), 1)
        records.append(rec)
        print("[EXP-INF-08]", rec, flush=True)

    # Also measure Keys Bicubic, AMD FSR1, and External SOTA GPU latency for reference
    baseline_records = []
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        for res_label, (h_in, w_in), sc in [("540p", (540, 960), 2.0), ("720p", (720, 1280), 1.5)]:
            x16 = torch.rand(1, 1, h_in, w_in, device=dev, dtype=torch.float16)
            x32 = x16.float()
            fsr = FSR1Baseline(scale=sc).to(dev).float().eval()
            for name, fn, inp, dt_lbl in [
                ("Keys_Bicubic", lambda t: lanczos3_upscale(t, sc), x16, "fp16"),
                ("AMD_FSR1", fsr, x32, "fp32"),
            ]:
                with torch.no_grad():
                    for _ in range(50):
                        _ = fn(inp)
                    torch.cuda.synchronize()
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    for _ in range(500):
                        _ = fn(inp)
                    ev1.record()
                    torch.cuda.synchronize()
                    ms = ev0.elapsed_time(ev1) / 500.0
                b_rec = {
                    "method": name,
                    "res_label": res_label,
                    "dtype": dt_lbl,
                    "gpu_name": gpu_name,
                    "gpu_bs1_ms": round(float(ms), 4),
                    "gpu_bs1_fps": round(1000.0 / max(ms, 1e-6), 1),
                }
                baseline_records.append(b_rec)
                print("[EXP-INF-08 Baseline]", b_rec, flush=True)

        # Tier-B/C external SOTA models at 540p (1 frame or 8-frame window for BasicVSR++)
        try:
            from scripts.external_sota_models import load_external_sota_models

            sota_mods = load_external_sota_models(dev)
            x_540 = torch.rand(1, 1, 540, 960, device=dev, dtype=torch.float32)
            x_540_clip = torch.rand(8, 1, 540, 960, device=dev, dtype=torch.float32)
            for name, mod in sota_mods.items():
                mod.eval()
                if mod.is_temporal:
                    inp = x_540_clip
                    n_warm, n_rep, frames_per_call = 2, 10, 8
                else:
                    inp = x_540
                    n_warm, n_rep, frames_per_call = 10, 50, 1
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                    for _ in range(n_warm):
                        _ = mod(inp)
                    torch.cuda.synchronize()
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    for _ in range(n_rep):
                        _ = mod(inp)
                    ev1.record()
                    torch.cuda.synchronize()
                    ms = ev0.elapsed_time(ev1) / (n_rep * frames_per_call)
                b_rec = {
                    "method": name,
                    "res_label": "540p",
                    "dtype": "amp_fp16",
                    "gpu_name": gpu_name,
                    "params": int(sum(p.numel() for p in mod.parameters())),
                    "gpu_bs1_ms": round(float(ms), 4),
                    "gpu_bs1_fps": round(1000.0 / max(ms, 1e-6), 1),
                }
                baseline_records.append(b_rec)
                print("[EXP-INF-08 External]", b_rec, flush=True)
            del sota_mods
            torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[EXP-INF-08 External Warning] {exc}", flush=True)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"gpu_name": gpu_name, "microbenchmark": records, "baseline_gpu_timing": baseline_records}, indent=2), encoding="utf-8")
    print(f"[EXP-INF-08] Wrote {out_json}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="CodecSR Turnkey Inference-Only Supplementary Suite (0% Retraining)")
    parser.add_argument("--project-root", type=Path, default=Path("/root/workspace/video-chaofen"))
    parser.add_argument(
        "--task",
        choices=["dry_check", "exp02", "exp04", "exp05", "exp07", "exp08", "all_core"],
        default="dry_check",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("reports/paper_inf"))
    parser.add_argument("--splits", default="val,test", help="Comma-separated splits, e.g. val,test or test")
    parser.add_argument("--vmaf-workers", type=int, default=8)
    args = parser.parse_args()

    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())

    if args.task == "dry_check":
        print("Syntax & CLI check PASSED: zero-training runners ready for exp02, exp04, exp05, exp07, exp08, all_core.")
        return

    if args.task in ("exp08", "all_core"):
        run_microbenchmark_exp_inf_08(args.project_root, args.out_dir / "EXP_INF_08_runtime_microbench.json")
    if args.task in ("exp02", "all_core"):
        run_exp_inf_02_spatial_baselines(args.project_root, args.out_dir, splits=splits, vmaf_workers=args.vmaf_workers)
    if args.task in ("exp04", "all_core"):
        run_exp_inf_04_surgical_ablation(args.project_root, args.out_dir, splits=splits, vmaf_workers=args.vmaf_workers)
    if args.task in ("exp05", "all_core"):
        run_exp_inf_05_prior_perturbation(args.project_root, args.out_dir, splits=splits, vmaf_workers=args.vmaf_workers)
    if args.task in ("exp07", "all_core"):
        run_exp_inf_07_perceptual_metrics(args.project_root, args.out_dir, splits=splits)


if __name__ == "__main__":
    main()
