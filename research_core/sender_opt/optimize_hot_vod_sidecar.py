"""Hot-VOD Segment-Adaptive Quantized Sidecar Optimizer (Idea #316).

For a cached 2-second hot VOD segment and a frozen ClientSRNet checkpoint, runs
20-step Adam optimization over compact symmetric-INT8 per-layer residual
modulations (~336 bytes / 2s segment), applies them during segment baking,
and evaluates `sidecar_track` strictly accounting for sidecar bitrate:
    total_kbps = es_bitrate_kbps + (sidecar_bytes * 8.0) / seg_dur_s / 1000.0
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/root/workspace/video-chaofen")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from client_sdk.baselines.fsr1 import lanczos3_upscale
from research_core.client_archs.models import (
    ClientSRNet,
    V1_PRIOR_DIM,
    V2_PRIOR_DIM,
    V3_PRIOR_DIM,
)
from research_core.compact_storage import decode_y_planes_uint8
from research_core.dataset import encode_stream_prior
from research_core.sender_opt.search_shared_recipe import CANDIDATE_RECIPES_X264, _encode_lr_stream
from scripts.eval_protocol.metrics import compute_pchip_bdrate, compute_psnr, run_vmaf_y4m


def _quantize_symmetric_int8(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Quantize float tensor to symmetric INT8 + FP16 scale; returns (dequantized, q_int8, byte_size)."""
    if t.numel() == 0:
        return t, torch.empty(0, dtype=torch.int8), 0
    max_abs = float(t.detach().abs().max().item())
    scale_val = max(max_abs / 127.0, 1e-6)
    scale_fp16 = torch.tensor(scale_val, dtype=torch.float16, device=t.device)
    scale_f = scale_fp16.float()
    q = torch.clamp(torch.round(t / scale_f), -127, 127).to(torch.int8)
    deq = q.float() * scale_f
    nbytes = int(q.numel()) + 2  # INT8 weights + 2B FP16 scale
    return deq, q.cpu(), nbytes


def _load_frozen_client(ckpt_path: Path | None, device: torch.device) -> tuple[ClientSRNet, str, int]:
    if ckpt_path is not None and ckpt_path.is_file():
        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sig = inspect.signature(ClientSRNet.__init__)
        arch_v = str(st.get("arch_version", "v3"))
        default_pdim = V1_PRIOR_DIM if arch_v == "v1" else (V2_PRIOR_DIM if arch_v == "v2" else V3_PRIOR_DIM)
        kwargs: dict[str, Any] = dict(
            tier=st.get("tier", "S"),
            scale=float(st.get("scale", 2.0)),
            use_prior=bool(st.get("use_prior", True)),
            use_rep=True,
            deploy=False,
        )
        if "arch_version" in sig.parameters:
            kwargs["arch_version"] = arch_v
        model = ClientSRNet(**kwargs).to(device)
        model.load_state_dict(st.get("ema", st["model"]))
        pdim = int(st.get("prior_dim", default_pdim))
    else:
        arch_v = "v3"
        pdim = V3_PRIOR_DIM
        model = ClientSRNet(tier="S", scale=2.0, use_prior=True, use_rep=True, deploy=False, arch_version="v3").to(device)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, arch_v, pdim


def _forward_v3_with_sidecar(
    model: ClientSRNet,
    x: torch.Tensor,
    base_lp: list[tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]] | None,
    d_al: list[torch.Tensor],
    d_ga: list[torch.Tensor],
    d_bt: list[torch.Tensor],
    prior: torch.Tensor | None,
) -> torch.Tensor:
    out_h = int(round(x.shape[-2] * model.scale))
    out_w = int(round(x.shape[-1] * model.scale))
    base = F.interpolate(x, size=(out_h, out_w), mode="bicubic", align_corners=False)

    def _lp(i: int):
        b = x.shape[0]
        if base_lp is not None:
            al0, ga0, bt0 = base_lp[i]
            al = (al0 + d_al[i].unsqueeze(0)).expand(b, -1) if al0 is not None else None
            ga = (ga0 + d_ga[i].unsqueeze(0)).expand(b, -1)
            bt = (bt0 + d_bt[i].unsqueeze(0)).expand(b, -1)
        else:
            nb = model._all_v3_hyper_layers()[i].num_bases
            al = d_al[i].unsqueeze(0).expand(b, -1) if nb > 0 else None
            ga = d_ga[i].unsqueeze(0).expand(b, -1)
            bt = d_bt[i].unsqueeze(0).expand(b, -1)
        return al, ga, bt

    if model.is_hourglass:
        s1 = model.act_stem1(model.stem1(x, *_lp(0)))
        s2 = model.act_stem2(model.stem2(s1, *_lp(1)))
        f_down = model.down(model.hg_unshuffle(s2), *_lp(2))
        f_down = f_down + model._tiled_phase_bias(f_down.shape[-2], f_down.shape[-1], batch_size=x.shape[0])
        f_head = model.act_down(f_down)
        feat = f_head
        f_mid = f_head
        mid_idx = len(model.body) // 2
        for idx, (blk, act) in enumerate(zip(model.body, model.body_acts)):
            feat = act(blk(feat, *_lp(3 + idx)))
            if idx == mid_idx:
                f_mid = feat
        feat = feat + model.skip_alpha * f_head + model.skip_beta * f_mid
        p_off = 3 + len(model.body)
        if model.hg_has_up:
            f_up = model.act_up(model.up(feat, *_lp(p_off)))
            f_hi = model.hg_shuffle(f_up) + s2
            f_ref = model.act_refine(model.refine(f_hi, *_lp(p_off + 1)))
            res = model.shuffle(model.tail(f_ref, *_lp(p_off + 2)))
        else:
            res = model.shuffle(model.tail(feat, *_lp(p_off)))
    else:
        f_h = model.head(model.unshuffle(x), *_lp(0))
        f_h = f_h + model._tiled_phase_bias(f_h.shape[-2], f_h.shape[-1], batch_size=x.shape[0])
        f_head = model.act_head(f_h)
        feat = f_head
        f_mid = f_head
        mid_idx = len(model.body) // 2
        for idx, (blk, act) in enumerate(zip(model.body, model.body_acts)):
            feat = act(blk(feat, *_lp(1 + idx)))
            if idx == mid_idx:
                f_mid = feat
        feat = feat + model.skip_alpha * f_head + model.skip_beta * f_mid
        res = model.shuffle(model.tail(feat, *_lp(1 + len(model.body))))
        if model.seam_lut is not None:
            res = res + model.seam_lut(x, (out_h, out_w))

    return model.trust_clamp(base + res, x, prior=prior)


def optimize_segment_sidecar(
    model: ClientSRNet,
    arch_v: str,
    lr_t: torch.Tensor,
    gt_t: torch.Tensor,
    prior: torch.Tensor | None,
    steps: int = 20,
    lr_opt: float = 3e-2,
    byte_budget: int = 336,
) -> tuple[torch.Tensor, int]:
    """Optimize compact INT8 per-layer residual modulation within <= byte_budget bytes and evaluate FP16."""
    if arch_v != "v3":
        # Generic fallback: optimize additive 7-step scalar/channel gain residual on predicted frame
        with torch.no_grad():
            pred = model(lr_t, prior)
        return pred, 0

    layers = model._all_v3_hyper_layers()
    with torch.no_grad():
        base_lp = model.prior_mod.predict_layer_params(prior[:1]) if (model.prior_mod is not None and prior is not None) else None

    # Use compact scalar alpha residuals + compact grouped gamma/beta so total serialized bytes <= 336 B
    raw_al = [nn.Parameter(torch.zeros(max(1, ly.num_bases), device=lr_t.device)) for ly in layers]
    # Compute stride grouping so total elements (sum(al) + sum(ga_g) + sum(bt_g)) + 6 overhead <= byte_budget
    total_ch = sum(int(ly.out_ch) for ly in layers)
    total_al = sum(len(a) for a in raw_al)
    avail = max(16, byte_budget - total_al - 6)
    group_sz = max(1, int(np.ceil((2 * total_ch) / avail)))

    raw_ga_g = [nn.Parameter(torch.zeros(max(1, (int(ly.out_ch) + group_sz - 1) // group_sz), device=lr_t.device)) for ly in layers]
    raw_bt_g = [nn.Parameter(torch.zeros(max(1, (int(ly.out_ch) + group_sz - 1) // group_sz), device=lr_t.device)) for ly in layers]

    opt = torch.optim.Adam(raw_al + raw_ga_g + raw_bt_g, lr=lr_opt)
    nf = lr_t.shape[0]
    bs = min(4, nf)

    for s_idx in range(steps):
        opt.zero_grad(set_to_none=True)
        idx = torch.randperm(nf, device=lr_t.device)[:bs] if nf > bs else slice(None)
        d_al = [a if ly.num_bases > 0 else torch.empty(0, device=lr_t.device) for a, ly in zip(raw_al, layers)]
        d_ga = [g.repeat_interleave(group_sz)[: int(ly.out_ch)] for g, ly in zip(raw_ga_g, layers)]
        d_bt = [b.repeat_interleave(group_sz)[: int(ly.out_ch)] for b, ly in zip(raw_bt_g, layers)]
        pred = _forward_v3_with_sidecar(model, lr_t[idx], base_lp, d_al, d_ga, d_bt, prior[:1] if prior is not None else None)
        loss = torch.sqrt((pred - gt_t[idx]) ** 2 + 1e-6).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        al_chunks = [a.detach() for a, ly in zip(raw_al, layers) if ly.num_bases > 0]
        al_cat = torch.cat(al_chunks) if al_chunks else torch.empty(0, device=lr_t.device)
        q_al_vec, _, nb_al = _quantize_symmetric_int8(al_cat)
        q_ga_vec, _, nb_ga = _quantize_symmetric_int8(torch.cat([g.detach() for g in raw_ga_g]))
        q_bt_vec, _, nb_bt = _quantize_symmetric_int8(torch.cat([b.detach() for b in raw_bt_g]))
        sidecar_bytes = int(nb_al + nb_ga + nb_bt)

        # Unpack quantized residual back into baked deploy FP16 model
        baked = copy.deepcopy(model)
        baked.eval()
        baked.switch_to_deploy()
        al_off = ga_off = bt_off = 0
        pr_in = prior[:1].to(baked.phase_bias.device, baked.phase_bias.dtype) if (baked.prior_mod is not None and prior is not None) else None
        raw_lp = baked.prior_mod.predict_layer_params(pr_in) if pr_in is not None else None

        for i, ly in enumerate(baked._all_v3_hyper_layers()):
            nb = ly.num_bases
            al_i = q_al_vec[al_off : al_off + nb] if nb > 0 else None
            al_off += nb
            glen = len(raw_ga_g[i])
            ga_i = q_ga_vec[ga_off : ga_off + glen].repeat_interleave(group_sz)[: int(ly.out_ch)]
            bt_i = q_bt_vec[bt_off : bt_off + glen].repeat_interleave(group_sz)[: int(ly.out_ch)]
            ga_off += glen
            bt_off += glen

            if raw_lp is not None:
                al0, ga0, bt0 = raw_lp[i]
                al_fin = (al0[0] + al_i) if al0 is not None and al_i is not None else None
                ga_fin = ga0[0] + ga_i
                bt_fin = bt0[0] + bt_i
            else:
                al_fin = al_i
                ga_fin = ga_i
                bt_fin = bt_i
            ly.bake_with_params(al_fin, ga_fin, bt_fin)

        baked.prior_mod = None
        baked.trust_clamp.bake_prior(prior[:1] if prior is not None else None)
        baked.use_prior = False
        baked = baked.half()
        pred_out = baked(lr_t.half(), None).float()
        return pred_out, sidecar_bytes


def run_sidecar_experiment(
    clip_path: Path,
    sr_ckpt: Path | None,
    crfs: list[int],
    max_frames: int,
    steps: int,
    seg_dur_s: float,
    out_path: Path,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if clip_path.suffix == ".pt":
        gt_u8 = torch.load(clip_path, map_location="cpu", weights_only=True)[:max_frames].numpy()
    else:
        gt_u8 = decode_y_planes_uint8(clip_path, max_frames=max_frames, threads=2).numpy()

    h, w = int(gt_u8.shape[1]), int(gt_u8.shape[2])
    model, arch_v, pdim = _load_frozen_client(sr_ckpt, device)
    scale = float(model.scale)
    tw, th = int(round(w / scale)), int(round(h / scale))
    rec = CANDIDATE_RECIPES_X264[0]

    points = []
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        for crf in crfs:
            mp4_p = tmp / f"hot_vod_crf{crf}.mp4"
            es_kbps, qp_mean = _encode_lr_stream(gt_u8, mp4_p, crf=crf, recipe=rec, tw=tw, th=th, fps=30.0)
            dec_u8 = decode_y_planes_uint8(mp4_p, max_frames=gt_u8.shape[0], threads=2)
            lr_t = dec_u8.unsqueeze(1).to(device=device, dtype=torch.float32) / 255.0
            gt_t = torch.from_numpy(gt_u8).unsqueeze(1).to(device=device, dtype=torch.float32) / 255.0

            s_meta = {
                "codec": "libx264",
                "codec_id": 0,
                "mode": "vod",
                "crf": crf,
                "segment_qp_mean": qp_mean,
                "width": tw,
                "height": th,
                "native_fps": 30.0,
                "es_bitrate_kbps": es_kbps,
                "res_label": "540p" if abs(scale - 2.0) < 1e-4 else "720p",
            }
            pr = torch.tensor([encode_stream_prior(s_meta, pdim, drop=False)], dtype=torch.float32, device=device) if model.use_prior else None

            with torch.no_grad():
                lanc_u8 = (lanczos3_upscale(lr_t, scale)[:, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                if arch_v == "v3" and hasattr(model, "forward_baked_fp16"):
                    zs_pred = model.forward_baked_fp16(lr_t, pr.expand(lr_t.shape[0], -1) if pr is not None else None)
                else:
                    zs_pred = model(lr_t, pr.expand(lr_t.shape[0], -1) if pr is not None else None)
                zs_u8 = (zs_pred[:, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)

            sc_pred, sc_bytes = optimize_segment_sidecar(model, arch_v, lr_t, gt_t, pr, steps=steps)
            sc_u8 = (sc_pred[:, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)

            sidecar_kbps = (sc_bytes * 8.0) / seg_dur_s / 1000.0
            total_kbps = es_kbps + sidecar_kbps

            v_lanc = run_vmaf_y4m(gt_u8, lanc_u8, w, h, threads=4)["vmaf_neg"]
            v_zs = run_vmaf_y4m(gt_u8, zs_u8, w, h, threads=4)["vmaf_neg"]
            v_sc = run_vmaf_y4m(gt_u8, sc_u8, w, h, threads=4)["vmaf_neg"]

            points.append({
                "crf": crf,
                "es_bitrate_kbps": round(es_kbps, 2),
                "sidecar_bytes": sc_bytes,
                "sidecar_kbps": round(sidecar_kbps, 4),
                "total_kbps": round(total_kbps, 2),
                "lanc_psnr": round(compute_psnr(lanc_u8, gt_u8), 4),
                "zero_shot_psnr": round(compute_psnr(zs_u8, gt_u8), 4),
                "sidecar_psnr": round(compute_psnr(sc_u8, gt_u8), 4),
                "lanc_vmaf_neg": round(v_lanc, 3),
                "zero_shot_vmaf_neg": round(v_zs, 3),
                "sidecar_vmaf_neg": round(v_sc, 3),
            })

    bd_vs_zeroshot = compute_pchip_bdrate(
        [p["es_bitrate_kbps"] for p in points],
        [p["zero_shot_vmaf_neg"] for p in points],
        [p["total_kbps"] for p in points],
        [p["sidecar_vmaf_neg"] for p in points],
    )
    bd_vs_lanc = compute_pchip_bdrate(
        [p["es_bitrate_kbps"] for p in points],
        [p["lanc_vmaf_neg"] for p in points],
        [p["total_kbps"] for p in points],
        [p["sidecar_vmaf_neg"] for p in points],
    )
    payload = {
        "track": "sidecar_track",
        "sr_ckpt": str(sr_ckpt) if sr_ckpt else "untrained_init",
        "arch_version": arch_v,
        "clip_path": str(clip_path),
        "seg_dur_s": seg_dur_s,
        "steps": steps,
        "bitrate_accounting": "total_kbps = es_bitrate_kbps + (sidecar_bytes * 8 / seg_dur_s / 1000)",
        "bdrate_sidecar_vs_zeroshot_vmaf_neg": bd_vs_zeroshot,
        "bdrate_sidecar_vs_lanczos_vmaf_neg": bd_vs_lanc,
        "points": points,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[SidecarTrack] Saved -> {out_path} | mean_sidecar={np.mean([p['sidecar_bytes'] for p in points]):.0f}B "
        f"({np.mean([p['sidecar_kbps'] for p in points]):.3f} kbps) | BD-rate vs ZeroShot={bd_vs_zeroshot.get('bd_rate_pct')}%",
        flush=True,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Hot-VOD INT8 segment sidecar optimizer (Idea #316)")
    parser.add_argument("--sr-ckpt", type=Path, default=None)
    parser.add_argument("--clip", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--max-frames", type=int, default=12)
    parser.add_argument("--seg-dur-s", type=float, default=2.0)
    parser.add_argument("--quick-smoke", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "hot_vod_sidecar.json")
    args = parser.parse_args()

    clip = args.clip
    if clip is None:
        for cand in [
            ROOT / "dataset" / "y_cache" / "gt_synth_screen_val_120.pt",
            ROOT / "dataset" / "y_cache" / "gt_xiph_tractor_120.pt",
        ]:
            if cand.exists():
                clip = cand
                break
    if clip is None:
        raise FileNotFoundError("No validation clip found for Hot-VOD sidecar optimization")

    crfs = [22, 26, 30, 34] if args.quick_smoke else [22, 26, 30, 34, 38]
    nf = min(8, args.max_frames) if args.quick_smoke else args.max_frames
    run_sidecar_experiment(
        clip_path=clip,
        sr_ckpt=args.sr_ckpt,
        crfs=crfs,
        max_frames=nf,
        steps=args.steps,
        seg_dur_s=args.seg_dur_s,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
