"""Hot-VOD Segment-Adaptive Quantized Sidecar Optimizer (Idea #316 -> Idea #366).

For a cached 2-second hot VOD segment and a frozen ClientSRNet checkpoint, runs
20-step Adam optimization over compact symmetric-INT8 per-layer residual
modulations (~336 bytes / 2s segment) together with a segment-adaptive
trust-clamp threshold delta (2 B FP16) and a seam-LUT scale factor (2 B FP16),
applies them during segment baking, and evaluates `sidecar_track` strictly
accounting for sidecar bitrate:
    total_kbps = es_bitrate_kbps + (sidecar_bytes * 8.0) / seg_dur_s / 1000.0

Idea #366 upgrades the 20-step RDO objective from Charbonnier-only to:
    L = Charbonnier + 0.12 * FastVIFNegLoss + 0.08 * LaplacianGatedAntiHaloEdgeLoss
and includes the 2 B trust-clamp delta + 2 B seam-LUT scale in the hard
`<= 336 B / 2s` budget (336 B / 2 s == 1.344 kbps sidecar bitrate).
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
from research_core.losses_distill.losses import (
    FastVIFNegLoss,  # alias of DifferentiableVIFNegLoss
    LaplacianGatedAntiHaloEdgeLoss,
)
from research_core.sender_opt.search_shared_recipe import ANCHOR_RECIPES, _encode_lr_stream
from scripts.eval_protocol.metrics import compute_pchip_bdrate, compute_psnr, run_vmaf_y4m

# Idea #366 RDO objective weights and hard sidecar budget.
CHARBONNIER_LOSS_WEIGHT = 1.0
VIF_NEG_LOSS_WEIGHT = 0.12
ANTI_HALO_LOSS_WEIGHT = 0.08
SIDECAR_BYTE_BUDGET = 336
SEG_DUR_S_DEFAULT = 2.0
TRUST_CLAMP_DELTA_BYTES = 2  # FP16 segment delta baked into QPAdaptiveTrustClamp
SEAM_LUT_GAIN_BYTES = 2  # FP16 segment scale factor baked into Seam3DLUT.seam_mask
N_BASE_INT8_SCALE_BYTES = 6  # 3 x FP16 scales (alpha / gamma / beta blocks)
EXPECTED_N_VAL_CLIPS = 4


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


def _quantize_fp16_scalar(t: torch.Tensor) -> tuple[float, int]:
    """Round a scalar to IEEE-754 FP16 (deployment wire format); returns (value, 2 bytes)."""
    value = float(t.detach().float().cpu().view(-1)[0].item())
    value_q = float(torch.tensor([value], dtype=torch.float16).float().view(-1)[0].item())
    return value_q, 2


def _trust_clamp_delta_from_raw(raw: torch.Tensor, lo: float = 0.002, hi: float = 0.120) -> torch.Tensor:
    """Differentiable bounded segment trust-clamp delta (the deployed 2 B threshold)."""
    return lo + (hi - lo) * torch.sigmoid(raw)


def _seam_gain_from_raw(raw: torch.Tensor, lo: float = 0.0, hi: float = 2.0) -> torch.Tensor:
    """Differentiable bounded seam-LUT scale factor (the deployed 2 B factor)."""
    return lo + (hi - lo) * torch.sigmoid(raw)


def _trust_clamp_with_delta(
    trust_clamp: nn.Module,
    y_raw: torch.Tensor,
    x_lr: torch.Tensor,
    delta: torch.Tensor,
) -> torch.Tensor:
    """Forward a QPAdaptiveTrustClamp with a differentiable segment-delta override.

    `QPAdaptiveTrustClamp.compute_delta` returns `baked_delta` verbatim when
    `is_baked` is True; temporarily installing a grad-carrying tensor therefore
    keeps the segment delta differentiable without touching models.py.
    """
    prev_delta = trust_clamp.baked_delta
    prev_baked = bool(trust_clamp.is_baked)
    try:
        trust_clamp.baked_delta = delta.reshape(1, 1, 1, 1)
        trust_clamp.is_baked = True
        return trust_clamp(y_raw, x_lr, prior=None)
    finally:
        trust_clamp.baked_delta = prev_delta
        trust_clamp.is_baked = prev_baked


def _sidecar_group_size(
    layers: list[Any], total_al: int, byte_budget: int
) -> tuple[int, dict[str, int]]:
    """Pick gamma/beta stride grouping so the serialized sidecar fits <= byte_budget bytes.

    Byte accounting: sum(alpha) + 2 * sum(grouped gamma) + 3 x FP16 INT8-block
    scales (6 B) + trust-clamp delta (2 B) + seam-LUT gain (2 B).
    """
    total_ch = sum(int(ly.out_ch) for ly in layers)
    fixed_overhead = N_BASE_INT8_SCALE_BYTES + TRUST_CLAMP_DELTA_BYTES + SEAM_LUT_GAIN_BYTES
    avail = max(16, byte_budget - total_al - fixed_overhead)
    group_sz = max(1, int(np.ceil((2 * total_ch) / avail)))
    while group_sz < 4096:
        ga_elems = sum(max(1, (int(ly.out_ch) + group_sz - 1) // group_sz) for ly in layers)
        est_bytes = total_al + 2 * ga_elems + fixed_overhead
        if est_bytes <= byte_budget:
            break
        group_sz += 1
    ga_elems = sum(max(1, (int(ly.out_ch) + group_sz - 1) // group_sz) for ly in layers)
    return group_sz, {
        "total_alpha_bytes": int(total_al),
        "grouped_gamma_bytes": int(ga_elems),
        "grouped_beta_bytes": int(ga_elems),
        "int8_scale_bytes": N_BASE_INT8_SCALE_BYTES,
        "trust_clamp_delta_bytes": TRUST_CLAMP_DELTA_BYTES,
        "seam_lut_gain_bytes": SEAM_LUT_GAIN_BYTES,
        "estimated_total_bytes": int(total_al + 2 * ga_elems + fixed_overhead),
    }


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
    delta_seg: torch.Tensor | None = None,
    seam_gain: torch.Tensor | None = None,
    base_lut_gain: torch.Tensor | None = None,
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
            if getattr(model, "hg_has_hr_skip", False):
                feat = feat + model.skip_hr.to(feat.dtype) * model.hg_unshuffle(s2)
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
            seam = model.seam_lut(x, (out_h, out_w), lut_gain=base_lut_gain)
            if seam_gain is not None:
                seam = seam * seam_gain.reshape(1, 1, 1, 1)
            res = res + seam

    y_raw = base + res
    if delta_seg is not None:
        return _trust_clamp_with_delta(model.trust_clamp, y_raw, x, delta_seg)
    return model.trust_clamp(y_raw, x, prior=prior)


def optimize_segment_sidecar(
    model: ClientSRNet,
    arch_v: str,
    lr_t: torch.Tensor,
    gt_t: torch.Tensor,
    prior: torch.Tensor | None,
    steps: int = 20,
    lr_opt: float = 3e-2,
    byte_budget: int = SIDECAR_BYTE_BUDGET,
    charbonnier_weight: float = CHARBONNIER_LOSS_WEIGHT,
    vif_neg_weight: float = VIF_NEG_LOSS_WEIGHT,
    anti_halo_weight: float = ANTI_HALO_LOSS_WEIGHT,
    return_meta: bool = False,
) -> tuple[torch.Tensor, int] | tuple[torch.Tensor, int, dict[str, Any]]:
    """20-step Idea #366 RDO over INT8 layer residuals + trust-clamp delta + seam-LUT gain.

    Objective:
        L = charbonnier_weight * Charbonnier
            + vif_neg_weight * FastVIFNegLoss
            + anti_halo_weight * LaplacianGatedAntiHaloEdgeLoss

    The serialized sidecar is  sum(INT8 alpha) + sum(INT8 grouped gamma/beta)
    + 3 x FP16 INT8-block scales (6 B) + trust-clamp delta (2 B FP16)
    + seam-LUT gain (2 B FP16), hard-capped at ``byte_budget`` bytes / segment.
    """
    if arch_v != "v3":
        # Generic fallback: no per-layer sidecar is available for non-V3 checkpoints.
        with torch.no_grad():
            pred = model(lr_t, prior)
        if return_meta:
            return pred, 0, {
                "sidecar_bytes": 0,
                "within_byte_budget": True,
                "byte_budget": int(byte_budget),
                "group_size_channels": 0,
                "trust_clamp_delta": None,
                "seam_lut_gain": None,
                "loss": {
                    "charbonnier_weight": float(charbonnier_weight),
                    "vif_neg_weight": float(vif_neg_weight),
                    "anti_halo_weight": float(anti_halo_weight),
                },
                "steps": int(steps),
            }
        return pred, 0

    device = lr_t.device
    layers = model._all_v3_hyper_layers()
    with torch.no_grad():
        base_lp = model.prior_mod.predict_layer_params(prior[:1]) if (model.prior_mod is not None and prior is not None) else None
        base_lut_gain = (
            model.prior_mod.predict_lut_gain(prior[:1])
            if (model.seam_lut is not None and model.prior_mod is not None and prior is not None)
            else None
        )

    # Compact scalar alpha residuals + grouped gamma/beta residuals.
    raw_al = [nn.Parameter(torch.zeros(max(1, ly.num_bases), device=device)) for ly in layers]
    total_al = sum(len(a) for a in raw_al)
    group_sz, byte_plan = _sidecar_group_size(layers, total_al, int(byte_budget))

    raw_ga_g = [
        nn.Parameter(torch.zeros(max(1, (int(ly.out_ch) + group_sz - 1) // group_sz), device=device))
        for ly in layers
    ]
    raw_bt_g = [
        nn.Parameter(torch.zeros(max(1, (int(ly.out_ch) + group_sz - 1) // group_sz), device=device))
        for ly in layers
    ]

    # Idea #366: segment-adaptive trust-clamp delta (init at the prior-baked delta)
    # and seam-LUT scale factor (init 1.0 == identity, i.e. the zero-shot masking).
    with torch.no_grad():
        if prior is not None and not bool(model.trust_clamp.is_baked):
            base_delta = float(
                model.trust_clamp.compute_delta(prior[:1], torch.float32, device).mean().item()
            )
        else:
            base_delta = 0.012
    delta_frac = min(max((base_delta - 0.002) / (0.120 - 0.002), 1e-3), 1.0 - 1e-3)
    raw_delta = nn.Parameter(
        torch.tensor(np.log(delta_frac / (1.0 - delta_frac)), dtype=torch.float32, device=device)
    )
    raw_seam = nn.Parameter(torch.zeros((), dtype=torch.float32, device=device))

    params = raw_al + raw_ga_g + raw_bt_g + [raw_delta, raw_seam]
    opt = torch.optim.Adam(params, lr=lr_opt)
    nf = lr_t.shape[0]
    bs = min(4, nf)

    # Idea #366 perceptual RDO terms (strict-FP32, frozen, GT context precomputed once).
    vif_fn = FastVIFNegLoss().to(device)
    halo_fn = LaplacianGatedAntiHaloEdgeLoss().to(device)
    vif_fn.eval()
    halo_fn.eval()
    with torch.no_grad():
        vif_ctx = vif_fn.precompute_target_ctx(gt_t)
        halo_ctx = halo_fn.precompute_target_ctx(gt_t)

    for _s_idx in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        idx = torch.randperm(nf, device=device)[:bs] if nf > bs else slice(None)
        d_al = [a if ly.num_bases > 0 else torch.empty(0, device=device) for a, ly in zip(raw_al, layers)]
        d_ga = [g.repeat_interleave(group_sz)[: int(ly.out_ch)] for g, ly in zip(raw_ga_g, layers)]
        d_bt = [b.repeat_interleave(group_sz)[: int(ly.out_ch)] for b, ly in zip(raw_bt_g, layers)]
        delta_seg = _trust_clamp_delta_from_raw(raw_delta)
        seam_gain = _seam_gain_from_raw(raw_seam)
        pred = _forward_v3_with_sidecar(
            model,
            lr_t[idx],
            base_lp,
            d_al,
            d_ga,
            d_bt,
            prior[:1] if prior is not None else None,
            delta_seg=delta_seg,
            seam_gain=seam_gain,
            base_lut_gain=base_lut_gain,
        )
        tgt = gt_t[idx]
        charbonnier = torch.sqrt((pred - tgt) ** 2 + 1e-6).mean()
        vif_sub = [tuple(x[idx] for x in scale_tup) for scale_tup in vif_ctx]
        vif_neg = vif_fn(pred, target_ctx=vif_sub)
        anti_halo = halo_fn(pred, target_ctx=tuple(t[idx] for t in halo_ctx))
        loss = (
            float(charbonnier_weight) * charbonnier
            + float(vif_neg_weight) * vif_neg
            + float(anti_halo_weight) * anti_halo
        )
        loss.backward()
        opt.step()

    with torch.no_grad():
        al_chunks = [a.detach() for a, ly in zip(raw_al, layers) if ly.num_bases > 0]
        al_cat = torch.cat(al_chunks) if al_chunks else torch.empty(0, device=device)
        q_al_vec, _, nb_al = _quantize_symmetric_int8(al_cat)
        q_ga_vec, _, nb_ga = _quantize_symmetric_int8(torch.cat([g.detach() for g in raw_ga_g]))
        q_bt_vec, _, nb_bt = _quantize_symmetric_int8(torch.cat([b.detach() for b in raw_bt_g]))

        # Idea #366: 2 B trust-clamp delta + 2 B seam-LUT scale in the shared budget.
        delta_val, nb_delta = _quantize_fp16_scalar(_trust_clamp_delta_from_raw(raw_delta.detach()))
        seam_val, nb_seam = _quantize_fp16_scalar(_seam_gain_from_raw(raw_seam.detach()))
        sidecar_bytes = int(nb_al + nb_ga + nb_bt + nb_delta + nb_seam)

        # Unpack quantized residual back into the baked deploy FP16 model.
        baked = copy.deepcopy(model)
        baked.eval()
        baked.switch_to_deploy()
        al_off = ga_off = bt_off = 0
        pr_in = prior[:1].to(baked.phase_bias.device, baked.phase_bias.dtype) if (baked.prior_mod is not None and prior is not None) else None
        raw_lp = baked.prior_mod.predict_layer_params(pr_in) if pr_in is not None else None
        prior_lut_gain = None
        if baked.seam_lut is not None and baked.prior_mod is not None and pr_in is not None:
            try:
                prior_lut_gain = baked.prior_mod.predict_lut_gain(pr_in)
            except Exception:
                prior_lut_gain = None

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
        # Override the prior-baked clamp threshold with the optimized segment delta.
        baked.trust_clamp.baked_delta.fill_(delta_val)
        baked.trust_clamp.is_baked = True
        if baked.seam_lut is not None:
            # Match bake_segment_prior() first (bake g_lut(p)), then apply the
            # optimized segment scale factor on top of the static 8x8 seam mask.
            if prior_lut_gain is not None:
                baked.seam_lut.seam_mask.data.mul_(
                    prior_lut_gain.mean().to(baked.seam_lut.seam_mask.dtype).view(1)
                )
            baked.seam_lut.seam_mask.data.mul_(seam_val)
        baked.use_prior = False
        baked = baked.half()
        pred_out = baked(lr_t.half(), None).float()

        meta: dict[str, Any] = {
            "sidecar_bytes": int(sidecar_bytes),
            "within_byte_budget": bool(sidecar_bytes <= int(byte_budget)),
            "byte_budget": int(byte_budget),
            "group_size_channels": int(group_sz),
            "trust_clamp_delta": round(float(delta_val), 6),
            "seam_lut_gain": round(float(seam_val), 6),
            "byte_breakdown": {
                **byte_plan,
                "alpha_int8_bytes": int(nb_al),
                "gamma_int8_bytes": int(nb_ga),
                "beta_int8_bytes": int(nb_bt),
                "trust_clamp_delta_bytes": int(nb_delta),
                "seam_lut_gain_bytes": int(nb_seam),
                "measured_total_bytes": int(sidecar_bytes),
            },
            "loss": {
                "objective": "Charbonnier + w_vif * FastVIFNegLoss + w_halo * LaplacianGatedAntiHaloEdgeLoss",
                "charbonnier_weight": float(charbonnier_weight),
                "vif_neg_weight": float(vif_neg_weight),
                "anti_halo_weight": float(anti_halo_weight),
            },
            "steps": int(steps),
        }
        if return_meta:
            return pred_out, sidecar_bytes, meta
        return pred_out, sidecar_bytes


def _run_single_clip(
    clip_path: Path,
    model: ClientSRNet,
    arch_v: str,
    pdim: int,
    crfs: list[int],
    max_frames: int,
    steps: int,
    seg_dur_s: float,
    byte_budget: int,
    device: torch.device,
) -> dict[str, Any]:
    if clip_path.suffix == ".pt":
        gt_u8 = torch.load(clip_path, map_location="cpu", weights_only=True)[:max_frames].numpy()
    else:
        gt_u8 = decode_y_planes_uint8(clip_path, max_frames=max_frames, threads=2).numpy()

    h, w = int(gt_u8.shape[1]), int(gt_u8.shape[2])
    scale = float(model.scale)
    tw, th = int(round(w / scale)), int(round(h / scale))
    # Keep the hot-VOD encode baseline identical to the legacy production recipe.
    rec = ANCHOR_RECIPES["libx264"]
    gt_t = torch.from_numpy(gt_u8).unsqueeze(1).to(device=device, dtype=torch.float32) / 255.0

    points: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        for crf in crfs:
            mp4_p = tmp / f"hot_vod_{clip_path.stem}_crf{crf}.mp4"
            es_kbps, qp_mean = _encode_lr_stream(gt_u8, mp4_p, crf=crf, recipe=rec, tw=tw, th=th, fps=30.0)
            dec_u8 = decode_y_planes_uint8(mp4_p, max_frames=gt_u8.shape[0], threads=2)
            lr_t = dec_u8.unsqueeze(1).to(device=device, dtype=torch.float32) / 255.0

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

            sc_pred, sc_bytes, sc_meta = optimize_segment_sidecar(
                model, arch_v, lr_t, gt_t, pr, steps=steps, byte_budget=byte_budget, return_meta=True
            )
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
                "within_byte_budget": sc_meta["within_byte_budget"],
                "trust_clamp_delta": sc_meta["trust_clamp_delta"],
                "seam_lut_gain": sc_meta["seam_lut_gain"],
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
    return {
        "clip_path": str(clip_path),
        "clip": clip_path.name,
        "frames": int(gt_u8.shape[0]),
        "resolution": [int(w), int(h)],
        "bdrate_sidecar_vs_zeroshot_vmaf_neg": bd_vs_zeroshot,
        "bdrate_sidecar_vs_lanczos_vmaf_neg": bd_vs_lanc,
        "mean_sidecar_bytes": round(float(np.mean([p["sidecar_bytes"] for p in points])), 1),
        "mean_sidecar_kbps": round(float(np.mean([p["sidecar_kbps"] for p in points])), 4),
        "max_sidecar_bytes": int(max(p["sidecar_bytes"] for p in points)),
        "all_within_byte_budget": bool(all(p["within_byte_budget"] for p in points)),
        "points": points,
    }


def _mean_valid_bdrate(clips: list[dict[str, Any]], key: str) -> float | None:
    vals = [
        float(c[key]["bd_rate_pct"])
        for c in clips
        if isinstance(c.get(key), dict) and c[key].get("valid") and c[key].get("bd_rate_pct") is not None
    ]
    return round(float(np.mean(vals)), 3) if vals else None


def run_sidecar_experiment(
    clip_path: Path,
    sr_ckpt: Path | None,
    crfs: list[int],
    max_frames: int,
    steps: int,
    seg_dur_s: float,
    out_path: Path,
    clip_paths: list[Path] | None = None,
    byte_budget: int = SIDECAR_BYTE_BUDGET,
) -> dict[str, Any]:
    """Idea #366 independent hot-VOD sidecar track over one or more (all 4) Val clips."""
    clips = [Path(p) for p in clip_paths] if clip_paths else [Path(clip_path)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, arch_v, pdim = _load_frozen_client(sr_ckpt, device)

    clip_reports: list[dict[str, Any]] = []
    for cp in clips:
        print(f"[SidecarTrack] Optimizing hot-VOD sidecar on {cp.name} ...", flush=True)
        clip_reports.append(
            _run_single_clip(
                cp,
                model,
                arch_v,
                pdim,
                crfs,
                max_frames,
                steps,
                seg_dur_s,
                int(byte_budget),
                device,
            )
        )

    primary = clip_reports[0]
    sidecar_kbps_target = (int(byte_budget) * 8.0) / seg_dur_s / 1000.0
    aggregate = {
        "n_clips": len(clip_reports),
        "clips": [c["clip"] for c in clip_reports],
        "expected_n_val_clips": EXPECTED_N_VAL_CLIPS,
        "covers_all_val_clips": len(clip_reports) >= EXPECTED_N_VAL_CLIPS,
        "steps": int(steps),
        "seg_dur_s": float(seg_dur_s),
        "byte_budget": int(byte_budget),
        "sidecar_kbps_target": round(sidecar_kbps_target, 4),
        "mean_sidecar_bytes": round(float(np.mean([c["mean_sidecar_bytes"] for c in clip_reports])), 1),
        "mean_sidecar_kbps": round(float(np.mean([c["mean_sidecar_kbps"] for c in clip_reports])), 4),
        "max_sidecar_bytes": int(max(c["max_sidecar_bytes"] for c in clip_reports)),
        "all_within_byte_budget": bool(all(c["all_within_byte_budget"] for c in clip_reports)),
        "mean_bdrate_sidecar_vs_zeroshot_vmaf_neg_pct": _mean_valid_bdrate(
            clip_reports, "bdrate_sidecar_vs_zeroshot_vmaf_neg"
        ),
        "mean_bdrate_sidecar_vs_lanczos_vmaf_neg_pct": _mean_valid_bdrate(
            clip_reports, "bdrate_sidecar_vs_lanczos_vmaf_neg"
        ),
        "loss_objective": {
            "objective": "Charbonnier + w_vif * FastVIFNegLoss + w_halo * LaplacianGatedAntiHaloEdgeLoss",
            "charbonnier_weight": CHARBONNIER_LOSS_WEIGHT,
            "vif_neg_weight": VIF_NEG_LOSS_WEIGHT,
            "anti_halo_weight": ANTI_HALO_LOSS_WEIGHT,
        },
        "sidecar_byte_breakdown": {
            "int8_layer_residuals": "sum(INT8 alpha) + sum(INT8 grouped gamma/beta)",
            "int8_block_scales_bytes": N_BASE_INT8_SCALE_BYTES,
            "trust_clamp_delta_bytes": TRUST_CLAMP_DELTA_BYTES,
            "seam_lut_gain_bytes": SEAM_LUT_GAIN_BYTES,
            "budget_bytes": int(byte_budget),
        },
    }

    payload = {
        "idea": "Idea #366",
        "track": "sidecar_track",
        "independent_hot_vod_track": True,
        "sr_ckpt": str(sr_ckpt) if sr_ckpt else "untrained_init",
        "arch_version": arch_v,
        "clip_path": str(clips[0]),
        "clip_paths": [str(c) for c in clips],
        "seg_dur_s": float(seg_dur_s),
        "steps": int(steps),
        "byte_budget": int(byte_budget),
        "sidecar_kbps_target": round(sidecar_kbps_target, 4),
        "bitrate_accounting": "total_kbps = es_bitrate_kbps + (sidecar_bytes * 8 / seg_dur_s / 1000)",
        "loss_weights": {
            "charbonnier": CHARBONNIER_LOSS_WEIGHT,
            "fast_vif_neg": VIF_NEG_LOSS_WEIGHT,
            "laplacian_gated_anti_halo_edge": ANTI_HALO_LOSS_WEIGHT,
        },
        "aggregate": aggregate,
        "clips": clip_reports,
        # Backward-compatible single-clip aliases (primary Val clip).
        "bdrate_sidecar_vs_zeroshot_vmaf_neg": primary["bdrate_sidecar_vs_zeroshot_vmaf_neg"],
        "bdrate_sidecar_vs_lanczos_vmaf_neg": primary["bdrate_sidecar_vs_lanczos_vmaf_neg"],
        "points": primary["points"],
        "points_clip": primary["clip"],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[SidecarTrack] Saved Idea #366 independent hot-VOD report ({len(clips)} clip(s)) -> {out_path} | "
        f"mean_sidecar={aggregate['mean_sidecar_bytes']:.0f}B "
        f"({aggregate['mean_sidecar_kbps']:.3f} kbps, target {sidecar_kbps_target:.3f} kbps) | "
        f"within_budget={aggregate['all_within_byte_budget']} | "
        f"BD-rate vs ZeroShot={aggregate['mean_bdrate_sidecar_vs_zeroshot_vmaf_neg_pct']}%",
        flush=True,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Idea #366 hot-VOD 336B/2s INT8 sidecar RDO (VIF-NEG + Halo + segment delta)"
    )
    parser.add_argument("--sr-ckpt", type=Path, default=None)
    parser.add_argument("--clip", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--max-frames", type=int, default=12)
    parser.add_argument("--seg-dur-s", type=float, default=SEG_DUR_S_DEFAULT)
    parser.add_argument("--byte-budget", type=int, default=SIDECAR_BYTE_BUDGET)
    parser.add_argument("--quick-smoke", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "hot_vod_sidecar.json")
    args = parser.parse_args()

    if args.clip is not None:
        clips = [args.clip]
    else:
        cands = [
            ROOT / "dataset" / "y_cache" / "gt_synth_screen_val_120.pt",
            ROOT / "dataset" / "y_cache" / "gt_xiph_life_120.pt",
            ROOT / "dataset" / "y_cache" / "gt_xiph_tractor_120.pt",
            ROOT / "dataset" / "y_cache" / "gt_xiph_park_joy_120.pt",
        ]
        avail = [c for c in cands if c.is_file()]
        # Idea #366: every Val segment by default; quick smoke uses one tiny clip.
        clips = [avail[0]] if (args.quick_smoke and avail) else avail
    if not clips:
        raise FileNotFoundError("No validation clip found for Hot-VOD sidecar optimization")

    crfs = [22, 26, 30, 34] if args.quick_smoke else [22, 26, 30, 34, 38]
    nf = min(8, args.max_frames) if args.quick_smoke else args.max_frames
    steps = min(3, args.steps) if args.quick_smoke else args.steps
    run_sidecar_experiment(
        clip_path=clips[0],
        sr_ckpt=args.sr_ckpt,
        crfs=crfs,
        max_frames=nf,
        steps=steps,
        seg_dur_s=args.seg_dur_s,
        out_path=args.out,
        clip_paths=clips,
        byte_budget=args.byte_budget,
    )


if __name__ == "__main__":
    main()
