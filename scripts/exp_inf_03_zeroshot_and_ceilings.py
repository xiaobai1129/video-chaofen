#!/usr/bin/env python3
"""EXP-INF-03: External Pretrained SOTA Zero-Shot Inference + Same-Domain Ceiling Teachers.

Zero retraining. Evaluates on 120-frame Val & Blind Test:
  1. External Zero-Shot Pretrained SOTA:
     - SPAN x2 (ch48, NTIRE'24 ESR 1st)
     - RLFN x4 (team04, NTIRE'22 ESR 1st, downscaled to 1080p)
     - Real-ESRGAN-animevideo-v3 x4 (SRVGGNetCompact, downscaled to 1080p)
     - BasicVSR++ (REDS4 x4 multi-frame, downscaled to 1080p)
  2. Same-Domain Ceiling Teachers (already trained in this repo):
     - TA-Net (`checkpoints/ta_540p_best.pt`, single-frame 1.11M, 540p)
     - UpperBoundMultiFrameNet (`checkpoints/v3/ub_{540p,720p}_best.pt`, bidirectional T=7 + RAFT)
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path("/root/workspace/video-chaofen")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from client_sdk.baselines.fsr1 import FSR1Baseline, lanczos3_upscale
from research_core.train_upper_bound import extract_display_rel_packet_bits
from research_core.upper_bound.models import TANet, UpperBoundMultiFrameNet
from scripts.eval_protocol import eval_models_bdrate_and_badcases as ev
from scripts.eval_protocol.metrics import compute_e_temporal, compute_psnr, run_vmaf_y4m, warp_tensor
from scripts.external_sota_models import load_external_sota_models


@torch.no_grad()
def evaluate_upper_bound_teacher(
    ub_model: UpperBoundMultiFrameNet,
    streams: list[dict[str, Any]],
    gt_u8_map: dict[str, torch.Tensor],
    lr_u8_map: Any,
    raft_map: Any,
    device: torch.device,
    vmaf_workers: int = 8,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = [{} for _ in range(len(streams))]
    max_in_flight = max(2, int(vmaf_workers) * 2)
    in_flight: deque[tuple[int, Any]] = deque()
    ub_model.eval()

    def _run_vmaf(ref_np: np.ndarray, dist_np: np.ndarray, w: int, h: int) -> dict[str, float]:
        return run_vmaf_y4m(ref_np, dist_np, w, h, threads=2)

    def _drain_one() -> None:
        j_idx, fut = in_flight.popleft()
        vm = fut.result()
        records[j_idx]["vmaf"] = round(vm["vmaf"], 3)
        records[j_idx]["vmaf_neg"] = round(vm["vmaf_neg"], 3)
        records[j_idx]["vmaf_phone"] = round(vm.get("vmaf_phone", vm["vmaf"]), 3)

    with ThreadPoolExecutor(max_workers=max(1, int(vmaf_workers))) as ex:
        for idx, s in enumerate(streams):
            cid = s["source_content_id"]
            gt_u8 = gt_u8_map[cid]
            lr_u8 = lr_u8_map[s["encoded_path"]]
            n_f = min(int(gt_u8.shape[0]), int(lr_u8.shape[0]))
            lr_t = lr_u8[:n_f].unsqueeze(1).to(device=device, dtype=torch.float32) / 255.0
            prior = ev.build_prior_tensor(s, 7, device)

            rel_bits = extract_display_rel_packet_bits(s["encoded_path"], max_frames=n_f)
            if len(rel_bits) < n_f:
                rel_bits = rel_bits + [0.0] * (n_f - len(rel_bits))
            rb_t = torch.tensor(rel_bits[:n_f], dtype=torch.float32, device=device)

            raft_item = raft_map[cid] if cid in raft_map else None
            fl_all, mk_all = raft_item if raft_item is not None else (None, None)
            out_frames = torch.empty((n_f, 1, int(gt_u8.shape[1]), int(gt_u8.shape[2])), dtype=torch.float32, device="cpu")

            pos = 0
            while pos < n_f:
                t0 = max(0, min(pos - 1, n_f - 7)) if n_f >= 7 else 0
                t1 = min(n_f, t0 + 7)
                x_win = lr_t[t0:t1].unsqueeze(0)
                r_win = rb_t[t0:t1].unsqueeze(0)
                fl_w = fl_all[t0 : t1 - 1].unsqueeze(0).to(device) if (fl_all is not None and t1 - t0 > 1) else None
                mk_w = mk_all[t0 : t1 - 1].unsqueeze(0).to(device) if (mk_all is not None and t1 - t0 > 1) else None
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred_w = ub_model(x_win, flows_to_prev=fl_w, valid_masks=mk_w, prior=prior, frame_rel_bits=r_win, trim_halo=0).float().squeeze(0).cpu()
                if t1 - t0 >= 7:
                    if t0 == 0 and pos == 0:
                        out_frames[0:6] = pred_w[0:6]
                        pos = 6
                    elif t1 == n_f:
                        out_frames[pos:n_f] = pred_w[pos - t0 :]
                        pos = n_f
                    else:
                        out_frames[t0 + 1 : t1 - 1] = pred_w[1:-1]
                        pos = t1 - 1
                else:
                    out_frames[t0:t1] = pred_w
                    pos = t1
            del lr_t

            pred_u8 = (out_frames[:, 0].numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            gt_np = gt_u8[:n_f].numpy()
            psnr_y = compute_psnr(pred_u8, gt_np)

            gt_cpu_f = gt_u8[:n_f].unsqueeze(1).float() / 255.0
            over_num = over_den = flat_num = flat_den = 0.0
            for start in range(0, n_f, 24):
                p_c = out_frames[start : start + 24].to(device)
                g_c = gt_cpu_f[start : start + 24].to(device)
                gp = ev.grad_mag(p_c)
                gg = ev.grad_mag(g_c)
                over_num += float(torch.clamp(gp - gg - 0.008, min=0.0).sum().item())
                over_den += float(gg.sum().item())
                fm = (gg < 0.02).float()
                flat_num += float((((p_c - g_c) ** 2) * fm).sum().item())
                flat_den += float(fm.sum().item())
            overshoot = over_num / max(over_den, 1e-4 * float(gt_cpu_f.numel()))
            flat_mse = flat_num / max(flat_den, 1.0)

            etemp = None
            if fl_all is not None and mk_all is not None:
                npairs = min(n_f - 1, int(fl_all.shape[0]))
                if npairs > 0:
                    num_e = den_e = 0.0
                    for start in range(0, npairs, 24):
                        end = min(start + 24, npairs)
                        fl_c = fl_all[start:end].to(device)
                        mk_c = mk_all[start:end].to(device)
                        wp_p = warp_tensor(out_frames[start:end].to(device), fl_c)
                        wp_g = warp_tensor(gt_cpu_f[start:end].to(device), fl_c)
                        diff = (out_frames[start + 1 : end + 1].to(device) - wp_p) - (gt_cpu_f[start + 1 : end + 1].to(device) - wp_g)
                        num_e += float((mk_c * diff.abs()).sum().item())
                        den_e += float(mk_c.sum().item())
                    etemp = num_e / max(den_e, 1.0)
            del out_frames, gt_cpu_f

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
            fut = ex.submit(_run_vmaf, gt_np, pred_u8, int(gt_np.shape[2]), int(gt_np.shape[1]))
            del pred_u8
            in_flight.append((idx, fut))
            while len(in_flight) >= max_in_flight:
                _drain_one()
        while in_flight:
            _drain_one()
    return records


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


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-INF-03: Zero-Shot External SOTA & Same-Domain Ceiling Teachers")
    parser.add_argument("--splits", default="val,test")
    parser.add_argument("--vmaf-workers", type=int, default=8)
    parser.add_argument("--skip-basicvsrpp", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "paper_inf")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ext_models = load_external_sota_models(device)
    if args.skip_basicvsrpp:
        ext_models.pop("ZeroShot_BasicVSRPP_REDS4_x4", None)

    ta_p = ROOT / "checkpoints" / "ta_540p_best.pt"

    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        out_path = args.out_dir / f"EXP_INF_03_zeroshot_and_ceilings_{split}.json"
        existing = _load_existing_json(out_path)
        split_payload: dict[str, Any] = (
            existing if (existing and isinstance(existing.get("resolutions"), dict))
            else {"split": split, "resolutions": {}}
        )
        split_payload["split"] = split

        def _expected_for_res(rl: str) -> list[str]:
            names = list(ext_models.keys())
            if rl == "540p" and ta_p.is_file():
                names.append("Ceiling_TANet_540p")
            if (ROOT / "checkpoints" / "v3" / f"ub_{rl}_best.pt").is_file():
                names.append(f"Ceiling_UpperBound_T7_{rl}")
            return names

        # Fast-skip split if all expected models for 540p & 720p are already saved
        all_done = True
        for rl in ("540p", "720p"):
            done_m = split_payload["resolutions"].get(rl, {}).get("models", {})
            if any(k not in done_m for k in _expected_for_res(rl)):
                all_done = False
                break
        if all_done:
            if not split_payload.get("complete"):
                split_payload["complete"] = True
                _atomic_write_json(out_path, split_payload)
            print(f"[EXP-INF-03] {split} already complete, skipping ({out_path})", flush=True)
            continue

        split_payload["complete"] = False
        for res_label in ("540p", "720p"):
            res_entry: dict[str, Any] = split_payload["resolutions"].setdefault(res_label, {"models": {}})
            models_map: dict[str, Any] = res_entry.setdefault("models", {})
            exp_names = _expected_for_res(res_label)
            if all(k in models_map for k in exp_names):
                print(f"[EXP-INF-03] {split} {res_label} already complete ({len(exp_names)}/{len(exp_names)}), skipping", flush=True)
                continue

            scale = 2.0 if res_label == "540p" else 1.5
            all_streams, eval_streams, _ = ev.load_eval_streams(split, res_label, max_streams=0)
            if not eval_streams:
                continue
            gt_map, lr_map, raft_map = ev.load_val_y_and_raft(eval_streams, max_frames=120)
            nat_rd = ev.compute_native_1080p_rd(all_streams, gt_map, split=split, max_frames=120, vmaf_workers=args.vmaf_workers)
            bic_recs = ev.evaluate_method("A1_keys_bicubic", lambda x: lanczos3_upscale(x, scale=scale), 7, False, eval_streams, gt_map, lr_map, raft_map, device, vmaf_workers=args.vmaf_workers)
            fsr_mod = FSR1Baseline(scale=scale).to(device).eval()
            fsr_recs = ev.evaluate_method("A1plus_fsr1", lambda x: fsr_mod(x), 7, False, eval_streams, gt_map, lr_map, raft_map, device, vmaf_workers=args.vmaf_workers)

            res_entry["num_streams"] = len(eval_streams)

            # 1. External Zero-Shot SOTA
            for m_name, m_wrap in ext_models.items():
                if m_name in models_map:
                    print(f"[EXP-INF-03] {split} {res_label} {m_name} already saved, skipping", flush=True)
                    continue
                recs = ev.evaluate_method(m_name, m_wrap, 7, False, eval_streams, gt_map, lr_map, raft_map, device, vmaf_workers=args.vmaf_workers)
                summ = ev.summarize_records(recs, bic_recs, fsr_recs, nat_rd)
                summ["params"] = int(sum(p.numel() for p in m_wrap.parameters()))
                models_map[m_name] = summ
                _atomic_write_json(out_path, split_payload)
                print(f"[EXP-INF-03] {split} {res_label} {m_name}: {summ['overall']} | bd_vs_lanc={summ['mean_bdrate_vmaf_neg_vs_lanczos_pct']}% [saved]", flush=True)

            # 2. TA-Net (540p only)
            if res_label == "540p" and ta_p.is_file() and "Ceiling_TANet_540p" not in models_map:
                ta_st = torch.load(ta_p, map_location="cpu", weights_only=False)
                ta_mod = TANet(scale=2.0, channels=64, num_blocks=10, use_prior=True, prior_dim=2, arch_version="v1").to(device).eval()
                ta_mod.load_state_dict(ta_st["model"])
                recs = ev.evaluate_method("Ceiling_TANet_540p", ta_mod, 2, True, eval_streams, gt_map, lr_map, raft_map, device, vmaf_workers=args.vmaf_workers)
                summ = ev.summarize_records(recs, bic_recs, fsr_recs, nat_rd)
                summ["params"] = int(sum(p.numel() for p in ta_mod.parameters()))
                models_map["Ceiling_TANet_540p"] = summ
                _atomic_write_json(out_path, split_payload)
                print(f"[EXP-INF-03] {split} {res_label} Ceiling_TANet_540p: {summ['overall']} | bd_vs_lanc={summ['mean_bdrate_vmaf_neg_vs_lanczos_pct']}% [saved]", flush=True)

            # 3. UpperBoundMultiFrameNet (T=7)
            ub_p = ROOT / "checkpoints" / "v3" / f"ub_{res_label}_best.pt"
            ub_key = f"Ceiling_UpperBound_T7_{res_label}"
            if ub_p.is_file() and ub_key not in models_map:
                ub_st = torch.load(ub_p, map_location="cpu", weights_only=False)
                ub_mod = UpperBoundMultiFrameNet(
                    scale=float(ub_st.get("scale", scale)),
                    channels=int(ub_st.get("channels", 96)),
                    num_blocks=int(ub_st.get("num_blocks", 8)),
                    prior_dim=int(ub_st.get("prior_dim", 7)),
                    arch_version=str(ub_st.get("arch_version", "v3")),
                ).to(device).eval()
                ub_mod.load_state_dict(ub_st["model"])
                recs = evaluate_upper_bound_teacher(ub_mod, eval_streams, gt_map, lr_map, raft_map, device, vmaf_workers=args.vmaf_workers)
                summ = ev.summarize_records(recs, bic_recs, fsr_recs, nat_rd)
                summ["params"] = int(sum(p.numel() for p in ub_mod.parameters()))
                models_map[ub_key] = summ
                _atomic_write_json(out_path, split_payload)
                print(f"[EXP-INF-03] {split} {res_label} {ub_key}: {summ['overall']} | bd_vs_lanc={summ['mean_bdrate_vmaf_neg_vs_lanczos_pct']}% [saved]", flush=True)

        split_payload["complete"] = True
        _atomic_write_json(out_path, split_payload)
        print(f"[EXP-INF-03] Wrote {out_path} (complete)", flush=True)


if __name__ == "__main__":
    main()
