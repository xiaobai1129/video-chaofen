#!/usr/bin/env python3
"""EXP-INF-09: Unseen Codec Zero-Shot (SVT-AV1, VP9), Cross-Ecosystem (NVENC, Cascaded UGC) & Sender Recipe Blind Test.

Zero retraining. Uses frozen V3.5 checkpoints (`client_{L,S,P}_540p_prior_best.pt`, baked FP16)
on 6 diverse blind test sequences (natural UVG/Xiph, HEVC Class B, and JCT-VC SCC Screen Content).
"""

from __future__ import annotations

import argparse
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
from research_core.compact_storage import decode_y_planes_uint8
from research_core.dataset import encode_stream_prior_7d
from research_core.sender_opt.search_shared_recipe import ANCHOR_RECIPES, _encode_lr_stream, _measure_es_kbps
from scripts.eval_protocol import eval_models_bdrate_and_badcases as ev
from scripts.eval_protocol.metrics import compute_pchip_bdrate, compute_psnr, run_vmaf_y4m


OOD_TEST_CIDS = (
    "uvg_jockey",
    "uvg_honeybee",
    "xiph_in_to_tree",
    "hevc_cactus",
    "hevc_basketballdrive",
    "scc_slide_editing",
)


def _encode_ood_540p(gt_y_u8: np.ndarray, out_mp4: Path, family: str, q_val: int, fps: float) -> tuple[float, float]:
    """Encode PC-range uint8 1080p Y stack -> 540p TV-range MP4/MKV for OOD codecs."""
    t, h, w = gt_y_u8.shape
    tw, th = w // 2, h // 2
    keyint = max(24, int(round(2.0 * fps)))
    vf = f"scale={tw}:{th}:flags=lanczos+accurate_rnd:in_range=pc:out_range=tv,format=yuv420p"

    if family == "ugc_cascade":
        # Two-stage UGC cascade: 1080p libx264 CRF 23 -> decode -> 540p libx264 CRF q_val
        stage1_mp4 = out_mp4.with_name(out_mp4.stem + "_stg1.mp4")
        cmd1 = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "gray", "-color_range", "pc",
            "-s", f"{w}x{h}", "-framerate", f"{fps:.3f}", "-i", "-",
            "-vf", "scale=in_range=pc:out_range=tv,format=yuv420p",
            "-c:v", "libx264", "-preset", "medium", "-crf", "23",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
            "-threads", "2", str(stage1_mp4),
        ]
        p1 = subprocess.Popen(cmd1, stdin=subprocess.PIPE)
        assert p1.stdin is not None
        p1.stdin.write(gt_y_u8.tobytes())
        p1.stdin.close()
        if p1.wait() != 0:
            raise RuntimeError(f"ugc stage1 failed for {out_mp4}")

        cmd2 = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(stage1_mp4),
            "-vf", f"scale={tw}:{th}:flags=lanczos+accurate_rnd,format=yuv420p",
            "-c:v", "libx264", "-preset", "medium", "-crf", str(q_val),
            "-x264-params", f"keyint={keyint}:min-keyint={keyint}:scenecut=0:bframes=3",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
            "-threads", "2", str(out_mp4),
        ]
        subprocess.run(cmd2, check=True)
        stage1_mp4.unlink(missing_ok=True)
        return _measure_es_kbps(out_mp4, t / fps), float(q_val) + 3.0

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "gray", "-color_range", "pc",
        "-s", f"{w}x{h}", "-framerate", f"{fps:.3f}", "-i", "-",
        "-vf", vf,
    ]
    if family == "svt_av1":
        cmd += ["-c:v", "libsvtav1", "-preset", "8", "-crf", str(q_val), "-g", str(keyint)]
        qp_est = min(51.0, float(q_val) * 0.78)
    elif family == "vp9":
        cmd += ["-c:v", "libvpx-vp9", "-crf", str(q_val), "-b:v", "0", "-cpu-used", "4", "-g", str(keyint)]
        qp_est = min(51.0, float(q_val) * 0.80)
    elif family == "h264_nvenc":
        cmd += ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", str(q_val), "-g", str(keyint), "-bf", "3"]
        qp_est = float(q_val) + 2.0
    elif family == "hevc_nvenc":
        cmd += ["-c:v", "hevc_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", str(q_val), "-g", str(keyint), "-bf", "3"]
        qp_est = float(q_val) + 1.5
    else:
        raise ValueError(f"Unknown OOD codec family: {family}")

    cmd += [
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        "-threads", "2", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    proc.stdin.write(gt_y_u8.tobytes())
    proc.stdin.close()
    if proc.wait() != 0 or not out_mp4.is_file():
        raise RuntimeError(f"ffmpeg OOD encode failed: {family} q={q_val}")
    return _measure_es_kbps(out_mp4, t / fps), qp_est


@torch.no_grad()
def _eval_stream_set(
    streams: list[dict[str, Any]],
    gt_map: dict[str, np.ndarray],
    models: dict[str, tuple[Any, str]],
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    """Evaluate Bicubic, FSR1, and SR models on custom streams with PCHIP BD-rate vs Bicubic."""
    fsr = FSR1Baseline(scale=2.0).to(device).eval()
    per_method: dict[str, list[dict[str, Any]]] = {"Keys_Bicubic": [], "AMD_FSR1": []}
    for k in models:
        per_method[k] = []

    for s in streams:
        cid = s["source_content_id"]
        gt_np = gt_map[cid]
        lr_u8 = decode_y_planes_uint8(Path(s["encoded_path"]), max_frames=gt_np.shape[0])
        nf = min(gt_np.shape[0], int(lr_u8.shape[0]))
        gt_ref = gt_np[:nf]
        lr_t = lr_u8[:nf].unsqueeze(1).to(device=device, dtype=torch.float32) / 255.0

        def _score(pred_t: torch.Tensor) -> dict[str, Any]:
            pu8 = (pred_t[:, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            psnr = compute_psnr(pu8, gt_ref)
            vm = run_vmaf_y4m(gt_ref, pu8, gt_ref.shape[2], gt_ref.shape[1], threads=4)
            return {
                "cid": cid,
                "q": s["q"],
                "kbps": s["es_bitrate_kbps"],
                "psnr_y": round(psnr, 4),
                "vmaf_neg": round(vm["vmaf_neg"], 3),
                "vmaf": round(vm["vmaf"], 3),
            }

        per_method["Keys_Bicubic"].append(_score(lanczos3_upscale(lr_t, 2.0)))
        per_method["AMD_FSR1"].append(_score(fsr(lr_t)))

        for mname, (mod, prior_mode) in models.items():
            drop = (prior_mode == "drop")
            vec = encode_stream_prior_7d(s, drop=drop)
            pr_t = torch.tensor([vec], dtype=torch.float32, device=device)
            baked = mod.bake_segment_prior(pr_t[0]).half()
            preds = []
            for i0 in range(0, nf, 10):
                preds.append(baked(lr_t[i0 : i0 + 10].half(), None).float())
            per_method[mname].append(_score(torch.cat(preds, dim=0)))

    bic_by_cid: dict[str, list[dict[str, Any]]] = {}
    for r in per_method["Keys_Bicubic"]:
        bic_by_cid.setdefault(r["cid"], []).append(r)

    summary: dict[str, dict[str, Any]] = {}
    for mname, recs in per_method.items():
        bds_v, bds_p = [], []
        by_cid: dict[str, list[dict[str, Any]]] = {}
        for r in recs:
            by_cid.setdefault(r["cid"], []).append(r)
        for cid, pts in sorted(by_cid.items()):
            anc = bic_by_cid[cid]
            bdv = compute_pchip_bdrate([a["kbps"] for a in anc], [a["vmaf_neg"] for a in anc], [p["kbps"] for p in pts], [p["vmaf_neg"] for p in pts])
            bdp = compute_pchip_bdrate([a["kbps"] for a in anc], [a["psnr_y"] for a in anc], [p["kbps"] for p in pts], [p["psnr_y"] for p in pts])
            if bdv.get("valid"):
                bds_v.append(float(bdv["bd_rate_pct"]))
            if bdp.get("valid"):
                bds_p.append(float(bdp["bd_rate_pct"]))
        summary[mname] = {
            "num_streams": len(recs),
            "psnr_y": round(float(np.mean([r["psnr_y"] for r in recs])), 4),
            "vmaf_neg": round(float(np.mean([r["vmaf_neg"] for r in recs])), 3),
            "vmaf": round(float(np.mean([r["vmaf"] for r in recs])), 3),
            "mean_bdrate_vmaf_neg_vs_bicubic_pct": round(float(np.mean(bds_v)), 3) if bds_v else None,
            "mean_bdrate_psnr_vs_bicubic_pct": round(float(np.mean(bds_p)), 3) if bds_p else None,
            "valid_clips": f"{len(bds_v)}/{len(by_cid)}",
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-INF-09: OOD Codecs & Sender Recipe Blind Test")
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--out-json", type=Path, default=ROOT / "reports" / "paper_inf" / "EXP_INF_09_ood_and_sender_test.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = {m["source_content_id"]: m for m in json.loads((ROOT / "manifests" / "dataset_manifest.json").read_text())}
    cids = [c for c in OOD_TEST_CIDS if c in manifest and Path(manifest[c]["file_path"]).is_file()]
    if not cids:
        raise RuntimeError("No blind test clips available locally; run EXP-INF-01 prep first.")

    gt_map: dict[str, np.ndarray] = {}
    for cid in cids:
        gt_map[cid] = decode_y_planes_uint8(Path(manifest[cid]["file_path"]), max_frames=args.max_frames).numpy()

    ckpt_dir = ROOT / "checkpoints" / "v3"
    base_models = {}
    for tier in ("L", "S", "P"):
        st = torch.load(ckpt_dir / f"client_{tier}_540p_prior_best.pt", map_location="cpu", weights_only=False)
        mod, _, _ = ev.instantiate_model_from_ckpt(st, device)
        base_models[tier] = mod

    payload: dict[str, Any] = {"test_clips": cids, "max_frames": args.max_frames, "ood_codecs": {}, "sender_recipe_blind_test": {}}

    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        # 1. OOD Codec Families
        ood_specs = [
            ("svt_av1", [28, 34, 40, 46, 52], "mp4"),
            ("vp9", [26, 32, 38, 44, 50], "mkv"),
            ("h264_nvenc", [22, 26, 30, 34, 38], "mp4"),
            ("hevc_nvenc", [22, 26, 30, 34, 38], "mp4"),
            ("ugc_cascade", [22, 26, 30, 34, 38], "mp4"),
        ]
        for fam, q_list, ext in ood_specs:
            fam_streams = []
            for cid in cids:
                fps = float(manifest[cid]["native_fps"])
                sc = bool(manifest[cid]["is_screen_content"])
                for q in q_list:
                    out_p = tmp / f"{cid}_{fam}_q{q}.{ext}"
                    kbps, qp_est = _encode_ood_540p(gt_map[cid], out_p, fam, q, fps)
                    fam_streams.append({
                        "source_content_id": cid,
                        "encoded_path": str(out_p),
                        "res_label": "540p",
                        "width": 960,
                        "height": 540,
                        "native_fps": fps,
                        "is_screen_content": sc,
                        "mode": "vod",
                        "codec_id": 0 if "264" in fam or "ugc" in fam else 1,
                        "es_bitrate_kbps": kbps,
                        "segment_qp_mean": qp_est,
                        "q": q,
                    })

            eval_dict = {}
            if fam in ("svt_av1", "vp9"):
                for tier, m in base_models.items():
                    eval_dict[f"CodecSR_{tier}_hasprior0"] = (m, "drop")
                    eval_dict[f"CodecSR_{tier}_codec1_proxy"] = (m, "full")
            else:
                for tier, m in base_models.items():
                    eval_dict[f"CodecSR_{tier}_prior"] = (m, "full")

            res = _eval_stream_set(fam_streams, gt_map, eval_dict, device)
            payload["ood_codecs"][fam] = res
            print(f"[EXP-INF-09 OOD] {fam}: {json.dumps(res)}", flush=True)

        # 2. Sender Shared Recipe Blind-Test Verification
        sender_ref = json.loads((ROOT / "reports" / "v3" / "sender_opt_pareto.json").read_text())
        crfs_sender = [22, 26, 30, 34, 38]
        for codec in ("libx264", "libx265"):
            anchor_rec = ANCHOR_RECIPES[codec]
            opt_rec = sender_ref["optimal_recipe_by_codec"][codec]["recipe"]
            anc_streams, opt_streams = [], []
            for cid in cids:
                fps = float(manifest[cid]["native_fps"])
                sc = bool(manifest[cid]["is_screen_content"])
                for crf in crfs_sender:
                    p_anc = tmp / f"{cid}_{codec}_anc_crf{crf}.mp4"
                    kbps_a, qp_a = _encode_lr_stream(gt_map[cid], p_anc, crf, anchor_rec, tw=960, th=540, fps=fps)
                    anc_streams.append({
                        "source_content_id": cid, "encoded_path": str(p_anc), "width": 960, "height": 540,
                        "native_fps": fps, "is_screen_content": sc, "mode": "vod",
                        "codec_id": 0 if codec == "libx264" else 1, "es_bitrate_kbps": kbps_a, "segment_qp_mean": qp_a, "q": crf,
                    })
                    p_opt = tmp / f"{cid}_{codec}_opt_crf{crf}.mp4"
                    kbps_o, qp_o = _encode_lr_stream(gt_map[cid], p_opt, crf, opt_rec, tw=960, th=540, fps=fps)
                    opt_streams.append({
                        "source_content_id": cid, "encoded_path": str(p_opt), "width": 960, "height": 540,
                        "native_fps": fps, "is_screen_content": sc, "mode": "vod",
                        "codec_id": 0 if codec == "libx264" else 1, "es_bitrate_kbps": kbps_o, "segment_qp_mean": qp_o, "q": crf,
                    })

            # Compare Optimal Recipe (Legacy Bicubic & CodecSR-S) vs Anchor Recipe (Legacy Bicubic & CodecSR-S)
            fsr_tmp = None
            eval_anc = _eval_stream_set(anc_streams, gt_map, {"CodecSR_S": (base_models["S"], "full")}, device)
            eval_opt = _eval_stream_set(opt_streams, gt_map, {"CodecSR_S": (base_models["S"], "full")}, device)

            # Direct cross-recipe BD-rate: Optimal-Legacy vs Anchor-Legacy, and Optimal-SR vs Anchor-SR
            def _direct_cross_bdrate(anc_list: list[dict], opt_list: list[dict], use_sr: bool) -> dict[str, Any]:
                bds = []
                for cid in cids:
                    a_pts, o_pts = [], []
                    for s_a, s_o in zip([x for x in anc_list if x["source_content_id"] == cid], [x for x in opt_list if x["source_content_id"] == cid]):
                        for target_pts, st_dict in ((a_pts, s_a), (o_pts, s_o)):
                            lr_u8 = decode_y_planes_uint8(Path(st_dict["encoded_path"]), max_frames=args.max_frames)
                            nf = min(gt_map[cid].shape[0], int(lr_u8.shape[0]))
                            lr_t = lr_u8[:nf].unsqueeze(1).to(device=device, dtype=torch.float32) / 255.0
                            if use_sr:
                                pr_t = torch.tensor([encode_stream_prior_7d(st_dict)], dtype=torch.float32, device=device)
                                bk = base_models["S"].bake_segment_prior(pr_t[0]).half()
                                pred_t = torch.cat([bk(lr_t[i0 : i0 + 10].half(), None).float() for i0 in range(0, nf, 10)], dim=0)
                            else:
                                pred_t = lanczos3_upscale(lr_t, 2.0)
                            pu8 = (pred_t[:, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                            vm = run_vmaf_y4m(gt_map[cid][:nf], pu8, 1920, 1080, threads=4)
                            target_pts.append((st_dict["es_bitrate_kbps"], vm["vmaf_neg"]))
                    bd = compute_pchip_bdrate([x[0] for x in a_pts], [x[1] for x in a_pts], [x[0] for x in o_pts], [x[1] for x in o_pts])
                    if bd.get("valid"):
                        bds.append(float(bd["bd_rate_pct"]))
                return {
                    "mean_bdrate_vmaf_neg_pct": round(float(np.mean(bds)), 3) if bds else None,
                    "max_bdrate_vmaf_neg_pct": round(float(np.max(bds)), 3) if bds else None,
                    "per_clip_bdrate_pct": [round(x, 3) for x in bds],
                }

            leg_cross = _direct_cross_bdrate(anc_streams, opt_streams, use_sr=False)
            sr_cross = _direct_cross_bdrate(anc_streams, opt_streams, use_sr=True)
            payload["sender_recipe_blind_test"][codec] = {
                "anchor_recipe": anchor_rec["name"],
                "optimal_recipe": opt_rec["name"],
                "legacy_bicubic_vs_anchor_bdrate": leg_cross,
                "codecsr_s_vs_anchor_sr_bdrate": sr_cross,
                "anchor_summary": eval_anc,
                "optimal_summary": eval_opt,
            }
            print(f"[EXP-INF-09 Sender] {codec}: legacy_vs_anchor={leg_cross['mean_bdrate_vmaf_neg_pct']}% (max={leg_cross['max_bdrate_vmaf_neg_pct']}%), sr_vs_anchor_sr={sr_cross['mean_bdrate_vmaf_neg_pct']}%", flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[EXP-INF-09] Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
