#!/usr/bin/env python3
"""EXP-INF-06: Cross-Generation (V1 -> V2 -> V3.5) Alignment & 6-Stage Compilation Precision Chain Audit.

Zero retraining.
Part 1: Evaluates archived V1 (`archive/round1_150ep/inst1_main/checkpoints/`), V2 (`checkpoints/`),
        and V3.5 (`checkpoints/v3/`) on the exact same 120-frame Val & Blind Test splits.
Part 2: Audits the 6 compilation precision stages on `CodecSR-{L,S,P}` (540p & 720p prior_best):
        1. Unfolded FP32
        2. Folded FP32
        3. Baked FP32
        4. Baked FP16
        5. CSR8 Dequantized INT8 (exact `.int8.bin` from `outputs/v3/shaders/`)
        6. Headless GLES 3.2 SSBO (`client_sdk/verify_compute_shader.py` on sampled streams)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path("/root/workspace/video-chaofen")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from client_sdk.baselines.fsr1 import FSR1Baseline, lanczos3_upscale
from client_sdk.verify_compute_shader import (
    SHADER_PATH,
    HeadlessGLES32,
    run_gles_shader_for_baked_model,
)
from research_core.client_archs.models import ClientSRNet
from scripts.eval_protocol import eval_models_bdrate_and_badcases as ev
from scripts.eval_protocol.metrics import compute_psnr


def load_dequantized_csr8_model(int8_bin: Path, device: torch.device) -> ClientSRNet:
    """Load exact shipped CSR8 INT8+FP16-scale blob from `outputs/v3/shaders/*.int8.bin`."""
    with open(int8_bin, "rb") as f:
        magic = f.read(4)
        assert magic == b"CSR8", f"Bad magic in {int8_bin}: {magic}"
        mlen = struct.unpack("<I", f.read(4))[0]
        meta = json.loads(f.read(mlen).decode("utf-8"))
        blob = f.read()

    raw_tensors: dict[str, np.ndarray] = {}
    for tmeta in meta["tensors"]:
        dt = np.int8 if tmeta["dtype"] == "int8" else np.float16
        arr = np.frombuffer(blob, dtype=dt, count=int(np.prod(tmeta["shape"])), offset=tmeta["offset"]).reshape(tmeta["shape"]).copy()
        raw_tensors[tmeta["name"]] = arr

    sd: dict[str, torch.Tensor] = {}
    for name, arr in raw_tensors.items():
        if name.endswith(".scale"):
            continue
        if arr.dtype == np.int8:
            sc_arr = raw_tensors[f"{name}.scale"].astype(np.float32)
            t_f = arr.astype(np.float32)
            # Reshape scale to broadcast along trailing dims
            while sc_arr.ndim < t_f.ndim:
                sc_arr = sc_arr[..., None]
            sd[name] = torch.from_numpy(t_f * sc_arr)
        else:
            sd[name] = torch.from_numpy(arr.astype(np.float32))

    m = ClientSRNet(
        tier=meta["tier"],
        scale=float(meta["scale"]),
        use_prior=bool(meta["use_prior"]),
        use_rep=True,
        deploy=True,
        arch_version=meta["arch_version"],
    ).to(device).eval()
    m.load_state_dict(sd, strict=True)
    return m


def _cached_baked_runner(base_model: ClientSRNet, fp16: bool):
    class _Runner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._key: tuple[float, ...] | None = None
            self._baked: ClientSRNet | None = None

        @torch.no_grad()
        def forward(self, lr_b: torch.Tensor, pr_b: torch.Tensor | None = None) -> torch.Tensor:
            key = tuple(round(float(v), 5) for v in pr_b[0].detach().cpu().tolist()) if pr_b is not None else ()
            if key != self._key or self._baked is None:
                bk = base_model.bake_segment_prior(pr_b[0] if pr_b is not None else None)
                self._baked = bk.half() if fp16 else bk.float()
                self._key = key
            if fp16:
                return self._baked(lr_b.half(), None).float()
            return self._baked(lr_b, None)

    return _Runner()


def run_gles_sampled_audit(
    ckpt_dir: Path,
    val_streams: list[dict[str, Any]],
    gt_map: dict[str, torch.Tensor],
    lr_map: dict[str, torch.Tensor],
    res_label: str,
) -> dict[str, Any]:
    """Run real Headless GLES 3.2 compute shader on sampled full frames from Val streams."""
    gl = HeadlessGLES32()
    prog = gl.compile_compute_program(SHADER_PATH.read_text(encoding="utf-8"))
    results: dict[str, Any] = {}
    # Pick 4 representative streams (one per val clip)
    picked = []
    seen_cids = set()
    for s in val_streams:
        cid = s["source_content_id"]
        if cid not in seen_cids and s["mode"] == "vod" and int(s["crf"]) in (26, 30):
            picked.append(s)
            seen_cids.add(cid)
    if not picked:
        picked = val_streams[:4]

    try:
        for tier in ("L", "S", "P"):
            ckpt_p = ckpt_dir / f"client_{tier}_{res_label}_prior_best.pt"
            if not ckpt_p.is_file():
                continue
            st = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            mod, _, pdim = ev.instantiate_model_from_ckpt(st, torch.device("cpu"))
            gles_vs_fp16_psnrs, gles_vs_gt_psnrs, fp16_vs_gt_psnrs, max_errs = [], [], [], []
            for s in picked:
                cid = s["source_content_id"]
                lr_u8 = lr_map[s["encoded_path"]]
                gt_u8 = gt_map[cid]
                pr = ev.build_prior_tensor(s, pdim, torch.device("cpu"))
                baked = mod.bake_segment_prior(pr[0])
                ref_fp16 = copy.deepcopy(baked).half().eval()
                for f_idx in (0, 30, 60):
                    if f_idx >= lr_u8.shape[0]:
                        continue
                    lr_np = lr_u8[f_idx].numpy().astype(np.float32) / 255.0
                    gt_np = gt_u8[f_idx].numpy().astype(np.float32) / 255.0
                    gles_out = run_gles_shader_for_baked_model(gl, prog, baked, lr_np)
                    with torch.no_grad():
                        pt_out = ref_fp16(torch.from_numpy(lr_np)[None, None].half(), None).float()[0, 0].numpy()
                    gles_vs_fp16_psnrs.append(compute_psnr(gles_out, pt_out, data_range=1.0))
                    gles_vs_gt_psnrs.append(compute_psnr(gles_out, gt_np, data_range=1.0))
                    fp16_vs_gt_psnrs.append(compute_psnr(pt_out, gt_np, data_range=1.0))
                    max_errs.append(float(np.max(np.abs(gles_out - pt_out))))
            results[f"client_{tier}_{res_label}_prior"] = {
                "num_frames_tested": len(gles_vs_fp16_psnrs),
                "gles_vs_baked_fp16_psnr_db": round(float(np.mean(gles_vs_fp16_psnrs)), 3),
                "gles_vs_gt_psnr_db": round(float(np.mean(gles_vs_gt_psnrs)), 4),
                "baked_fp16_vs_gt_psnr_db": round(float(np.mean(fp16_vs_gt_psnrs)), 4),
                "delta_psnr_gles_minus_fp16_db": round(float(np.mean(gles_vs_gt_psnrs) - np.mean(fp16_vs_gt_psnrs)), 5),
                "max_abs_err": round(float(max(max_errs)), 6),
            }
            print(f"[EXP-INF-06 GLES] {res_label} {tier}: {results[f'client_{tier}_{res_label}_prior']}", flush=True)
    finally:
        gl.glDeleteProgram(prog)
        gl.close()
    return results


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
    parser = argparse.ArgumentParser(description="EXP-INF-06: Cross-Generation Alignment & 6-Stage Precision Chain")
    parser.add_argument("--splits", default="val,test")
    parser.add_argument("--vmaf-workers", type=int, default=8)
    parser.add_argument("--out-json", type=Path, default=ROOT / "reports" / "paper_inf" / "EXP_INF_06_generations_and_precision.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    existing = _load_existing_json(args.out_json)
    payload: dict[str, Any] = (
        existing if (existing and isinstance(existing.get("generations"), dict) and isinstance(existing.get("precision_chain"), dict))
        else {"generations": {}, "precision_chain": {}}
    )
    payload["complete"] = False

    # Part 1: Cross-generation V1 -> V2 -> V3.5 on 540p (120 frames, identical grid)
    gen_dirs = {
        "V1_round1": ROOT / "archive" / "round1_150ep" / "inst1_main" / "checkpoints",
        "V2_baseline": ROOT / "checkpoints",
        "V35_final": ROOT / "checkpoints" / "v3",
    }
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        split_gen: dict[str, Any] = payload["generations"].setdefault(split, {"versions": {}})
        versions_map: dict[str, Any] = split_gen.setdefault("versions", {})

        # Fast-skip split if all existing checkpoints across all gen_dirs are already saved
        pending_any = False
        for gen_name, cdir in gen_dirs.items():
            if not cdir.is_dir():
                continue
            done_g = versions_map.get(gen_name, {})
            for ckpt_p in sorted(cdir.glob("client_*_540p_*_best.pt")):
                if ckpt_p.stem not in done_g:
                    pending_any = True
                    break
            if pending_any:
                break
        if not pending_any:
            print(f"[EXP-INF-06 Gen] {split} already complete, skipping", flush=True)
            continue

        all_streams, eval_streams, _ = ev.load_eval_streams(split, "540p", max_streams=0)
        if not eval_streams:
            continue
        gt_map, lr_map, raft_map = ev.load_val_y_and_raft(eval_streams, max_frames=120)
        nat_rd = ev.compute_native_1080p_rd(all_streams, gt_map, split=split, max_frames=120, vmaf_workers=args.vmaf_workers)
        bic_recs = ev.evaluate_method("A1_keys_bicubic", lambda x: lanczos3_upscale(x, scale=2.0), 7, False, eval_streams, gt_map, lr_map, raft_map, device, vmaf_workers=args.vmaf_workers)
        fsr_mod = FSR1Baseline(scale=2.0).to(device).eval()
        fsr_recs = ev.evaluate_method("A1plus_fsr1", lambda x: fsr_mod(x), 7, False, eval_streams, gt_map, lr_map, raft_map, device, vmaf_workers=args.vmaf_workers)

        split_gen["num_streams"] = len(eval_streams)
        for gen_name, cdir in gen_dirs.items():
            if not cdir.is_dir():
                continue
            gen_map = versions_map.setdefault(gen_name, {})
            for ckpt_p in sorted(cdir.glob("client_*_540p_*_best.pt")):
                if ckpt_p.stem in gen_map:
                    print(f"[EXP-INF-06 Gen] {split} {gen_name} {ckpt_p.stem} already saved, skipping", flush=True)
                    continue
                st = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                mod, arch_v, pdim = ev.instantiate_model_from_ckpt(st, device)
                use_p = bool(st.get("use_prior", True))
                use_fp16 = (gen_name == "V35_final")
                recs = ev.evaluate_method(
                    f"{gen_name}__{ckpt_p.stem}", mod, pdim, use_p,
                    eval_streams, gt_map, lr_map, raft_map, device,
                    vmaf_workers=args.vmaf_workers, baked_fp16=use_fp16,
                )
                summ = ev.summarize_records(recs, bic_recs, fsr_recs, nat_rd)
                summ["arch_version"] = arch_v
                summ["baked_fp16"] = use_fp16
                gen_map[ckpt_p.stem] = summ
                _atomic_write_json(args.out_json, payload)
                print(f"[EXP-INF-06 Gen] {split} {gen_name} {ckpt_p.stem}: {summ['overall']} | bd_lanc={summ['mean_bdrate_vmaf_neg_vs_lanczos_pct']}% [saved]", flush=True)

    # Part 2: 6-stage compilation precision chain on Val (120f) for 540p & 720p CodecSR-{L,S,P}
    v3_dir = ROOT / "checkpoints" / "v3"
    shader_dir = ROOT / "outputs" / "v3" / "shaders"
    for res_label in ("540p", "720p"):
        res_prec: dict[str, Any] = payload["precision_chain"].setdefault(res_label, {"models": {}})
        models_map: dict[str, Any] = res_prec.setdefault("models", {})

        # Check if all tiers + GLES audit are already saved for this res_label
        pending_prec = ("6_gles32_ssbo_sampled" not in res_prec)
        if not pending_prec:
            for tier in ("L", "S", "P"):
                mkey = f"client_{tier}_{res_label}_prior"
                st_map = models_map.get(mkey, {})
                req = ["1_unfolded_fp32", "2_folded_fp32", "3_baked_fp32", "4_baked_fp16"]
                if (shader_dir / f"client_{tier}_{res_label}_prior.int8.bin").is_file():
                    req.append("5_csr8_dequant_int8")
                if any(k not in st_map for k in req):
                    pending_prec = True
                    break
        if not pending_prec:
            print(f"[EXP-INF-06 Prec] {res_label} already complete, skipping", flush=True)
            continue

        scale = 2.0 if res_label == "540p" else 1.5
        all_streams, val_streams, _ = ev.load_eval_streams("val", res_label, max_streams=0)
        gt_map, lr_map, raft_map = ev.load_val_y_and_raft(val_streams, max_frames=120)
        nat_rd = ev.compute_native_1080p_rd(all_streams, gt_map, split="val", max_frames=120, vmaf_workers=args.vmaf_workers)
        bic_recs = ev.evaluate_method("A1_keys_bicubic", lambda x: lanczos3_upscale(x, scale=scale), 7, False, val_streams, gt_map, lr_map, raft_map, device, vmaf_workers=args.vmaf_workers)
        fsr_mod = FSR1Baseline(scale=scale).to(device).eval()
        fsr_recs = ev.evaluate_method("A1plus_fsr1", lambda x: fsr_mod(x), 7, False, val_streams, gt_map, lr_map, raft_map, device, vmaf_workers=args.vmaf_workers)

        for tier in ("L", "S", "P"):
            mkey = f"client_{tier}_{res_label}_prior"
            stages: dict[str, Any] = models_map.setdefault(mkey, {})
            ckpt_p = v3_dir / f"client_{tier}_{res_label}_prior_best.pt"
            st = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            unfolded, _, pdim = ev.instantiate_model_from_ckpt(st, device)
            folded = copy.deepcopy(unfolded).eval()
            folded.switch_to_deploy()

            stage_specs: list[tuple[str, str, Any]] = [
                ("1_unfolded_fp32", f"{tier}_{res_label}_unfolded", unfolded),
                ("2_folded_fp32", f"{tier}_{res_label}_folded", folded),
                ("3_baked_fp32", f"{tier}_{res_label}_baked_fp32", _cached_baked_runner(unfolded, fp16=False)),
                ("4_baked_fp16", f"{tier}_{res_label}_baked_fp16", _cached_baked_runner(unfolded, fp16=True)),
            ]
            for sn, mname, mrunner in stage_specs:
                if sn in stages:
                    continue
                stages[sn] = ev.summarize_records(
                    ev.evaluate_method(mname, mrunner, pdim, True, val_streams, gt_map, lr_map, raft_map, device, vmaf_workers=args.vmaf_workers, baked_fp16=False),
                    bic_recs, fsr_recs, nat_rd,
                )
                _atomic_write_json(args.out_json, payload)
                sv = stages[sn]
                print(f"[EXP-INF-06 Prec] {res_label} {tier} {sn}: PSNR={sv['overall']['psnr_y']} VMAF-NEG={sv['overall']['vmaf_neg']} BD-Lanc={sv['mean_bdrate_vmaf_neg_vs_lanczos_pct']}% [saved]", flush=True)

            int8_bin = shader_dir / f"client_{tier}_{res_label}_prior.int8.bin"
            if int8_bin.is_file() and "5_csr8_dequant_int8" not in stages:
                m_i8 = load_dequantized_csr8_model(int8_bin, device)
                stages["5_csr8_dequant_int8"] = ev.summarize_records(
                    ev.evaluate_method(f"{tier}_{res_label}_csr8", m_i8, pdim, True, val_streams, gt_map, lr_map, raft_map, device, vmaf_workers=args.vmaf_workers, baked_fp16=False),
                    bic_recs, fsr_recs, nat_rd,
                )
                _atomic_write_json(args.out_json, payload)
                sv = stages["5_csr8_dequant_int8"]
                print(f"[EXP-INF-06 Prec] {res_label} {tier} 5_csr8_dequant_int8: PSNR={sv['overall']['psnr_y']} VMAF-NEG={sv['overall']['vmaf_neg']} BD-Lanc={sv['mean_bdrate_vmaf_neg_vs_lanczos_pct']}% [saved]", flush=True)

        if "6_gles32_ssbo_sampled" not in res_prec:
            res_prec["6_gles32_ssbo_sampled"] = run_gles_sampled_audit(v3_dir, val_streams, gt_map, lr_map, res_label)
            _atomic_write_json(args.out_json, payload)
            print(f"[EXP-INF-06 Prec] {res_label} 6_gles32_ssbo_sampled [saved]", flush=True)

    payload["complete"] = True
    _atomic_write_json(args.out_json, payload)
    print(f"[EXP-INF-06] Wrote {args.out_json} (complete)", flush=True)


if __name__ == "__main__":
    main()
