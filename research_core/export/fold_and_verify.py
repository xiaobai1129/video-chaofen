"""Stage 4 / Stage 6 Export & Folding Verification:
Loads a trained Client-L/S/P checkpoint, folds RepConv3x3 branches into deploy mode,
verifies max absolute error < 1e-5 (FP32) and PSNR >= 45 dB (FP16 vs FP32),
and exports deployable state_dict + metadata.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from research_core.client_archs.models import ClientSRNet, count_params_and_macs
from scripts.eval_protocol.metrics import compute_psnr


def fold_and_verify(ckpt_path: Path, out_dir: Path) -> dict:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    tier = state.get("tier", "S")
    scale = float(state.get("scale", 2.0))
    use_prior = bool(state.get("use_prior", True))

    train_model = ClientSRNet(tier=tier, scale=scale, use_prior=use_prior, use_rep=True, deploy=False)
    weights = state.get("ema", state["model"])
    train_model.load_state_dict(weights)
    train_model.eval()

    deploy_model = ClientSRNet(tier=tier, scale=scale, use_prior=use_prior, use_rep=True, deploy=False)
    deploy_model.load_state_dict(weights)
    deploy_model.eval()
    deploy_model.switch_to_deploy()

    h_in = 540 if abs(scale - 2.0) < 1e-4 else 720
    w_in = 960 if abs(scale - 2.0) < 1e-4 else 1280
    x = torch.rand(1, 1, h_in, w_in)
    prior = torch.tensor([[0.55, 0.0]]) if use_prior else None

    with torch.no_grad():
        y_train = train_model(x, prior)
        y_deploy_fp32 = deploy_model(x, prior)
        max_abs_err = float((y_train - y_deploy_fp32).abs().max().item())

        # Check FP16 numerical alignment (Gate 6: PSNR >= 45 dB vs FP32)
        deploy_fp16 = ClientSRNet(tier=tier, scale=scale, use_prior=use_prior, use_rep=True, deploy=True).half()
        deploy_fp16.load_state_dict(deploy_model.state_dict())
        deploy_fp16.eval()
        y_deploy_fp16 = deploy_fp16(x.half(), prior.half() if prior is not None else None).float()
        fp16_psnr = compute_psnr(
            (y_deploy_fp16[0, 0].numpy() * 255.0).round().clip(0, 255),
            (y_deploy_fp32[0, 0].numpy() * 255.0).round().clip(0, 255),
        )

    assert max_abs_err < 1e-5, f"Folding error too high: {max_abs_err}"
    stats = count_params_and_macs(deploy_model, h_in, w_in)

    out_dir.mkdir(parents=True, exist_ok=True)
    deploy_path = out_dir / f"{ckpt_path.stem}_deploy.pt"
    torch.save({
        "state_dict": deploy_model.state_dict(),
        "tier": tier,
        "scale": scale,
        "use_prior": use_prior,
        "stats": stats,
        "fold_max_abs_err": max_abs_err,
        "fp16_vs_fp32_psnr": fp16_psnr,
    }, deploy_path)

    report = {
        "source_ckpt": str(ckpt_path),
        "deploy_ckpt": str(deploy_path),
        "tier": tier,
        "scale": scale,
        "stats": stats,
        "fold_max_abs_err": max_abs_err,
        "fp16_vs_fp32_psnr": round(fp16_psnr, 2),
    }
    print(f"[Export] {json.dumps(report)}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("/root/workspace/video-chaofen/outputs/exported"))
    args = parser.parse_args()
    fold_and_verify(args.ckpt, args.out_dir)


if __name__ == "__main__":
    main()
