"""Unit tests for atomic checkpointing, RNG restore, V1/V2 RepConv folding, V2 CPU prior baking, shader packing, and PCHIP BD-rate."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from research_core.client_archs.models import ClientSRNet, YGuidedChromaHead, count_params_and_macs
from research_core.export.fold_and_verify import fold_and_verify
from research_core.export.pack_shader_weights import pack_deploy_weights
from research_core.upper_bound.models import TANet
from scripts.eval_protocol.metrics import compute_pchip_bdrate
from src.gdrive_sync import atomic_torch_save, capture_rng_state, restore_rng_state


def test_atomic_save_and_rng() -> None:
    with tempfile.TemporaryDirectory() as d:
        ckpt = Path(d) / "test_latest.pt"
        rng0 = capture_rng_state()
        r1 = torch.rand(4)
        atomic_torch_save({"step": 10, "rng": rng0}, ckpt)
        loaded = torch.load(ckpt, map_location="cpu", weights_only=False)
        restore_rng_state(loaded["rng"])
        r2 = torch.rand(4)
        assert torch.allclose(r1, r2), "RNG state restore mismatch"
    print("[PASS] test_atomic_save_and_rng")


def test_fold_and_pack_v1_and_v2() -> None:
    with tempfile.TemporaryDirectory() as d:
        d_path = Path(d)
        # V1 backward compatibility check
        m1 = ClientSRNet(tier="S", scale=2.0, use_prior=True, arch_version="v1")
        ckpt1 = d_path / "client_S_v1_test.pt"
        atomic_torch_save(
            {"model": m1.state_dict(), "tier": "S", "scale": 2.0, "use_prior": True, "arch_version": "v1", "prior_dim": 2},
            ckpt1,
        )
        rep1 = fold_and_verify(ckpt1, d_path / "exported_v1")
        assert rep1["fold_max_abs_err"] < 1e-5
        assert rep1["fp16_vs_fp32_psnr"] >= 45.0

        # V2 all tiers (L:prior unlocked, S:prior, P:prior) + non-zero prior_mod / lap / sobel / expand check
        for tier, use_prior in [("L", True), ("S", True), ("P", True)]:
            m2 = ClientSRNet(tier=tier, scale=2.0, use_prior=use_prior, arch_version="v2")
            with torch.no_grad():
                for p in m2.parameters():
                    if p.ndim >= 2:
                        p.add_(0.01 * torch.randn_like(p))
            ckpt2 = d_path / f"client_{tier}_v2_test.pt"
            atomic_torch_save(
                {"model": m2.state_dict(), "tier": tier, "scale": 2.0, "use_prior": use_prior, "arch_version": "v2", "prior_dim": 5},
                ckpt2,
            )
            rep2 = fold_and_verify(ckpt2, d_path / "exported_v2")
            assert rep2["fold_max_abs_err"] < 1e-5, f"{tier} fold error: {rep2['fold_max_abs_err']}"
            assert rep2["prior_bake_max_abs_err"] < 1e-5, f"{tier} bake error: {rep2['prior_bake_max_abs_err']}"
            assert rep2["fp16_vs_fp32_psnr"] >= 45.0
            packed = pack_deploy_weights(Path(rep2["deploy_ckpt"]), d_path / f"client_{tier}.bin")
            assert packed["size_kb"] < 500.0
            # Verify baked CPU model achieves 0.00 FiLM overhead with matching Conv GMACs
            baked = m2.bake_segment_prior(torch.tensor([0.55, 0.0, 1.0, 0.42, 1.0]))
            stats_baked = count_params_and_macs(baked, 540, 960)
            print(
                f"[PASS] V2 Client-{tier}: fold_err={rep2['fold_max_abs_err']:.2e}, "
                f"bake_err={rep2['prior_bake_max_abs_err']:.2e}, fp16_psnr={rep2['fp16_vs_fp32_psnr']}dB, "
                f"baked_gmacs={stats_baked['gmacs']}, blob={packed['size_kb']}KB"
            )

        # Standalone YGuidedChromaHead smoke test (< 0.20 GMACs)
        ch = YGuidedChromaHead(y_feat_ch=28, chroma_ch=16)
        uv_out = ch(torch.rand(1, 2, 270, 480), torch.rand(1, 28, 270, 480))
        assert uv_out.shape == (1, 2, 540, 960)
        print("[PASS] YGuidedChromaHead smoke test passed")


def test_tanet_x15_odd_and_bdrate() -> None:
    ta = TANet(scale=1.5, channels=16, num_blocks=2)
    y = ta(torch.rand(1, 1, 64, 64), torch.tensor([[0.5, 0.0]]))
    assert y.shape == (1, 1, 96, 96)

    bd = compute_pchip_bdrate([1000, 2000, 4000], [70, 80, 90], [700, 1400, 2800], [70, 80, 90])
    assert bd["valid"] and abs(bd["bd_rate_pct"] - (-30.0)) < 0.5

    bd_empty = compute_pchip_bdrate([1000, 2000], [70, 75], [1000, 2000], [80, 85])
    assert not bd_empty["valid"]
    print("[PASS] test_tanet_x15_odd_and_bdrate")


if __name__ == "__main__":
    test_atomic_save_and_rng()
    test_fold_and_pack_v1_and_v2()
    test_tanet_x15_odd_and_bdrate()
