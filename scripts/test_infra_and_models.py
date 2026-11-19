"""Unit & Integration Verification Suite for V1/V2/V3 Infra, Models, Losses, Packing, and Metrics."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path("/root/workspace/video-chaofen")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_core.client_archs.models import (
    ClientSRNet,
    YGuidedChromaHead,
    apply_d4_flow,
    apply_d4_tensor,
    count_params_and_macs,
)
from research_core.dataset import compute_stratified_stream_weights, encode_stream_prior_7d
from research_core.export.fold_and_verify import fold_and_verify
from research_core.export.pack_shader_weights import pack_deploy_weights
from research_core.losses_distill.losses import (
    BicubicNonRegressionMarginLoss,
    DifferentiableVIFNegLoss,
    FeatureProjectorDistillLoss,
    LaplacianGatedAntiHaloEdgeLoss,
    MultiHopTemporalLoss,
    PhaseAwareFFTLoss,
)
from research_core.upper_bound.models import TANet, UpperBoundMultiFrameNet, invert_flow_soft_splat
from scripts.eval_protocol.metrics import compute_akima_bdrate, compute_pchip_bdrate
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
        m1 = ClientSRNet(tier="S", scale=2.0, use_prior=True, arch_version="v1")
        ckpt1 = d_path / "client_S_v1_test.pt"
        atomic_torch_save(
            {"model": m1.state_dict(), "tier": "S", "scale": 2.0, "use_prior": True, "arch_version": "v1", "prior_dim": 2},
            ckpt1,
        )
        rep1 = fold_and_verify(ckpt1, d_path / "exported_v1")
        assert rep1["fold_max_abs_err"] < 1e-5
        assert rep1["fp16_vs_fp32_psnr"] >= 45.0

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
            baked = m2.bake_segment_prior(torch.tensor([0.55, 0.0, 1.0, 0.42, 1.0]))
            stats_baked = count_params_and_macs(baked, 540, 960)
            print(
                f"[PASS] V2 Client-{tier}: fold_err={rep2['fold_max_abs_err']:.2e}, "
                f"bake_err={rep2['prior_bake_max_abs_err']:.2e}, fp16_psnr={rep2['fp16_vs_fp32_psnr']}dB, "
                f"baked_gmacs={stats_baked['gmacs']}, blob={packed['size_kb']}KB"
            )

        for res_sc, (ih, iw) in [(2.0, (270, 480)), (1.5, (360, 640))]:
            ch = YGuidedChromaHead(y_feat_ch=28, chroma_ch=16, scale=res_sc)
            uv_out = ch(torch.rand(1, 2, ih, iw), torch.rand(1, 28, ih, iw))
            assert uv_out.shape == (1, 2, int(round(ih * res_sc)), int(round(iw * res_sc)))
        print("[PASS] Dual-scale YGuidedChromaHead (2.0x & 1.5x) passed")


def test_v3_all_12_configs_fold_bake_and_pack() -> None:
    with tempfile.TemporaryDirectory() as d:
        d_path = Path(d)
        for res_name, sc, h_in, w_in in [("540p", 2.0, 540, 960), ("720p", 1.5, 720, 1280)]:
            for tier in ("L", "S", "P"):
                for use_prior in (False, True):
                    torch.manual_seed(7)
                    m3 = ClientSRNet(tier=tier, scale=sc, use_prior=use_prior, use_rep=True, deploy=False, arch_version="v3").eval()
                    with torch.no_grad():
                        for p in m3.parameters():
                            if p.ndim >= 2:
                                p.add_(0.002 * torch.randn_like(p))
                    ckpt3 = d_path / f"client_{tier}_{res_name}_{'prior' if use_prior else 'noprior'}.pt"
                    atomic_torch_save(
                        {
                            "model": m3.state_dict(),
                            "tier": tier,
                            "scale": sc,
                            "use_prior": use_prior,
                            "arch_version": "v3",
                            "prior_dim": 7,
                        },
                        ckpt3,
                    )
                    rep3 = fold_and_verify(ckpt3, d_path / "exported_v3")
                    assert rep3["fold_max_abs_err"] < 1e-5, f"V3 fold error: {rep3}"
                    assert rep3["prior_bake_max_abs_err"] < 5e-5, f"V3 bake error: {rep3}"
                    assert rep3["fp16_vs_fp32_psnr"] >= 45.0
                    assert rep3["baked_fp16_vs_fp32_psnr"] >= 45.0

                    bin_p = d_path / f"{ckpt3.stem}.bin"
                    packed = pack_deploy_weights(Path(rep3["deploy_ckpt"]), bin_p, export_int8=True)
                    assert packed["size_kb"] < 420.0, f"{ckpt3.name} exceeded 420KB: {packed['size_kb']}"
                    assert Path(packed["out_int8_bin"]).exists()
                    assert packed["int8_vs_fp32_psnr"] >= 38.0, f"INT8 PSNR too low: {packed['int8_vs_fp32_psnr']}"

                    # Verify forward_baked_fp16 output shape
                    lr_test = torch.rand(2, 1, 32, 32)
                    pr_test = torch.rand(2, 7) if use_prior else None
                    out_b = m3.forward_baked_fp16(lr_test, pr_test)
                    assert out_b.shape == (2, 1, int(round(32 * sc)), int(round(32 * sc)))

                    baked = m3.bake_segment_prior(torch.rand(7) if use_prior else None)
                    stats = count_params_and_macs(baked, h_in, w_in)
                    print(
                        f"[PASS] V3 {res_name} Client-{tier} prior={use_prior}: "
                        f"fold={rep3['fold_max_abs_err']:.1e}, bake={rep3['prior_bake_max_abs_err']:.1e}, "
                        f"bakedFP16={rep3['baked_fp16_vs_fp32_psnr']}dB, blob={packed['size_kb']}KB, "
                        f"int8={packed['int8_size_kb']}KB ({packed['int8_vs_fp32_psnr']}dB), gmacs={stats['gmacs']}"
                    )


def test_d4_equivariance_and_soft_splat() -> None:
    rng_t = torch.rand(1, 1, 16, 16)
    base_flow = torch.randn(1, 2, 16, 16)
    yy, xx = torch.meshgrid(torch.arange(16, dtype=torch.float32), torch.arange(16, dtype=torch.float32), indexing="ij")
    for op in range(8):
        img_op = apply_d4_tensor(rng_t, op)
        fl_op = apply_d4_flow(base_flow, op)
        # Warping transformed image with transformed flow must match transformed warped image
        gy = 2.0 * (yy + base_flow[0, 1]) / 15.0 - 1.0
        gx = 2.0 * (xx + base_flow[0, 0]) / 15.0 - 1.0
        w0 = F.grid_sample(rng_t, torch.stack([gx, gy], dim=-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
        w0_op = apply_d4_tensor(w0, op)

        gy_op = 2.0 * (yy + fl_op[0, 1]) / 15.0 - 1.0
        gx_op = 2.0 * (xx + fl_op[0, 0]) / 15.0 - 1.0
        w_op = F.grid_sample(img_op, torch.stack([gx_op, gy_op], dim=-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
        assert (w0_op - w_op).abs().max().item() < 1e-5, f"D4 op={op} equivariance failed!"

    inv_fl, inv_wt = invert_flow_soft_splat(torch.zeros(1, 2, 16, 16), torch.ones(1, 1, 16, 16))
    assert inv_fl.shape == (1, 2, 16, 16) and inv_wt.shape == (1, 1, 16, 16)

    ub = UpperBoundMultiFrameNet(scale=2.0, channels=16, num_blocks=2, prior_dim=7, arch_version="v3").eval()
    seq = torch.rand(1, 5, 1, 32, 32)
    fls = torch.randn(1, 4, 2, 32, 32) * 0.5
    mks = torch.ones(1, 4, 1, 32, 32)
    pr = torch.rand(1, 7)
    rb = torch.tensor([[1.8, 1.0, 0.7, 1.0, 0.8]])
    out_seq, feat_seq = ub(seq, flows_to_prev=fls, valid_masks=mks, prior=pr, frame_rel_bits=rb, return_feat=True)
    assert out_seq.shape == (1, 5, 1, 64, 64) and feat_seq.shape == (1, 5, 16, 32, 32)
    print("[PASS] test_d4_equivariance_and_soft_splat")


def test_v3_losses_data_and_compile() -> None:
    pred = torch.rand(2, 1, 64, 64, requires_grad=True)
    tgt = torch.rand(2, 1, 64, 64)
    bic = F.interpolate(F.avg_pool2d(tgt, 2), size=(64, 64), mode="bicubic", align_corners=False)

    l1 = PhaseAwareFFTLoss()(pred, tgt)
    l2 = LaplacianGatedAntiHaloEdgeLoss()(pred, tgt)
    l3 = DifferentiableVIFNegLoss()(pred, tgt)
    l4 = BicubicNonRegressionMarginLoss()(pred, bic, tgt)
    l5 = FeatureProjectorDistillLoss(28, 96)(torch.rand(2, 28, 32, 32), torch.rand(2, 96, 32, 32))
    l6 = MultiHopTemporalLoss(hop2_weight=0.5, accel_weight=0.25, hop4_weight=0.2, photometric_gate=True)(
        [torch.rand(1, 1, 32, 32, requires_grad=True) for _ in range(5)],
        torch.rand(1, 5, 1, 32, 32),
        torch.zeros(1, 4, 2, 32, 32),
        torch.ones(1, 4, 1, 32, 32),
        teacher_seq=torch.rand(1, 5, 1, 32, 32),
        prior=torch.tensor([[0.5, 0.0, 0.0, 0.5, 1.0, 0.4, 0.5]]),
    )
    tot = l1 + l2 + l3 + l4 + l5 + l6
    tot.backward()
    assert torch.isfinite(tot) and pred.grad is not None and torch.isfinite(pred.grad).all()

    p7 = encode_stream_prior_7d({"segment_qp_mean": 28.0, "codec_id": 1, "mode": "vod", "width": 960, "height": 540, "native_fps": 30.0, "es_bitrate_kbps": 900.0, "is_screen_content": False})
    assert len(p7) == 7
    w_s = compute_stratified_stream_weights([
        {"crf": 22, "codec": "libx264", "mode": "vod", "is_screen_content": False},
        {"crf": 38, "codec": "libx265", "mode": "live", "is_screen_content": True},
    ])
    assert len(w_s) == 2 and all(w > 0 for w in w_s)

    ak = compute_akima_bdrate([1000, 2000, 4000], [70, 80, 90], [700, 1400, 2800], [70, 80, 90])
    assert ak["valid"] and abs(ak["bd_rate_pct"] - (-30.0)) < 1.0

    if hasattr(torch, "compile"):
        m_c = torch.compile(ClientSRNet(tier="L", scale=2.0, use_prior=True, arch_version="v3"), mode="default")
        y_c = m_c(torch.rand(1, 1, 32, 32), torch.rand(1, 7))
        assert y_c.shape == (1, 1, 64, 64)

        if torch.cuda.is_available():
            dev = torch.device("cuda")
            x_cu = torch.rand(4, 1, 32, 32, device=dev)
            pr_cu = torch.rand(4, 7, device=dev)
            d4_cu = torch.tensor([0, 3, 5, 7], device=dev, dtype=torch.long)
            for tier in ("L",):
                m_eager = ClientSRNet(tier=tier, scale=2.0, use_prior=True, arch_version="v3").to(dev).eval()
                m_comp = torch.compile(m_eager, mode="default")
                for qat_flag in (False, True):
                    with torch.no_grad():
                        y_e = m_eager(x_cu, pr_cu, qat_fp16=qat_flag, d4_op=d4_cu)
                        y_k = m_comp(x_cu, pr_cu, qat_fp16=qat_flag, d4_op=d4_cu)
                    err = float((y_e - y_k).abs().max().item())
                    tol = 1e-3 if qat_flag else 1e-4
                    assert err < tol, f"CUDA compile D4 mismatch tier={tier} qat={qat_flag}: err={err}"

    print("[PASS] test_v3_losses_data_and_compile")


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
    test_v3_all_12_configs_fold_bake_and_pack()
    test_d4_equivariance_and_soft_splat()
    test_v3_losses_data_and_compile()
    test_tanet_x15_odd_and_bdrate()
    print("\nALL INFRA & V1/V2/V3 UNIT TESTS PASSED!")
