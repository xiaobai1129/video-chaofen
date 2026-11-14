"""Unit tests for atomic checkpointing, RNG restore, RepConv folding, shader packing, and PCHIP BD-rate."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from research_core.client_archs.models import ClientSRNet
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


def test_fold_and_pack() -> None:
    with tempfile.TemporaryDirectory() as d:
        d_path = Path(d)
        m = ClientSRNet(tier="S", scale=2.0, use_prior=True)
        ckpt = d_path / "client_S_test.pt"
        atomic_torch_save({"model": m.state_dict(), "tier": "S", "scale": 2.0, "use_prior": True}, ckpt)
        rep = fold_and_verify(ckpt, d_path / "exported")
        assert rep["fold_max_abs_err"] < 1e-5
        assert rep["fp16_vs_fp32_psnr"] >= 45.0
        packed = pack_deploy_weights(Path(rep["deploy_ckpt"]), d_path / "client_S.bin")
        assert packed["size_kb"] < 500.0
    print(f"[PASS] test_fold_and_pack (blob={packed['size_kb']} KB, fp16_psnr={rep['fp16_vs_fp32_psnr']} dB)")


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
    test_fold_and_pack()
    test_tanet_x15_odd_and_bdrate()
