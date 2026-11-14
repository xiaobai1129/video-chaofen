"""Client-L / S / P Edge-Deployable Super-Resolution Architectures (x2 and x1.5).

Implements exact topologies, structural reparameterization (RepConv3x3),
segment-level QP + codec_id FiLM conditioning, and exact MAC/Param accounting
from Section 4.2 of the project plan.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RepConv3x3(nn.Module):
    """Training-time multi-branch linear block (Conv3x3 + Conv1x1 + Identity + Fixed Laplacian)
    that algebraically folds into a single Conv2d(C, C, 3, 1, 1) for zero-overhead deployment.
    """

    def __init__(self, channels: int, use_laplacian: bool = True, deploy: bool = False):
        super().__init__()
        self.channels = channels
        self.use_laplacian = use_laplacian
        self.deploy = deploy

        if deploy:
            self.reparam_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        else:
            self.conv3x3 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
            self.conv1x1 = nn.Conv2d(channels, channels, kernel_size=1, padding=0, bias=True)
            self.use_identity = True
            if use_laplacian:
                # Depthwise fixed 3x3 Laplacian filter scaled by learnable per-channel alpha
                lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
                self.register_buffer("lap_kernel", lap.view(1, 1, 3, 3))
                self.lap_scale = nn.Parameter(torch.zeros(channels, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.reparam_conv(x)
        out = self.conv3x3(x) + self.conv1x1(x) + x
        if self.use_laplacian:
            w_lap = self.lap_kernel.expand(self.channels, 1, 3, 3) * self.lap_scale
            out = out + F.conv2d(x, w_lap, bias=None, padding=1, groups=self.channels)
        return out

    @torch.no_grad()
    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.deploy:
            return self.reparam_conv.weight.data.clone(), self.reparam_conv.bias.data.clone()

        w = self.conv3x3.weight.data.clone()
        b = self.conv3x3.bias.data.clone()

        # Fold 1x1 into center of 3x3
        w[:, :, 1:2, 1:2] += self.conv1x1.weight.data
        b += self.conv1x1.bias.data

        # Fold identity
        idx = torch.arange(self.channels, device=w.device)
        w[idx, idx, 1, 1] += 1.0

        # Fold depthwise Laplacian
        if self.use_laplacian:
            w_lap = (self.lap_kernel.expand(self.channels, 1, 3, 3) * self.lap_scale).squeeze(1)
            w[idx, idx, :, :] += w_lap

        return w, b

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        w, b = self.get_equivalent_kernel_bias()
        self.reparam_conv = nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1, bias=True).to(w.device, w.dtype)
        self.reparam_conv.weight.data.copy_(w)
        self.reparam_conv.bias.data.copy_(b)
        for attr in ("conv3x3", "conv1x1", "lap_kernel", "lap_scale"):
            if hasattr(self, attr):
                delattr(self, attr)
        self.deploy = True


class FiLMConditioner(nn.Module):
    """Maps [segment_qp_norm, codec_id] (shape B, 2) -> per-channel affine (gamma, beta)."""

    def __init__(self, channels: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2, 16),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(16, channels * 2),
        )
        # Initialize close to identity modulation (gamma=1, beta=0)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.channels = channels

    def forward(self, feat: torch.Tensor, prior: torch.Tensor | None) -> torch.Tensor:
        if prior is None:
            return feat
        gb = self.mlp(prior).view(feat.shape[0], self.channels * 2, 1, 1)
        gamma, beta = gb[:, : self.channels], gb[:, self.channels :]
        return feat * (1.0 + gamma) + beta


class ClientSRNet(nn.Module):
    """Unified Client-L / Client-S / Client-P super-resolution network.

    Supports:
      - scale=2.0 (540p -> 1080p) with optional PixelUnshuffle(2) spatial folding
      - scale=1.5 (720p -> 1080p) with PixelUnshuffle(2) + PixelShuffle(3) exact integer grid!
    """

    def __init__(
        self,
        tier: str = "S",
        scale: float = 2.0,
        use_prior: bool = True,
        use_rep: bool = True,
        deploy: bool = False,
    ):
        super().__init__()
        self.tier = tier.upper()
        self.scale = float(scale)
        self.use_prior = use_prior
        self.use_rep = use_rep
        self.deploy = deploy

        if abs(self.scale - 2.0) < 1e-4:
            if self.tier == "L":
                # Scheme B: PixelUnshuffle(2) -> 4x4=16 -> 4xConv(16->16) -> PixelShuffle(4)
                self.unshuffle_factor = 2
                self.shuffle_factor = 4
                channels = 16
                num_body = 4
                use_rep_block = False
            elif self.tier == "S":
                # Client-S: PixelUnshuffle(2) -> 5xRepConv(28->28) -> FiLM -> PixelShuffle(4)
                self.unshuffle_factor = 2
                self.shuffle_factor = 4
                channels = 28
                num_body = 5
                use_rep_block = use_rep
            elif self.tier == "P":
                # Client-P: 540p full-res 6xRepConv(32->32) -> FiLM -> PixelShuffle(2)
                self.unshuffle_factor = 1
                self.shuffle_factor = 2
                channels = 32
                num_body = 6
                use_rep_block = use_rep
            else:
                raise ValueError(f"Unknown tier: {tier}")
        elif abs(self.scale - 1.5) < 1e-4:
            # Native integer-grid x1.5: PixelUnshuffle(2) -> body -> PixelShuffle(3)
            self.unshuffle_factor = 2
            self.shuffle_factor = 3
            if self.tier == "L":
                channels, num_body, use_rep_block = 16, 4, False
            elif self.tier == "S":
                channels, num_body, use_rep_block = 24, 5, use_rep
            elif self.tier == "P":
                channels, num_body, use_rep_block = 32, 6, use_rep
            else:
                raise ValueError(f"Unknown tier: {tier}")
        else:
            raise ValueError(f"Unsupported scale {scale}; expected 2.0 or 1.5")

        in_ch = self.unshuffle_factor * self.unshuffle_factor
        out_ch = self.shuffle_factor * self.shuffle_factor
        self.channels = channels

        self.unshuffle = nn.PixelUnshuffle(self.unshuffle_factor) if self.unshuffle_factor > 1 else nn.Identity()
        self.head = nn.Conv2d(in_ch, channels, kernel_size=3, padding=1, bias=True)
        self.act = nn.LeakyReLU(0.1, inplace=True)

        blocks = []
        for _ in range(num_body):
            if use_rep_block:
                blocks.append(RepConv3x3(channels, use_laplacian=True, deploy=deploy))
            else:
                blocks.append(nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True))
        self.body = nn.ModuleList(blocks)
        self.film = FiLMConditioner(channels) if use_prior else None
        self.tail = nn.Conv2d(channels, out_ch, kernel_size=3, padding=1, bias=True)
        nn.init.normal_(self.tail.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.tail.bias)
        self.shuffle = nn.PixelShuffle(self.shuffle_factor)

    def forward(self, x: torch.Tensor, prior: torch.Tensor | None = None) -> torch.Tensor:
        out_h = int(round(x.shape[-2] * self.scale))
        out_w = int(round(x.shape[-1] * self.scale))
        base = F.interpolate(x, size=(out_h, out_w), mode="bilinear", align_corners=False)

        feat = self.act(self.head(self.unshuffle(x)))
        for idx, blk in enumerate(self.body):
            feat = self.act(blk(feat))
            if self.film is not None and idx == len(self.body) // 2:
                feat = self.film(feat, prior)

        res = self.shuffle(self.tail(feat))
        return (base + res).clamp(0.0, 1.0)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for blk in self.body:
            if isinstance(blk, RepConv3x3):
                blk.switch_to_deploy()
        self.deploy = True


def build_client_model(tier: str = "S", scale: float = 2.0, use_prior: bool = True) -> ClientSRNet:
    return ClientSRNet(tier=tier, scale=scale, use_prior=use_prior, use_rep=True, deploy=False)


def count_params_and_macs(model: nn.Module, input_h: int = 540, input_w: int = 960) -> dict[str, float]:
    """Compute exact parameter count and single-frame GMACs across Conv2d layers."""
    total_params = sum(p.numel() for p in model.parameters())
    total_macs = 0
    hooks = []

    def _hook(mod: nn.Conv2d, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        _, _, oh, ow = out.shape
        k_h, k_w = mod.kernel_size
        macs = oh * ow * mod.in_channels * mod.out_channels * k_h * k_w // mod.groups
        total_macs += macs

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(_hook))

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    dummy = torch.zeros(1, 1, input_h, input_w, device=device, dtype=dtype)
    with torch.no_grad():
        try:
            model(dummy, torch.zeros(1, 2, device=device, dtype=dtype))
        except TypeError:
            model(dummy)

    for h in hooks:
        h.remove()
    if was_training:
        model.train()

    return {
        "params": int(total_params),
        "params_k": round(total_params / 1e3, 2),
        "gmacs": round(total_macs / 1e9, 3),
    }
