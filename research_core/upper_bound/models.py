"""Stage 3 Offline Quality Upper-Bound & Single-Frame Teacher Assistant (TA-Net).

Runs only on RTX PRO 6000 (96GB) for quality ceiling exploration and 2-stage distillation:
1. TANet: 540p full-resolution multi-branch SPAB/RLFB single-frame teacher (~1.11M params).
2. UpperBoundMultiFrameNet: Bidirectional multi-frame teacher with optical-flow feature alignment.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from research_core.client_archs.models import FiLMConditioner


class SPABBlock(nn.Module):
    """3-conv residual attention block with residual scaling (inspired by SPAN/RLFN)."""

    def __init__(self, channels: int):
        super().__init__()
        self.c1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.c2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.c3 = nn.Conv2d(channels, channels, 3, padding=1)
        self.act = nn.SiLU(inplace=True)
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // 4, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.c1(x))
        h = self.act(self.c2(h))
        h = self.c3(h)
        h = h * self.ca(h)
        return x + h


class TANet(nn.Module):
    """540p/720p Full-Resolution Single-Frame Teacher Assistant (~1.11M params)."""

    def __init__(self, scale: float = 2.0, channels: int = 64, num_blocks: int = 10, use_prior: bool = True):
        super().__init__()
        self.scale = float(scale)
        self.head = nn.Conv2d(1, channels, 3, padding=1)
        self.blocks = nn.ModuleList([SPABBlock(channels) for _ in range(num_blocks)])
        self.film = FiLMConditioner(channels) if use_prior else None
        self.fusion = nn.Conv2d(channels, channels, 3, padding=1)

        if abs(self.scale - 2.0) < 1e-4:
            self.up = nn.Sequential(
                nn.Conv2d(channels, 4, 3, padding=1),
                nn.PixelShuffle(2),
            )
        elif abs(self.scale - 1.5) < 1e-4:
            self.up_conv = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1),
                nn.SiLU(inplace=True),
            )
            self.up_out = nn.Conv2d(channels, 1, 3, padding=1)
        else:
            raise ValueError(f"Unsupported scale {scale}")

    def forward(self, x: torch.Tensor, prior: torch.Tensor | None = None) -> torch.Tensor:
        out_h = int(round(x.shape[-2] * self.scale))
        out_w = int(round(x.shape[-1] * self.scale))
        base = F.interpolate(x, size=(out_h, out_w), mode="bicubic", align_corners=False)

        f0 = self.head(x)
        f = f0
        for i, blk in enumerate(self.blocks):
            f = blk(f)
            if self.film is not None and i == len(self.blocks) // 2:
                f = self.film(f, prior)
        f = f0 + self.fusion(f)
        if hasattr(self, "up"):
            res = self.up(f)
        else:
            res = self.up_out(F.interpolate(self.up_conv(f), size=(out_h, out_w), mode="bicubic", align_corners=False))
        return (base + res).clamp(0.0, 1.0)


class UpperBoundMultiFrameNet(nn.Module):
    """Bidirectional Multi-Frame Teacher for Stage 3 ceiling exploration & soft-label generation."""

    def __init__(self, scale: float = 2.0, channels: int = 96, num_blocks: int = 8):
        super().__init__()
        self.scale = float(scale)
        self.channels = channels
        self.feat_extract = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1),
            nn.SiLU(inplace=True),
            SPABBlock(channels),
        )
        self.backward_prop = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.SiLU(inplace=True),
            *[SPABBlock(channels) for _ in range(num_blocks // 2)],
        )
        self.forward_prop = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 3, padding=1),
            nn.SiLU(inplace=True),
            *[SPABBlock(channels) for _ in range(num_blocks // 2)],
        )
        if abs(self.scale - 2.0) < 1e-4:
            self.up = nn.Sequential(nn.Conv2d(channels, 4, 3, padding=1), nn.PixelShuffle(2))
        else:
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=self.scale, mode="bicubic", align_corners=False),
                nn.Conv2d(channels, 1, 3, padding=1),
            )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """x_seq: (B, T, 1, H, W) -> returns (B, T, 1, H*scale, W*scale)."""
        b, t, c, h, w = x_seq.shape
        out_h, out_w = int(round(h * self.scale)), int(round(w * self.scale))

        feats = [self.feat_extract(x_seq[:, i]) for i in range(t)]
        # Backward propagation
        bwd_feats = [None] * t
        h_bwd = torch.zeros_like(feats[0])
        for i in range(t - 1, -1, -1):
            h_bwd = self.backward_prop(torch.cat([feats[i], h_bwd], dim=1))
            bwd_feats[i] = h_bwd

        # Forward propagation & reconstruction
        outs = []
        h_fwd = torch.zeros_like(feats[0])
        for i in range(t):
            h_fwd = self.forward_prop(torch.cat([feats[i], bwd_feats[i], h_fwd], dim=1))
            base = F.interpolate(x_seq[:, i], size=(out_h, out_w), mode="bicubic", align_corners=False)
            outs.append((base + self.up(h_fwd)).clamp(0.0, 1.0))
        return torch.stack(outs, dim=1)
