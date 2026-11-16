"""Stage 3 Offline Quality Upper-Bound & Single-Frame Teacher Assistant (TA-Net).

Runs only on RTX PRO 6000 (96GB) for quality ceiling exploration and 2-stage distillation:
1. TANet: 540p full-resolution multi-branch SPAB/RLFB single-frame teacher (~1.11M params),
   safely slicing V2 5D priors to [:2] when serving as frozen distillation teacher.
2. UpperBoundMultiFrameNet: Bidirectional multi-frame teacher with RAFT optical-flow
   feature warping and occlusion-fallback gates (Idea #006).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from research_core.client_archs.models import FiLMConditioner
from scripts.eval_protocol.metrics import warp_tensor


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
        self.film = FiLMConditioner(channels, prior_dim=2) if use_prior else None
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

        prior_in = prior[:, :2] if (prior is not None and prior.shape[-1] > 2) else prior
        f0 = self.head(x)
        f = f0
        for i, blk in enumerate(self.blocks):
            f = blk(f)
            if self.film is not None and i == len(self.blocks) // 2:
                f = self.film(f, prior_in)
        f = f0 + self.fusion(f)
        if hasattr(self, "up"):
            res = self.up(f)
        else:
            res = self.up_out(F.interpolate(self.up_conv(f), size=(out_h, out_w), mode="bicubic", align_corners=False))
        return (base + res).clamp(0.0, 1.0)


class UpperBoundMultiFrameNet(nn.Module):
    """Bidirectional Multi-Frame Teacher with RAFT optical-flow warping & occlusion gating (Idea #006)."""

    def __init__(self, scale: float = 2.0, channels: int = 96, num_blocks: int = 8, prior_dim: int = 5):
        super().__init__()
        self.scale = float(scale)
        self.channels = channels
        self.feat_extract = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1),
            nn.SiLU(inplace=True),
            SPABBlock(channels),
        )
        self.prior_cond = FiLMConditioner(channels, prior_dim=prior_dim)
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

    @staticmethod
    def _align_hidden(
        h_neighbor: torch.Tensor,
        f_curr: torch.Tensor,
        flow_curr_to_neighbor: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if flow_curr_to_neighbor is None:
            return h_neighbor
        fh, fw = f_curr.shape[-2], f_curr.shape[-1]
        flow = flow_curr_to_neighbor.to(dtype=f_curr.dtype)
        if flow.shape[-2] != fh or flow.shape[-1] != fw:
            scale_x = float(fw) / max(1, flow.shape[-1])
            scale_y = float(fh) / max(1, flow.shape[-2])
            flow = F.interpolate(flow, size=(fh, fw), mode="bilinear", align_corners=False)
            flow = torch.stack([flow[:, 0] * scale_x, flow[:, 1] * scale_y], dim=1)
        warped = warp_tensor(h_neighbor, flow)
        if valid_mask is None:
            return warped
        mk = valid_mask.to(dtype=f_curr.dtype)
        if mk.shape[-2] != fh or mk.shape[-1] != fw:
            mk = F.interpolate(mk, size=(fh, fw), mode="nearest")
        return mk * warped + (1.0 - mk) * f_curr

    def forward(
        self,
        x_seq: torch.Tensor,
        flows_to_prev: torch.Tensor | None = None,
        valid_masks: torch.Tensor | None = None,
        prior: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x_seq: (B, T, 1, H, W) -> returns (B, T, 1, H*scale, W*scale).

        flows_to_prev: optional (B, T-1, 2, H_f, W_f) optical flow from frame t to t-1.
        valid_masks: optional (B, T-1, 1, H_f, W_f) forward-backward occlusion validity mask.
        """
        _, t, _, h, w = x_seq.shape
        out_h, out_w = int(round(h * self.scale)), int(round(w * self.scale))

        feats = [self.feat_extract(x_seq[:, i]) for i in range(t)]
        if prior is not None:
            feats = [self.prior_cond(f, prior) for f in feats]

        bwd_feats: list[torch.Tensor] = [feats[0]] * t
        h_bwd = torch.zeros_like(feats[0])
        for i in range(t - 1, -1, -1):
            if i < t - 1 and flows_to_prev is not None:
                # Reverse flow proxy: negate (i+1 -> i) displacement; gate via mask
                mk = valid_masks[:, i] if valid_masks is not None else None
                h_aligned = self._align_hidden(h_bwd, feats[i], -flows_to_prev[:, i], mk)
            else:
                h_aligned = h_bwd
            h_bwd = self.backward_prop(torch.cat([feats[i], h_aligned], dim=1))
            bwd_feats[i] = h_bwd

        outs = []
        h_fwd = torch.zeros_like(feats[0])
        for i in range(t):
            if i > 0 and flows_to_prev is not None:
                mk = valid_masks[:, i - 1] if valid_masks is not None else None
                h_aligned = self._align_hidden(h_fwd, feats[i], flows_to_prev[:, i - 1], mk)
            else:
                h_aligned = h_fwd
            h_fwd = self.forward_prop(torch.cat([feats[i], bwd_feats[i], h_aligned], dim=1))
            base = F.interpolate(x_seq[:, i], size=(out_h, out_w), mode="bicubic", align_corners=False)
            outs.append((base + self.up(h_fwd)).clamp(0.0, 1.0))
        return torch.stack(outs, dim=1)
