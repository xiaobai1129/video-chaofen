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


def invert_flow_soft_splat(
    flow_next_to_curr: torch.Tensor,
    mask_next_to_curr: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert backward flow F_{i+1 -> i} (defined on frame i+1 grid) into forward flow F_{i -> i+1}
    defined on frame i grid via confidence-weighted bilinear forward splatting (Idea #308.1).
    """
    with torch.amp.autocast("cuda", enabled=False):
        fl = flow_next_to_curr.float()
        b, _, h, w = fl.shape
        yy, xx = torch.meshgrid(
            torch.arange(h, device=fl.device, dtype=torch.float32),
            torch.arange(w, device=fl.device, dtype=torch.float32),
            indexing="ij",
        )
        tx = xx[None] + fl[:, 0]
        ty = yy[None] + fl[:, 1]
        in_bounds = (tx >= 0.0) & (tx <= float(w - 1)) & (ty >= 0.0) & (ty <= float(h - 1))
        w_src = in_bounds.float()
        if mask_next_to_curr is not None:
            w_src = w_src * mask_next_to_curr[:, 0].float().clamp(0.0, 1.0)

        disp_x = -fl[:, 0]
        disp_y = -fl[:, 1]

        x0 = torch.floor(tx).long().clamp(0, max(0, w - 1))
        y0 = torch.floor(ty).long().clamp(0, max(0, h - 1))
        x1 = (x0 + 1).clamp(0, max(0, w - 1))
        y1 = (y0 + 1).clamp(0, max(0, h - 1))

        fx = (tx - x0.float()).clamp(0.0, 1.0)
        fy = (ty - y0.float()).clamp(0.0, 1.0)
        w00 = (1.0 - fx) * (1.0 - fy) * w_src
        w10 = fx * (1.0 - fy) * w_src
        w01 = (1.0 - fx) * fy * w_src
        w11 = fx * fy * w_src

        hw = h * w
        acc_x = fl.new_zeros((b, hw))
        acc_y = fl.new_zeros((b, hw))
        acc_w = fl.new_zeros((b, hw))

        for ix, iy, wk in ((x0, y0, w00), (x1, y0, w10), (x0, y1, w01), (x1, y1, w11)):
            flat_idx = (iy * w + ix).reshape(b, hw)
            wk_f = wk.reshape(b, hw)
            acc_w.scatter_add_(1, flat_idx, wk_f)
            acc_x.scatter_add_(1, flat_idx, wk_f * disp_x.reshape(b, hw))
            acc_y.scatter_add_(1, flat_idx, wk_f * disp_y.reshape(b, hw))

        acc_w_grid = acc_w.view(b, 1, h, w)
        flow_inv = torch.stack(
            [acc_x.view(b, h, w), acc_y.view(b, h, w)],
            dim=1,
        ) / acc_w_grid.clamp(min=1e-4)
        mask_inv = (acc_w_grid > 0.25).float()
        return flow_inv.to(dtype=flow_next_to_curr.dtype), mask_inv.to(dtype=flow_next_to_curr.dtype)


class TANet(nn.Module):
    """540p/720p Full-Resolution Single-Frame Teacher Assistant (~1.11M params)."""

    def __init__(
        self,
        scale: float = 2.0,
        channels: int = 64,
        num_blocks: int = 10,
        use_prior: bool = True,
        prior_dim: int = 2,
        arch_version: str = "v1",
    ):
        super().__init__()
        self.scale = float(scale)
        self.arch_version = str(arch_version).lower()
        self.prior_dim = int(prior_dim) if self.arch_version == "v1" else max(7, int(prior_dim))
        self.head = nn.Conv2d(1, channels, 3, padding=1)
        self.blocks = nn.ModuleList([SPABBlock(channels) for _ in range(num_blocks)])
        self.film = FiLMConditioner(channels, prior_dim=self.prior_dim) if use_prior else None
        self.fusion = nn.Conv2d(channels, channels, 3, padding=1)

        if abs(self.scale - 2.0) < 1e-4:
            self.up = nn.Sequential(
                nn.Conv2d(channels, 4, 3, padding=1),
                nn.PixelShuffle(2),
            )
        elif abs(self.scale - 1.5) < 1e-4:
            if self.arch_version == "v3":
                # Sub-pixel aligned 1.5x head matching ClientSRNet(scale=1.5) (Idea #317.1)
                self.up = nn.Sequential(
                    nn.PixelUnshuffle(2),
                    nn.Conv2d(channels * 4, channels, 3, padding=1),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(channels, 9, 3, padding=1),
                    nn.PixelShuffle(3),
                )
            else:
                self.up_conv = nn.Sequential(
                    nn.Conv2d(channels, channels, 3, padding=1),
                    nn.SiLU(inplace=True),
                )
                self.up_out = nn.Conv2d(channels, 1, 3, padding=1)
        else:
            raise ValueError(f"Unsupported scale {scale}")

    def forward(
        self,
        x: torch.Tensor,
        prior: torch.Tensor | None = None,
        return_feat: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        out_h = int(round(x.shape[-2] * self.scale))
        out_w = int(round(x.shape[-1] * self.scale))
        base = F.interpolate(x, size=(out_h, out_w), mode="bicubic", align_corners=False)

        if prior is not None and prior.shape[-1] > self.prior_dim:
            prior_in = prior[:, : self.prior_dim]
        elif prior is not None and prior.shape[-1] < self.prior_dim:
            prior_in = F.pad(prior, (0, self.prior_dim - prior.shape[-1]))
        else:
            prior_in = prior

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
        out = (base + res).clamp(0.0, 1.0)
        return (out, f) if return_feat else out


class UpperBoundMultiFrameNet(nn.Module):
    """Bidirectional Multi-Frame Teacher with Soft-Splat Inverted RAFT & Packet-Size Prior (Idea #308, #317)."""

    def __init__(
        self,
        scale: float = 2.0,
        channels: int = 96,
        num_blocks: int = 8,
        prior_dim: int = 7,
        arch_version: str = "v3",
    ):
        super().__init__()
        self.scale = float(scale)
        self.channels = int(channels)
        self.prior_dim = int(prior_dim)
        self.arch_version = str(arch_version).lower()
        self.feat_extract = nn.Sequential(
            nn.Conv2d(2, channels, 3, padding=1),
            nn.SiLU(inplace=True),
            SPABBlock(channels),
        )
        self.prior_cond = FiLMConditioner(channels, prior_dim=self.prior_dim)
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
        elif abs(self.scale - 1.5) < 1e-4:
            if self.arch_version == "v3":
                self.up = nn.Sequential(
                    nn.PixelUnshuffle(2),
                    nn.Conv2d(channels * 4, channels, 3, padding=1),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(channels, 9, 3, padding=1),
                    nn.PixelShuffle(3),
                )
            else:
                self.up = nn.Sequential(
                    nn.Upsample(scale_factor=self.scale, mode="bicubic", align_corners=False),
                    nn.Conv2d(channels, 1, 3, padding=1),
                )
        else:
            raise ValueError(f"Unsupported scale {scale}")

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
        frame_rel_bits: torch.Tensor | None = None,
        return_feat: bool = False,
        trim_halo: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """x_seq: (B, T, 1, H, W) -> returns (B, T_out, 1, H*scale, W*scale) [and optional feat_seq].

        flows_to_prev: optional (B, T-1, 2, H_f, W_f) optical flow from frame t to t-1.
        valid_masks: optional (B, T-1, 1, H_f, W_f) forward-backward occlusion validity mask.
        frame_rel_bits: optional (B, T) or (B, T, 1) per-frame relative log packet-size ratio.
        trim_halo: trim front/back halo frames before upsampling (e.g. T=7 -> T=5 when trim_halo=1).
        """
        b, t, _, h, w = x_seq.shape
        out_h, out_w = int(round(h * self.scale)), int(round(w * self.scale))

        if prior is not None and prior.shape[-1] < self.prior_dim:
            prior = F.pad(prior, (0, self.prior_dim - prior.shape[-1]))
        elif prior is not None and prior.shape[-1] > self.prior_dim:
            prior = prior[:, : self.prior_dim]

        if frame_rel_bits is None:
            r_map = x_seq.new_zeros((b, t, 1, h, w))
        else:
            r_map = frame_rel_bits.to(dtype=x_seq.dtype, device=x_seq.device).view(b, t, 1, 1, 1).expand(b, t, 1, h, w)

        c = self.channels
        xr_flat = torch.cat([x_seq, r_map], dim=2).flatten(0, 1)
        feats_flat = self.feat_extract(xr_flat)
        if prior is not None:
            gb = self.prior_cond.mlp(prior).view(b, 1, c * 2, 1, 1)
            feats_seq = feats_flat.view(b, t, c, h, w) * (1.0 + gb[:, :, :c]) + gb[:, :, c:]
        else:
            feats_seq = feats_flat.view(b, t, c, h, w)
        feats = [feats_seq[:, i] for i in range(t)]

        fl_lr: torch.Tensor | None = None
        mk_lr: torch.Tensor | None = None
        fl_inv: torch.Tensor | None = None
        mk_inv: torch.Tensor | None = None
        if flows_to_prev is not None and t > 1:
            fl_all = flows_to_prev.flatten(0, 1)
            if fl_all.shape[-2] != h or fl_all.shape[-1] != w:
                sx = float(w) / max(1, fl_all.shape[-1])
                sy = float(h) / max(1, fl_all.shape[-2])
                fl_rs = F.interpolate(fl_all.float(), size=(h, w), mode="bilinear", align_corners=False)
                fl_all = torch.stack([fl_rs[:, 0] * sx, fl_rs[:, 1] * sy], dim=1).to(dtype=flows_to_prev.dtype)
            fl_lr = fl_all.view(b, t - 1, 2, h, w)
            if valid_masks is not None:
                mk_all = valid_masks.flatten(0, 1)
                if mk_all.shape[-2] != h or mk_all.shape[-1] != w:
                    mk_all = F.interpolate(mk_all.float(), size=(h, w), mode="nearest").to(dtype=valid_masks.dtype)
                mk_lr = mk_all.view(b, t - 1, 1, h, w)
            fl_inv_flat, mk_inv_flat = invert_flow_soft_splat(
                fl_all, mk_lr.flatten(0, 1) if mk_lr is not None else None
            )
            fl_inv = fl_inv_flat.view(b, t - 1, 2, h, w)
            mk_inv = mk_inv_flat.view(b, t - 1, 1, h, w)

        bwd_feats: list[torch.Tensor] = [feats[0]] * t
        h_bwd = torch.zeros_like(feats[0])
        for i in range(t - 1, -1, -1):
            if i < t - 1 and fl_inv is not None:
                mk_i = mk_inv[:, i] if mk_inv is not None else None
                h_aligned = self._align_hidden(h_bwd, feats[i], fl_inv[:, i], mk_i)
            else:
                h_aligned = h_bwd
            h_bwd = self.backward_prop(torch.cat([feats[i], h_aligned], dim=1))
            bwd_feats[i] = h_bwd

        fwd_feats: list[torch.Tensor] = []
        h_fwd = torch.zeros_like(feats[0])
        for i in range(t):
            if i > 0 and fl_lr is not None:
                mk_i = mk_lr[:, i - 1] if mk_lr is not None else None
                h_aligned = self._align_hidden(h_fwd, feats[i], fl_lr[:, i - 1], mk_i)
            else:
                h_aligned = h_fwd
            h_fwd = self.forward_prop(torch.cat([feats[i], bwd_feats[i], h_aligned], dim=1))
            fwd_feats.append(h_fwd)

        if trim_halo > 0 and 2 * trim_halo < t:
            s_idx = slice(trim_halo, t - trim_halo)
            x_target = x_seq[:, s_idx]
            fwd_target = fwd_feats[s_idx]
            bwd_target = bwd_feats[s_idx]
        else:
            x_target = x_seq
            fwd_target = fwd_feats
            bwd_target = bwd_feats
        t_out = len(fwd_target)

        x_flat = x_target.reshape(b * t_out, 1, h, w)
        h_fwd_flat = torch.stack(fwd_target, dim=1).reshape(b * t_out, c, h, w)
        base_flat = F.interpolate(x_flat, size=(out_h, out_w), mode="bicubic", align_corners=False)
        out_seq = (base_flat + self.up(h_fwd_flat)).clamp(0.0, 1.0).view(b, t_out, 1, out_h, out_w)
        if return_feat:
            fused_feat = 0.5 * (torch.stack(fwd_target, dim=1) + torch.stack(bwd_target, dim=1))
            return out_seq, fused_feat
        return out_seq
