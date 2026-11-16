"""Client-L / S / P Edge-Deployable Super-Resolution Architectures (x2 and x1.5).

Supports both:
- `arch_version="v1"`: Round-1 baseline (RepConv3x3 on S/P body only, 2D middle FiLM, bilinear skip, LeakyReLU)
- `arch_version="v2"`: Zero-deployment-overhead V2 upgrade (Idea #003, #004, #005, #011, #014):
    * 5-branch SeqECBRepConv2d covering head, ALL body blocks (including Client-L), and tail
    * Catmull-Rom bicubic global skip + per-layer learnable channel PReLU
    * Modulo-8 DCT block-phase periodic bias in feature space
    * Collision-free 5D segment-level prior [qp_norm, codec_id, is_live_vbv, log_bpp_norm, has_prior]
      with CPU pre-foldable per-layer affine absorption (`bake_segment_prior`) for 0.00 shader FiLM MACs
    * Optional YGuidedChromaHead for 270p YUV420 chroma de-bleeding (<0.20 GMACs)
"""

from __future__ import annotations

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

V1_PRIOR_DIM = 2
V2_PRIOR_DIM = 5


class RepConv3x3(nn.Module):
    """V1 multi-branch linear block (Conv3x3 + Conv1x1 + Identity + Fixed Laplacian)."""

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
        w[:, :, 1:2, 1:2] += self.conv1x1.weight.data
        b += self.conv1x1.bias.data
        idx = torch.arange(self.channels, device=w.device)
        w[idx, idx, 1, 1] += 1.0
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


class SeqECBRepConv2d(nn.Module):
    """V2 Five-Branch Sequential-Parallel Reparameterized 3x3 Block (Idea #004).

    Branches during training (no nonlinearity inside):
      1. Standard 3x3 conv (in_ch -> out_ch)
      2. Sequential rank-expanded conv: 1x1(in_ch -> mid_ch, bias=False) -> 3x3(mid_ch -> out_ch)
      3. Cross-channel 1x1 conv (in_ch -> out_ch)
      4. Directional coding-boundary priors: 1x1(in_ch -> out_ch, bias=False) -> Fixed Depthwise Sobel-X / Sobel-Y
      5. Identity + Depthwise Laplacian residual (enabled when in_ch == out_ch)

    Algebraically folds with exact zero boundary error into one Conv2d(in_ch, out_ch, 3, padding=1, bias=True).
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        expand_ratio: int = 2,
        zero_init_out: bool = False,
        deploy: bool = False,
    ):
        super().__init__()
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.has_identity = self.in_ch == self.out_ch
        self.deploy = bool(deploy)

        if self.deploy:
            self.reparam_conv = nn.Conv2d(self.in_ch, self.out_ch, kernel_size=3, padding=1, bias=True)
            return

        mid_ch = max(self.out_ch, int(round(max(self.in_ch, self.out_ch) * expand_ratio)))

        # Branch 1: standard 3x3
        self.conv3x3 = nn.Conv2d(self.in_ch, self.out_ch, kernel_size=3, padding=1, bias=True)

        # Branch 2: sequential linear expansion (bias=False on inner 1x1 ensures 0 padding error)
        self.expand_1x1 = nn.Conv2d(self.in_ch, mid_ch, kernel_size=1, padding=0, bias=False)
        self.expand_3x3 = nn.Conv2d(mid_ch, self.out_ch, kernel_size=3, padding=1, bias=True)

        # Branch 3: 1x1 mix
        self.conv1x1 = nn.Conv2d(self.in_ch, self.out_ch, kernel_size=1, padding=0, bias=True)

        # Branch 4: directional horizontal/vertical block-boundary Sobel branches (bias=False on 1x1)
        self.sobel_x_1x1 = nn.Conv2d(self.in_ch, self.out_ch, kernel_size=1, padding=0, bias=False)
        self.sobel_y_1x1 = nn.Conv2d(self.in_ch, self.out_ch, kernel_size=1, padding=0, bias=False)
        sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) * 0.25
        sy = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32) * 0.25
        self.register_buffer("sobel_x_kernel", sx.view(1, 1, 3, 3))
        self.register_buffer("sobel_y_kernel", sy.view(1, 1, 3, 3))

        # Branch 5: identity + learnable depthwise Laplacian when channels match
        if self.has_identity:
            lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
            self.register_buffer("lap_kernel", lap.view(1, 1, 3, 3))
            self.lap_scale = nn.Parameter(torch.zeros(self.out_ch, 1, 1, 1))

        if zero_init_out:
            nn.init.normal_(self.conv3x3.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.conv3x3.bias)
            nn.init.zeros_(self.expand_3x3.weight)
            nn.init.zeros_(self.expand_3x3.bias)
            nn.init.zeros_(self.conv1x1.weight)
            nn.init.zeros_(self.conv1x1.bias)
            nn.init.zeros_(self.sobel_x_1x1.weight)
            nn.init.zeros_(self.sobel_y_1x1.weight)

    def _compute_equivalent_weight_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.deploy:
            return self.reparam_conv.weight, self.reparam_conv.bias

        # Branch 1
        w = self.conv3x3.weight.clone()
        b = self.conv3x3.bias.clone()

        # Branch 2: W_seq[o, i, h, w] = sum_m W_3x3[o, m, h, w] * W_1x1[m, i, 0, 0]
        w_seq = torch.einsum("omhw,mi->oihw", self.expand_3x3.weight, self.expand_1x1.weight[:, :, 0, 0])
        w = w + w_seq
        b = b + self.expand_3x3.bias

        # Branch 3: 1x1 folded into 3x3 center
        w_center = F.pad(self.conv1x1.weight, (1, 1, 1, 1))
        w = w + w_center
        b = b + self.conv1x1.bias

        # Branch 4: depthwise Sobel-X and Sobel-Y composed with bias-free 1x1
        w = w + self.sobel_x_1x1.weight * self.sobel_x_kernel
        w = w + self.sobel_y_1x1.weight * self.sobel_y_kernel

        # Branch 5: identity + Laplacian
        if self.has_identity:
            idx = torch.arange(self.out_ch, device=w.device)
            eye = torch.zeros_like(w)
            eye[idx, idx, 1, 1] = 1.0
            lap_w = torch.zeros_like(w)
            lap_w[idx, idx, :, :] = (self.lap_kernel.expand(self.out_ch, 1, 3, 3) * self.lap_scale).squeeze(1)
            w = w + eye + lap_w

        return w, b

    def equivalent_weight_l2(self) -> torch.Tensor:
        """Differentiable L2 norm on equivalent folded weights (Idea #019 stability regularizer)."""
        w, _ = self._compute_equivalent_weight_bias()
        return (w * w).mean()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.reparam_conv(x)

        out = self.conv3x3(x)
        out = out + self.expand_3x3(self.expand_1x1(x))
        out = out + self.conv1x1(x)
        out = out + F.conv2d(
            self.sobel_x_1x1(x),
            self.sobel_x_kernel.expand(self.out_ch, 1, 3, 3),
            bias=None,
            padding=1,
            groups=self.out_ch,
        )
        out = out + F.conv2d(
            self.sobel_y_1x1(x),
            self.sobel_y_kernel.expand(self.out_ch, 1, 3, 3),
            bias=None,
            padding=1,
            groups=self.out_ch,
        )
        if self.has_identity:
            w_lap = self.lap_kernel.expand(self.out_ch, 1, 3, 3) * self.lap_scale
            out = out + x + F.conv2d(x, w_lap, bias=None, padding=1, groups=self.out_ch)
        return out

    @torch.no_grad()
    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        w, b = self._compute_equivalent_weight_bias()
        return w.detach().clone(), b.detach().clone()

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        w, b = self.get_equivalent_kernel_bias()
        self.reparam_conv = nn.Conv2d(self.in_ch, self.out_ch, kernel_size=3, padding=1, bias=True).to(w.device, w.dtype)
        self.reparam_conv.weight.data.copy_(w)
        self.reparam_conv.bias.data.copy_(b)
        for attr in (
            "conv3x3",
            "expand_1x1",
            "expand_3x3",
            "conv1x1",
            "sobel_x_1x1",
            "sobel_y_1x1",
            "sobel_x_kernel",
            "sobel_y_kernel",
            "lap_kernel",
            "lap_scale",
        ):
            if hasattr(self, attr):
                delattr(self, attr)
        self.deploy = True


class FiLMConditioner(nn.Module):
    """V1 middle-stage FiLM mapper [segment_qp_norm, codec_id] (B, 2) -> (gamma, beta)."""

    def __init__(self, channels: int, prior_dim: int = V1_PRIOR_DIM):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(prior_dim, 16),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(16, channels * 2),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.channels = channels

    def forward(self, feat: torch.Tensor, prior: torch.Tensor | None) -> torch.Tensor:
        if prior is None:
            return feat
        gb = self.mlp(prior).view(feat.shape[0], self.channels * 2, 1, 1)
        gamma, beta = gb[:, : self.channels], gb[:, self.channels :]
        return feat * (1.0 + gamma) + beta


class PreFoldablePriorModulator(nn.Module):
    """V2 Segment-Level All-Layer Prior Modulator (Idea #003).

    Predicts per-layer (gamma_l, beta_l) for head + all body blocks from 5D segment prior:
      prior = [qp_norm, codec_id, is_live_vbv, log_bpp_norm, has_prior].
    During deployment, these scalars are folded once per 2-second segment on CPU directly into
    each deployed Conv3x3 weight & bias (and head phase_bias), leaving 0.00 GPU FiLM MACs/frame.
    """

    def __init__(self, channels: int, num_layers: int, prior_dim: int = V2_PRIOR_DIM):
        super().__init__()
        self.channels = int(channels)
        self.num_layers = int(num_layers)
        self.prior_dim = int(prior_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.prior_dim, 24),
            nn.SiLU(inplace=True),
            nn.Linear(24, self.num_layers * self.channels * 2),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def predict_params(self, prior: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = prior.shape[0]
        raw = self.mlp(prior).view(b, self.num_layers, 2, self.channels)
        return raw[:, :, 0, :], raw[:, :, 1, :]


class YGuidedChromaHead(nn.Module):
    """Optional <0.20 GMACs 270p Luma-Guided Chroma Refinement Head for YUV420 540p->1080p (Idea #011).

    In 540p YUV420, U/V planes are 480x270 — exact 1:1 grid aligned with PixelUnshuffle(2) luma features.
    """

    def __init__(self, y_feat_ch: int = 28, chroma_ch: int = 16):
        super().__init__()
        self.fuse = nn.Conv2d(2 + y_feat_ch, chroma_ch, kernel_size=1, padding=0, bias=True)
        self.dw = nn.Conv2d(chroma_ch, chroma_ch, kernel_size=3, padding=1, groups=chroma_ch, bias=True)
        self.pw = nn.Conv2d(chroma_ch, chroma_ch, kernel_size=1, padding=0, bias=True)
        self.act = nn.PReLU(chroma_ch, init=0.1)
        self.out_conv = nn.Conv2d(chroma_ch, 2 * 4, kernel_size=3, padding=1, bias=True)
        nn.init.normal_(self.out_conv.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.out_conv.bias)
        self.shuffle = nn.PixelShuffle(2)

    def forward(self, uv_270: torch.Tensor, y_feat_270: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(uv_270, scale_factor=2.0, mode="bicubic", align_corners=False)
        h = self.act(self.fuse(torch.cat([uv_270, y_feat_270], dim=1)))
        h = self.act(self.pw(self.dw(h)))
        res = self.shuffle(self.out_conv(h))
        return (base + res).clamp(0.0, 1.0)


class ClientSRNet(nn.Module):
    """Unified Client-L / Client-S / Client-P super-resolution network (v1 & v2)."""

    def __init__(
        self,
        tier: str = "S",
        scale: float = 2.0,
        use_prior: bool = True,
        use_rep: bool = True,
        deploy: bool = False,
        arch_version: str = "v2",
    ):
        super().__init__()
        self.tier = tier.upper()
        self.scale = float(scale)
        self.use_prior = bool(use_prior)
        self.use_rep = bool(use_rep)
        self.deploy = bool(deploy)
        self.arch_version = str(arch_version).lower()
        if self.arch_version not in ("v1", "v2"):
            raise ValueError(f"Unsupported arch_version={arch_version}; expected 'v1' or 'v2'")
        self.prior_dim = V1_PRIOR_DIM if self.arch_version == "v1" else V2_PRIOR_DIM

        if abs(self.scale - 2.0) < 1e-4:
            if self.tier == "L":
                self.unshuffle_factor = 2
                self.shuffle_factor = 4
                channels = 16
                num_body = 4
                v1_rep = False
            elif self.tier == "S":
                self.unshuffle_factor = 2
                self.shuffle_factor = 4
                channels = 28
                num_body = 5
                v1_rep = use_rep
            elif self.tier == "P":
                self.unshuffle_factor = 1
                self.shuffle_factor = 2
                channels = 32
                num_body = 6
                v1_rep = use_rep
            else:
                raise ValueError(f"Unknown tier: {tier}")
        elif abs(self.scale - 1.5) < 1e-4:
            self.unshuffle_factor = 2
            self.shuffle_factor = 3
            if self.tier == "L":
                channels, num_body, v1_rep = 16, 4, False
            elif self.tier == "S":
                channels, num_body, v1_rep = 24, 5, use_rep
            elif self.tier == "P":
                channels, num_body, v1_rep = 32, 6, use_rep
            else:
                raise ValueError(f"Unknown tier: {tier}")
        else:
            raise ValueError(f"Unsupported scale {scale}; expected 2.0 or 1.5")

        in_ch = self.unshuffle_factor * self.unshuffle_factor
        out_ch = self.shuffle_factor * self.shuffle_factor
        self.channels = channels
        self.num_body = num_body
        self.unshuffle = nn.PixelUnshuffle(self.unshuffle_factor) if self.unshuffle_factor > 1 else nn.Identity()
        self.shuffle = nn.PixelShuffle(self.shuffle_factor)

        if self.arch_version == "v1":
            self.head = nn.Conv2d(in_ch, channels, kernel_size=3, padding=1, bias=True)
            self.act = nn.LeakyReLU(0.1, inplace=True)
            blocks = [
                RepConv3x3(channels, use_laplacian=True, deploy=deploy)
                if v1_rep
                else nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
                for _ in range(num_body)
            ]
            self.body = nn.ModuleList(blocks)
            self.film = FiLMConditioner(channels, prior_dim=V1_PRIOR_DIM) if self.use_prior else None
            self.tail = nn.Conv2d(channels, out_ch, kernel_size=3, padding=1, bias=True)
            nn.init.normal_(self.tail.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.tail.bias)
            return

        # === V2 Architecture (Idea #003, #004, #005, #014) ===
        self.skip_mode = "bicubic"
        self.head = SeqECBRepConv2d(in_ch, channels, expand_ratio=2, zero_init_out=False, deploy=deploy)
        self.act_head = nn.PReLU(channels, init=0.1)

        self.phase_period = 8 // self.unshuffle_factor  # 4 for 270p (L/S), 8 for 540p (P)
        self.phase_bias = nn.Parameter(torch.zeros(1, channels, self.phase_period, self.phase_period))

        self.body = nn.ModuleList(
            [
                SeqECBRepConv2d(channels, channels, expand_ratio=2, zero_init_out=False, deploy=deploy)
                if use_rep
                else nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
                for _ in range(num_body)
            ]
        )
        self.body_acts = nn.ModuleList([nn.PReLU(channels, init=0.1) for _ in range(num_body)])
        self.prior_mod = PreFoldablePriorModulator(channels, 1 + num_body, prior_dim=V2_PRIOR_DIM) if self.use_prior else None
        self.tail = SeqECBRepConv2d(channels, out_ch, expand_ratio=2, zero_init_out=True, deploy=deploy)

    def _tiled_phase_bias(self, h: int, w: int) -> torch.Tensor:
        p = self.phase_period
        rep_h = (h + p - 1) // p
        rep_w = (w + p - 1) // p
        return self.phase_bias.repeat(1, 1, rep_h, rep_w)[:, :, :h, :w]

    def forward(self, x: torch.Tensor, prior: torch.Tensor | None = None) -> torch.Tensor:
        out_h = int(round(x.shape[-2] * self.scale))
        out_w = int(round(x.shape[-1] * self.scale))

        if self.arch_version == "v1":
            base = F.interpolate(x, size=(out_h, out_w), mode="bilinear", align_corners=False)
            feat = self.act(self.head(self.unshuffle(x)))
            for idx, blk in enumerate(self.body):
                feat = self.act(blk(feat))
                if self.film is not None and idx == len(self.body) // 2:
                    feat = self.film(feat, prior)
            res = self.shuffle(self.tail(feat))
            return (base + res).clamp(0.0, 1.0)

        base = F.interpolate(x, size=(out_h, out_w), mode="bicubic", align_corners=False)
        gammas = betas = None
        if self.prior_mod is not None and prior is not None:
            gammas, betas = self.prior_mod.predict_params(prior)

        feat = self.head(self.unshuffle(x))
        feat = feat + self._tiled_phase_bias(feat.shape[-2], feat.shape[-1])
        if gammas is not None and betas is not None:
            feat = feat * (1.0 + gammas[:, 0].unsqueeze(-1).unsqueeze(-1)) + betas[:, 0].unsqueeze(-1).unsqueeze(-1)
        feat = self.act_head(feat)

        for idx, (blk, act) in enumerate(zip(self.body, self.body_acts)):
            feat = blk(feat)
            if gammas is not None and betas is not None:
                l_idx = idx + 1
                feat = feat * (1.0 + gammas[:, l_idx].unsqueeze(-1).unsqueeze(-1)) + betas[:, l_idx].unsqueeze(-1).unsqueeze(-1)
            feat = act(feat)

        res = self.shuffle(self.tail(feat))
        return (base + res).clamp(0.0, 1.0)

    def equivalent_kernel_l2_reg(self) -> torch.Tensor:
        """Compute L2 norm across equivalent deployable Conv2d kernels (Idea #019)."""
        if self.arch_version == "v1":
            return torch.zeros((), device=next(self.parameters()).device)
        regs = [self.head.equivalent_weight_l2(), self.tail.equivalent_weight_l2()]
        for blk in self.body:
            if isinstance(blk, SeqECBRepConv2d):
                regs.append(blk.equivalent_weight_l2())
        return sum(regs) / max(1, len(regs))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if isinstance(self.head, (RepConv3x3, SeqECBRepConv2d)):
            self.head.switch_to_deploy()
        for blk in self.body:
            if isinstance(blk, (RepConv3x3, SeqECBRepConv2d)):
                blk.switch_to_deploy()
        if hasattr(self, "tail") and isinstance(self.tail, (RepConv3x3, SeqECBRepConv2d)):
            self.tail.switch_to_deploy()
        self.deploy = True

    @torch.no_grad()
    def bake_segment_prior(self, prior_1d: torch.Tensor) -> "ClientSRNet":
        """Pre-fold a 2s-segment 5D prior vector directly into deployed Conv3x3 weights on CPU.

        Returns a self-contained static deploy copy with `use_prior=False` (0.00 GPU FiLM MACs/frame).
        """
        if self.arch_version != "v2":
            raise NotImplementedError("bake_segment_prior is supported for arch_version='v2' only")
        if prior_1d.ndim == 1:
            prior_1d = prior_1d.unsqueeze(0)

        baked = copy.deepcopy(self)
        baked.eval()
        baked.switch_to_deploy()

        if baked.prior_mod is not None:
            gammas, betas = baked.prior_mod.predict_params(prior_1d.to(baked.phase_bias.device, baked.phase_bias.dtype))
            g0 = gammas[0, 0]
            b0 = betas[0, 0]
            s0 = (1.0 + g0).view(-1, 1, 1, 1)
            baked.head.reparam_conv.weight.data.mul_(s0)
            baked.head.reparam_conv.bias.data.mul_(1.0 + g0).add_(b0)
            baked.phase_bias.data.mul_((1.0 + g0).view(1, -1, 1, 1))

            for idx, blk in enumerate(baked.body):
                g_l = gammas[0, idx + 1]
                b_l = betas[0, idx + 1]
                s_l = (1.0 + g_l).view(-1, 1, 1, 1)
                blk.reparam_conv.weight.data.mul_(s_l)
                blk.reparam_conv.bias.data.mul_(1.0 + g_l).add_(b_l)

            baked.prior_mod = None
        baked.use_prior = False
        return baked


def build_client_model(
    tier: str = "S",
    scale: float = 2.0,
    use_prior: bool = True,
    arch_version: str = "v2",
) -> ClientSRNet:
    return ClientSRNet(
        tier=tier,
        scale=scale,
        use_prior=use_prior,
        use_rep=True,
        deploy=False,
        arch_version=arch_version,
    )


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
    prior_dim = int(getattr(model, "prior_dim", V1_PRIOR_DIM))
    dummy = torch.zeros(1, 1, input_h, input_w, device=device, dtype=dtype)
    with torch.no_grad():
        try:
            model(dummy, torch.zeros(1, prior_dim, device=device, dtype=dtype))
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
