"""Stage 3 & Stage 4 Losses and Two-Stage Confidence-Weighted Distillation.

Includes V1 and V2 (Idea #007, #008, #015) losses:
- Phase A fidelity: CharbonnierLoss + FFTFreqLoss + WaveletHFDistillLoss
- Phase B/C perceptual & anti-halo: AsymmetricAntiHaloEdgeLoss + FP32 MultiScaleStructureLoss
- Multi-hop B-frame temporal consistency: OcclusionTemporalLoss + MultiHopTemporalLoss (dt=1, dt=2, accel)
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.eval_protocol.metrics import warp_tensor


class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-4):
        super().__init__()
        self.eps2 = eps * eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((pred - target) ** 2 + self.eps2).mean()


class FFTFreqLoss(nn.Module):
    """2D FFT amplitude spectrum L1 loss for crisp high-frequency recovery."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            pf = torch.fft.rfft2(pred.float(), norm="ortho")
            tf = torch.fft.rfft2(target.float(), norm="ortho")
            return F.l1_loss(torch.abs(pf), torch.abs(tf))


class EdgeGradientLoss(nn.Module):
    """V1 symmetric finite-difference spatial gradient L1 loss."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pdx = pred[..., :, 1:] - pred[..., :, :-1]
        tdx = target[..., :, 1:] - target[..., :, :-1]
        pdy = pred[..., 1:, :] - pred[..., :-1, :]
        tdy = target[..., 1:, :] - target[..., :-1, :]
        return 0.5 * (F.l1_loss(pdx, tdx) + F.l1_loss(pdy, tdy))


class AsymmetricAntiHaloEdgeLoss(nn.Module):
    """V2 Asymmetric Anti-Halo Edge Loss aligned with VMAF-NEG ADM2 (Idea #008).

    Penalizes edge overshoot/ringing (`|grad(pred)| > |grad(gt)| + margin`) at `overshoot_weight`
    (default 2.0x) while keeping 1.0x penalty on undersharpened regions.
    """

    def __init__(self, overshoot_weight: float = 2.0, margin: float = 0.008):
        super().__init__()
        self.overshoot_weight = float(overshoot_weight)
        self.margin = float(margin)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.float()
        t = target.float()
        pdx = p[..., :, 1:] - p[..., :, :-1]
        tdx = t[..., :, 1:] - t[..., :, :-1]
        pdy = p[..., 1:, :] - p[..., :-1, :]
        tdy = t[..., 1:, :] - t[..., :-1, :]

        wx = torch.where(pdx.abs() > (tdx.abs() + self.margin), self.overshoot_weight, 1.0)
        wy = torch.where(pdy.abs() > (tdy.abs() + self.margin), self.overshoot_weight, 1.0)
        lx = (wx * (pdx - tdx).abs()).mean()
        ly = (wy * (pdy - tdy).abs()).mean()
        return 0.5 * (lx + ly)


class MultiScaleStructureLoss(nn.Module):
    """Strict-FP32 3-scale local structural covariance loss (1 - MS-SSIM_Y, Idea #008)."""

    def __init__(self, weights: Sequence[float] = (0.5, 0.3, 0.2), win_size: int = 7):
        super().__init__()
        self.weights = list(weights)
        self.win_size = int(win_size)
        self.c1 = 0.01 ** 2
        self.c2 = 0.03 ** 2

    def _ssim_scale(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        pad = self.win_size // 2
        mu_x = F.avg_pool2d(x, self.win_size, stride=1, padding=pad)
        mu_y = F.avg_pool2d(y, self.win_size, stride=1, padding=pad)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sig_x2 = F.avg_pool2d(x * x, self.win_size, stride=1, padding=pad) - mu_x2
        sig_y2 = F.avg_pool2d(y * y, self.win_size, stride=1, padding=pad) - mu_y2
        sig_xy = F.avg_pool2d(x * y, self.win_size, stride=1, padding=pad) - mu_xy
        sig_x2 = sig_x2.clamp(min=0.0)
        sig_y2 = sig_y2.clamp(min=0.0)
        num = (2.0 * mu_xy + self.c1) * (2.0 * sig_xy + self.c2)
        den = (mu_x2 + mu_y2 + self.c1) * (sig_x2 + sig_y2 + self.c2)
        ssim = num / den.clamp(min=1e-8)
        return ssim.mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            x = pred.float()
            y = target.float()
            if x.ndim == 5:
                x = x.flatten(0, 1)
                y = y.flatten(0, 1)
            total_w = 0.0
            ssim_acc = x.new_zeros(())
            for w in self.weights:
                if x.shape[-2] < self.win_size or x.shape[-1] < self.win_size:
                    break
                ssim_acc = ssim_acc + float(w) * self._ssim_scale(x, y)
                total_w += float(w)
                x = F.avg_pool2d(x, kernel_size=2, stride=2)
                y = F.avg_pool2d(y, kernel_size=2, stride=2)
            if total_w <= 0.0:
                return x.new_zeros(())
            return (1.0 - (ssim_acc / total_w)).clamp(min=0.0)


class WaveletHFDistillLoss(nn.Module):
    """2x2 Haar Wavelet High-Frequency Decoupled Confidence Distillation (Idea #007).

    Focuses teacher distillation on deterministic high-frequency edges (LH, HL, HH)
    while keeping low-frequency LL lightly weighted to avoid teacher brightness bias.
    """

    def __init__(self, alpha: float = 15.0, ll_weight: float = 0.15, hf_weight: float = 1.0):
        super().__init__()
        self.alpha = float(alpha)
        self.ll_weight = float(ll_weight)
        self.hf_weight = float(hf_weight)
        filters = torch.tensor(
            [
                [[[0.5, 0.5], [0.5, 0.5]]],
                [[[0.5, 0.5], [-0.5, -0.5]]],
                [[[0.5, -0.5], [0.5, -0.5]]],
                [[[0.5, -0.5], [-0.5, 0.5]]],
            ],
            dtype=torch.float32,
        )
        self.register_buffer("haar_filters", filters)

    def _dwt2(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 5:
            x = x.flatten(0, 1)
        h, w = x.shape[-2], x.shape[-1]
        eh, ew = h - (h % 2), w - (w % 2)
        x = x[..., :eh, :ew].float()
        flt = self.haar_filters.to(device=x.device, dtype=torch.float32)
        return F.conv2d(x, flt, stride=2, padding=0)

    def forward(
        self,
        student: torch.Tensor,
        teacher: torch.Tensor,
        gt: torch.Tensor,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            s_sub = self._dwt2(student)
            t_sub = self._dwt2(teacher)
            g_sub = self._dwt2(gt)
            with torch.no_grad():
                conf = torch.exp(-self.alpha * (t_sub - g_sub).abs()).clamp(0.05, 1.0)
            diff = conf * (s_sub - t_sub).abs()
            loss_ll = diff[:, 0:1].mean()
            loss_hf = diff[:, 1:4].mean()
            return self.ll_weight * loss_ll + self.hf_weight * loss_hf


class OcclusionTemporalLoss(nn.Module):
    """Occlusion-masked relative temporal warping loss (Section 4.3):

    L_temporal = mean(M_valid * |(pred_t - Warp(pred_{t-1}, F)) - (gt_t - Warp(gt_{t-1}, F))|)
    """

    def forward(
        self,
        pred_curr: torch.Tensor,
        pred_prev: torch.Tensor,
        gt_curr: torch.Tensor,
        gt_prev: torch.Tensor,
        flow_curr_to_prev: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        warped_pred = warp_tensor(pred_prev.float(), flow_curr_to_prev.float())
        warped_gt = warp_tensor(gt_prev.float(), flow_curr_to_prev.float())
        diff = (pred_curr.float() - warped_pred) - (gt_curr.float() - warped_gt)
        denom = valid_mask.float().sum().clamp(min=1.0)
        return (valid_mask.float() * diff.abs()).sum() / denom


class MultiHopTemporalLoss(nn.Module):
    """Multi-hop RAFT temporal consistency + 2nd-order motion acceleration loss (Idea #015).

    Suppresses both 1-frame flicker (dt=1) and B-frame pyramid low-frequency pumping (dt=2 + accel).
    """

    def __init__(self, hop2_weight: float = 0.5, accel_weight: float = 0.25):
        super().__init__()
        self.hop2_weight = float(hop2_weight)
        self.accel_weight = float(accel_weight)

    def forward(
        self,
        preds: Sequence[torch.Tensor],
        gt_seq: torch.Tensor,
        flows: torch.Tensor,
        valid_masks: torch.Tensor,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            t_len = len(preds)
            if t_len < 2:
                return gt_seq.new_zeros((), dtype=torch.float32)

            p_f = [p.float() for p in preds]
            g_f = gt_seq.float()
            fl_f = flows.float()
            mk_f = valid_masks.float()

            w1_preds: list[torch.Tensor] = []
            w1_gts: list[torch.Tensor] = []
            hop1_loss = p_f[0].new_zeros(())
            for i in range(1, t_len):
                f1 = fl_f[:, i - 1]
                m1 = mk_f[:, i - 1]
                wp = warp_tensor(p_f[i - 1], f1)
                wg = warp_tensor(g_f[:, i - 1], f1)
                w1_preds.append(wp)
                w1_gts.append(wg)
                diff1 = (p_f[i] - wp) - (g_f[:, i] - wg)
                hop1_loss = hop1_loss + (m1 * diff1.abs()).sum() / m1.sum().clamp(min=1.0)
            hop1_loss = hop1_loss / max(1, t_len - 1)

            if t_len < 3 or (self.hop2_weight <= 0.0 and self.accel_weight <= 0.0):
                return hop1_loss

            hop2_loss = p_f[0].new_zeros(())
            accel_loss = p_f[0].new_zeros(())
            num_h2 = max(1, t_len - 2)
            for i in range(2, t_len):
                f_curr_prev = fl_f[:, i - 1]
                f_prev_prev2 = fl_f[:, i - 2]
                m_curr = mk_f[:, i - 1]
                m_prev = mk_f[:, i - 2]

                f2 = f_curr_prev + warp_tensor(f_prev_prev2, f_curr_prev)
                m2 = ((m_curr * warp_tensor(m_prev, f_curr_prev)) > 0.5).float()
                denom2 = m2.sum().clamp(min=1.0)

                w2_p = warp_tensor(p_f[i - 2], f2)
                w2_g = warp_tensor(g_f[:, i - 2], f2)
                diff2 = (p_f[i] - w2_p) - (g_f[:, i] - w2_g)
                hop2_loss = hop2_loss + (m2 * diff2.abs()).sum() / denom2

                w1_p = w1_preds[i - 1]
                w1_g = w1_gts[i - 1]
                accel_diff = (p_f[i] - 2.0 * w1_p + w2_p) - (g_f[:, i] - 2.0 * w1_g + w2_g)
                accel_loss = accel_loss + (m2 * accel_diff.abs()).sum() / denom2

            return hop1_loss + self.hop2_weight * (hop2_loss / num_h2) + self.accel_weight * (accel_loss / num_h2)


class ConfidenceWeightedDistillLoss(nn.Module):
    """Distill from teacher output while downweighting pixels where teacher diverges from GT."""

    def __init__(self, alpha: float = 15.0):
        super().__init__()
        self.alpha = alpha

    def forward(
        self,
        student: torch.Tensor,
        teacher: torch.Tensor,
        gt: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            teacher_err = (teacher - gt).abs()
            conf = torch.exp(-self.alpha * teacher_err).clamp(0.05, 1.0)
        return (conf * (student - teacher).abs()).mean()
