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

    def __init__(self, hop2_weight: float = 0.5, accel_weight: float = 0.25, hop4_weight: float = 0.0, photometric_gate: bool = False):
        super().__init__()
        self.hop2_weight = float(hop2_weight)
        self.accel_weight = float(accel_weight)
        self.hop4_weight = float(hop4_weight)
        self.photometric_gate = bool(photometric_gate)

    def forward(
        self,
        preds: Sequence[torch.Tensor],
        gt_seq: torch.Tensor,
        flows: torch.Tensor,
        valid_masks: torch.Tensor,
        teacher_seq: torch.Tensor | None = None,
        prior: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            t_len = len(preds)
            if t_len < 2:
                return gt_seq.new_zeros((), dtype=torch.float32)

            p_f = [p.float() for p in preds]
            g_f = gt_seq.float()
            # Optional soft temporal trajectory blend with multi-frame teacher on high-QP streams (Idea #309.2)
            if teacher_seq is not None:
                t_f = teacher_seq.float().detach()
                if prior is not None:
                    qp_norm = prior[:, 0].float().clamp(0.0, 1.0).view(-1, 1, 1, 1, 1)
                    alpha_t = ((qp_norm - 0.50) / 0.30).clamp(0.0, 0.5)
                else:
                    alpha_t = 0.25
                g_ref = (1.0 - alpha_t) * g_f + alpha_t * t_f
            else:
                g_ref = g_f
            fl_f = flows.float()
            mk_f = valid_masks.float()

            w1_preds: list[torch.Tensor] = []
            w1_gts: list[torch.Tensor] = []
            hop1_loss = p_f[0].new_zeros(())
            for i in range(1, t_len):
                f1 = fl_f[:, i - 1]
                m1 = mk_f[:, i - 1]
                wp = warp_tensor(p_f[i - 1], f1)
                wg_true = warp_tensor(g_f[:, i - 1], f1)
                wg_ref = warp_tensor(g_ref[:, i - 1], f1) if teacher_seq is not None else wg_true
                if self.photometric_gate:
                    with torch.no_grad():
                        c_gate = torch.exp(-20.0 * (g_f[:, i] - wg_true).abs()).clamp(0.05, 1.0)
                    m1 = m1 * c_gate
                w1_preds.append(wp)
                w1_gts.append(wg_ref)
                diff1 = (p_f[i] - wp) - (g_ref[:, i] - wg_ref)
                hop1_loss = hop1_loss + (m1 * diff1.abs()).sum() / m1.sum().clamp(min=1.0)
            hop1_loss = hop1_loss / max(1, t_len - 1)

            if t_len < 3 or (self.hop2_weight <= 0.0 and self.accel_weight <= 0.0 and self.hop4_weight <= 0.0):
                return hop1_loss

            hop2_loss = p_f[0].new_zeros(())
            accel_loss = p_f[0].new_zeros(())
            f2_list: list[torch.Tensor] = []
            m2_list: list[torch.Tensor] = []
            num_h2 = max(1, t_len - 2)
            for i in range(2, t_len):
                f_curr_prev = fl_f[:, i - 1]
                f_prev_prev2 = fl_f[:, i - 2]
                m_curr = mk_f[:, i - 1]
                m_prev = mk_f[:, i - 2]

                f2 = f_curr_prev + warp_tensor(f_prev_prev2, f_curr_prev)
                m2_raw = ((m_curr * warp_tensor(m_prev, f_curr_prev)) > 0.5).float()
                f2_list.append(f2)
                m2_list.append(m2_raw)

                w2_p = warp_tensor(p_f[i - 2], f2)
                w2_g_true = warp_tensor(g_f[:, i - 2], f2)
                w2_g = warp_tensor(g_ref[:, i - 2], f2) if teacher_seq is not None else w2_g_true
                if self.photometric_gate:
                    with torch.no_grad():
                        c2 = torch.exp(-20.0 * (g_f[:, i] - w2_g_true).abs()).clamp(0.05, 1.0)
                    m2 = m2_raw * c2
                else:
                    m2 = m2_raw
                denom2 = m2.sum().clamp(min=1.0)
                diff2 = (p_f[i] - w2_p) - (g_ref[:, i] - w2_g)
                hop2_loss = hop2_loss + (m2 * diff2.abs()).sum() / denom2

                w1_p = w1_preds[i - 1]
                w1_g = w1_gts[i - 1]
                accel_diff = (p_f[i] - 2.0 * w1_p + w2_p) - (g_ref[:, i] - 2.0 * w1_g + w2_g)
                accel_loss = accel_loss + (m2 * accel_diff.abs()).sum() / denom2

            total = hop1_loss + self.hop2_weight * (hop2_loss / num_h2) + self.accel_weight * (accel_loss / num_h2)

            if self.hop4_weight > 0.0 and t_len >= 5:
                hop4_loss = p_f[0].new_zeros(())
                num_h4 = max(1, t_len - 4)
                for i in range(4, t_len):
                    f2_curr = f2_list[i - 2]
                    f2_prev = f2_list[i - 4]
                    m2_curr = m2_list[i - 2]
                    m2_prev = m2_list[i - 4]
                    f4 = f2_curr + warp_tensor(f2_prev, f2_curr)
                    m4 = ((m2_curr * warp_tensor(m2_prev, f2_curr)) > 0.5).float()
                    w4_p = warp_tensor(p_f[i - 4], f4)
                    w4_g_true = warp_tensor(g_f[:, i - 4], f4)
                    w4_g = warp_tensor(g_ref[:, i - 4], f4) if teacher_seq is not None else w4_g_true
                    if self.photometric_gate:
                        with torch.no_grad():
                            c4 = torch.exp(-20.0 * (g_f[:, i] - w4_g_true).abs()).clamp(0.05, 1.0)
                        m4 = m4 * c4
                    diff4 = (p_f[i] - w4_p) - (g_ref[:, i] - w4_g)
                    hop4_loss = hop4_loss + (m4 * diff4.abs()).sum() / m4.sum().clamp(min=1.0)
                total = total + self.hop4_weight * (hop4_loss / num_h4)

            return total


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


class PhaseAwareFFTLoss(nn.Module):
    """Strict-FP32 Magnitude + Normalized Complex-Spectrum Phase FFT Loss (Idea #307.2)."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            pf = torch.fft.rfft2(pred.float(), norm="ortho")
            tf = torch.fft.rfft2(target.float(), norm="ortho")
            mag_p = torch.abs(pf)
            mag_t = torch.abs(tf)
            loss_mag = F.l1_loss(torch.log1p(mag_p), torch.log1p(mag_t))
            p_unit = pf / (mag_p + 1e-5)
            t_unit = tf / (mag_t + 1e-5)
            loss_phase = F.l1_loss(torch.view_as_real(p_unit), torch.view_as_real(t_unit))
            return 0.7 * loss_mag + 0.3 * loss_phase


class LaplacianGatedAntiHaloEdgeLoss(nn.Module):
    """Unbiased Anti-Halo Edge Loss (Idea #313.1):

    Applies `overshoot_weight` (2.0x) ONLY where edge overshoot coincides with either 2nd-order
    Laplacian sign reversal (Gibbs ringing) or local 3x3 extrema violation; keeps 1.0x symmetric
    regression on monotonic natural edges to eliminate the 33% quantile blur bias.
    """

    def __init__(self, overshoot_weight: float = 2.0, margin: float = 0.008):
        super().__init__()
        self.overshoot_weight = float(overshoot_weight)
        self.margin = float(margin)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.float()
        t = target.float()
        if p.ndim == 5:
            p = p.flatten(0, 1)
            t = t.flatten(0, 1)

        t_pad = F.pad(t, (1, 1, 1, 1), mode="replicate")
        p_pad = F.pad(p, (1, 1, 1, 1), mode="replicate")
        lap_t = 4.0 * t - (t_pad[..., :-2, 1:-1] + t_pad[..., 2:, 1:-1] + t_pad[..., 1:-1, :-2] + t_pad[..., 1:-1, 2:])
        lap_p = 4.0 * p - (p_pad[..., :-2, 1:-1] + p_pad[..., 2:, 1:-1] + p_pad[..., 1:-1, :-2] + p_pad[..., 1:-1, 2:])
        t_max = F.max_pool2d(t_pad, kernel_size=3, stride=1)
        t_min = -F.max_pool2d(-t_pad, kernel_size=3, stride=1)

        ring_pix = ((lap_p * lap_t) < -1e-5) | (p > t_max + 0.004) | (p < t_min - 0.004)

        pdx = p[..., :, 1:] - p[..., :, :-1]
        tdx = t[..., :, 1:] - t[..., :, :-1]
        pdy = p[..., 1:, :] - p[..., :-1, :]
        tdy = t[..., 1:, :] - t[..., :-1, :]

        rx = ring_pix[..., :, 1:] | ring_pix[..., :, :-1]
        ry = ring_pix[..., 1:, :] | ring_pix[..., :-1, :]
        wx = torch.where((pdx.abs() > (tdx.abs() + self.margin)) & rx, self.overshoot_weight, 1.0)
        wy = torch.where((pdy.abs() > (tdy.abs() + self.margin)) & ry, self.overshoot_weight, 1.0)
        lx = (wx * (pdx - tdx).abs()).mean()
        ly = (wy * (pdy - tdy).abs()).mean()
        return 0.5 * (lx + ly)


class DifferentiableVIFNegLoss(nn.Module):
    """Strict-FP32 4-scale Gaussian-pyramid Differentiable VIF-NEG Loss (Idea #307.1).

    Models VMAF v0.6.1 NEG (`enhn_gain_limit = 1.0`): clamps local signal gain g_neg = clamp(g, 0, 1)
    while penalizing uncaptured overshoot energy Var(Y - g_neg * X) in the denominator.
    """

    def __init__(
        self,
        scale_weights: Sequence[float] = (0.35, 0.30, 0.20, 0.15),
        sigma_n2: float = 2.0 / (255.0 * 255.0),
    ):
        super().__init__()
        self.scale_weights = [float(w) for w in scale_weights]
        self.sigma_n2 = float(sigma_n2)

        def _gauss_1d(k: int, sigma: float) -> torch.Tensor:
            coords = torch.arange(k, dtype=torch.float32) - (k - 1) * 0.5
            g = torch.exp(-0.5 * (coords / sigma) ** 2)
            return g / g.sum()

        k9 = _gauss_1d(9, 1.5)
        w2d = torch.outer(k9, k9).view(1, 1, 9, 9)
        self.register_buffer("gauss_win", w2d)

    def _blur(self, x: torch.Tensor) -> torch.Tensor:
        w = self.gauss_win.to(device=x.device, dtype=torch.float32)
        xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
        return F.conv2d(xp, w)

    def _vif_scale(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        x = target
        y = pred
        mu_x = self._blur(x)
        mu_y = self._blur(y)
        sx2 = (self._blur(x * x) - mu_x * mu_x).clamp(min=0.0)
        sy2 = (self._blur(y * y) - mu_y * mu_y).clamp(min=0.0)
        sxy = self._blur(x * y) - mu_x * mu_y

        g = sxy / (sx2 + 1e-7)
        g = torch.where(sx2 < 1e-7, torch.zeros_like(g), g)
        g_neg = g.clamp(0.0, 1.0)
        sv2 = (sy2 - 2.0 * g_neg * sxy + (g_neg * g_neg) * sx2).clamp(min=0.0)

        sn2 = self.sigma_n2
        num = torch.log2(1.0 + (g_neg * g_neg) * sx2 / (sv2 + sn2)).sum(dim=(-2, -1))
        den = torch.log2(1.0 + sx2 / sn2).sum(dim=(-2, -1))
        vif = torch.where(den > 1e-4, num / den.clamp(min=1e-4), torch.ones_like(num))
        return vif.clamp(0.0, 1.0).mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            y = pred.float()
            x = target.float()
            if y.ndim == 5:
                y = y.flatten(0, 1)
                x = x.flatten(0, 1)
            acc = y.new_zeros(())
            tw = 0.0
            for w in self.scale_weights:
                if y.shape[-2] < 9 or y.shape[-1] < 9:
                    break
                acc = acc + w * self._vif_scale(y, x)
                tw += w
                y = F.avg_pool2d(y, kernel_size=2, stride=2)
                x = F.avg_pool2d(x, kernel_size=2, stride=2)
            if tw <= 0.0:
                return y.new_zeros(())
            return (1.0 - (acc / tw)).clamp(min=0.0)


class BicubicNonRegressionMarginLoss(nn.Module):
    """Patch-level non-regression hinge penalty vs bicubic skip baseline (Idea #307.3)."""

    def __init__(self, patch_size: int = 16, margin_ratio: float = 0.995):
        super().__init__()
        self.patch_size = int(patch_size)
        self.margin_ratio = float(margin_ratio)

    def forward(self, pred: torch.Tensor, bicubic_base: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            p = pred.float()
            b = bicubic_base.float()
            t = target.float()
            if p.ndim == 5:
                p = p.flatten(0, 1)
                b = b.flatten(0, 1)
                t = t.flatten(0, 1)
            err_p = (p - t).square()
            err_b = (b - t).square()
            ps = self.patch_size
            if p.shape[-2] >= ps and p.shape[-1] >= ps:
                mse_p = F.avg_pool2d(err_p, kernel_size=ps, stride=ps)
                mse_b = F.avg_pool2d(err_b, kernel_size=ps, stride=ps)
            else:
                mse_p = err_p.mean(dim=(-2, -1), keepdim=True)
                mse_b = err_b.mean(dim=(-2, -1), keepdim=True)
            return F.relu(mse_p - self.margin_ratio * mse_b).mean()


class FeatureProjectorDistillLoss(nn.Module):
    """Training-only 1x1 conv feature projector KD against multi-frame teacher features (Idea #308.3)."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        ic, oc = int(in_channels), int(out_channels)
        mid = max(ic * 2, oc // 2)
        self.proj = nn.Sequential(
            nn.Conv2d(ic, mid, kernel_size=1, padding=0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, oc, kernel_size=1, padding=0, bias=True),
        )

    def forward(self, stu_feat: torch.Tensor, tea_feat: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            td = tea_feat.detach()
            if td.shape[-2:] != stu_feat.shape[-2:]:
                if td.shape[-2] >= stu_feat.shape[-2] and td.shape[-1] >= stu_feat.shape[-1]:
                    td = F.adaptive_avg_pool2d(td.float(), stu_feat.shape[-2:])
                else:
                    td = F.interpolate(td.float(), size=stu_feat.shape[-2:], mode="bilinear", align_corners=False)
            else:
                td = td.float()
            sf = self.proj(stu_feat.float())
            sn = F.normalize(sf, dim=1, eps=1e-6)
            tn = F.normalize(td, dim=1, eps=1e-6)
            cos_l = (1.0 - (sn * tn).sum(dim=1)).mean()
            l1_l = F.l1_loss(sn, tn)
            return 0.5 * cos_l + 0.5 * l1_l
