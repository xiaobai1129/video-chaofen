"""Stage 3 & Stage 4 Losses and Two-Stage Confidence-Weighted Distillation.

Includes V1 and V2 (Idea #007, #008, #015) losses:
- Phase A fidelity: CharbonnierLoss + FFTFreqLoss + WaveletHFDistillLoss
- Phase B/C perceptual & anti-halo: AsymmetricAntiHaloEdgeLoss + FP32 MultiScaleStructureLoss
- Multi-hop B-frame temporal consistency: OcclusionTemporalLoss + MultiHopTemporalLoss (dt=1, dt=2, accel)
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.eval_protocol.metrics import warp_tensor


@torch.no_grad()
def compute_spatial_focal_weight(gt: torch.Tensor) -> torch.Tensor:
    """Normalized spatial texture hardness weight (mean == 1.0 per frame, Idea #361.1)."""
    with torch.amp.autocast("cuda", enabled=False):
        g = gt.float()
        orig_shape = g.shape
        g4 = g.flatten(0, 1) if g.ndim == 5 else g
        gp = F.pad(g4, (1, 1, 1, 1), mode="replicate")
        gx = 0.5 * (gp[:, :, 1:-1, 2:] - gp[:, :, 1:-1, :-2])
        gy = 0.5 * (gp[:, :, 2:, 1:-1] - gp[:, :, :-2, 1:-1])
        g_mag = torch.hypot(gx, gy)
        g_mean = g_mag.mean(dim=(-2, -1), keepdim=True)
        w_raw = (0.65 + 0.70 * (g_mag / (g_mean + 1e-4))).clamp(0.65, 2.20)
        w_focal = w_raw / w_raw.mean(dim=(-2, -1), keepdim=True).clamp(min=1e-4)
        return w_focal.view(orig_shape)


class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-4):
        super().__init__()
        self.eps2 = eps * eps

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        spatial_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        err = torch.sqrt((pred.float() - target.float()) ** 2 + self.eps2)
        if spatial_weight is not None:
            return (spatial_weight.view_as(err) * err).mean()
        return err.mean()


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
    """2-Level 2x2 Haar Wavelet High-Frequency + Teacher Advantage Gate Distillation (Idea #007, #360).

    Focuses teacher distillation on deterministic 2px & 4px high-frequency subbands (LH, HL, HH)
    and masks out regions where the teacher underperforms bicubic relative to GT.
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

    def _dwt2_two_level(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sub1 = self._dwt2(x)
        if sub1.shape[-2] >= 2 and sub1.shape[-1] >= 2:
            sub2 = self._dwt2(sub1[:, 0:1])
        else:
            sub2 = sub1.new_zeros((sub1.shape[0], 4, 1, 1))
        return sub1, sub2

    @torch.no_grad()
    def precompute_target_ctx(
        self,
        teacher: torch.Tensor,
        gt: torch.Tensor,
        bicubic_base: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.amp.autocast("cuda", enabled=False):
            t1, t2 = self._dwt2_two_level(teacher)
            g1, g2 = self._dwt2_two_level(gt)
            conf1_hf = torch.exp(-self.alpha * (t1[:, 1:4] - g1[:, 1:4]).abs()).clamp(0.05, 1.0)
            conf2_hf = torch.exp(-self.alpha * (t2[:, 1:4] - g2[:, 1:4]).abs()).clamp(0.05, 1.0)
            conf2_ll = torch.exp(-self.alpha * (t2[:, 0:1] - g2[:, 0:1]).abs()).clamp(0.05, 1.0)

            if bicubic_base is not None:
                b1, b2 = self._dwt2_two_level(bicubic_base)
                adv1 = ((t1[:, 1:4] - g1[:, 1:4]).abs() < (b1[:, 1:4] - g1[:, 1:4]).abs() + 1e-5).float()
                adv2 = ((t2[:, 1:4] - g2[:, 1:4]).abs() < (b2[:, 1:4] - g2[:, 1:4]).abs() + 1e-5).float()
                w1_hf = adv1 * conf1_hf
                w2_hf = adv2 * conf2_hf
            else:
                w1_hf = conf1_hf
                w2_hf = conf2_hf

            return {
                "t1_hf": t1[:, 1:4],
                "w1_hf": w1_hf,
                "t2_ll": t2[:, 0:1],
                "w2_ll": conf2_ll,
                "t2_hf": t2[:, 1:4],
                "w2_hf": w2_hf,
            }

    def forward(
        self,
        student: torch.Tensor,
        teacher: torch.Tensor | None = None,
        gt: torch.Tensor | None = None,
        bicubic_base: torch.Tensor | None = None,
        target_ctx: dict[str, torch.Tensor] | None = None,
        frame_slice: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            s1, s2 = self._dwt2_two_level(student)
            if target_ctx is None:
                assert teacher is not None and gt is not None
                ctx = self.precompute_target_ctx(teacher, gt, bicubic_base=bicubic_base)
            else:
                ctx = target_ctx

            if frame_slice is not None:
                s0, e0 = frame_slice
                t1_hf = ctx["t1_hf"][s0:e0]
                w1_hf = ctx["w1_hf"][s0:e0]
                t2_ll = ctx["t2_ll"][s0:e0]
                w2_ll = ctx["w2_ll"][s0:e0]
                t2_hf = ctx["t2_hf"][s0:e0]
                w2_hf = ctx["w2_hf"][s0:e0]
            else:
                t1_hf, w1_hf = ctx["t1_hf"], ctx["w1_hf"]
                t2_ll, w2_ll = ctx["t2_ll"], ctx["w2_ll"]
                t2_hf, w2_hf = ctx["t2_hf"], ctx["w2_hf"]

            loss_ll = (w2_ll * (s2[:, 0:1] - t2_ll).abs()).mean()
            loss_hf1 = (w1_hf * (s1[:, 1:4] - t1_hf).abs()).mean()
            loss_hf2 = (w2_hf * (s2[:, 1:4] - t2_hf).abs()).mean()
            return self.ll_weight * loss_ll + self.hf_weight * (0.60 * loss_hf1 + 0.40 * loss_hf2)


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
    """Multi-hop RAFT temporal consistency + 2nd-order motion acceleration loss (Idea #015, #352, #361).

    Supports SharedLossContext (`precompute_target_ctx`) to avoid redundant flow composition and
    GT/teacher warping across multiple students, plus Live vs VOD adaptive hop weighting.
    """

    def __init__(self, hop2_weight: float = 0.5, accel_weight: float = 0.25, hop4_weight: float = 0.0, photometric_gate: bool = False):
        super().__init__()
        self.hop2_weight = float(hop2_weight)
        self.accel_weight = float(accel_weight)
        self.hop4_weight = float(hop4_weight)
        self.photometric_gate = bool(photometric_gate)

    @torch.no_grad()
    def precompute_target_ctx(
        self,
        gt_seq: torch.Tensor,
        flows: torch.Tensor,
        valid_masks: torch.Tensor,
        teacher_seq: torch.Tensor | None = None,
        prior: torch.Tensor | None = None,
        is_live_flags: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        with torch.amp.autocast("cuda", enabled=False):
            b_sz, t_len = gt_seq.shape[0], gt_seq.shape[1]
            g_f = gt_seq.float()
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

            has_live_mode = ((is_live_flags is not None) or (prior is not None)) and self.photometric_gate
            if is_live_flags is not None:
                is_live = is_live_flags.to(device=gt_seq.device, dtype=torch.bool).view(-1)
            elif prior is not None and prior.shape[1] >= 3:
                is_live = (prior[:, 2] > 0.5) & (prior[:, -1] > 0.5)
            else:
                is_live = torch.zeros((b_sz,), dtype=torch.bool, device=gt_seq.device)

            f1_list: list[torch.Tensor] = []
            m1_list: list[torch.Tensor] = []
            wg_ref_list: list[torch.Tensor] = []
            dg1_list: list[torch.Tensor] = []
            for i in range(1, t_len):
                f1 = fl_f[:, i - 1]
                m1 = mk_f[:, i - 1]
                wg_true = warp_tensor(g_f[:, i - 1], f1)
                wg_ref = warp_tensor(g_ref[:, i - 1], f1) if teacher_seq is not None else wg_true
                if self.photometric_gate:
                    c_gate = torch.exp(-20.0 * (g_f[:, i] - wg_true).abs()).clamp(0.05, 1.0)
                    m1 = m1 * c_gate
                f1_list.append(f1)
                m1_list.append(m1)
                wg_ref_list.append(wg_ref)
                dg1_list.append(g_ref[:, i] - wg_ref)

            f2_list: list[torch.Tensor] = []
            m2_raw_list: list[torch.Tensor] = []
            m2_list: list[torch.Tensor] = []
            dg2_list: list[torch.Tensor] = []
            accel_g_list: list[torch.Tensor] = []
            need_h2 = (t_len >= 3) and (self.hop2_weight > 0.0 or self.accel_weight > 0.0 or self.hop4_weight > 0.0 or has_live_mode)
            if need_h2:
                for i in range(2, t_len):
                    f_curr_prev = fl_f[:, i - 1]
                    f_prev_prev2 = fl_f[:, i - 2]
                    m_curr = mk_f[:, i - 1]
                    m_prev = mk_f[:, i - 2]

                    f2 = f_curr_prev + warp_tensor(f_prev_prev2, f_curr_prev)
                    m2_raw = ((m_curr * warp_tensor(m_prev, f_curr_prev)) > 0.5).float()
                    w2_g_true = warp_tensor(g_f[:, i - 2], f2)
                    w2_g = warp_tensor(g_ref[:, i - 2], f2) if teacher_seq is not None else w2_g_true
                    if self.photometric_gate:
                        c2 = torch.exp(-20.0 * (g_f[:, i] - w2_g_true).abs()).clamp(0.05, 1.0)
                        m2 = m2_raw * c2
                    else:
                        m2 = m2_raw
                    f2_list.append(f2)
                    m2_raw_list.append(m2_raw)
                    m2_list.append(m2)
                    dg2_list.append(g_ref[:, i] - w2_g)
                    w1_g = wg_ref_list[i - 1]
                    accel_g_list.append(g_ref[:, i] - 2.0 * w1_g + w2_g)

            f4_list: list[torch.Tensor] = []
            m4_list: list[torch.Tensor] = []
            dg4_list: list[torch.Tensor] = []
            need_h4 = (t_len >= 5) and (self.hop4_weight > 0.0 or has_live_mode)
            if need_h4:
                for i in range(4, t_len):
                    f2_curr = f2_list[i - 2]
                    f2_prev = f2_list[i - 4]
                    m2_curr = m2_raw_list[i - 2]
                    m2_prev = m2_raw_list[i - 4]
                    f4 = f2_curr + warp_tensor(f2_prev, f2_curr)
                    m4 = ((m2_curr * warp_tensor(m2_prev, f2_curr)) > 0.5).float()
                    w4_g_true = warp_tensor(g_f[:, i - 4], f4)
                    w4_g = warp_tensor(g_ref[:, i - 4], f4) if teacher_seq is not None else w4_g_true
                    if self.photometric_gate:
                        c4 = torch.exp(-20.0 * (g_f[:, i] - w4_g_true).abs()).clamp(0.05, 1.0)
                        m4 = m4 * c4
                    f4_list.append(f4)
                    m4_list.append(m4)
                    dg4_list.append(g_ref[:, i] - w4_g)

            return {
                "t_len": t_len,
                "has_live_mode": has_live_mode,
                "is_live": is_live,
                "f1": f1_list,
                "m1": m1_list,
                "dg1": dg1_list,
                "f2": f2_list,
                "m2": m2_list,
                "dg2": dg2_list,
                "accel_g": accel_g_list,
                "f4": f4_list,
                "m4": m4_list,
                "dg4": dg4_list,
            }

    def forward(
        self,
        preds: Sequence[torch.Tensor] | torch.Tensor,
        gt_seq: torch.Tensor | None = None,
        flows: torch.Tensor | None = None,
        valid_masks: torch.Tensor | None = None,
        teacher_seq: torch.Tensor | None = None,
        prior: torch.Tensor | None = None,
        is_live_flags: torch.Tensor | None = None,
        target_ctx: dict[str, Any] | None = None,
        clip_slice: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            p_list = [preds[:, i] for i in range(preds.shape[1])] if isinstance(preds, torch.Tensor) else list(preds)
            t_len = len(p_list)
            if t_len < 2:
                return p_list[0].new_zeros((), dtype=torch.float32)

            p_f = [p.float() for p in p_list]
            if target_ctx is None:
                assert gt_seq is not None and flows is not None and valid_masks is not None
                ctx = self.precompute_target_ctx(
                    gt_seq, flows, valid_masks, teacher_seq=teacher_seq, prior=prior, is_live_flags=is_live_flags
                )
            else:
                ctx = target_ctx

            b_c = p_f[0].shape[0]
            c0, c1 = clip_slice if clip_slice is not None else (0, b_c)

            w1_preds: list[torch.Tensor] = []
            hop1_b = p_f[0].new_zeros((b_c,))
            for idx in range(t_len - 1):
                f1 = ctx["f1"][idx][c0:c1]
                m1 = ctx["m1"][idx][c0:c1]
                dg1 = ctx["dg1"][idx][c0:c1]
                wp = warp_tensor(p_f[idx], f1)
                w1_preds.append(wp)
                diff1 = (p_f[idx + 1] - wp) - dg1
                hop1_b = hop1_b + (m1 * diff1.abs()).sum(dim=(1, 2, 3)) / m1.sum(dim=(1, 2, 3)).clamp(min=1.0)
            hop1_b = hop1_b / max(1, t_len - 1)

            if not ctx["f2"]:
                return hop1_b.mean()

            hop2_b = p_f[0].new_zeros((b_c,))
            accel_b = p_f[0].new_zeros((b_c,))
            num_h2 = len(ctx["f2"])
            for idx in range(num_h2):
                i = idx + 2
                f2 = ctx["f2"][idx][c0:c1]
                m2 = ctx["m2"][idx][c0:c1]
                dg2 = ctx["dg2"][idx][c0:c1]
                accel_g = ctx["accel_g"][idx][c0:c1]

                w2_p = warp_tensor(p_f[i - 2], f2)
                denom2 = m2.sum(dim=(1, 2, 3)).clamp(min=1.0)
                diff2 = (p_f[i] - w2_p) - dg2
                hop2_b = hop2_b + (m2 * diff2.abs()).sum(dim=(1, 2, 3)) / denom2

                w1_p = w1_preds[i - 1]
                accel_diff = (p_f[i] - 2.0 * w1_p + w2_p) - accel_g
                accel_b = accel_b + (m2 * accel_diff.abs()).sum(dim=(1, 2, 3)) / denom2
            hop2_b = hop2_b / max(1, num_h2)
            accel_b = accel_b / max(1, num_h2)

            hop4_b = p_f[0].new_zeros((b_c,))
            if ctx["f4"]:
                num_h4 = len(ctx["f4"])
                for idx in range(num_h4):
                    i = idx + 4
                    f4 = ctx["f4"][idx][c0:c1]
                    m4 = ctx["m4"][idx][c0:c1]
                    dg4 = ctx["dg4"][idx][c0:c1]
                    w4_p = warp_tensor(p_f[i - 4], f4)
                    diff4 = (p_f[i] - w4_p) - dg4
                    hop4_b = hop4_b + (m4 * diff4.abs()).sum(dim=(1, 2, 3)) / m4.sum(dim=(1, 2, 3)).clamp(min=1.0)
                hop4_b = hop4_b / max(1, num_h4)

            if ctx["has_live_mode"]:
                is_live = ctx["is_live"][c0:c1]
                w2_v = torch.where(is_live, 0.25, 0.50)
                wa_v = torch.where(is_live, 0.40, 0.25)
                w4_v = torch.where(is_live, 0.05, 0.25)
                per_clip = hop1_b + w2_v * hop2_b + wa_v * accel_b + w4_v * hop4_b
            else:
                per_clip = hop1_b + self.hop2_weight * hop2_b + self.accel_weight * accel_b + self.hop4_weight * hop4_b
            return per_clip.mean()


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
    """Strict-FP32 Magnitude + Normalized Complex-Spectrum Phase FFT Loss (Idea #307.2, #352)."""

    @torch.no_grad()
    def precompute_target_ctx(self, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast("cuda", enabled=False):
            t = target.float()
            if t.ndim == 5:
                t = t.flatten(0, 1)
            tf = torch.fft.rfft2(t, norm="ortho")
            mag_t = torch.abs(tf)
            log_mag_t = torch.log1p(mag_t)
            t_unit = torch.view_as_real(tf / (mag_t + 1e-5))
            return log_mag_t, t_unit

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor | None = None,
        target_ctx: tuple[torch.Tensor, torch.Tensor] | None = None,
        frame_slice: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            p = pred.float()
            if p.ndim == 5:
                p = p.flatten(0, 1)
            pf = torch.fft.rfft2(p, norm="ortho")
            mag_p = torch.abs(pf)
            p_unit = torch.view_as_real(pf / (mag_p + 1e-5))
            if target_ctx is None:
                assert target is not None
                log_mag_t, t_unit = self.precompute_target_ctx(target)
            else:
                log_mag_t, t_unit = target_ctx
                if frame_slice is not None:
                    s0, e0 = frame_slice
                    log_mag_t = log_mag_t[s0:e0]
                    t_unit = t_unit[s0:e0]
            loss_mag = F.l1_loss(torch.log1p(mag_p), log_mag_t)
            loss_phase = F.l1_loss(p_unit, t_unit)
            return 0.7 * loss_mag + 0.3 * loss_phase


class LaplacianGatedAntiHaloEdgeLoss(nn.Module):
    """Unbiased Anti-Halo Edge Loss (Idea #313.1, #352):

    Applies `overshoot_weight` (2.0x) ONLY where edge overshoot coincides with either 2nd-order
    Laplacian sign reversal (Gibbs ringing) or local 3x3 extrema violation; keeps 1.0x symmetric
    regression on monotonic natural edges to eliminate the 33% quantile blur bias.
    """

    def __init__(self, overshoot_weight: float = 2.0, margin: float = 0.008):
        super().__init__()
        self.overshoot_weight = float(overshoot_weight)
        self.margin = float(margin)

    @torch.no_grad()
    def precompute_target_ctx(self, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        t = target.float()
        if t.ndim == 5:
            t = t.flatten(0, 1)
        t_pad = F.pad(t, (1, 1, 1, 1), mode="replicate")
        lap_t = 4.0 * t - (t_pad[..., :-2, 1:-1] + t_pad[..., 2:, 1:-1] + t_pad[..., 1:-1, :-2] + t_pad[..., 1:-1, 2:])
        t_max = F.max_pool2d(t_pad, kernel_size=3, stride=1)
        t_min = -F.max_pool2d(-t_pad, kernel_size=3, stride=1)
        tdx = t[..., :, 1:] - t[..., :, :-1]
        tdy = t[..., 1:, :] - t[..., :-1, :]
        return lap_t, t_max, t_min, tdx, tdy

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor | None = None,
        target_ctx: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        frame_slice: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        p = pred.float()
        if p.ndim == 5:
            p = p.flatten(0, 1)

        if target_ctx is None:
            assert target is not None
            lap_t, t_max, t_min, tdx, tdy = self.precompute_target_ctx(target)
        else:
            lap_t, t_max, t_min, tdx, tdy = target_ctx
            if frame_slice is not None:
                s0, e0 = frame_slice
                lap_t = lap_t[s0:e0]
                t_max = t_max[s0:e0]
                t_min = t_min[s0:e0]
                tdx = tdx[s0:e0]
                tdy = tdy[s0:e0]

        p_pad = F.pad(p, (1, 1, 1, 1), mode="replicate")
        lap_p = 4.0 * p - (p_pad[..., :-2, 1:-1] + p_pad[..., 2:, 1:-1] + p_pad[..., 1:-1, :-2] + p_pad[..., 1:-1, 2:])
        ring_pix = ((lap_p * lap_t) < -1e-5) | (p > t_max + 0.004) | (p < t_min - 0.004)

        pdx = p[..., :, 1:] - p[..., :, :-1]
        pdy = p[..., 1:, :] - p[..., :-1, :]

        rx = ring_pix[..., :, 1:] | ring_pix[..., :, :-1]
        ry = ring_pix[..., 1:, :] | ring_pix[..., :-1, :]
        wx = torch.where((pdx.abs() > (tdx.abs() + self.margin)) & rx, self.overshoot_weight, 1.0)
        wy = torch.where((pdy.abs() > (tdy.abs() + self.margin)) & ry, self.overshoot_weight, 1.0)
        lx = (wx * (pdx - tdx).abs()).mean()
        ly = (wy * (pdy - tdy).abs()).mean()
        return 0.5 * (lx + ly)


class DifferentiableVIFNegLoss(nn.Module):
    """Strict-FP32 4-scale Separable Gaussian-pyramid Differentiable VIF-NEG Loss (Idea #307.1, #351).

    Uses 1x9 + 9x1 separable depthwise Gaussian blur, precomputable GT pyramid context,
    and single groups=3 packed blur for (mu_y, E[y^2], E[xy]) for ~18x speedup with <1e-6 diff.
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
        self.register_buffer("gauss_h", k9.view(1, 1, 1, 9))
        self.register_buffer("gauss_v", k9.view(1, 1, 9, 1))

    def _blur_sep(self, x: torch.Tensor) -> torch.Tensor:
        c = int(x.shape[1])
        kh = self.gauss_h.to(device=x.device, dtype=torch.float32).expand(c, 1, 1, 9)
        kv = self.gauss_v.to(device=x.device, dtype=torch.float32).expand(c, 1, 9, 1)
        xh = F.conv2d(F.pad(x, (4, 4, 0, 0), mode="reflect"), kh, groups=c)
        return F.conv2d(F.pad(xh, (0, 0, 4, 4), mode="reflect"), kv, groups=c)

    def _blur(self, x: torch.Tensor) -> torch.Tensor:
        return self._blur_sep(x)

    @torch.no_grad()
    def precompute_target_ctx(
        self,
        target: torch.Tensor,
        chunk_n: int = 240,
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        with torch.amp.autocast("cuda", enabled=False):
            x = target.float()
            if x.ndim == 5:
                x = x.flatten(0, 1)
            ctx: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
            for _w in self.scale_weights:
                if x.shape[-2] < 9 or x.shape[-1] < 9:
                    break
                n_tot = x.shape[0]
                if n_tot <= chunk_n:
                    b2 = self._blur_sep(torch.cat([x, x * x], dim=1))
                    mu_x = b2[:, 0:1]
                    ex2 = b2[:, 1:2]
                else:
                    mu_chunks, ex2_chunks = [], []
                    for s0 in range(0, n_tot, chunk_n):
                        xc = x[s0 : s0 + chunk_n]
                        b2 = self._blur_sep(torch.cat([xc, xc * xc], dim=1))
                        mu_chunks.append(b2[:, 0:1])
                        ex2_chunks.append(b2[:, 1:2])
                    mu_x = torch.cat(mu_chunks, dim=0)
                    ex2 = torch.cat(ex2_chunks, dim=0)
                sx2 = (ex2 - mu_x * mu_x).clamp(min=0.0)
                den = torch.log2(1.0 + sx2 / self.sigma_n2).sum(dim=(-2, -1))
                ctx.append((x, mu_x, sx2, den))
                x = F.avg_pool2d(x, kernel_size=2, stride=2)
            return ctx

    def _vif_scale_from_stats(
        self,
        pred: torch.Tensor,
        x_s: torch.Tensor,
        mu_x: torch.Tensor,
        sx2: torch.Tensor,
        den: torch.Tensor,
    ) -> torch.Tensor:
        b3 = self._blur_sep(torch.cat([pred, pred * pred, x_s * pred], dim=1))
        mu_y, ey2, exy = b3[:, 0:1], b3[:, 1:2], b3[:, 2:3]
        sy2 = (ey2 - mu_y * mu_y).clamp(min=0.0)
        sxy = exy - mu_x * mu_y

        g = sxy / (sx2 + 1e-7)
        g = torch.where(sx2 < 1e-7, torch.zeros_like(g), g)
        g_neg = g.clamp(0.0, 1.0)
        sv2 = (sy2 - 2.0 * g_neg * sxy + (g_neg * g_neg) * sx2).clamp(min=0.0)

        sn2 = self.sigma_n2
        num = torch.log2(1.0 + (g_neg * g_neg) * sx2 / (sv2 + sn2)).sum(dim=(-2, -1))
        vif = torch.where(den > 1e-4, num / den.clamp(min=1e-4), torch.ones_like(num))
        return vif.clamp(0.0, 1.0).mean()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor | None = None,
        target_ctx: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
        frame_slice: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            y = pred.float()
            if y.ndim == 5:
                y = y.flatten(0, 1)
            x = None
            if target_ctx is None:
                assert target is not None
                x = target.float()
                if x.ndim == 5:
                    x = x.flatten(0, 1)

            acc = y.new_zeros(())
            tw = 0.0
            for idx, w in enumerate(self.scale_weights):
                if y.shape[-2] < 9 or y.shape[-1] < 9:
                    break
                if target_ctx is not None:
                    if idx >= len(target_ctx):
                        break
                    x_s, mu_x, sx2, den = target_ctx[idx]
                    if frame_slice is not None:
                        s0, e0 = frame_slice
                        x_s = x_s[s0:e0]
                        mu_x = mu_x[s0:e0]
                        sx2 = sx2[s0:e0]
                        den = den[s0:e0]
                else:
                    assert x is not None
                    x_s = x
                    b2 = self._blur_sep(torch.cat([x_s, x_s * x_s], dim=1))
                    mu_x, ex2 = b2[:, 0:1], b2[:, 1:2]
                    sx2 = (ex2 - mu_x * mu_x).clamp(min=0.0)
                    den = torch.log2(1.0 + sx2 / self.sigma_n2).sum(dim=(-2, -1))

                acc = acc + w * self._vif_scale_from_stats(y, x_s, mu_x, sx2, den)
                tw += w
                y = F.avg_pool2d(y, kernel_size=2, stride=2)
                if x is not None:
                    x = F.avg_pool2d(x, kernel_size=2, stride=2)
            if tw <= 0.0:
                return y.new_zeros(())
            return (1.0 - (acc / tw)).clamp(min=0.0)


FastVIFNegLoss = DifferentiableVIFNegLoss


class BicubicNonRegressionMarginLoss(nn.Module):
    """Patch-level non-regression hinge penalty vs bicubic skip baseline (Idea #307.3, #352)."""

    def __init__(self, patch_size: int = 16, margin_ratio: float = 0.995):
        super().__init__()
        self.patch_size = int(patch_size)
        self.margin_ratio = float(margin_ratio)

    @torch.no_grad()
    def precompute_target_ctx(self, bicubic_base: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        b = bicubic_base.float()
        t = target.float()
        if b.ndim == 5:
            b = b.flatten(0, 1)
        if t.ndim == 5:
            t = t.flatten(0, 1)
        err_b = (b - t).square()
        ps = self.patch_size
        if b.shape[-2] >= ps and b.shape[-1] >= ps:
            return F.avg_pool2d(err_b, kernel_size=ps, stride=ps)
        return err_b.mean(dim=(-2, -1), keepdim=True)

    def forward(
        self,
        pred: torch.Tensor,
        bicubic_base: torch.Tensor | None = None,
        target: torch.Tensor | None = None,
        mse_b_ctx: torch.Tensor | None = None,
        frame_slice: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            assert target is not None
            p = pred.float()
            t = target.float()
            if p.ndim == 5:
                p = p.flatten(0, 1)
                t = t.flatten(0, 1)
            err_p = (p - t).square()
            ps = self.patch_size
            if p.shape[-2] >= ps and p.shape[-1] >= ps:
                mse_p = F.avg_pool2d(err_p, kernel_size=ps, stride=ps)
            else:
                mse_p = err_p.mean(dim=(-2, -1), keepdim=True)

            if mse_b_ctx is not None:
                mse_b = mse_b_ctx[frame_slice[0] : frame_slice[1]] if frame_slice is not None else mse_b_ctx
            else:
                assert bicubic_base is not None
                mse_b = self.precompute_target_ctx(bicubic_base, t)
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
