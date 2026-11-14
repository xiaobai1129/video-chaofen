"""Stage 3 & Stage 4 Losses and Two-Stage Confidence-Weighted Distillation.

Includes:
- Phase A fidelity: CharbonnierLoss + FFTFreqLoss
- Phase B perceptual/temporal: EdgeGradientLoss + OcclusionTemporalLoss (Eq. Section 4.3)
- Two-stage distillation: ConfidenceWeightedDistillLoss (downweights unreliable teacher regions)
"""

from __future__ import annotations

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
        pf = torch.fft.rfft2(pred.float(), norm="ortho")
        tf = torch.fft.rfft2(target.float(), norm="ortho")
        return F.l1_loss(torch.abs(pf), torch.abs(tf))


class EdgeGradientLoss(nn.Module):
    """Finite-difference spatial gradient L1 loss."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pdx = pred[..., :, 1:] - pred[..., :, :-1]
        tdx = target[..., :, 1:] - target[..., :, :-1]
        pdy = pred[..., 1:, :] - pred[..., :-1, :]
        tdy = target[..., 1:, :] - target[..., :-1, :]
        return 0.5 * (F.l1_loss(pdx, tdx) + F.l1_loss(pdy, tdy))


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
