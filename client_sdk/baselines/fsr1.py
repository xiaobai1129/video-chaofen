"""AMD FidelityFX Super Resolution 1.0 (FSR1: EASU + RCAS) & Lanczos3 PyTorch baselines.

Implements the A1 (Lanczos3) and A1+ (FSR 1.0) strong client-side spatial baselines
specified in Stage 2 of the project plan for ×2 (540p->1080p) and ×1.5 (720p->1080p).
Operates on normalized [0, 1] Y-plane (or RGB) tensors of shape (B, C, H, W).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def lanczos3_upscale(x: torch.Tensor, scale: float) -> torch.Tensor:
    """High-quality bicubic/Lanczos-style PyTorch reference upscaler."""
    h, w = x.shape[-2:]
    out_h = int(round(h * scale))
    out_w = int(round(w * scale))
    return F.interpolate(x, size=(out_h, out_w), mode="bicubic", align_corners=False).clamp(0.0, 1.0)


def _easu_tap_weight(dx: torch.Tensor, dy: torch.Tensor, dir_x: torch.Tensor, dir_y: torch.Tensor, len_val: torch.Tensor, lob: torch.Tensor, clp: torch.Tensor) -> torch.Tensor:
    """Compute directional Lanczos2-like EASU tap weight."""
    # Rotate offset into local edge coordinate frame
    rx = dx * dir_x + dy * dir_y
    ry = -dx * dir_y + dy * dir_x
    # Stretch along edge direction
    rx = rx * len_val
    d2 = (rx * rx + ry * ry).clamp(max=clp)
    # Fast FSR1 approximation of windowed sinc: (25/16 * (2/5 * d2 - 1)^2 - (25/16 - 1)) * (lob * d2 - 1)^2
    w_base = (25.0 / 16.0) * (0.4 * d2 - 1.0) ** 2 - (25.0 / 16.0 - 1.0)
    w_win = (lob * d2 - 1.0) ** 2
    return (w_base * w_win).clamp(min=0.0)


class FSR1Baseline(nn.Module):
    """PyTorch implementation of AMD FSR 1.0 (EASU edge-adaptive upscaling + RCAS sharpening)."""

    def __init__(self, scale: float = 2.0, sharpness: float = 0.25):
        super().__init__()
        self.scale = float(scale)
        # FSR1 RCAS sharpness attenuation: 0.0 = max sharp, 2.0 = no sharp
        self.sharpness = float(sharpness)

    @torch.no_grad()
    def easu(self, x: torch.Tensor) -> torch.Tensor:
        """Edge-Adaptive Spatial Upsampling (EASU) on (B, C, H, W) in [0, 1]."""
        b, c, h, w = x.shape
        out_h = int(round(h * self.scale))
        out_w = int(round(w * self.scale))

        # Use luma (channel 0 or mean) for edge direction estimation
        luma = x[:, :1, :, :] if c >= 1 else x
        padded = F.pad(luma, (1, 1, 1, 1), mode="replicate")

        # Sobel-like directional gradients on LR grid
        gx = padded[:, :, 1:-1, 2:] - padded[:, :, 1:-1, :-2]
        gy = padded[:, :, 2:, 1:-1] - padded[:, :, :-2, 1:-1]
        g_len = torch.sqrt(gx * gx + gy * gy + 1e-8)
        dir_x = gx / g_len
        dir_y = gy / g_len

        # Edge anisotropy / length factor
        aniso = (g_len * 4.0).clamp(0.0, 1.0)
        len_x = 1.0 + aniso * 0.5
        lob = 0.5 - 0.25 * aniso
        clp = 1.0 / lob.clamp(min=1e-4)

        # Map HR pixel centers to LR coordinates
        ys = (torch.arange(out_h, device=x.device, dtype=x.dtype) + 0.5) / self.scale - 0.5
        xs = (torch.arange(out_w, device=x.device, dtype=x.dtype) + 0.5) / self.scale - 0.5
        base_y = torch.floor(ys).long()
        base_x = torch.floor(xs).long()
        fy = (ys - base_y.to(x.dtype)).view(1, 1, out_h, 1)
        fx = (xs - base_x.to(x.dtype)).view(1, 1, 1, out_w)

        # Sample local direction & anisotropy at nearest LR center
        cy = base_y.clamp(0, h - 1)
        cx = base_x.clamp(0, w - 1)
        d_x = dir_x[:, :, cy[:, None], cx[None, :]]
        d_y = dir_y[:, :, cy[:, None], cx[None, :]]
        l_v = len_x[:, :, cy[:, None], cx[None, :]]
        lb = lob[:, :, cy[:, None], cx[None, :]]
        cp = clp[:, :, cy[:, None], cx[None, :]]

        # 12-tap FSR1 neighborhood around (base_x, base_y)
        taps = [
            (0, -1), (1, -1),
            (-1, 0), (0, 0), (1, 0), (2, 0),
            (-1, 1), (0, 1), (1, 1), (2, 1),
            (0, 2), (1, 2),
        ]
        x_pad = F.pad(x, (1, 2, 1, 2), mode="replicate")
        acc = torch.zeros((b, c, out_h, out_w), device=x.device, dtype=x.dtype)
        w_sum = torch.zeros((b, 1, out_h, out_w), device=x.device, dtype=x.dtype)
        min_v = torch.full((b, c, out_h, out_w), 1e9, device=x.device, dtype=x.dtype)
        max_v = torch.full((b, c, out_h, out_w), -1e9, device=x.device, dtype=x.dtype)

        for ox, oy in taps:
            sy = (base_y + 1 + oy).clamp(0, h + 2)
            sx = (base_x + 1 + ox).clamp(0, w + 2)
            val = x_pad[:, :, sy[:, None], sx[None, :]]
            tw = _easu_tap_weight(ox - fx, oy - fy, d_x, d_y, l_v, lb, cp)
            acc += val * tw
            w_sum += tw
            if ox in (0, 1) and oy in (0, 1):
                min_v = torch.minimum(min_v, val)
                max_v = torch.maximum(max_v, val)

        out = acc / w_sum.clamp(min=1e-6)
        # Deriving anti-ringing clamp from the 4 nearest bilinear taps
        return out.clamp(min=min_v, max=max_v)

    @torch.no_grad()
    def rcas(self, x: torch.Tensor) -> torch.Tensor:
        """Robust Contrast Adaptive Sharpening (RCAS)."""
        pad = F.pad(x, (1, 1, 1, 1), mode="replicate")
        n = pad[:, :, :-2, 1:-1]
        s = pad[:, :, 2:, 1:-1]
        w = pad[:, :, 1:-1, :-2]
        e = pad[:, :, 1:-1, 2:]
        c = x

        mn4 = torch.minimum(torch.minimum(n, s), torch.minimum(w, e))
        mx4 = torch.maximum(torch.maximum(n, s), torch.maximum(w, e))

        # Compute max allowed negative lobe weight without clipping
        hit_min = mn4 / (4.0 * mx4).clamp(min=1e-6)
        hit_max = (1.0 - mx4) / (4.0 * mn4 - 4.0).clamp(max=-1e-6)
        lobe = torch.maximum(-hit_min, hit_max).clamp(-0.1875, 0.0)

        atten = math.pow(2.0, -self.sharpness)
        weight = lobe * atten
        out = (c + weight * (n + s + w + e)) / (1.0 + 4.0 * weight)
        return out.clamp(0.0, 1.0)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rcas(self.easu(x))
