#!/usr/bin/env python3
"""Standalone Zero-Shot Inference Wrappers for External Pretrained SOTA Models (EXP-INF-03).

Loads official pretrained weights with strict state_dict matching (ZERO retraining):
  1. SPAN (NTIRE'24 ESR 1st): `spanx2_ch48.pth` (x2, 48ch)
  2. RLFN (NTIRE'22 ESR 1st): `team04_rlfn.pth` (x4, nf=46, mf=48)
  3. Real-ESRGAN-animevideo-v3: `realesr-animevideov3.pth` (SRVGGNetCompact x4, 64ch, 16 convs)
  4. BasicVSR++ (REDS4): `basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth` (x4, T-frame)
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import deform_conv2d

ROOT = Path("/root/workspace/video-chaofen")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_protocol.metrics import warp_tensor


# ---------------------------------------------------------------------------
# 1. SPAN (Swift Parameter-free Attention Network, x2)
# ---------------------------------------------------------------------------
class _Conv3XC(nn.Module):
    def __init__(self, c_in: int, c_out: int, gain1: int = 2, s: int = 1, bias: bool = True, relu: bool = False):
        super().__init__()
        self.stride = s
        self.has_relu = relu
        self.sk = nn.Conv2d(c_in, c_out, 1, padding=0, stride=s, bias=bias)
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, c_in * gain1, 1, padding=0, bias=bias),
            nn.Conv2d(c_in * gain1, c_out * gain1, 3, stride=s, padding=0, bias=bias),
            nn.Conv2d(c_out * gain1, c_out, 1, padding=0, bias=bias),
        )
        self.eval_conv = nn.Conv2d(c_in, c_out, 3, padding=1, stride=s, bias=bias)
        self._folded = False

    @torch.no_grad()
    def fold(self) -> None:
        if self._folded:
            return
        w1, b1 = self.conv[0].weight.data, self.conv[0].bias.data
        w2, b2 = self.conv[1].weight.data, self.conv[1].bias.data
        w3, b3 = self.conv[2].weight.data, self.conv[2].bias.data
        w = F.conv2d(w1.flip(2, 3).permute(1, 0, 2, 3), w2, padding=2, stride=1).flip(2, 3).permute(1, 0, 2, 3)
        b = (w2 * b1.reshape(1, -1, 1, 1)).sum((1, 2, 3)) + b2
        wc = F.conv2d(w.flip(2, 3).permute(1, 0, 2, 3), w3, padding=0, stride=1).flip(2, 3).permute(1, 0, 2, 3)
        bc = (w3 * b.reshape(1, -1, 1, 1)).sum((1, 2, 3)) + b3
        sk_w = F.pad(self.sk.weight.data, [1, 1, 1, 1])
        self.eval_conv.weight.data.copy_(wc + sk_w)
        self.eval_conv.bias.data.copy_(bc + self.sk.bias.data)
        self._folded = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._folded:
            self.fold()
        out = self.eval_conv(x)
        return F.leaky_relu(out, negative_slope=0.05) if self.has_relu else out


class _SPAB(nn.Module):
    def __init__(self, ch: int, bias: bool = True):
        super().__init__()
        self.c1_r = _Conv3XC(ch, ch, gain1=2, s=1, bias=bias)
        self.c2_r = _Conv3XC(ch, ch, gain1=2, s=1, bias=bias)
        self.c3_r = _Conv3XC(ch, ch, gain1=2, s=1, bias=bias)
        self.act1 = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out1 = self.c1_r(x)
        out2 = self.c2_r(self.act1(out1))
        out3 = self.c3_r(self.act1(out2))
        sim_att = torch.sigmoid(out3) - 0.5
        return (out3 + x) * sim_att, out1


class SPANNet(nn.Module):
    def __init__(self, feature_channels: int = 48, upscale: int = 2):
        super().__init__()
        self.img_range = 255.0
        self.register_buffer("rgb_mean", torch.tensor([0.4488, 0.4371, 0.4040]).view(1, 3, 1, 1), persistent=False)
        self.conv_1 = _Conv3XC(3, feature_channels, gain1=2, s=1)
        for i in range(1, 7):
            setattr(self, f"block_{i}", _SPAB(feature_channels, bias=True))
        self.conv_cat = nn.Conv2d(feature_channels * 4, feature_channels, 1, padding=0, bias=True)
        self.conv_2 = _Conv3XC(feature_channels, feature_channels, gain1=2, s=1)
        self.upsampler = nn.Sequential(
            nn.Conv2d(feature_channels, 3 * (upscale ** 2), 3, padding=1, bias=True),
            nn.PixelShuffle(upscale),
        )

    def forward(self, x_01_rgb: torch.Tensor) -> torch.Tensor:
        x = (x_01_rgb - self.rgb_mean.to(dtype=x_01_rgb.dtype)) * self.img_range
        f0 = self.conv_1(x)
        b1, _ = self.block_1(f0)
        b2, _ = self.block_2(b1)
        b3, _ = self.block_3(b2)
        b4, _ = self.block_4(b3)
        b5, _ = self.block_5(b4)
        b6, b5_2 = self.block_6(b5)
        b6 = self.conv_2(b6)
        out = self.conv_cat(torch.cat([f0, b6, b1, b5_2], dim=1))
        return self.upsampler(out).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# 2. Real-ESRGAN-animevideo-v3 (SRVGGNetCompact x4)
# ---------------------------------------------------------------------------
class SRVGGNetCompact(nn.Module):
    def __init__(self, num_in_ch: int = 3, num_out_ch: int = 3, num_feat: int = 64, num_conv: int = 16, upscale: int = 4):
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList()
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(nn.PReLU(num_parameters=num_feat))
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_parameters=num_feat))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * (upscale ** 2), 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        base = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
        return (out + base).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# 3. BasicVSR++ (REDS4 x4, standalone PyTorch + torchvision.ops.deform_conv2d)
# ---------------------------------------------------------------------------
class _SPyNetBasicModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.basic_module = nn.Sequential(
            nn.Sequential(nn.Conv2d(8, 32, 7, padding=3), nn.ReLU(inplace=False)),
            nn.Sequential(nn.Conv2d(32, 64, 7, padding=3), nn.ReLU(inplace=False)),
            nn.Sequential(nn.Conv2d(64, 32, 7, padding=3), nn.ReLU(inplace=False)),
            nn.Sequential(nn.Conv2d(32, 16, 7, padding=3), nn.ReLU(inplace=False)),
            nn.Sequential(nn.Conv2d(16, 2, 7, padding=3)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.basic_module(x)


# Fix layer attr names inside Sequential to match `.conv.weight`
def _make_spynet_basic():
    m = nn.Module()
    seq = nn.ModuleList()
    for ic, oc, act in [(8, 32, True), (32, 64, True), (64, 32, True), (32, 16, True), (16, 2, False)]:
        blk = nn.Module()
        blk.conv = nn.Conv2d(ic, oc, 7, padding=3)
        blk.act = nn.ReLU(inplace=False) if act else None
        seq.append(blk)
    m.basic_module = seq
    return m


class _SPyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.basic_module = nn.ModuleList([_make_spynet_basic() for _ in range(6)])

    def _run_basic(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        for blk in self.basic_module[idx].basic_module:
            x = blk.conv(x)
            if blk.act is not None:
                x = blk.act(x)
        return x

    def forward(self, ref: torch.Tensor, supp: torch.Tensor) -> torch.Tensor:
        b, _, h, w = ref.shape
        # Pad to multiple of 32
        ph = (32 - h % 32) % 32
        pw = (32 - w % 32) % 32
        ref_p = F.pad(ref, (0, pw, 0, ph), mode="replicate")
        sup_p = F.pad(supp, (0, pw, 0, ph), mode="replicate")
        hp, wp = ref_p.shape[-2:]

        ref_n = [(ref_p - self.mean.to(ref.dtype)) / self.std.to(ref.dtype)]
        sup_n = [(sup_p - self.mean.to(supp.dtype)) / self.std.to(supp.dtype)]
        for _ in range(5):
            ref_n.insert(0, F.avg_pool2d(ref_n[0], kernel_size=2, stride=2))
            sup_n.insert(0, F.avg_pool2d(sup_n[0], kernel_size=2, stride=2))

        flow = ref_n[0].new_zeros(b, 2, hp // 32, wp // 32)
        for lvl in range(6):
            if lvl > 0:
                flow = F.interpolate(flow, scale_factor=2, mode="bilinear", align_corners=True) * 2.0
            sup_w = warp_tensor(sup_n[lvl], flow)
            flow = flow + self._run_basic(lvl, torch.cat([ref_n[lvl], sup_w, flow], dim=1))
        return flow[:, :, :h, :w]


class _ResidualBlockNoBN(nn.Module):
    def __init__(self, mid_channels: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.relu(self.conv1(x)))


class _ResidualBlocksWithInputConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 64, num_blocks: int = 7):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Sequential(*[_ResidualBlockNoBN(out_channels) for _ in range(num_blocks)]),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x)


class _PixelShufflePack(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, scale_factor: int = 2):
        super().__init__()
        self.scale_factor = scale_factor
        self.upsample_conv = nn.Conv2d(in_ch, out_ch * scale_factor * scale_factor, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.pixel_shuffle(self.upsample_conv(x), self.scale_factor)


class _SecondOrderDeformableAlignment(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, deform_groups: int = 16, max_residue_magnitude: float = 10.0):
        super().__init__()
        self.deform_groups = deform_groups
        self.max_residue_magnitude = max_residue_magnitude
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, 3, 3))
        self.bias = nn.Parameter(torch.empty(out_channels))
        self.conv_offset = nn.Sequential(
            nn.Conv2d(3 * out_channels + 4, out_channels, 3, 1, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_channels, 27 * deform_groups, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor, extra_feat: torch.Tensor, flow_1: torch.Tensor, flow_2: torch.Tensor) -> torch.Tensor:
        out = self.conv_offset(extra_feat)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        # Note: torchvision deform_conv2d expects (dy, dx) order whereas flow is (dx, dy)!
        off1 = self.max_residue_magnitude * torch.tanh(o1)
        off2 = self.max_residue_magnitude * torch.tanh(o2)
        f1_yx = flow_1.flip(1).repeat(1, (self.deform_groups // 2) * 9, 1, 1)
        f2_yx = flow_2.flip(1).repeat(1, (self.deform_groups // 2) * 9, 1, 1)
        offset = torch.cat([off1 + f1_yx, off2 + f2_yx], dim=1)
        mask = torch.sigmoid(mask)
        return deform_conv2d(x, offset, self.weight, self.bias, padding=1, mask=mask)


class BasicVSRPlusPlusNet(nn.Module):
    def __init__(self, mid_channels: int = 64, num_blocks: int = 7):
        super().__init__()
        self.mid_channels = mid_channels
        self.spynet = _SPyNet()
        self.feat_extract = _ResidualBlocksWithInputConv(3, mid_channels, 5)
        self.deform_align = nn.ModuleDict()
        self.backbone = nn.ModuleDict()
        for idx, name in enumerate(["backward_1", "forward_1", "backward_2", "forward_2"]):
            self.deform_align[name] = _SecondOrderDeformableAlignment(2 * mid_channels, mid_channels, deform_groups=16)
            self.backbone[name] = _ResidualBlocksWithInputConv((2 + idx) * mid_channels, mid_channels, num_blocks)
        self.reconstruction = _ResidualBlocksWithInputConv(5 * mid_channels, mid_channels, 5)
        self.upsample1 = _PixelShufflePack(mid_channels, mid_channels, 2)
        self.upsample2 = _PixelShufflePack(mid_channels, 64, 2)
        self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)

    def _compute_flows(self, lqs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n, t, c, h, w = lqs.shape
        l1 = lqs[:, :-1].reshape(-1, c, h, w)
        l2 = lqs[:, 1:].reshape(-1, c, h, w)
        fb = self.spynet(l1, l2).view(n, t - 1, 2, h, w)
        ff = self.spynet(l2, l1).view(n, t - 1, 2, h, w)
        return ff, fb

    def _propagate(self, feats: dict[str, list[torch.Tensor]], flows: tuple[torch.Tensor, torch.Tensor], module_name: str) -> None:
        n, t_m1, _, h, w = flows[0].shape
        t = t_m1 + 1
        is_bwd = "backward" in module_name
        flows_dir = flows[1] if is_bwd else flows[0]
        indices = range(t - 1, -1, -1) if is_bwd else range(0, t)

        feat_prop = flows_dir.new_zeros(n, self.mid_channels, h, w)
        for i, t_idx in enumerate(indices):
            feat_curr = feats["spatial"][t_idx]
            if i > 0:
                flow_n1 = flows_dir[:, t_idx if is_bwd else t_idx - 1]
                cond_n1 = warp_tensor(feat_prop, flow_n1)
                feat_n2 = torch.zeros_like(feat_prop)
                flow_n2 = torch.zeros_like(flow_n1)
                cond_n2 = torch.zeros_like(cond_n1)
                if i > 1:
                    feat_n2 = feats[module_name][-2]
                    flow_n2 = flow_n1 + warp_tensor(flows_dir[:, t_idx + 1 if is_bwd else t_idx - 2], flow_n1)
                    cond_n2 = warp_tensor(feat_n2, flow_n2)
                cond = torch.cat([cond_n1, feat_curr, cond_n2, flow_n1, flow_n2], dim=1)
                feat_prop = self.deform_align[module_name](torch.cat([feat_prop, feat_n2], dim=1), cond, flow_n1, flow_n2)
            fused = [feat_curr] + [feats[k][t_idx] for k in feats if k not in ("spatial", module_name)] + [feat_prop]
            feat_prop = feat_prop + self.backbone[module_name](torch.cat(fused, dim=1))
            feats[module_name].append(feat_prop)
        if is_bwd:
            feats[module_name] = feats[module_name][::-1]

    def forward(self, lqs: torch.Tensor) -> torch.Tensor:
        return self._forward_impl(lqs, out_hw_y=None)

    def forward_y_out(self, lqs: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
        return self._forward_impl(lqs, out_hw_y=out_hw)

    def _forward_impl(self, lqs: torch.Tensor, out_hw_y: tuple[int, int] | None = None) -> torch.Tensor:
        # lqs: (B, T, 3, H, W) in [0, 1]
        n, t, c, h, w = lqs.shape
        ff, fb = self._compute_flows(lqs)
        feats: dict[str, list[torch.Tensor]] = {"spatial": []}
        flat_f = self.feat_extract(lqs.view(-1, c, h, w)).view(n, t, -1, h, w)
        feats["spatial"] = [flat_f[:, i] for i in range(t)]
        for name in ["backward_1", "forward_1", "backward_2", "forward_2"]:
            feats[name] = []
            self._propagate(feats, (ff, fb), name)
        del ff, fb

        outs = []
        for i in range(t):
            hr = torch.cat([feats[k][i] for k in feats], dim=1)
            hr = self.reconstruction(hr)
            hr = self.lrelu(self.upsample1(hr))
            hr = self.lrelu(self.upsample2(hr))
            hr = self.lrelu(self.conv_hr(hr))
            hr = self.conv_last(hr)
            hr = (hr + F.interpolate(lqs[:, i], scale_factor=4, mode="bilinear", align_corners=False)).clamp(0.0, 1.0)
            if out_hw_y is not None:
                y = _rgb_to_y(hr.float())
                if y.shape[-2:] != out_hw_y:
                    y = F.interpolate(y, size=out_hw_y, mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
                outs.append(y.cpu())
            else:
                outs.append(hr)
            del hr
        del feats
        if out_hw_y is not None:
            return torch.stack(outs, dim=1)
        return torch.stack(outs, dim=1)


# ---------------------------------------------------------------------------
# Unified loaders for Y-only [T, 1, H, W] -> [T, 1, 1080, 1920] evaluation
# ---------------------------------------------------------------------------
def _rgb_to_y(rgb: torch.Tensor) -> torch.Tensor:
    return (0.2126 * rgb[:, 0:1] + 0.7152 * rgb[:, 1:2] + 0.0722 * rgb[:, 2:3]).clamp(0.0, 1.0)


class LumaExternalSRWrapper(nn.Module):
    """Wrap any pretrained RGB x2/x4 SR model for [T, 1, H, W] -> [T, 1, 1080, 1920] evaluation."""

    def __init__(self, model: nn.Module, is_temporal: bool = False, out_hw: tuple[int, int] = (1080, 1920), chunk: int = 4):
        super().__init__()
        self.model = model
        self.is_temporal = is_temporal
        self.out_hw = out_hw
        self.chunk = chunk

    @torch.no_grad()
    def forward(self, lr_y: torch.Tensor, _prior: Any = None) -> torch.Tensor:
        # lr_y: [T, 1, H, W] in [0, 1]
        if self.is_temporal:
            t = lr_y.shape[0]
            outs = []
            win = 6 if int(lr_y.shape[-2]) >= 700 else 10
            for s0 in range(0, t, win):
                sub = lr_y[s0 : min(s0 + win, t)].repeat(1, 3, 1, 1).unsqueeze(0)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    if hasattr(self.model, "forward_y_out"):
                        sr_y = self.model.forward_y_out(sub, self.out_hw).squeeze(0)
                    else:
                        sr_rgb = self.model(sub).float().squeeze(0)
                        sr_y = _rgb_to_y(sr_rgb)
                        if sr_y.shape[-2:] != self.out_hw:
                            sr_y = F.interpolate(sr_y, size=self.out_hw, mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
                        sr_y = sr_y.cpu()
                outs.append(sr_y)
                del sub
            return torch.cat(outs, dim=0)

        outs = []
        for s0 in range(0, lr_y.shape[0], self.chunk):
            rgb = lr_y[s0 : s0 + self.chunk].repeat(1, 3, 1, 1)
            sr_rgb = self.model(rgb)
            sr_y = _rgb_to_y(sr_rgb)
            if sr_y.shape[-2:] != self.out_hw:
                sr_y = F.interpolate(sr_y, size=self.out_hw, mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
            outs.append(sr_y)
        return torch.cat(outs, dim=0)


def load_external_sota_models(device: torch.device) -> dict[str, LumaExternalSRWrapper]:
    sota_dir = ROOT / "checkpoints" / "external_sota"
    models: dict[str, LumaExternalSRWrapper] = {}

    # 1. SPAN x2 (ch48)
    span = SPANNet(feature_channels=48, upscale=2)
    span_sd = torch.load(sota_dir / "span_weights" / "spanx2_ch48.pth", map_location="cpu", weights_only=False)
    span.load_state_dict(span_sd.get("params_ema", span_sd.get("params", span_sd)), strict=True)
    span.to(device).eval()
    models["ZeroShot_SPAN_x2_ch48"] = LumaExternalSRWrapper(span, is_temporal=False, chunk=4)

    # 2. RLFN x4 (team04 NTIRE22)
    sys.path.insert(0, str(sota_dir))
    from team04_rlfn import RLFN_cut
    rlfn = RLFN_cut(in_nc=3, out_nc=3, nf=46, mf=48, upscale=4)
    rlfn.load_state_dict(torch.load(sota_dir / "team04_rlfn.pth", map_location="cpu", weights_only=False), strict=True)
    rlfn.to(device).eval()
    models["ZeroShot_RLFN_x4_NTIRE22"] = LumaExternalSRWrapper(rlfn, is_temporal=False, chunk=2)

    # 3. Real-ESRGAN-animevideo-v3 x4
    esr = SRVGGNetCompact(3, 3, num_feat=64, num_conv=16, upscale=4)
    esr.load_state_dict(torch.load(sota_dir / "realesr-animevideov3.pth", map_location="cpu", weights_only=False)["params"], strict=True)
    esr.to(device).eval()
    models["ZeroShot_RealESRGAN_AnimeV3_x4"] = LumaExternalSRWrapper(esr, is_temporal=False, chunk=2)

    # 4. BasicVSR++ x4 (REDS4)
    bvsr = BasicVSRPlusPlusNet(mid_channels=64, num_blocks=7)
    raw_sd = torch.load(sota_dir / "basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth", map_location="cpu", weights_only=False)["state_dict"]
    clean_sd = {k[len("generator."):]: v for k, v in raw_sd.items() if k.startswith("generator.")}
    bvsr.load_state_dict(clean_sd, strict=True)
    bvsr.to(device).eval()
    models["ZeroShot_BasicVSRPP_REDS4_x4"] = LumaExternalSRWrapper(bvsr, is_temporal=True, chunk=12)

    return models


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ms = load_external_sota_models(dev)
    x = torch.full((4, 1, 128, 128), 0.5, device=dev)
    for name, mod in ms.items():
        y = mod(x)
        print(f"OK {name}: out={tuple(y.shape)}, mean={y.mean().item():.4f}, params={sum(p.numel() for p in mod.parameters()):,}")
