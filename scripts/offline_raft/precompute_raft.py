"""Stage 1 / Stage 3 Offline RAFT Optical Flow & Forward-Backward Occlusion Mask Precomputation.

Runs on RTX PRO 6000 (96GB) using torchvision raft_large in BF16.
Computes adjacent display-ordered (PTS-ordered) flow F_{t -> t-1} and consistency
occlusion mask M_valid for each sequence in dataset_manifest.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

from research_core.compact_storage import raft_num_pairs, save_compact_raft


def compute_fb_occlusion_mask(
    flow_fwd: torch.Tensor,
    flow_bwd: torch.Tensor,
    alpha1: float = 0.01,
    alpha2: float = 0.5,
) -> torch.Tensor:
    """Compute forward-backward consistency mask (1=valid/non-occluded, 0=occluded)."""
    b, _, h, w = flow_fwd.shape
    yy, xx = torch.meshgrid(
        torch.arange(h, device=flow_fwd.device, dtype=flow_fwd.dtype),
        torch.arange(w, device=flow_fwd.device, dtype=flow_fwd.dtype),
        indexing="ij",
    )
    gx = 2.0 * (xx[None] + flow_fwd[:, 0]) / max(w - 1, 1) - 1.0
    gy = 2.0 * (yy[None] + flow_fwd[:, 1]) / max(h - 1, 1) - 1.0
    grid = torch.stack([gx, gy], dim=-1)
    warped_bwd = F.grid_sample(flow_bwd, grid, mode="bilinear", padding_mode="border", align_corners=True)

    fb_diff = (flow_fwd + warped_bwd).pow(2).sum(dim=1, keepdim=True)
    mag_sq = flow_fwd.pow(2).sum(dim=1, keepdim=True) + warped_bwd.pow(2).sum(dim=1, keepdim=True)
    thresh = alpha1 * mag_sq + alpha2
    return (fb_diff <= thresh).to(torch.uint8)


@torch.no_grad()
def precompute_sequence_raft(
    model: torch.nn.Module,
    y4m_path: Path,
    out_path: Path,
    max_frames: int = 120,
    batch_size: int = 40,
    proc_h: int = 544,
    proc_w: int = 960,
    device: torch.device = torch.device("cuda"),
    compact: bool = True,
) -> dict:
    """Load display-ordered frames from y4m_path and save flow_{t->t-1} + valid_mask."""
    if out_path.exists():
        data = torch.load(out_path, map_location="cpu", weights_only=True)
        return {"path": str(out_path), "pairs": raft_num_pairs(data), "status": "cached"}

    frames = []
    with av.open(str(y4m_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for idx, frame in enumerate(container.decode(stream)):
            if idx >= max_frames:
                break
            rgb = frame.to_ndarray(format="rgb24")
            t_rgb = torch.from_numpy(rgb).permute(2, 0, 1).float() / 127.5 - 1.0
            t_rgb = F.interpolate(t_rgb.unsqueeze(0), size=(proc_h, proc_w), mode="bilinear", align_corners=False).squeeze(0)
            frames.append(t_rgb)

    num_frames = len(frames)
    if num_frames < 2:
        raise RuntimeError(f"Sequence too short for RAFT: {y4m_path}")

    flows = []
    masks = []
    # Compute flow from frame t -> frame t-1 (backward in time, matching Warp(frame_{t-1}, F_{t->t-1}))
    pairs_curr = torch.stack(frames[1:], dim=0)
    pairs_prev = torch.stack(frames[:-1], dim=0)

    for start in range(0, len(pairs_curr), batch_size):
        end = min(start + batch_size, len(pairs_curr))
        c_batch = pairs_curr[start:end].to(device)
        p_batch = pairs_prev[start:end].to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            flow_c2p = model(c_batch, p_batch)[-1].float()
            flow_p2c = model(p_batch, c_batch)[-1].float()

        valid_mask = compute_fb_occlusion_mask(flow_c2p, flow_p2c)
        # Rescale flow to exact 540x960 grid for clean x2 scaling to 1080p
        flow_540 = F.interpolate(flow_c2p, size=(540, 960), mode="bilinear", align_corners=False)
        flow_540[:, 0] *= 960.0 / proc_w
        flow_540[:, 1] *= 540.0 / proc_h
        mask_540 = F.interpolate(valid_mask.float(), size=(540, 960), mode="nearest").to(torch.uint8)

        flows.append(flow_540.half().cpu())
        masks.append(mask_540.cpu())

    flow_cat = torch.cat(flows, dim=0)
    mask_cat = torch.cat(masks, dim=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        save_compact_raft(flow_cat, mask_cat, out_path)
    else:
        tmp_path = out_path.with_suffix(".pt.tmp")
        torch.save({"flow": flow_cat, "valid_mask": mask_cat, "base_size": (540, 960)}, tmp_path)
        tmp_path.replace(out_path)
    return {"path": str(out_path), "pairs": int(flow_cat.shape[0]), "status": "computed"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute offline RAFT optical flow & occlusion masks")
    parser.add_argument("--manifest", type=Path, default=Path("/root/workspace/video-chaofen/manifests/dataset_manifest.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("/root/workspace/video-chaofen/dataset/raft_flow"))
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=40)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[RAFT] Loading raft_large on {device} ...", flush=True)
    model = raft_large(weights=Raft_Large_Weights.DEFAULT).to(device).eval()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    for item in manifest:
        if item["split"] == "test":
            continue
        cid = item["source_content_id"]
        out_p = args.out_dir / f"{cid}_raft.pt"
        res = precompute_sequence_raft(
            model=model,
            y4m_path=Path(item["file_path"]),
            out_path=out_p,
            max_frames=args.max_frames,
            batch_size=args.batch_size,
            device=device,
        )
        print(f"[RAFT] {cid} ({item['split']}): {res['status']} ({res['pairs']} frame pairs)", flush=True)


if __name__ == "__main__":
    main()
