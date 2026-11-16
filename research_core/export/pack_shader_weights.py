"""Stage 6: Pack folded Client-L/S/P FP16 weights into a compact binary blob (<500 KB)
for mobile OpenGL ES 3.1 / Vulkan Compute Shader loading.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch


def pack_deploy_weights(deploy_ckpt: Path, out_bin: Path) -> dict:
    payload = torch.load(deploy_ckpt, map_location="cpu", weights_only=False)
    sd = payload["state_dict"]

    tensors = []
    manifest = []
    offset = 0
    for name, tensor in sd.items():
        arr = tensor.detach().cpu().to(torch.float16).numpy().copy()
        raw = arr.tobytes()
        manifest.append({
            "name": name,
            "shape": list(arr.shape),
            "dtype": "float16",
            "offset": offset,
            "nbytes": len(raw),
        })
        tensors.append(raw)
        offset += len(raw)

    meta_bytes = json.dumps({
        "tier": payload["tier"],
        "scale": payload["scale"],
        "use_prior": payload["use_prior"],
        "arch_version": payload.get("arch_version", "v1"),
        "prior_dim": payload.get("prior_dim", 2),
        "tensors": manifest,
    }, separators=(",", ":")).encode("utf-8")

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_bin.with_suffix(".bin.tmp")
    with open(tmp, "wb") as f:
        f.write(b"CSR1")
        f.write(struct.pack("<I", len(meta_bytes)))
        f.write(meta_bytes)
        for chunk in tensors:
            f.write(chunk)
    tmp.replace(out_bin)

    size_kb = out_bin.stat().st_size / 1024.0
    assert size_kb < 500.0, f"SDK weight blob exceeds 500 KB limit: {size_kb:.2f} KB"
    return {"out_bin": str(out_bin), "size_kb": round(size_kb, 2), "num_tensors": len(manifest)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deploy-ckpt", type=Path, required=True)
    parser.add_argument("--out-bin", type=Path, required=True)
    args = parser.parse_args()
    res = pack_deploy_weights(args.deploy_ckpt, args.out_bin)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
