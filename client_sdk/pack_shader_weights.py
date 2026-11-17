"""Stage 6 Batch & Single Entrypoint for Mobile Shader FP16 Weight Packing.

Supports both:
- Single artifact mode: `--deploy-ckpt ... --out-bin ...`
- Batch pipeline mode (default when called with no args by auto_full_pipeline.py):
  packs every `outputs/exported/*_deploy.pt` into `client_sdk/shaders/<name>.bin`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path("/root/workspace/video-chaofen")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_core.export.pack_shader_weights import pack_deploy_weights


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack folded deploy weights into mobile shader blobs")
    parser.add_argument("--deploy-ckpt", type=Path, default=None)
    parser.add_argument("--out-bin", type=Path, default=None)
    parser.add_argument("--export-dir", type=Path, default=ROOT / "outputs" / "exported")
    parser.add_argument("--shader-dir", type=Path, default=ROOT / "client_sdk" / "shaders")
    parser.add_argument("--summary-out", type=Path, default=ROOT / "reports" / "shader_pack_summary.json")
    parser.add_argument("--no-int8", action="store_true", help="Skip companion .int8.bin export")
    args = parser.parse_args()
    export_int8 = not args.no_int8

    if args.deploy_ckpt is not None:
        out_bin = args.out_bin or (args.shader_dir / f"{args.deploy_ckpt.stem}.bin")
        res = pack_deploy_weights(args.deploy_ckpt, out_bin, export_int8=export_int8)
        print(json.dumps(res, indent=2), flush=True)
        return

    deploy_ckpts = sorted(args.export_dir.glob("*_deploy.pt"))
    if not deploy_ckpts:
        raise FileNotFoundError(f"No *_deploy.pt checkpoints found in {args.export_dir}")

    packed = []
    errors = []
    for ckpt in deploy_ckpts:
        stem = ckpt.stem
        for suffix in ("_best_deploy", "_latest_deploy", "_deploy"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        out_bin = args.shader_dir / f"{stem}.bin"
        try:
            res = pack_deploy_weights(ckpt, out_bin, export_int8=export_int8)
            packed.append(res)
            int8_msg = ""
            if "int8_size_kb" in res:
                int8_msg = f", int8={res['int8_size_kb']} KB (PSNR={res.get('int8_vs_fp32_psnr', 0.0):.2f} dB)"
            print(f"[ShaderPack] {ckpt.name} -> {out_bin.name} ({res['size_kb']} KB{int8_msg})", flush=True)
        except Exception as exc:
            errors.append({"deploy_ckpt": str(ckpt), "error": str(exc)})
            print(f"[ShaderPack-ERR] {ckpt}: {exc}", flush=True)

    manifest_path = args.shader_dir / "shader_pack_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps({"blobs": packed, "errors": errors}, indent=2), encoding="utf-8")

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps({"blobs": packed, "errors": errors}, indent=2), encoding="utf-8")
    print(f"[ShaderPack] Summary written -> {args.summary_out} (ok={len(packed)}, err={len(errors)})", flush=True)
    if errors or not packed:
        raise RuntimeError(f"Shader packing failed for {len(errors)} artifact(s): {errors}")


if __name__ == "__main__":
    main()
