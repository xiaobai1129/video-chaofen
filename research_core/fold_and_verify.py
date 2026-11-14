"""Stage 5/6 Batch & Single Entrypoint for RepConv3x3 Folding & FP16 Verification.

Supports both:
- Single checkpoint mode: `--ckpt path/to/ckpt.pt`
- Batch pipeline mode (default when called with no args by auto_full_pipeline.py):
  discovers all trained `checkpoints/client_*_best.pt` (falling back to `*_latest.pt`)
  and exports folded deploy checkpoints into `outputs/exported/`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path("/root/workspace/video-chaofen")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_core.export.fold_and_verify import fold_and_verify


def discover_client_checkpoints(ckpt_dir: Path) -> list[Path]:
    """Select the best checkpoint (or latest fallback) for every client model tag."""
    selected: dict[str, Path] = {}
    for p in sorted(ckpt_dir.glob("client_*_latest.pt")):
        tag = p.name[: -len("_latest.pt")]
        selected[tag] = p
    for p in sorted(ckpt_dir.glob("client_*_best.pt")):
        tag = p.name[: -len("_best.pt")]
        selected[tag] = p
    return [selected[k] for k in sorted(selected)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fold RepConv3x3 and verify FP16 alignment")
    parser.add_argument("--ckpt", type=Path, default=None, help="Optional single checkpoint path")
    parser.add_argument("--ckpt-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "exported")
    parser.add_argument("--summary-out", type=Path, default=ROOT / "reports" / "export_fold_summary.json")
    args = parser.parse_args()

    if args.ckpt is not None:
        fold_and_verify(args.ckpt, args.out_dir)
        return

    ckpts = discover_client_checkpoints(args.ckpt_dir)
    if not ckpts:
        raise FileNotFoundError(f"No client_*.pt checkpoints found in {args.ckpt_dir}")

    reports = []
    errors = []
    for ckpt in ckpts:
        try:
            reports.append(fold_and_verify(ckpt, args.out_dir))
        except Exception as exc:
            errors.append({"ckpt": str(ckpt), "error": str(exc)})
            print(f"[Export-ERR] {ckpt}: {exc}", flush=True)

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(
        json.dumps({"exported": reports, "errors": errors}, indent=2),
        encoding="utf-8",
    )
    print(f"[Export] Summary written -> {args.summary_out} (ok={len(reports)}, err={len(errors)})", flush=True)
    if errors or not reports:
        raise RuntimeError(f"Folding failed for {len(errors)} checkpoint(s): {errors}")


if __name__ == "__main__":
    main()
