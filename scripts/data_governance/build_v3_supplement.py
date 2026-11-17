"""Stage 1b V3 Data Supplement Generator (Idea #302, #315, #318.3).

Strictly operates ONLY on split=="train" source clips and verifies zero overlap with val/test
via pHash + SSIM cross-split dedup (`is_duplicate_of_eval`). Generates:
1. Missing continuous CRF endpoints (18, 22, 32, 35, 38, 40) & missing 720p HEVC Live / x264 CRF 32
2. Codec-aware vector text / barrage / UI / game-HUD synthetic clips on train backgrounds
3. Real-world UGC ecosystem degradations (NVENC H.264/HEVC, 2-pass cascade re-encode, mild ISP sensor noise)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

ROOT = Path("/root/workspace/video-chaofen")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_core.compact_storage import (
    decode_y_planes_uint8,
    encode_gt_y_tensor_to_mp4,
    save_compact_raft,
)
from scripts.data_governance.encode_multimode import (
    LIVE_VBV_LADDER_KBPS,
    RESOLUTION_LADDER,
    compute_es_bytes_and_qp,
    parse_qp_from_ffmpeg_log,
)
from scripts.data_governance.ingest_full_lake import _load_eval_records, is_duplicate_of_eval
from scripts.offline_raft.precompute_raft import compute_fb_occlusion_mask


FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
]

UI_CORPUS = [
    "LIVE STREAM 60FPS",
    "SCORE 1024 : 980",
    "FPS 59.94  RTT 18ms",
    "SELECT UNIT [CTRL+1]",
    "SYSTEM LOG: OK",
    "CHAPTER 04 - OVERVIEW",
    "BANDWIDTH 1.45 MBPS",
    "COMMENTARY FEED #88",
    "PLAYER_A > READY",
    "TIMER 02:45.18",
]


def _encode_gray_pc_to_stream(
    gt_y_u8: np.ndarray,
    out_mp4: Path,
    res_label: str,
    codec: str,
    mode: str,
    crf: int,
    fps: float,
    encoder_backend: str = "sw",
    variant: str = "",
    isp_noise_std: float = 0.0,
) -> tuple[int, float, float, int]:
    """Encode PC-range [0,255] gray Y frames via exact single PC->TV BT.709 conversion into MP4."""
    t, h_src, w_src = gt_y_u8.shape
    tw, th = RESOLUTION_LADDER[res_label]
    keyint = max(24, int(round(2.0 * fps)))
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    qp_sidecar = out_mp4.with_suffix(".qp.json")

    frames_in = gt_y_u8
    if isp_noise_std > 0.0:
        rng = np.random.default_rng(abs(hash(out_mp4.name)) % (2**31))
        noisy = frames_in.astype(np.float32) + rng.normal(0.0, isp_noise_std, size=frames_in.shape).astype(np.float32)
        frames_in = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)

    if out_mp4.exists() and out_mp4.stat().st_size > 1024 and qp_sidecar.exists():
        qi = json.loads(qp_sidecar.read_text(encoding="utf-8"))
        es_bytes, _, _, dec_frames = compute_es_bytes_and_qp(out_mp4, codec)
        if dec_frames == t:
            return es_bytes, float(qi["segment_qp_mean"]), float(qi["slice_qp_proxy"]), dec_frames

    def _run_ffmpeg_encode(in_bytes: bytes, w_in: int, h_in: int, target_w: int, target_h: int, dst_p: Path, use_crf: int, use_nvenc: bool) -> tuple[float, float]:
        vf = (
            f"scale={target_w}:{target_h}:flags=lanczos+accurate_rnd"
            f":in_range=pc:out_range=tv,format=yuv420p"
        )
        cmd = [
            "ffmpeg", "-y", "-hide_banner",
            "-f", "rawvideo", "-pix_fmt", "gray", "-color_range", "pc",
            "-s", f"{w_in}x{h_in}", "-framerate", f"{fps:.4f}", "-i", "-",
            "-vf", vf,
            "-fps_mode", "passthrough",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
            "-threads", "2",
        ]
        if use_nvenc:
            nv_codec = "h264_nvenc" if codec == "libx264" else "hevc_nvenc"
            cmd += ["-c:v", nv_codec, "-preset", "p4", "-rc", "vbr", "-cq", str(use_crf), "-g", str(keyint), "-bf", "0" if mode == "live" else "3"]
        elif codec == "libx264":
            cmd += ["-c:v", "libx264"]
            if mode == "vod":
                cmd += ["-preset", "medium", "-crf", str(use_crf), "-x264-params", f"keyint={keyint}:min-keyint={keyint}:scenecut=0:bframes=3:aq-mode=1:psy-rd=1.0,0.0"]
            else:
                mr, bs = LIVE_VBV_LADDER_KBPS[res_label]
                cmd += ["-preset", "veryfast", "-crf", str(use_crf), "-x264-params", f"keyint={keyint}:min-keyint={keyint}:scenecut=0:bframes=0:vbv-maxrate={mr}:vbv-bufsize={bs}"]
        else:
            cmd += ["-c:v", "libx265"]
            if mode == "vod":
                cmd += ["-preset", "medium", "-crf", str(use_crf), "-x265-params", f"keyint={keyint}:min-keyint={keyint}:scenecut=0:bframes=3:psy-rd=2.0:psy-rdoq=1.0:log-level=info"]
            else:
                mr, bs = LIVE_VBV_LADDER_KBPS[res_label]
                cmd += ["-preset", "veryfast", "-crf", str(use_crf), "-x265-params", f"keyint={keyint}:min-keyint={keyint}:scenecut=0:bframes=0:vbv-maxrate={mr}:vbv-bufsize={bs}:log-level=info"]

        tmp_p = dst_p.with_name(f"{dst_p.stem}.tmp.{os.getpid()}{dst_p.suffix}")
        cmd += ["-f", "mp4", str(tmp_p)]
        proc = subprocess.run(cmd, input=in_bytes, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
        tmp_p.replace(dst_p)
        out_log = proc.stdout.decode("utf-8", errors="ignore")
        if use_nvenc:
            return float(use_crf), float(use_crf)
        return parse_qp_from_ffmpeg_log(out_log, codec)

    if variant == "ugc_reencode":
        with tempfile.TemporaryDirectory() as td:
            mid_mp4 = Path(td) / "mid_720p.mp4"
            _run_ffmpeg_encode(frames_in.tobytes(), w_src, h_src, 1280, 720, mid_mp4, use_crf=24, use_nvenc=False)
            mid_y = decode_y_planes_uint8(mid_mp4, max_frames=t, threads=2).numpy()
            seg_qp, slice_qp = _run_ffmpeg_encode(mid_y.tobytes(), 1280, 720, tw, th, out_mp4, use_crf=crf, use_nvenc=False)
    else:
        seg_qp, slice_qp = _run_ffmpeg_encode(
            frames_in.tobytes(),
            w_src,
            h_src,
            tw,
            th,
            out_mp4,
            use_crf=crf,
            use_nvenc=(encoder_backend == "nvenc"),
        )

    qp_sidecar.write_text(json.dumps({"segment_qp_mean": seg_qp, "slice_qp_proxy": slice_qp}), encoding="utf-8")
    es_bytes, _, _, dec_frames = compute_es_bytes_and_qp(out_mp4, codec)
    if dec_frames != t:
        raise RuntimeError(f"Frame mismatch for {out_mp4}: {dec_frames} != {t}")
    return es_bytes, seg_qp, slice_qp, dec_frames


def _synthesize_screen_overlay_frames(bg_y_u8: np.ndarray, seed: int) -> np.ndarray:
    """Overlay crisp multi-font vector text, code panels, and game HUD bars onto a train luma clip."""
    rng = random.Random(seed)
    t, h, w = bg_y_u8.shape
    fonts = [ImageFont.truetype(fp, sz) for fp in FONT_CANDIDATES if Path(fp).exists() for sz in (22, 30, 42)]
    if not fonts:
        fonts = [ImageFont.load_default()]

    panel_x0 = rng.randint(40, max(40, w - 580))
    panel_y0 = rng.randint(40, max(40, h - 420))
    panel_w, panel_h = 520, 360
    bar_x0 = rng.randint(60, max(60, w - 420))
    bar_y0 = rng.randint(40, max(40, h - 120))
    n_lines = 6
    lines = [rng.choice(UI_CORPUS) for _ in range(n_lines)]
    speeds = [rng.randint(8, 18) for _ in range(4)]
    y_rows = [110 + i * 210 for i in range(4)]
    barrage_msgs = [rng.choice(UI_CORPUS) for _ in range(4)]

    out = np.empty_like(bg_y_u8)
    for fi in range(t):
        img = Image.fromarray(bg_y_u8[fi], mode="L")
        draw = ImageDraw.Draw(img)
        # Left/random crisp UI panel
        draw.rectangle([panel_x0, panel_y0, panel_x0 + panel_w, panel_y0 + panel_h], fill=28, outline=225, width=2)
        for li, msg in enumerate(lines):
            draw.text((panel_x0 + 18, panel_y0 + 18 + li * 52), f"[{fi:03d}] {msg}", fill=235 if li % 2 == 0 else 195, font=fonts[li % len(fonts)])
        # Game HUD health/energy bars
        pct = 0.25 + 0.70 * (0.5 + 0.5 * np.sin(fi * 0.15 + seed))
        draw.rectangle([bar_x0, bar_y0, bar_x0 + 320, bar_y0 + 28], fill=20, outline=240, width=2)
        draw.rectangle([bar_x0 + 3, bar_y0 + 3, bar_x0 + int(314 * pct), bar_y0 + 25], fill=215)
        # Scrolling vector barrage text
        for bi, bmsg in enumerate(barrage_msgs):
            bx = (w - (fi * speeds[bi] + bi * 380)) % (w + 500) - 250
            draw.text((int(bx), y_rows[bi]), bmsg, fill=245 if bi % 2 == 0 else 18, font=fonts[(bi + 1) % len(fonts)])
        out[fi] = np.asarray(img, dtype=np.uint8)
    return out


@torch.no_grad()
def _compute_compact_raft_from_y(y_u8: np.ndarray, out_raft: Path, raft_model: torch.nn.Module, device: torch.device) -> None:
    if out_raft.exists():
        return
    t, h, w = y_u8.shape
    y_t = torch.from_numpy(y_u8).unsqueeze(1).float() / 127.5 - 1.0
    rgb_t = y_t.repeat(1, 3, 1, 1)
    proc_h, proc_w = 544, 960
    rgb_rs = F.interpolate(rgb_t, size=(proc_h, proc_w), mode="bilinear", align_corners=False)

    pairs_c = rgb_rs[1:]
    pairs_p = rgb_rs[:-1]
    flows, masks = [], []
    bs = 16
    for s_i in range(0, len(pairs_c), bs):
        e_i = min(len(pairs_c), s_i + bs)
        cb = pairs_c[s_i:e_i].to(device)
        pb = pairs_p[s_i:e_i].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            f_c2p = raft_model(cb, pb)[-1].float()
            f_p2c = raft_model(pb, cb)[-1].float()
        mk = compute_fb_occlusion_mask(f_c2p, f_p2c)
        f_540 = F.interpolate(f_c2p, size=(540, 960), mode="bilinear", align_corners=False)
        f_540[:, 0] *= 960.0 / proc_w
        f_540[:, 1] *= 540.0 / proc_h
        m_540 = F.interpolate(mk.float(), size=(540, 960), mode="nearest").to(torch.uint8)
        flows.append(f_540.half().cpu())
        masks.append(m_540.cpu())

    save_compact_raft(torch.cat(flows, dim=0), torch.cat(masks, dim=0), out_raft)


def _record_dict(
    cid: str,
    is_screen: bool,
    gt_path: str,
    raft_path: str,
    enc_path: Path,
    res_label: str,
    fps: float,
    frames: int,
    codec: str,
    mode: str,
    crf: int,
    es_bytes: int,
    seg_qp: float,
    slice_qp: float,
    variant: str = "",
) -> dict[str, Any]:
    tw, th = RESOLUTION_LADDER[res_label]
    dur = frames / float(fps)
    return {
        "source_content_id": cid,
        "split": "train",
        "is_screen_content": bool(is_screen),
        "src_path": gt_path,
        "gt_path": gt_path,
        "raft_path": raft_path,
        "encoded_path": str(enc_path),
        "res_label": res_label,
        "width": tw,
        "height": th,
        "native_fps": fps,
        "frame_count": frames,
        "duration_sec": round(dur, 4),
        "codec": codec,
        "codec_id": 0 if codec == "libx264" else 1,
        "mode": mode,
        "crf": int(crf),
        "es_bytes": int(es_bytes),
        "es_bitrate_kbps": round((es_bytes * 8.0) / max(dur, 1e-3) / 1000.0, 3),
        "segment_qp_mean": round(float(seg_qp), 3),
        "slice_qp_proxy": round(float(slice_qp), 3),
        "variant": variant,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build V3 compliant train-only continuous-CRF, screen-UI & UGC supplement")
    parser.add_argument("--pilot-mode", action="store_true", help="Fast isolated pilot generation into outputs/pilot_v3/supplement")
    parser.add_argument("--num-crf-clips", type=int, default=200)
    parser.add_argument("--num-screen-clips", type=int, default=80)
    parser.add_argument("--num-ugc-clips", type=int, default=60)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--out-jsonl", type=Path, default=None)
    args = parser.parse_args()

    manifest = json.loads((ROOT / "manifests" / "dataset_manifest.json").read_text(encoding="utf-8"))
    train_clips = [m for m in manifest if m.get("split") == "train"]
    assert train_clips and all(m["split"] == "train" for m in train_clips), "Integrity check failed!"

    # Filter to clips that have local compact GT MP4
    local_train = []
    for m in train_clips:
        cid = m["source_content_id"]
        gt_mp4 = ROOT / "dataset" / "gt_compact" / f"gt_{cid}_120.mp4"
        raft_p = ROOT / "dataset" / "raft_flow" / f"{cid}_raft.pt"
        if gt_mp4.exists() and not gt_mp4.is_symlink() and raft_p.exists():
            local_train.append((m, gt_mp4, raft_p))
    if not local_train:
        raise RuntimeError("No local train gt_compact clips found!")

    rng = random.Random(20261117)
    rng.shuffle(local_train)

    if args.pilot_mode:
        n_crf, n_scr, n_ugc = 2, 1, 1
        max_f = 30
        out_dir = args.out_dir or (ROOT / "outputs" / "pilot_v3" / "supplement")
        out_jsonl = args.out_jsonl or (ROOT / "outputs" / "pilot_v3" / "pilot_v3_supplement_streams.jsonl")
    else:
        n_crf, n_scr, n_ugc = args.num_crf_clips, args.num_screen_clips, args.num_ugc_clips
        max_f = 120
        out_dir = args.out_dir or (ROOT / "dataset" / "v3_supplement")
        out_jsonl = args.out_jsonl or (ROOT / "manifests" / "v3_supplement_streams.jsonl")

    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    # 1. Continuous CRF endpoints & missing 720p HEVC Live / x264 CRF 32
    crf_specs = [
        ("540p", "libx264", "vod", 18),
        ("540p", "libx264", "vod", 22),
        ("540p", "libx264", "vod", 35),
        ("540p", "libx264", "vod", 38),
        ("540p", "libx265", "vod", 22),
        ("540p", "libx265", "vod", 35),
        ("540p", "libx265", "vod", 38),
        ("720p", "libx264", "vod", 22),
        ("720p", "libx264", "vod", 32),
        ("720p", "libx264", "vod", 38),
        ("720p", "libx265", "vod", 22),
        ("720p", "libx265", "vod", 35),
        ("720p", "libx265", "live", 27),
        ("720p", "libx265", "live", 34),
    ]
    if not args.pilot_mode:
        crf_specs.extend([("540p", "libx264", "vod", 40), ("540p", "libx265", "vod", 40), ("720p", "libx265", "vod", 40)])

    crf_subset = local_train[: min(n_crf, len(local_train))]

    def _run_crf_clip(item: tuple[dict, Path, Path], specs: list[tuple[str, str, str, int]]) -> list[dict[str, Any]]:
        m, gt_mp4, raft_p = item
        cid = m["source_content_id"]
        fps = float(m.get("native_fps", 30.0))
        y_u8 = decode_y_planes_uint8(gt_mp4, max_frames=max_f, threads=2).numpy()
        out_recs: list[dict[str, Any]] = []
        for res_l, codec, mode, crf in specs:
            mp4 = out_dir / "crf_fill" / cid / f"{cid}_{res_l}_{codec}_{mode}_crf{crf}.mp4"
            es_b, sqp, slqp, nf = _encode_gray_pc_to_stream(y_u8, mp4, res_l, codec, mode, crf, fps)
            out_recs.append(_record_dict(cid, bool(m.get("is_screen_content", False)), str(gt_mp4), str(raft_p), mp4, res_l, fps, nf, codec, mode, crf, es_b, sqp, slqp))
        return out_recs

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, max(1, len(crf_subset)))) as ex:
        futs = [ex.submit(_run_crf_clip, item, crf_specs) for item in crf_subset]
        for fut in concurrent.futures.as_completed(futs):
            records.extend(fut.result())
    print(f"[Supplement] Phase 1 (CRF + 720p HEVC Live): {len(records)} streams", flush=True)

    # 2. Codec-aware vector text / barrage / UI synthesis (train-only + dedup audit)
    eval_records = _load_eval_records(manifest, max_frames=120)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raft_net = raft_large(weights=Raft_Large_Weights.DEFAULT).to(device).eval()

    scr_subset = local_train[: min(n_scr, len(local_train))]
    scr_specs = [
        ("540p", "libx264", "vod", 22),
        ("540p", "libx265", "vod", 26),
        ("540p", "libx265", "live", 32),
        ("720p", "libx264", "vod", 22),
        ("720p", "libx265", "vod", 28),
        ("720p", "libx265", "live", 30),
    ]
    scr_count = 0
    for idx, (m, gt_mp4, _) in enumerate(scr_subset):
        src_cid = m["source_content_id"]
        fps = float(m.get("native_fps", 30.0))
        syn_cid = f"v3_synscreen_{idx:03d}_{src_cid}"
        y_bg = decode_y_planes_uint8(gt_mp4, max_frames=max_f, threads=2).numpy()
        y_syn = _synthesize_screen_overlay_frames(y_bg, seed=9000 + idx)

        thumbs = [
            np.asarray(Image.fromarray(y_syn[k]).resize((128, 72), Image.Resampling.BILINEAR), dtype=np.uint8)
            for k in (0, min(25, len(y_syn) - 1), min(50, len(y_syn) - 1))
        ]
        phashes = [str(imagehash.phash(Image.fromarray(y_syn[k]))) for k in (0, min(25, len(y_syn) - 1), min(50, len(y_syn) - 1))]
        if is_duplicate_of_eval({"perceptual_hash_keyframes": phashes, "thumbs": thumbs}, eval_records):
            print(f"[Dedup-Skip] {syn_cid} matched eval set; skipping", flush=True)
            continue

        syn_gt_mp4 = out_dir / "screen_gt" / f"gt_{syn_cid}_{max_f}.mp4"
        if not syn_gt_mp4.exists():
            encode_gt_y_tensor_to_mp4(torch.from_numpy(y_syn), syn_gt_mp4, fps=fps, crf=10, keyint=8)
        syn_raft_p = out_dir / "screen_raft" / f"{syn_cid}_raft.pt"
        _compute_compact_raft_from_y(y_syn, syn_raft_p, raft_net, device)

        for res_l, codec, mode, crf in scr_specs:
            mp4 = out_dir / "screen_enc" / syn_cid / f"{syn_cid}_{res_l}_{codec}_{mode}_crf{crf}.mp4"
            es_b, sqp, slqp, nf = _encode_gray_pc_to_stream(y_syn, mp4, res_l, codec, mode, crf, fps)
            records.append(_record_dict(syn_cid, True, str(syn_gt_mp4), str(syn_raft_p), mp4, res_l, fps, nf, codec, mode, crf, es_b, sqp, slqp, variant="synscreen"))
            scr_count += 1
    del raft_net
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[Supplement] Phase 2 (Screen/UI Synthesis, dedup=PASS): {scr_count} streams", flush=True)

    # 3. Real-world UGC ecosystem degradations (NVENC + 2-pass reencode + mild ISP sensor noise)
    ugc_subset = local_train[: min(n_ugc, len(local_train))]
    ugc_specs = [
        ("540p", "libx264", "vod", 26, "nvenc", "nvenc", 0.0),
        ("540p", "libx265", "live", 28, "nvenc", "nvenc", 0.0),
        ("720p", "libx264", "vod", 26, "nvenc", "nvenc", 0.0),
        ("540p", "libx264", "vod", 28, "sw", "ugc_reencode", 0.0),
        ("720p", "libx265", "vod", 28, "sw", "isp_noise", 1.5),
    ]
    ugc_count = 0
    for m, gt_mp4, raft_p in ugc_subset:
        cid = m["source_content_id"]
        fps = float(m.get("native_fps", 30.0))
        y_u8 = decode_y_planes_uint8(gt_mp4, max_frames=max_f, threads=2).numpy()
        for res_l, codec, mode, crf, backend, var_tag, n_std in ugc_specs:
            mp4 = out_dir / "ugc" / cid / f"{cid}_{res_l}_{codec}_{mode}_crf{crf}_{var_tag}.mp4"
            es_b, sqp, slqp, nf = _encode_gray_pc_to_stream(
                y_u8, mp4, res_l, codec, mode, crf, fps,
                encoder_backend=backend, variant=var_tag, isp_noise_std=n_std,
            )
            records.append(_record_dict(cid, False, str(gt_mp4), str(raft_p), mp4, res_l, fps, nf, codec, mode, crf, es_b, sqp, slqp, variant=var_tag))
            ugc_count += 1
    print(f"[Supplement] Phase 3 (NVENC/UGC/ISP): {ugc_count} streams", flush=True)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp_j = out_jsonl.with_suffix(".jsonl.tmp")
    with open(tmp_j, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_j.replace(out_jsonl)
    print(f"[Done] Wrote {len(records)} V3 supplement records -> {out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
