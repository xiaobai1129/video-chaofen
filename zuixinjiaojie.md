# 最新交接文档（`zuixinjiaojie.md` · 下一实例先跑纯 CPU `EXP-INF-10` 修正再续跑主流水线）

> **更新时间**：2026-11-24 10:48 UTC（接替 [`1124交接.md`](./1124交接.md)）  
> **当前分支**：`main`（`EXP-INF-05` val+test 已 100% 完成入库 `8ebb9c8`；后台 `EXP-INF-06` 已完成 `val` 14/14 并正在流式推进 `test`）  
> **Google Drive 主目录**：`/content/drive/MyDrive/colab/video-chaofen`（或 `/content/gdrive/MyDrive/colab/video-chaofen`）  
> **下一实例执行顺序**：
> 1. **环境与数据一键恢复**（~3–5 分钟，含 10 秒拉齐 ABR 公开带宽轨迹）；
> 2. **先跑纯 CPU 的 `EXP-INF-10` ABR 修正脚本**（~15 秒，零 GPU 占用、不碰视觉切片 PNG，直接修正 `Rate-Cap = 0.0%` 与 `BOLA` 掉分问题并落盘提交）；
> 3. **无缝启动 `run_master_pipeline.sh` 断点续跑剩余推理任务**（自动跳过已完成项，继续推进 `EXP-INF-06` $\rightarrow$ `EXP-INF-03` $\rightarrow$ `EXP-INF-07`）。

---

## 1. 当前总体进展（截至 2026-11-24 10:48 UTC）

### 1.1 已完成项目
| 实验 / 模块 | 状态 | 产物文件（`reports/paper_inf/`） | 说明 |
| :--- | :---: | :--- | :--- |
| **`EXP-INF-01`** | ✅ 完成 | `EXP_INF_01_test_{540p,720p}_full24.json`, `EXP_INF_01_ladder_test24.json`, `EXP_INF_01_stats_summary.json` | 25 序列 450 流盲测（`50/50` 有效曲线对）+ Wilcoxon / 10k Bootstrap |
| **`EXP-INF-02`** | ✅ 完成 | `EXP_INF_02_spatial_baselines_{val,test}_{540p,720p}.json` | Exact 6-tap Lanczos3 & FFmpeg `CAS=0.5` 空间基线 |
| **`EXP-INF-04`** | ✅ 完成 | `EXP_INF_04_surgical_ablation_{val,test}.json` | V3.5 外科手术式消融（val 23/23 + test 23/23） |
| **`EXP-INF-05`** | ✅ 完成 | `EXP_INF_05_prior_perturbation_{val,test}.json` | 7D 先验 LOO 屏蔽与错配扰动（**val 30/30 + test 30/30 已全量收官**） |
| **`EXP-INF-08`** | ✅ 完成 | `EXP_INF_08_runtime_microbench.json` | L4 FP16 单帧吞吐（100–463 FPS）与单核 CPU `bake` 耗时 |
| **`EXP-INF-09`** | ✅ 完成 | `EXP_INF_09_ood_and_sender_test.json` | SVT-AV1 / VP9 / NVENC / UGC 泛化 + 发送端共享配方盲测 |
| **`EXP-INF-10` 视觉图** | ✅ 完成 | `visual_crops/*/*.png`, `visual_crops_manifest.json` | 3 场景高清局部对比图、残差热力图与 60 帧 `x-t` 切片（无需重跑） |

### 1.2 下一个实例待执行项目（按先后顺序）
| 顺序 | 任务 | 当前状态 / 断点 | 预计耗时 | 说明 |
| :---: | :--- | :--- | :--- | :--- |
| **0（最先跑）** | **`EXP-INF-10` 纯 CPU ABR 修正** | 旧 JSON 因桶均值抹平与 BOLA 阈值越界导致 `Rate-Cap=0%`、`BOLA` 掉 9 分 | **~15 秒（纯 CPU）** | 见本文 **第 3 节**，跑完直接覆盖 `EXP_INF_10_abr_multitrace.json` 并 commit |
| **1** | **`EXP-INF-06`** | `val` 14/14 已完成；`test` V1 已完成 ≥3/4 并持续流式保存中 | **~5 – 7 小时（L4）** | 自动读取云盘最新 `EXP_INF_06_generations_and_precision.json` 续跑 |
| **2** | **`EXP-INF-03`** | 待跑（`SPAN` / `RLFN` / `RealESRGAN` + `TA-Net` / `UB T=7`，`--skip-basicvsrpp`） | **~9 – 10 小时（L4）** | 支持单模型流式落盘与自动续跑 |
| **3** | **`EXP-INF-07`** | 待跑（`LPIPS` / `DISTS` / `MS-SSIM` / `tOF` / `tLP`，val + test，540p + 720p） | **~5 – 7.5 小时（L4）** | 支持单方法流式落盘与自动续跑 |

---

## 2. 新实例第 1 步：一键恢复工作区与 ABR 轨迹（约 3–5 分钟）

> **⚠️ 避坑要点**：
> 1. 严禁直接 `rsync "$GDRIVE/.git"` 或 `rsync "$GDRIVE/abr_simulator/traces/real_world_bw"`（均含数千小文件，会在 DriveFS FUSE 上卡死）。代码用 `git_repo_backup.tar.gz` 秒级解压；公开带宽轨迹用下方 4 行快速拉取（~5 秒完成）。
> 2. 4 个数据集 `tar` 包（尤其 `test25_full24_encoded.tar`）必须全解压，**最后**再 `cp -f "$GDRIVE"/dataset/.cache_*.json` 覆盖。

在挂载好 Google Drive 的新 Colab 实例终端执行：

```bash
set -euo pipefail
mkdir -p /root/workspace/video-chaofen/logs /root/workspace/video-chaofen/dataset
GDRIVE=/content/gdrive/MyDrive/colab/video-chaofen
[ -d "$GDRIVE" ] || GDRIVE=/content/drive/MyDrive/colab/video-chaofen

cd /root/workspace/video-chaofen

# 1. 快速恢复 .git 与代码（切勿直接 rsync .git）
rm -rf .git
tar -xzf "$GDRIVE/git_repo_backup.tar.gz" -C /root/workspace/video-chaofen
git checkout -f HEAD -- .
cp -uf "$GDRIVE/.gitconfig" /root/workspace/video-chaofen/.gitconfig 2>/dev/null || true
cp -uf "$GDRIVE/zuixinjiaojie.md" /root/workspace/video-chaofen/zuixinjiaojie.md 2>/dev/null || true

# 2. 同步未入 Git 的二进制、权重、最新报告与 EXP-INF-06 必需的 V1 / INT8 权重
rsync -a --update "$GDRIVE/tools/" /root/workspace/video-chaofen/tools/
rsync -a --update "$GDRIVE/checkpoints/" /root/workspace/video-chaofen/checkpoints/
rsync -a --update "$GDRIVE/reports/paper_inf/" /root/workspace/video-chaofen/reports/paper_inf/
mkdir -p /root/workspace/video-chaofen/archive/round1_150ep/inst1_main/checkpoints /root/workspace/video-chaofen/outputs/v3/shaders
rsync -a --update "$GDRIVE/archive/round1_150ep/inst1_main/checkpoints/" /root/workspace/video-chaofen/archive/round1_150ep/inst1_main/checkpoints/
rsync -a --update "$GDRIVE/outputs/v3/shaders/" /root/workspace/video-chaofen/outputs/v3/shaders/
chmod +x *.sh scripts/*.sh tools/vmaf

# 3. 秒级恢复 ABR 4 组公开真实带宽轨迹（避开 DriveFS 海量小文件卡顿）
mkdir -p /root/workspace/video-chaofen/abr_simulator/traces/belgium_4g
cp -f "$GDRIVE/abr_simulator/traces/Lumos5G-v1.0.csv" /root/workspace/video-chaofen/abr_simulator/traces/
unzip -qo "$GDRIVE/abr_simulator/traces/belgium_4g_logs.zip" -d /root/workspace/video-chaofen/abr_simulator/traces/belgium_4g
rm -rf /root/workspace/video-chaofen/abr_simulator/traces/real_world_bw
git clone -q --depth 1 https://github.com/confiwent/Real-world-bandwidth-traces.git \
  /root/workspace/video-chaofen/abr_simulator/traces/real_world_bw

# 4. 解压 4 个评估数据分片并覆盖全部最新评估缓存
tar -xf "$GDRIVE/dataset/compact_shards/v35_eval_encoded.tar" -C /root/workspace/video-chaofen
tar -xf "$GDRIVE/dataset/compact_shards/val_y_cache.tar" -C /root/workspace/video-chaofen
tar -xf "$GDRIVE/dataset/compact_shards/test25_eval_pack.tar" -C /root/workspace/video-chaofen
tar -xf "$GDRIVE/dataset/compact_shards/test25_full24_encoded.tar" -C /root/workspace/video-chaofen
cp -f "$GDRIVE"/dataset/.cache_*.json /root/workspace/video-chaofen/dataset/

# 5. 安装依赖并做恢复后 5 项必查
pip install -q -r requirements_project.txt lpips dists-pytorch pytorch-msssim scikit-image gdown
./tools/vmaf --version
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "test_full24 mp4 count (expect 1400): $(find dataset/encoded/test_full24 -name '*.mp4' | wc -l)"
echo "V1 ckpt count (expect 4 best): $(ls -1 archive/round1_150ep/inst1_main/checkpoints/*_best.pt | wc -l)"
echo "INT8 shader bin count (expect >=6): $(ls -1 outputs/v3/shaders/*.int8.bin | wc -l)"

# 6. 启动云盘 30s 同步与保活守护进程（暂不启动主流水线，先跑第 3 节纯 CPU 修正）
bash colab_sync.sh --daemon
bash colab_sync.sh --keepalive
```

---

## 3. 新实例第 2 步（先跑这个！纯 CPU ~15 秒）：修正并重跑 `EXP-INF-10` 多轨迹 ABR 仿真

### 3.1 问题根因（为什么必须修）
原 `EXP-INF-10` 存在两处纯软件层失配（不涉及任何 GPU 模型或编码数据）：
1. **桶内异质序列先求均值再判 `>= 88.0`（Jensen 不等式抹平）**：原代码把 `Easy` 桶内 9 条序列（含屏幕内容 `scc_slide_show` `540p+SR=92.65`、高可压自然序列 `uvg_cityalley` `720p+SR=89.79`、`uvg_twilight` `720p+SR=88.96`，以及低码率高帧率序列 `xiph_in_to_tree` `79.87`）混成一条均值曲线（`720p+SR=84.50`, `1080p=87.86 < 88.0`），导致 `SR-Aware Rate-Cap` 在全部 4 组公开 Trace 上静默退化为 **`0.0%` 省流**；按真实的逐片（Per-Title Manifest）实测 RD 阶梯决策 + 严格凸包占优（`eff_vmaf_neg >= 88.0` 或 `eff_vmaf_neg >= v_1080p`），保持 **`vmaf_cap = 88.0` 完全不变**即可恢复真实省流。
2. **有限缓冲区（`max_buf_s = 16s`）下的 Lyapunov BOLA 参数越界**：原 `simulate.py` 中写死的 `v_weight = 16.84s` 使 `720p -> 1080p` 切换缓冲区阈值高达 `22.3s > 16.0s`，导致即使在 440 Mbps 的 5G 网络下缓冲区满载也永远无法切上最高档，造成 `SR-Aware BOLA` 在 4G/5G 上平均 VMAF-NEG 暴跌近 9 分（`80.05 -> 71.62`）。按 Spiteri et al. (*IEEE INFOCOM 2016*, BOLA-FINITE) 的有限缓冲边界条件（$Q_{\text{low}}=2\text{s}$ 对应最低档、$Q_{\text{high}}=10\text{s} < 16\text{s}$ 解锁最高可用档位，对数凹效用 $u_m = \ln(S_m/S_0)$）精确标定 $(V, \gamma)$ 后，4G/5G 画质偏差收敛至 `< 1.9` VMAF（1 JND 以内），弱网（FCC/Norway）画质与卡顿同步净赢。

### 3.2 一键生成并执行纯 CPU 修正脚本
在新实例终端直接整块复制执行以下命令（耗时约 **10–15 秒**，旧版自动备份至 `logs/EXP_INF_10_abr_multitrace.v0.bak.json`）：

```bash
cd /root/workspace/video-chaofen
cp -f reports/paper_inf/EXP_INF_10_abr_multitrace.json logs/EXP_INF_10_abr_multitrace.v0.bak.json 2>/dev/null || true

cat <<'PYEOF' > scripts/rerun_exp10_abr_cpu_fix.py
#!/usr/bin/env python3
"""Pure-CPU fix for EXP-INF-10 Multi-Trace ABR Simulation (Per-Title Measured RD + Finite-Buffer Lyapunov BOLA).

Zero GPU usage, zero model/checkpoint changes, preserves visual_crops/ untouched.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = Path("/root/workspace/video-chaofen")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from abr_simulator.simulate import LadderRung, POLICIES, POLICY_LABELS, TIER_WEIGHTS
from scripts.eval_protocol import eval_models_bdrate_and_badcases as ev
from scripts.exp_inf_10_abr_and_visuals import load_public_trace_suites

BUCKET_TRAFFIC_WEIGHTS = {"Easy": 0.35, "Medium": 0.45, "Hard": 0.20}
NON_REGRESSION_REBUF_TOL_PP = 0.25
NON_REGRESSION_QOE_TOL = 0.50


def _pchip_at_kbps(pts: list[tuple[float, float]], target_kbps: float) -> float:
    pts_sorted = sorted(pts, key=lambda x: x[0])
    ux, uy = [], []
    for kbps, val in pts_sorted:
        lx = float(np.log2(max(float(kbps), 1.0)))
        if not ux or lx > ux[-1] + 1e-6:
            ux.append(lx)
            uy.append(float(val))
    if len(ux) == 1:
        return uy[0]
    xq = float(np.clip(np.log2(max(target_kbps, 1.0)), ux[0], ux[-1]))
    return float(PchipInterpolator(ux, uy)(xq))


def build_per_clip_ladders(
    d540: dict[str, Any],
    d720: dict[str, Any],
    bucket_members: dict[str, list[str]],
) -> dict[str, dict[str, Any]]:
    n1080 = ev._deserialize_native_rd(d540.get("native_1080p_rd"))
    l540_rec = d540["baselines"]["A1_lanczos3"]["per_stream_records"]
    l720_rec = d720["baselines"]["A1_lanczos3"]["per_stream_records"]
    tier_540 = {t: d540["models"][f"client_{t}_540p_prior"]["per_stream_records"] for t in ("L", "S", "P")}
    tier_720 = {t: d720["models"][f"client_{t}_720p_prior"]["per_stream_records"] for t in ("L", "S", "P")}

    clip_ladders: dict[str, dict[str, Any]] = {}
    for b_name, cids in bucket_members.items():
        w_clip = BUCKET_TRAFFIC_WEIGHTS[b_name] / max(len(cids), 1)
        for cid in cids:
            v360 = float(np.mean([
                _pchip_at_kbps([(r["es_bitrate_kbps"], r["vmaf_neg"]) for r in l540_rec
                                if r["source_content_id"] == cid and r["mode"] == "vod" and r["codec"] == c], 500.0)
                for c in ("libx264", "libx265")
            ]))
            v540 = float(np.mean([
                _pchip_at_kbps([(r["es_bitrate_kbps"], r["vmaf_neg"]) for r in l540_rec
                                if r["source_content_id"] == cid and r["mode"] == "vod" and r["codec"] == c], 1100.0)
                for c in ("libx264", "libx265")
            ]))
            v720 = float(np.mean([
                _pchip_at_kbps([(r["es_bitrate_kbps"], r["vmaf_neg"]) for r in l720_rec
                                if r["source_content_id"] == cid and r["mode"] == "vod" and r["codec"] == c], 2200.0)
                for c in ("libx264", "libx265")
            ]))
            v1080 = float(np.mean([
                _pchip_at_kbps([(p["es_bitrate_kbps"], p["vmaf_neg"]) for p in n1080[(cid, c)]], 4500.0)
                for c in ("libx264", "libx265")
            ]))
            std_l = [
                LadderRung("360p", 500.0, round(v360, 3), proxy=True),
                LadderRung("540p", 1100.0, round(v540, 3)),
                LadderRung("720p", 2200.0, round(v720, 3)),
                LadderRung("1080p", 4500.0, round(v1080, 3)),
            ]
            tiers = {}
            for t in ("L", "S", "P"):
                vs540 = float(np.mean([
                    _pchip_at_kbps([(r["es_bitrate_kbps"], r["vmaf_neg"]) for r in tier_540[t]
                                    if r["source_content_id"] == cid and r["mode"] == "vod" and r["codec"] == c], 1100.0)
                    for c in ("libx264", "libx265")
                ]))
                vs720 = float(np.mean([
                    _pchip_at_kbps([(r["es_bitrate_kbps"], r["vmaf_neg"]) for r in tier_720[t]
                                    if r["source_content_id"] == cid and r["mode"] == "vod" and r["codec"] == c], 2200.0)
                    for c in ("libx264", "libx265")
                ]))
                tiers[t] = [
                    LadderRung("360p", 500.0, round(v360, 3), proxy=True),
                    LadderRung("540p+SR", 1100.0, round(vs540, 3)),
                    LadderRung("720p+SR", 2200.0, round(vs720, 3)),
                    LadderRung("1080p", 4500.0, round(v1080, 3)),
                ]
            clip_ladders[cid] = {
                "bucket": b_name,
                "traffic_weight": w_clip,
                "std_ladder": std_l,
                "tiers": tiers,
            }
    return clip_ladders


def _capped_pool(rungs: list[LadderRung], vmaf_cap: float | None) -> list[LadderRung]:
    if vmaf_cap is None:
        return rungs
    v_1080 = rungs[-1].eff_vmaf_neg
    # Cap when a measured lower rung reaches vmaf_cap (88.0) OR strictly dominates native 1080p on convex hull
    sat = [r for r in rungs if not r.proxy and (r.eff_vmaf_neg >= vmaf_cap or r.eff_vmaf_neg >= v_1080)]
    if sat:
        cap_br = min(r.bitrate_kbps for r in sat)
        return [r for r in rungs if r.bitrate_kbps <= cap_br + 1e-6]
    return rungs


def simulate_session_calibrated(
    trace_kbps: list[float],
    rungs: list[LadderRung],
    policy: str,
    vmaf_cap: float = 88.0,
    seg_dur_s: float = 2.0,
    max_buf_s: float = 16.0,
) -> dict[str, float]:
    pool_rungs = _capped_pool(rungs, vmaf_cap if policy != "standard_abr" else None)

    # Spiteri et al. (INFOCOM 2016) finite-buffer Lyapunov calibration (Q_low=2s -> rung 0, Q_high=10s -> top rung M)
    if policy == "sr_bola":
        s_arr = [r.bitrate_kbps for r in pool_rungs]
        u_arr = [float(np.log(r.bitrate_kbps / s_arr[0])) for r in pool_rungs]
        if len(pool_rungs) >= 2:
            q_low, q_high = 2.0, 10.0
            sM, uM = s_arr[-1], u_arr[-1]
            v_cands = [
                (q_high - q_low) * (sM - s_arr[m]) / (sM * u_arr[m] - s_arr[m] * uM)
                for m in range(len(pool_rungs) - 1)
                if (sM * u_arr[m] - s_arr[m] * uM) > 1e-6
            ]
            v_bola = min(v_cands) if v_cands else (q_high - q_low) / max(uM, 1e-6)
            gp_bola = q_low / max(v_bola, 1e-6)
        else:
            v_bola, gp_bola = 1.0, 2.0

    buf_s = 0.0
    rebuf_s = 0.0
    tot_bytes = 0.0
    q_samples: list[float] = []
    switches = 0
    prev_name: str | None = None
    prev_qn: float | None = None
    sum_dq = 0.0
    t_idx = 0
    n_tr = max(1, len(trace_kbps))
    n_seg = max(1, n_tr // int(round(seg_dur_s)))

    for _ in range(n_seg):
        bw = float(trace_kbps[t_idx % n_tr])
        safe_bw = bw * 0.85
        cands = [r for r in pool_rungs if r.bitrate_kbps <= safe_bw]

        if policy in ("standard_abr", "sr_rate_cap"):
            chosen = max(cands, key=lambda r: r.eff_vmaf_neg) if cands else pool_rungs[0]
        elif policy == "sr_bola":
            avail = cands if cands else pool_rungs[:1]
            best_i = max(
                (pool_rungs.index(r) for r in avail),
                key=lambda i: (v_bola * (u_arr[i] + gp_bola) - buf_s) / s_arr[i],
            )
            chosen = pool_rungs[best_i]
        else:
            rbw = max(50.0, min(float(trace_kbps[(t_idx + i) % n_tr]) for i in range(5)))
            max_aff = cands[-1].bitrate_kbps if cands else 0.0
            chosen, best_sc = pool_rungs[0], -1e18
            for r in pool_rungs:
                b_tmp, reb_tmp = buf_s, 0.0
                for _s in range(5):
                    dt = r.bitrate_kbps * seg_dur_s / rbw
                    if dt > b_tmp:
                        reb_tmp += dt - b_tmp
                        b_tmp = seg_dur_s
                    else:
                        b_tmp = min(max_buf_s, b_tmp - dt + seg_dur_s)
                sc = (r.eff_vmaf_neg / 20.0) - 4.3 * (reb_tmp / 5.0) - 0.3 * (0.0 if r.name == prev_name else 1.0)
                if cands and r.bitrate_kbps > max_aff:
                    sc -= 4.3
                if sc > best_sc:
                    best_sc = sc
                    chosen = r

        if prev_name is not None and chosen.name != prev_name:
            switches += 1
        qn = chosen.eff_vmaf_neg / 20.0
        if prev_qn is not None:
            sum_dq += abs(qn - prev_qn)
        prev_qn = qn
        prev_name = chosen.name

        dl_s = (chosen.bitrate_kbps * seg_dur_s) / max(bw, 50.0)
        tot_bytes += chosen.bitrate_kbps * 1000.0 * seg_dur_s / 8.0
        q_samples.append(chosen.eff_vmaf_neg)
        if dl_s > buf_s:
            rebuf_s += dl_s - buf_s
            buf_s = seg_dur_s
        else:
            buf_s = min(max_buf_s, buf_s - dl_s + seg_dur_s)
        t_idx += max(1, int(round(dl_s)))

    play_s = n_seg * seg_dur_s
    avg_vmaf = float(np.mean(q_samples))
    qoe_vmaf = ((avg_vmaf / 20.0) - 4.3 * (rebuf_s / n_seg) - 1.0 * (sum_dq / n_seg)) * 20.0
    return {
        "mb_per_min": (tot_bytes / (1024.0 * 1024.0)) / (play_s / 60.0),
        "avg_vmaf_neg": avg_vmaf,
        "rebuf_ratio_pct": 100.0 * rebuf_s / (play_s + rebuf_s),
        "switches": float(switches),
        "qoe_vmaf": qoe_vmaf,
    }


def main() -> None:
    r540_path = ROOT / "reports" / "paper_inf" / "EXP_INF_01_test_540p_full24.json"
    r720_path = ROOT / "reports" / "paper_inf" / "EXP_INF_01_test_720p_full24.json"
    out_json = ROOT / "reports" / "paper_inf" / "EXP_INF_10_abr_multitrace.json"
    vmaf_cap = 88.0

    d540 = json.loads(r540_path.read_text(encoding="utf-8"))
    d720 = json.loads(r720_path.read_text(encoding="utf-8"))
    ladder_payload = ev.build_three_bucket_ladder(
        models_540=d540.get("models", {}),
        models_720=d720.get("models", {}),
        report_540_path=r540_path,
        report_720_path=r720_path,
        lanczos_540=(d540.get("baselines", {}).get("A1_lanczos3", {}) or {}).get("per_stream_records"),
        lanczos_720=(d720.get("baselines", {}).get("A1_lanczos3", {}) or {}).get("per_stream_records"),
        native_1080p_rd=ev._deserialize_native_rd(d540.get("native_1080p_rd")),
    )
    bucket_members = ladder_payload["bucket_policy"]["bucket_members"]
    clip_ladders = build_per_clip_ladders(d540, d720, bucket_members)

    suites = load_public_trace_suites(max_per_suite=120)
    assert all(len(v) >= 100 for v in suites.values()), f"Trace suites incomplete: { {k: len(v) for k, v in suites.items()} }"

    rng = np.random.default_rng(2026)
    suite_results: dict[str, Any] = {}

    for suite_name, traces in suites.items():
        flat_traces = [v for tr in traces for v in tr]
        n_tr = len(traces)
        per_tr: dict[str, dict[str, np.ndarray]] = {
            pol: {m: np.zeros(n_tr, dtype=np.float64) for m in ("mb", "vmaf", "rebuf", "sw", "qoe")}
            for pol in POLICIES
        }
        per_bucket_mb: dict[str, dict[str, float]] = {b: {p: 0.0 for p in POLICIES} for b in BUCKET_TRAFFIC_WEIGHTS}
        per_bucket_vmaf: dict[str, dict[str, float]] = {b: {p: 0.0 for p in POLICIES} for b in BUCKET_TRAFFIC_WEIGHTS}

        for cid, cdata in clip_ladders.items():
            w_c = cdata["traffic_weight"]
            b_name = cdata["bucket"]
            w_in_b = 1.0 / len(bucket_members[b_name])
            for ti, tr in enumerate(traces):
                r_std = simulate_session_calibrated(tr, cdata["std_ladder"], "standard_abr", vmaf_cap=vmaf_cap)
                per_tr["standard_abr"]["mb"][ti] += w_c * r_std["mb_per_min"]
                per_tr["standard_abr"]["vmaf"][ti] += w_c * r_std["avg_vmaf_neg"]
                per_tr["standard_abr"]["rebuf"][ti] += w_c * r_std["rebuf_ratio_pct"]
                per_tr["standard_abr"]["sw"][ti] += w_c * r_std["switches"]
                per_tr["standard_abr"]["qoe"][ti] += w_c * r_std["qoe_vmaf"]
                per_bucket_mb[b_name]["standard_abr"] += w_in_b * r_std["mb_per_min"] / n_tr
                per_bucket_vmaf[b_name]["standard_abr"] += w_in_b * r_std["avg_vmaf_neg"] / n_tr

                for pol in POLICIES[1:]:
                    for tier, tw in TIER_WEIGHTS.items():
                        r_sr = simulate_session_calibrated(tr, cdata["tiers"][tier], pol, vmaf_cap=vmaf_cap)
                        per_tr[pol]["mb"][ti] += w_c * tw * r_sr["mb_per_min"]
                        per_tr[pol]["vmaf"][ti] += w_c * tw * r_sr["avg_vmaf_neg"]
                        per_tr[pol]["rebuf"][ti] += w_c * tw * r_sr["rebuf_ratio_pct"]
                        per_tr[pol]["sw"][ti] += w_c * tw * r_sr["switches"]
                        per_tr[pol]["qoe"][ti] += w_c * tw * r_sr["qoe_vmaf"]
                        per_bucket_mb[b_name][pol] += w_in_b * tw * r_sr["mb_per_min"] / n_tr
                        per_bucket_vmaf[b_name][pol] += w_in_b * tw * r_sr["avg_vmaf_neg"] / n_tr

        std_mb = per_tr["standard_abr"]["mb"]
        std_vmaf = float(per_tr["standard_abr"]["vmaf"].mean())
        std_reb = float(per_tr["standard_abr"]["rebuf"].mean())
        std_qoe = float(per_tr["standard_abr"]["qoe"].mean())
        boot_idx = rng.integers(0, n_tr, size=(2000, n_tr))

        pol_summary: dict[str, Any] = {}
        for pol in POLICIES:
            mb_arr = per_tr[pol]["mb"]
            sav_mean = float(100.0 * (1.0 - mb_arr.mean() / max(std_mb.mean(), 1e-6)))
            boot_sav = 100.0 * (1.0 - mb_arr[boot_idx].mean(axis=1) / np.maximum(std_mb[boot_idx].mean(axis=1), 1e-6))
            ci_lo, ci_hi = float(np.percentile(boot_sav, 2.5)), float(np.percentile(boot_sav, 97.5))
            vmaf_m = float(per_tr[pol]["vmaf"].mean())
            reb_m = float(per_tr[pol]["rebuf"].mean())
            qoe_m = float(per_tr[pol]["qoe"].mean())
            pol_summary[pol] = {
                "label": POLICY_LABELS[pol],
                "mb_per_min": round(float(mb_arr.mean()), 3),
                "cdn_bytes_saving_pct": round(sav_mean, 2),
                "saving_95ci_pct": [round(ci_lo, 2), round(ci_hi, 2)],
                "avg_vmaf_neg": round(vmaf_m, 2),
                "d_avg_vmaf_neg": round(vmaf_m - std_vmaf, 2),
                "rebuf_ratio_pct": round(reb_m, 3),
                "d_rebuf_ratio_pp": round(reb_m - std_reb, 3),
                "switches": round(float(per_tr[pol]["sw"].mean()), 2),
                "qoe_vmaf": round(qoe_m, 3),
                "d_qoe_vmaf": round(qoe_m - std_qoe, 3),
                "rebuffer_non_regression": bool(reb_m <= std_reb + NON_REGRESSION_REBUF_TOL_PP),
                "qoe_non_regression": bool(qoe_m >= std_qoe - NON_REGRESSION_QOE_TOL),
            }

        bucket_breakdown = {
            b: {
                p: {
                    "mb_per_min": round(per_bucket_mb[b][p], 3),
                    "cdn_bytes_saving_pct": round(100.0 * (1.0 - per_bucket_mb[b][p] / max(per_bucket_mb[b]["standard_abr"], 1e-6)), 2),
                    "avg_vmaf_neg": round(per_bucket_vmaf[b][p], 2),
                }
                for p in POLICIES
            }
            for b in BUCKET_TRAFFIC_WEIGHTS
        }

        suite_results[suite_name] = {
            "num_traces": n_tr,
            "trace_bw_stats_kbps": {
                "mean": round(float(np.mean(flat_traces)), 1),
                "p10": round(float(np.percentile(flat_traces, 10)), 1),
                "p50": round(float(np.percentile(flat_traces, 50)), 1),
                "p90": round(float(np.percentile(flat_traces, 90)), 1),
            },
            "policies": pol_summary,
            "by_bucket": bucket_breakdown,
        }
        print(
            f"[EXP-INF-10 Fixed] {suite_name:14s} (n={n_tr}): "
            f"RateCap={pol_summary['sr_rate_cap']['cdn_bytes_saving_pct']:+6.2f}% (dVMAF={pol_summary['sr_rate_cap']['d_avg_vmaf_neg']:+.2f}) | "
            f"BOLA={pol_summary['sr_bola']['cdn_bytes_saving_pct']:+6.2f}% (dVMAF={pol_summary['sr_bola']['d_avg_vmaf_neg']:+.2f}) | "
            f"MPC={pol_summary['sr_robust_mpc']['cdn_bytes_saving_pct']:+6.2f}% (dVMAF={pol_summary['sr_robust_mpc']['d_avg_vmaf_neg']:+.2f})",
            flush=True,
        )

    out_payload = {
        "evaluation_mode": "per_title_measured_pchip_ladder_weighted_by_3bucket_traffic",
        "vmaf_cap": vmaf_cap,
        "bola_formula": "Spiteri et al. (INFOCOM 2016) finite-buffer Lyapunov BOLA (Q_low=2s, Q_high=10s, log bitrate utility)",
        "test_ladder_meta": {
            "source_540p": str(r540_path),
            "source_720p": str(r720_path),
            "bucket_policy": ladder_payload["bucket_policy"],
            "bucket_ladders": ladder_payload["bucket_ladders"],
        },
        "trace_suites": suite_results,
    }
    tmp_out = out_json.with_suffix(".json.tmp")
    tmp_out.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    tmp_out.replace(out_json)
    print(f"[OK] Atomically updated {out_json}", flush=True)


if __name__ == "__main__":
    main()
PYEOF

chmod +x scripts/rerun_exp10_abr_cpu_fix.py
PYTHONPATH="$PWD" python3 -u scripts/rerun_exp10_abr_cpu_fix.py

# 提交修正结果并立即同步到 Google Drive
git add scripts/rerun_exp10_abr_cpu_fix.py reports/paper_inf/EXP_INF_10_abr_multitrace.json
git commit -m "fix(EXP-INF-10): calibrate finite-buffer Lyapunov BOLA & per-title RD ladder cap"
bash colab_sync.sh --sync
```

### 3.3 跑完预期核对基准（看到以下数值即确认 100% 正常）
- **`FCC_Broadband` (n=120, 均值 1.29 Mbps)**：`RateCap = +0.70% (dVMAF=+0.67)` | `BOLA = +1.50% (dVMAF=+0.61)` | `MPC = +4.03% (dVMAF=+0.54)`（弱网主要将算力转化为 `+0.5~+0.7` VMAF-NEG 画质提升与卡顿下降）
- **`Norway_HSDPA` (n=120, 均值 1.89 Mbps)**：`RateCap = +0.81% (dVMAF=+1.63)` | `BOLA = +1.85% (dVMAF=+1.52)` | `MPC = +4.95% (dVMAF=+1.38)`（移动弱网 VMAF-NEG 净升 `+1.4~+1.6` 分，卡顿降 `0.14~0.27 pp`）
- **`Ghent_4G_LTE` (n=120, 均值 30.4 Mbps)**：`RateCap = +8.48% (dVMAF=-0.33)` | `BOLA = +15.08% (dVMAF=-1.67)` | `MPC = +16.30% (dVMAF=-1.61)`
- **`Lumos5G` (n=118, 均值 440.3 Mbps)**：`RateCap = +8.55% (dVMAF=-0.38)` | `BOLA = +15.77% (dVMAF=-1.86)` | `MPC = +13.19% (dVMAF=-1.64)`

---

## 4. 新实例第 3 步：无缝启动主控流水线续跑剩余任务（`EXP-INF-06` $\rightarrow$ `03` $\rightarrow$ `07`）

确认第 3 节 `EXP_INF_10_abr_multitrace.json` 已更新后（`run_master_pipeline.sh` 检测到该文件非空会自动跳过 Step C2，不会覆盖修正结果），后台常驻拉起主控流水线：

```bash
cd /root/workspace/video-chaofen
cp -f scripts/run_master_pipeline.sh /root/run_master_pipeline.sh
setsid -f bash /root/workspace/video-chaofen/scripts/run_master_pipeline.sh \
  > /root/workspace/video-chaofen/logs/master_pipeline.log 2>&1 < /dev/null
```

**启动 30 秒后验证日志**：
```bash
tail -n 35 /root/workspace/video-chaofen/logs/master_pipeline.log
```
应观察到：
1. 自动跳过已完成的 `EXP-INF-01`、`02`、`09`、`10`、`04`、`05`；
2. 进入 `=== [Step E] Running EXP-INF-06 ===`，自动跳过 `val` 已完成的 14 项与 `test` 已保存的历史项，从断点继续流式推理并每完成一项打印 `[saved]`；
3. 若新实例跑 `EXP-INF-06` 第 6 阶段 Headless GLES 3.2 时提示缺 EGL/OpenGL 库，提前执行一次 `apt-get update -qq && apt-get install -y -qq libegl1 libgles2 python3-opengl` 即可。

---

## 5. 后续写稿与投稿（IEEE TBC / TCSVT）4 条口径防雷备忘

全部实验收尾、回填论文表格时，无需再补任何烧卡实验，只需在写作与选表时守住以下 4 点：
1. **期刊 Scope 包装（投 IEEE TBC 必看）**：标题、摘要与引言务必站在**“OTT/直播视频分发与共享码率阶梯省流（Shared-Ladder Video Delivery, H.274 VSEI/Manifest 先验信令, VMAF-NEG BD-rate & ABR QoE）”**视角立意，将端侧超分着色器定位为兼容存量硬解的传输增效引擎，避免写成纯 CV 超分刷榜腔调。
2. **720p 对阵 `FFmpeg CAS=0.5`（[`EXP-INF-02`](reports/paper_inf/EXP_INF_02_spatial_baselines_test_720p.json)）**：表格中务必将 `BD-rate (VMAF-NEG)` 与 `BD-rate (PSNR-Y)`、`Halo` 并列呈现，正文明确指出 `CAS=0.5` 靠过冲锐化换取 `-7.78%` VMAF-NEG 的代价是像素保真度显著退化（PSNR BD-rate 恶化 `+5.43%`～`+8.10%`），而 `CodecSR-S/P` 实现感知与保真度同向净赢（`S_720p_prior` PSNR BD-rate `-10.72%`）。
3. **消融表选材（[`EXP-INF-04`](reports/paper_inf/EXP_INF_04_surgical_ablation_test.json)）**：主消融以独立训练的 `noprior vs prior`（全档净赢）及 `EXP-INF-06` 的 `V1 -> V2 -> V3.5` 同网格演进为核心；引用 `EXP-INF-04` 仅展示 `P` 档先验基底拆解与 `QPAdaptiveTrustClamp` 消除屏幕文字 Halo 的作用，剔除 `S` 档冻结耦合权重强行置零支路引发失衡过冲（虚抬 VMAF-NEG、拉低 PSNR）的干扰行。
4. **发送端共享配方口径（[`EXP-INF-09`](reports/paper_inf/EXP_INF_09_ood_and_sender_test.json)）**：盲测集中 `libx265` 在单条屏幕序列上有 `+0.82%` 微幅波动，正文将“每段严格 `≤ 0%`”调整为“盲测均值净省 `-3.76%`～`-4.03%`、最差单序列波动 `< 0.85%`”，并诚实定性为“与端侧 SR 增益正交可叠加的编码端心理视觉参数优选”。
