# video-chaofen（CodecSR-Client）

> **低码率视频编码与客户端实时超分辨率联合优化系统（V3.5 冻结版 · `arch_version="v3"`）**
> 面向点播（VOD）与低延迟直播（Live VBV）场景：CDN 只发 **540p / 720p 共享档位**，每 2 秒分片在 CPU 侧把 **7D 码流先验 + $K=4$ 正交核基底** 预折叠成一套静态 `3×3` 卷积核，客户端用 **单帧、无状态、`< 420 KB` FP16 权重的 GLSL ES 3.2 Compute Shader** 实时恢复 1080p，在同等感知画质下节省下行 CDN 流量、改善弱网 QoE。

> [!IMPORTANT]
> **项目状态：已结项（2026-11-21）。**
> V3 正式 7 阶段流水线于 `2026-11-21 06:13 UTC` 全部跑完（`logs/v3_pipeline_all_done.flag`），最终权重已在盲测前冻结 SHA256（[`frozen_checkpoints_sha256.json`](./reports/v3/frozen_checkpoints_sha256.json)），并完成 UVG 6 段多 CRF 冻结 Test 盲测。最终代码基准：`main @ 77bc9b1`。

---

## 目录

- [零、一页读懂本项目](#零一页读懂本项目)
- [一、最终结果（V3.5 冻结版）](#一最终结果v35-冻结版)
- [二、结论、负结果与局限](#二结论负结果与局限)
- [三、核心研发红线](#三核心研发红线)
- [四、交付物清单](#四交付物清单)
- [五、目录结构](#五目录结构)
- [六、复现命令](#六复现命令)
- [七、运维与云盘（仅复跑时需要）](#七运维与云盘仅复跑时需要)
- [八、文档索引](#八文档索引)
- [九、后续工作建议](#九后续工作建议)

---

## 零、一页读懂本项目

### 0.1 解决什么问题

视频平台的主要成本是 CDN 下行流量。本项目的思路是**给客户端发 540p / 720p 码流，用手机 / PC 的 GPU 实时超分回 1080p**，拿端侧闲置算力换带宽。真正落地有三条硬约束，现有学术方法大多不满足：

1. **系统硬解（MediaCodec / VideoToolbox）不暴露运动矢量和宏块 QP**，依赖 MV / 残差的压缩域 VSR 用不了；
2. **端侧每帧只有几毫秒、几到几十 GMACs 的预算**，只能跑单帧、无状态、纯 3×3 卷积链的着色器；
3. **CDN 档位要和不开超分的老设备共用**，发送端任何改动都不能让老设备画质变差。

### 0.2 数据集

| 划分 | 来源 | 规模 | 用途 |
| :--- | :--- | :--- | :--- |
| **Train（基础湖）** | `Inter4K`（4K→1080p 抗混叠下采样）1,000 段 + `MCL-JCV` 30 段 + `Xiph` 19 段 + 合成屏幕/弹幕 1 段 | **1,050** 个独立源场景（按 `source_content_id` 隔离），`8,368` 条紧凑基础流 | 训练上限教师与端侧学生 |
| **Train（V3 增补）** | [`manifests/v3_supplement_streams.jsonl`](./manifests/v3_supplement_streams.jsonl)（[`build_v3_supplement.py`](./scripts/data_governance/build_v3_supplement.py) 生成，`dedup=PASS`） | **4,180** 条流（`CRF 18–40` 全谱、`720p HEVC Live` / `x264 CRF 32` 补缺、矢量文字/弹幕/HUD 合成、NVENC/二压 UGC/ISP 噪声退化） | 解决 V2 的 CRF 单点坍缩、720p HEVC Live 缺口和屏幕内容欠采样 |
| **Val** | `Xiph` life / park_joy / tractor + 合成屏幕弹幕 `synth_screen_val` | 4 段 × 20 种编码 = **80 条 540p + 80 条 720p**（含 [`build_v35_val_anchors.py`](./scripts/data_governance/build_v35_val_anchors.py) 生成的 `CRF18` / 1080p `CRF42` 端点流） | 选模、Badcase 诊断、ABR 阶梯标定 |
| **Test（冻结盲测）** | `UVG` 6 段（beauty / bosphorus / honeybee / jockey / shakendry / yachtride） | 每段前 120 帧；540p 96 流、720p 84 流、1080p 锚点 84 流（[`uvg_test_bdrate_streams.jsonl`](./manifests/uvg_test_bdrate_streams.jsonl) + 原有 Test 流） | 仅在权重 SHA256 冻结后跑一次 |

- **去重审计**：跨集合 `pHash + SSIM` 检查 `flagged_count = 0`（[`dedup_audit.json`](./manifests/dedup_audit.json)）。
- **编码网格**（[`encoding_grid.yaml`](./configs/encoding_grid.yaml)）：`libx264` / `libx265` × **VOD**（`medium`、GOP 2s、`bframes=3`）与 **Live VBV**（`veryfast`、无 B 帧）× `540p / 720p / 1080p`，BT.709 TV range。Test 盲测额外用 [`build_uvg_test_bdrate_grid.py`](./scripts/data_governance/build_uvg_test_bdrate_grid.py) 编了 VOD `CRF 18–38`（1080p 到 `CRF 42`）的完整 BD-rate 网格。
- **离线辅助数据**：RAFT 预计算光流 + 遮挡掩码（`compact_int8_v1`），只在训练时使用，推理时不需要光流。

### 0.3 算法组成（V3 全栈）

| 模块 | 实现 | 为什么这么选 |
| :--- | :--- | :--- |
| **端侧骨干** | `L/S`：`PixelUnshuffle(÷2)` → 低分空间纯 `3×3` 卷积链 + `SPAN-Lite` 无参长跳跃 + `PixelShuffle`；`P`：**无状态双尺度沙漏**；`L` 档附带 `17³` **`Seam3DLUT`**；输出端 **`QPAdaptiveTrustClamp`** 软信任域钳位 | 低分空间卷积让感受野翻倍、访存减半；沙漏覆盖 `>64×64` CTU；软钳位抑制文字白边（Halo）和高码率掉点 |
| **重参数化与相位先验** | 五分支 **`SeqECBRepConv2d`**（Strict-FP32 折叠）+ **模 16 宏块/CTU 相位偏置** + bicubic 残差底座 + **宏块保相 `D4` 八重对称增广** | 消除训练中期塌陷，区分块边界和真实边缘，免费补齐竖屏和多样性 |
| **7D 先验与动态核预折叠** | `[qp_norm, codec_id, is_live_vbv, log_bpp_norm, rd_complexity, is_screen_content, has_prior]` + **$K=4$ 正交核基底 `HyperBasisConv3x3`**，每 2s 分片由 CPU `bake_segment_prior()` 合成一套静态核 | 码流自适应，同时端侧着色器 **0 FiLM / Basis MACs** |
| **多帧上限教师与蒸馏** | `T=7` 双向光流 **`UpperBoundMultiFrameNet`**（软溅射反向流 + 逐帧包长比引导）+ 两级 Haar 小波高频蒸馏 + Teacher Advantage Gate + 2× hflip TTA | 离线借 I/P 帧纹理教单帧学生 |
| **损失与训练** | `FastVIFNegLoss` + `PhaseAwareFFTLoss` + `LaplacianGatedAntiHaloEdgeLoss` + `BicubicNonRegressionMarginLoss` + `MultiHopTemporalLoss`；120 轮三阶段（A 1–36 / B 37–98 / C 99–120，QAT 109–120）+ 全层 `STE-FP16 QAT` + `baked-FP16` Model Soup | 对齐 VMAF-NEG，压闪烁，保证训推一致 |
| **全彩与端侧闭环** | 双倍率 **`YGuidedChromaHead`** + **`client_sr_v3.comp`**（GLSL ES 3.2）+ `CSR1` FP16 / `CSR8` 对称逐通道 INT8 打包 | 打通 GPU Shader / NPU INT8 交付 |
| **发送端协同** | `x264/x265` 双群体零劣化共享配方搜索（`aq-mode=2` 网格）+ 热片 `336B/2s` Sidecar 独立赛道 | 在不伤老设备的前提下挖发送端增益 |
| **评测与 ABR** | PCHIP + Akima 共同区间 BD-rate（VMAF-NEG / VMAF-Phone / PSNR-Y / $E_{\text{temporal}}$ / halo）+ 实测 RD 曲线驱动的三桶 × L/S/P 设备 ABR 仿真（100 条混合 Trace） | 用实测曲线算省流，并带“诚实声明”门控 |

### 0.4 结果速览

| 指标（`Client-P`，baked-FP16 部署路径，120 帧） | 540p → 1080p（×2） | 720p → 1080p（×1.5） |
| :--- | :---: | :---: |
| **Val**：相对 Lanczos3 的 ΔPSNR-Y / ΔVMAF-NEG | **+1.32 dB / +4.91** | **+1.19 dB / +3.28** |
| **Val**：BD-rate（VMAF-NEG）vs Lanczos3 | **−24.50%** | **−18.17%** |
| **Test（UVG 盲测）**：ΔPSNR-Y / ΔVMAF-NEG vs Lanczos3 | +0.24 dB / +2.13 | +0.20 dB / +1.49 |
| **Test（UVG 盲测）**：BD-rate（VMAF-NEG）vs Lanczos3 | **−10.40%** | **−7.31%** |
| FP16 / INT8 权重包 | 407.0 KB / 220.2 KB | 395.7 KB / 212.4 KB |
| 无头 GLES 3.2 着色器 vs PyTorch FP16 | 75.19 dB | 74.45 dB |

**系统层（Val 实测阶梯，100 条 Trace）**：SR-Aware Rate-Cap 节省 **18.77%** CDN 流量（RobustMPC 为 **22.23%**），同时平均 VMAF-NEG +1.06、卡顿率 −0.17 pp，通过不退化门控。

---

## 一、最终结果（V3.5 冻结版）

所有数字均来自 `reports/v3/`，评测走 **折叠 + 先验烘焙 + FP16** 的真实部署路径（`--baked-fp16`），每流 120 帧。

### 1.1 Val（80 流 / 分辨率）

基线：540p Lanczos3 `28.003 dB / VMAF-NEG 58.75`，FSR1 `26.176 dB / 58.65`；720p Lanczos3 `29.495 dB / 68.37`，FSR1 `28.255 dB / 68.88`。
来源：[`eval_540p_bdrate.json`](./reports/v3/eval_540p_bdrate.json)、[`eval_720p_bdrate.json`](./reports/v3/eval_720p_bdrate.json)。

| 模型 | Epoch | PSNR-Y（Δ vs Lanc） | VMAF-NEG（Δ） | VMAF-Phone（Δ） | $E_{\text{temporal}}$ | halo | BD-rate vs Lanczos | BD-rate vs 原生 1080p（x264 / x265） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L_540p_noprior` | 114 | 28.620（+0.617） | 61.73（+2.98） | 79.98（+2.48） | 0.014565 | 0.119 | −16.08% | −15.33%（−28.24 / −2.42） |
| `L_540p_prior` | 120 | 28.699（+0.696） | 61.96（+3.21） | 80.12（+2.63） | 0.014403 | 0.113 | −17.48% | −16.17%（−28.59 / −3.75） |
| `S_540p_noprior` | 120 | 28.812（+0.810） | 62.27（+3.52） | 80.14（+2.65） | 0.014437 | 0.107 | −18.37% | −17.88%（−30.12 / −5.64） |
| `S_540p_prior` | 120 | 28.912（+0.910） | 62.79（+4.04） | 80.61（+3.12） | 0.014268 | 0.105 | −20.91% | −19.70%（−31.30 / −8.10） |
| **`P_540p_prior`** | 119 | **29.319（+1.317）** | **63.66（+4.91）** | **81.00（+3.51）** | **0.013940** | **0.070** | **−24.50%** | **−23.08%（−33.59 / −12.57）** |
| `L_720p_noprior` | 118 | 30.166（+0.671） | 70.02（+1.65） | 86.36（+0.87） | 0.013270 | 0.100 | −9.99% | −12.31%（−19.00 / −5.62） |
| `L_720p_prior` | 113 | 30.254（+0.759） | 70.37（+2.00） | 86.71（+1.22） | 0.013141 | 0.092 | −11.69% | −13.23%（−19.61 / −6.84） |
| `S_720p_noprior` | 120 | 30.219（+0.724） | 70.16（+1.78） | 86.43（+0.94） | 0.013193 | 0.091 | −10.83% | −12.96%（−19.78 / −6.14） |
| `S_720p_prior` | 118 | 30.371（+0.876） | 70.68（+2.30） | 86.88（+1.39） | 0.013040 | 0.086 | −13.21% | −14.52%（−20.64 / −8.40） |
| **`P_720p_prior`** | 120 | **30.681（+1.186）** | **71.66（+3.28）** | **87.41（+1.92）** | **0.012730** | **0.060** | **−18.17%** | **−19.19%（−24.78 / −13.60）** |

- 所有 BD-rate 均为 PCHIP，8/8 曲线对有效；Akima 复核差异 `< 0.15 pp`。
- 7D 先验在每个档位都带来稳定正收益（540p S 档：BD-rate vs Lanczos −18.37% → −20.91%）。
- `T=7` 多帧上限教师最终 Val PSNR：`UB-540p 29.870 dB`、`UB-720p 30.985 dB`（[`ub_*_metrics.csv`](./logs/v3/)，45 epoch，约 370 s/epoch）。

### 1.2 冻结 Test 盲测（UVG 6 段，多 CRF 网格）

基线：540p Lanczos3 `30.872 dB / VMAF-NEG 49.26`，FSR1 `29.521 dB / 49.73`；720p Lanczos3 `31.518 dB / 56.69`，FSR1 `30.780 dB / 57.65`。
来源：[`eval_test_540p_bdrate.json`](./reports/v3/eval_test_540p_bdrate.json)、[`eval_test_720p_bdrate.json`](./reports/v3/eval_test_720p_bdrate.json)。权重 SHA256 已在 `2026-11-21T07:09Z` 冻结（`8cb353a`），之后没有任何调参。

| 模型 | PSNR-Y（Δ vs Lanc） | VMAF-NEG（Δ） | VMAF-Phone（Δ） | $E_{\text{temporal}}$ | BD-rate vs Lanczos（VMAF-NEG / PSNR-Y） | BD-rate vs 原生 1080p（x264 / x265） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `L_540p_noprior` | 30.973（+0.101） | 49.53（+0.28） | 69.71（+0.24） | 0.010367 | −1.17% / −2.34% | −29.04%（−40.22 / −17.87） |
| `L_540p_prior` | 31.033（+0.161） | 49.85（+0.59） | 70.06（+0.59） | 0.010285 | −3.01% / −4.14% | −30.38%（−40.67 / −20.10） |
| `S_540p_noprior` | 30.993（+0.121） | 49.98（+0.72） | 70.27（+0.80） | 0.010340 | −3.50% / −2.37% | −30.68%（−41.58 / −19.79） |
| `S_540p_prior` | 31.034（+0.162） | 50.66（+1.40） | 71.11（+1.64） | 0.010250 | −7.03% / −4.43% | −33.15%（−43.26 / −23.05） |
| **`P_540p_prior`** | **31.115（+0.243）** | **51.38（+2.13）** | **71.98（+2.51）** | **0.010184** | **−10.40% / −6.85%** | **−35.46%（−45.14 / −25.78）** |
| `L_720p_noprior` | 31.579（+0.061） | 56.65（**−0.04**） | 76.65（−0.02） | 0.009895 | **+0.45%** / +0.06% | −20.94%（−28.33 / −13.55） |
| `L_720p_prior` | 31.664（+0.147） | 56.91（+0.22） | 76.92（+0.25） | 0.009806 | −0.72% / −5.32% | −21.88%（−28.89 / −14.88） |
| `S_720p_noprior` | 31.619（+0.101） | 56.99（+0.30） | 77.06（+0.39） | 0.009859 | −1.52% / −1.73% | −22.45%（−29.57 / −15.33） |
| `S_720p_prior` | 31.673（+0.155） | 57.43（+0.75） | 77.57（+0.90） | 0.009776 | −3.45% / −5.40% | −24.06%（−30.80 / −17.33） |
| **`P_720p_prior`** | **31.721（+0.203）** | **58.18（+1.49）** | **78.38（+1.71）** | **0.009683** | **−7.31% / −6.70%** | **−27.10%（−33.74 / −20.45）** |

> [!NOTE]
> **怎么读这张表**：“BD-rate vs 原生 1080p”衡量“发低分辨率码流 + 端侧上采样”整条链路相对直接发 1080p 的码率节省，其中**有相当一部分来自低分辨率编码本身**（UVG 片段在中低码率下 Lanczos 上采样已经很有竞争力）。**超分模型本身的净贡献要看 “BD-rate vs Lanczos” 列**：`Client-P` 在盲测上为 −10.40%（540p）/ −7.31%（720p）。

- `Client-P` 540p 逐段 ΔVMAF-NEG：jockey +3.15、yachtride +3.76、bosphorus +2.60、honeybee +1.82、beauty +1.74，**shakendry −0.31**；beauty 段 ΔPSNR 为 −0.25 dB。
- 12/12 曲线对有效，Akima 复核差异 `< 0.2 pp`。

### 1.3 端侧部署指标（10 个亮度模型 + 2 个色度头）

来源：[`export_fold_summary.json`](./reports/v3/export_fold_summary.json)、[`shader_pack_summary.json`](./reports/v3/shader_pack_summary.json)、[`shader_verify.json`](./reports/v3/shader_verify.json)。GLES 校验环境：`OpenGL ES 3.2 Mesa 25.2.8 / llvmpipe`（软件光栅，**不是真机**）。

| 模型 | 训练参数 | 部署 GMACs/帧 | 折叠误差 / 烘焙误差 | baked-FP16 vs FP32 | FP16 `.bin` | INT8 `.int8.bin`（vs FP32） | GLES 3.2 vs PyTorch FP16 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L_540p_noprior` | 18.28K | 1.568 | 0 / 0 | 61.10 dB | 38.0 KB | 27.0 KB（46.30 dB） | 74.32 dB |
| `L_540p_prior` | 70.86K | 1.568 | 0 / 7.2e-7 | 61.42 dB | 142.6 KB | 83.0 KB（43.95 dB） | 74.58 dB |
| `S_540p_noprior` | 47.45K | 5.225 | 0 / 0 | 61.16 dB | 95.3 KB | 57.0 KB（43.90 dB） | 73.95 dB |
| `S_540p_prior` | 145.78K | 5.225 | 0 / 1.1e-6 | 61.24 dB | 289.4 KB | 159.5 KB（41.46 dB） | 74.56 dB |
| `P_540p_prior` | 205.39K | 23.907 | 0 / 7.2e-7 | 61.69 dB | 407.0 KB | 220.2 KB（44.75 dB） | 75.19 dB |
| `L_720p_noprior` | 17.26K | 2.555 | 0 / 0 | 61.62 dB | 36.0 KB | 26.0 KB（46.40 dB） | 73.74 dB |
| `L_720p_prior` | 65.55K | 2.555 | 0 / 7.7e-7 | 61.62 dB | 132.2 KB | 77.6 KB（46.94 dB） | 74.03 dB |
| `S_720p_noprior` | 35.54K | 6.619 | 0 / 0 | 61.16 dB | 72.0 KB | 45.0 KB（45.50 dB） | 73.78 dB |
| `S_720p_prior` | 105.05K | 6.619 | 0 / 8.9e-7 | 61.54 dB | 209.9 KB | 118.8 KB（44.38 dB） | 74.24 dB |
| `P_720p_prior` | 200.26K | 37.424 | 0 / 8.3e-7 | 61.46 dB | 395.7 KB | 212.4 KB（37.94 dB） | 74.45 dB |

- `prior` 模型的训练参数含 $K=4$ 基底，每 2s 烘焙后部署算力与同档 `noprior` 相同。
- 10 个 FP16 包全部 `< 420 KB`；GLES 着色器与 PyTorch 逐像素对齐 `73.7–75.2 dB`，`max_abs_err ≤ 9.3e-4`。
- `P_720p` 按 idea3.5 #357 加宽为 `stem 16 / mid 64 / body 3`，GMACs 从试点的 23.9 增至 37.4。
- 色度头：`chroma_S_540p.bin` 4.9 KB、`chroma_S_720p.bin` 22.8 KB（见 §2.2 负结果）。

### 1.4 发送端共享配方（Stage 6b）

来源：[`sender_opt_pareto.json`](./reports/v3/sender_opt_pareto.json)（24 个候选，4 段 Val 全覆盖，门控规则：每段 legacy BD-rate ≤ 0%）。

| 编码器 | 最优配方 | 老设备（Lanczos）BD-rate 最差 / 平均 | SR 设备 BD-rate（VMAF-NEG） |
| :--- | :--- | :---: | :---: |
| `libx264` | `aq-mode=2, aq-strength=0.85, psy-rd=0.95:0, deblock=-1:-1` | −0.15% / −2.85% | **−2.99%** |
| `libx265` | `aq-mode=2, no-sao, psy-rd=1.0, psy-rdoq=0, deblock=0:0` | −0.01% / −1.95% | **−2.78%** |

两个配方都满足双群体不退化：老设备不变差，开 SR 的设备再省约 3%。

### 1.5 SR 感知 ABR 仿真（Stage 7c）

来源：[`abr_sim_summary.json`](./reports/v3/abr_sim_summary.json)、[`empirical_sr_ladder.json`](./reports/v3/empirical_sr_ladder.json)。100 条混合网络 Trace（均值 4.75 Mbps，CV 0.52），档位 360p/540p/720p/1080p = 0.5/1.1/2.2/4.5 Mbps，VMAF 上限 88，设备权重 L/S/P = 0.25/0.55/0.20。

| 策略 | MB/min | 平均 VMAF-NEG | 卡顿率 | 切换次数 | CDN 节省（诚实值） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Standard ABR | 19.945 | 75.60 | 1.025% | 6.82 | — |
| **SR-Aware Rate-Cap（主策略）** | **16.201** | **76.66** | **0.861%** | **5.04** | **18.77%** |
| SR-Aware BOLA | 16.201 | 76.66 | 0.861% | 5.04 | 18.77% |
| SR-Aware RobustMPC | 15.511 | 76.28 | 0.599% | 5.13 | 22.23% |

- **分桶**：Easy（屏幕内容，35% 流量）节省 **53.64%**；Medium（life / tractor，45%）和 Hard（park_joy，20%）**主策略节省为 0%**，只换来 +1.21 / +0.41 VMAF-NEG 的画质提升（RobustMPC 下约 1.1–1.3%）。
- **分设备**：L 档 10.86%，S / P 档 21.41%。
- **VMAF 上限敏感性**：86 → 21.41%、88 → 18.77%、90 → 12.97%。
- 相比 V2 静态 ABR 的 `cdn_bytes_saving_pct = 0.0%`，V3 首次在通过“不退化门控”的前提下给出非零省流。

### 1.6 版本演进（相对 Lanczos3 的增益）

| 版本 / 最强模型 | 评测协议 | ΔPSNR-Y | ΔVMAF-NEG | BD-rate（VMAF-NEG）vs Lanczos | 包体 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| V1 `client_P_540p_prior` | 64 流 540p Val | +0.802 dB | +4.60 | −21.06% | — |
| V2 `client_P_540p_prior` | 64 流 540p Val | +0.910 dB | +4.96 | −22.57% | 26–141 KB |
| **V3.5 `client_P_540p_prior`** | 80 流 540p Val，120 帧，baked-FP16 | **+1.317 dB** | +4.91 | **−24.50%** | 36–407 KB |
| **V3.5 `client_P_720p_prior`**（新增） | 80 流 720p Val | +1.186 dB | +3.28 | −18.17% | 36–396 KB |

> V1/V2 用的是 64 流协议，V3.5 的 Val 增加了 CRF18 / CRF42 端点、改为 120 帧并走 baked-FP16 部署路径，绝对值不能直接对比，表中只比较相对 Lanczos 的增益。V1/V2 详细数据见 [`round1_v1_badcase_and_bdrate.json`](./reports/round1_v1_badcase_and_bdrate.json)、[`round2_v2_badcase_and_bdrate.json`](./reports/round2_v2_badcase_and_bdrate.json)。

---

## 二、结论、负结果与局限

### 2.1 主要结论

1. **满足端侧约束的单帧着色器能稳定打赢 Lanczos / FSR1**：10 个模型在 Val 和盲测上基本全线为正（唯一例外：`L_720p_noprior` 盲测 VMAF-NEG 持平略负），算力越高收益越大（L < S < P）。
2. **7D 码流先验 + CPU 预折叠是“免费”收益**：同档同算力下，`prior` 一致优于 `noprior`（盲测 540p S 档 BD-rate −3.50% → −7.03%），端侧零额外 MACs。
3. **部署链路闭环可信**：折叠误差为 0、烘焙误差 `≤ 1.1e-6`、GLES 3.2 着色器对齐 `> 73 dB`；所有报告分数都按真实部署路径算出。
4. **系统层省流来自内容自适应**：节省主要集中在易压内容（屏幕/UI），复杂自然内容上 SR 主要表现为画质提升，而不是省带宽。

### 2.2 负结果（如实记录）

| 项目 | 结果 | 说明 |
| :--- | :--- | :--- |
| **`YGuidedChromaHead` 色度头** | 540p：PSNR-U/V `37.319 / 38.809` vs bicubic `37.336 / 38.809`；720p：`38.938 / 40.358` vs bicubic `38.961 / 40.360` | **没有超过 bicubic**（差 0.00–0.02 dB）。工程上可直接用 bicubic 处理色度，色度头不作为贡献点 |
| **热片 Sidecar（336B/2s）** | 平均 222 B/2s，全部在预算内；相对 Lanczos BD-rate −5.90%，但**相对零样本 SR 为 +7.17%**（屏幕段 +0.75%） | 实例级微调**没有带来额外收益**，反而比通用模型差；保留为独立赛道的负结果 |
| **ABR Medium / Hard 桶** | 主策略省流 0% | 见 §1.5 |
| **`L_720p_noprior` 盲测** | VMAF-NEG −0.04，BD-rate vs Lanczos +0.45% | 最小档在 ×1.5 倍率、自然内容上已到能力边界 |

### 2.3 局限

- **Test 规模偏小**：盲测只覆盖 UVG 6 段、每段前 120 帧（120 fps 源，约 1 秒）、仅 VOD 网格。`dataset_manifest.json` 中的 2 段 Xiph Test（`in_to_tree` / `old_town_cross`）只编了 CRF18 / CRF42 端点流（`dataset/encoded/test/`），没有主编码网格，也没登记到流清单，因此**未参与盲测**。
- **Val 与 Test 增益差距明显**：Val（含合成屏幕段，Δ VMAF-NEG 达 +10.3）的增益显著高于 UVG 盲测，论文主结论应以盲测为准。
- **没有真机测试**：可部署性证据只有 GMACs / 包体 / Mesa llvmpipe 软件 GLES 对齐，没有真机延迟和功耗数据。
- **没有主观实验，也没有同算力 SOTA 对比和系统化消融**（`paper/list.md` Stage E / F / G 未执行）。
- **ABR 仿真**的阶梯和分桶都来自 4 段 Val 实测曲线，桶内样本很少（Easy、Hard 各只有 1 段）。

---

## 三、核心研发红线

1. **端侧部署硬红线**：推理期保持**纯单帧无状态直筒 GPU 着色器**，FP16 权重严格 `< 500 KB`（V3 内控 `< 420 KB`）；客户端不引入光流、多帧缓冲、Attention，也不依赖硬解器不暴露的 MV / 逐宏块 QP。
2. **CDN 与存量兼容红线**：坚持**共享 CDN 编码档位（0% 边缘缓存分裂）**与**双群体不退化**——发送端优化不得让未开超分的老终端退化（`BD-rate_legacy ≤ 0.0%`）。
3. **指标诚实与零泄漏红线**：以 `BD-rate (VMAF v0.6.1 NEG)`、`PSNR-Y`、$E_{\text{temporal}}$ 同向净赢为准，禁止靠 Halo 刷普通 VMAF；`Test` 按 `source_content_id` 物理隔离，只在权重冻结后跑一次。

---

## 四、交付物清单

| 类别 | 路径 | 内容 | 是否入 Git |
| :--- | :--- | :--- | :---: |
| 训练权重 | `checkpoints/v3/` | `ub_{540p,720p}_best.pt`、10 个 `client_*_best.pt`、2 个 `chroma_S_*_best.pt`（另有 `*_latest.pt`） | 否（云盘） |
| 权重指纹 | [`reports/v3/frozen_checkpoints_sha256.json`](./reports/v3/frozen_checkpoints_sha256.json) | 14 个 best 权重的 SHA256 与字节数 | 是 |
| 部署模型 | `outputs/v3/exported/*_deploy.pt` | 折叠后的 10 个部署模型 | 否（云盘） |
| 着色器权重 | `outputs/v3/shaders/` | 10 × FP16 `.bin` + 10 × INT8 `.int8.bin` + 2 个色度头 + `shader_pack_manifest.json` | 否（云盘） |
| 着色器源码 | [`client_sdk/shaders/client_sr_v3.comp`](./client_sdk/shaders/client_sr_v3.comp) | GLSL ES 3.2 Compute Shader（同目录的 `.bin` 是 V2 旧产物） | 是 |
| 评测报告 | [`reports/v3/`](./reports/v3/) | Val / Test BD-rate、折叠、打包、GLES 校验、发送端配方、Sidecar、ABR | 是 |
| 训练日志 | `logs/v3/` | 各模型 metrics CSV 与 `v3_formal_pipeline.log` | 否（云盘） |
| 历史基线 | `reports/round{1,2}_*.json`、`checkpoints/ta_540p_*.pt`、`checkpoints/client_*_540p_*.pt` | V1 / V2 归档 | 报告入 Git |

云盘主目录：`/content/gdrive/MyDrive/colab/video-chaofen`（或 `/content/drive/MyDrive/colab/video-chaofen`）。数据集分片在其 `dataset/compact_shards/` 下（45 个基础分片 + `val_y_cache.tar` + `v3_supplement.tar` + `v35_eval_encoded.tar`）。最后一个是 V3.5 评测新增的 Val/Test 端点流和 UVG 多 CRF 网格，`resume_on_new_instance.sh` 不会自动解压，需要时在项目根目录手动 `tar -xf`。

---

## 五、目录结构

```text
video-chaofen/
├── abr_simulator/simulate.py        # 三桶内容复杂度 × L/S/P 设备 × 多策略 ABR 仿真
├── checkpoints/                     # v3/（最终权重）、pilot_v3/（试点）、V2 收官权重
├── client_sdk/
│   ├── baselines/fsr1.py            # Lanczos3 / FSR1 对照基线
│   ├── pack_shader_weights.py       # FP16 (.bin) 与对称 INT8 (.int8.bin) 打包
│   ├── verify_compute_shader.py     # 无头 EGL + OpenGL ES 3.2 逐像素对齐校验
│   └── shaders/client_sr_v3.comp    # GLSL ES 3.2 Compute Shader 源码
├── configs/encoding_grid.yaml       # VOD / Live VBV 编码网格与 BT.709 色彩契约
├── dataset/                         # 本地紧凑数据集（gt_compact/ encoded/ raft_flow/ y_cache/ v3_supplement/）
├── logs/v3/                         # V3 正式流水线日志与 metrics CSV
├── manifests/                       # dataset_manifest / streams / encoded_streams / dedup_audit /
│                                    # v3_supplement_streams / uvg_test_bdrate_streams
├── outputs/v3/                      # exported/（部署模型）、shaders/（着色器权重包）
├── paper/                           # 论文综述框架 paper_survey_outline.md 与实验清单 list.md
├── reports/
│   ├── v3/                          # ★ 最终报告
│   ├── pilot_v3/                    # V3 试点报告
│   └── round1_*/round2_*            # V1 / V2 归档报告
├── research_core/
│   ├── client_archs/models.py       # ClientSRNet、HyperBasisConv3x3、Seam3DLUT、QPAdaptiveTrustClamp、YGuidedChromaHead
│   ├── upper_bound/models.py        # TANet、UpperBoundMultiFrameNet
│   ├── losses_distill/losses.py     # FastVIFNeg、PhaseAwareFFT、LaplacianGatedAntiHalo、MultiHopTemporal 等
│   ├── export/ & fold_and_verify.py # 折叠、先验烘焙与校验
│   ├── sender_opt/                  # search_shared_recipe.py、optimize_hot_vod_sidecar.py
│   ├── dataset.py / compact_storage.py
│   ├── train_upper_bound.py         # Stage 2：多帧上限教师
│   ├── train_multi_client_gpu.py    # Stage 3：一师五生联合蒸馏
│   └── train_chroma_head.py         # Stage 4：色度头
├── scripts/
│   ├── run_v3_graduation_pipeline.py # V3 7 阶段总控（幂等跳过 + 断点续训 + Git/云盘收官）
│   ├── test_infra_and_models.py     # 折叠/烘焙/打包/D4/损失/torch.compile 单测
│   ├── data_governance/             # 数据下载、编码、增补、Val 端点、UVG Test 网格、分片同步
│   ├── eval_protocol/               # BD-rate 评测（PCHIP+Akima、VMAF-NEG/Phone、baked-FP16）
│   └── offline_raft/precompute_raft.py
├── src/                             # gdrive_sync.py（原子写 + 云盘同步）、keepalive.py（看门狗）
├── tools/                           # vmaf 二进制与模型（vmaf_v0.6.1 / neg / 4k）
├── colab_sync.sh / resume_on_new_instance.sh / start_dsh_2.sh
└── keep_alive.ipynb / colab_keepalive.ipynb
```

> V1 归档目录 `archive/round1_150ep/` 不在当前工作区（被 `.gitignore` 排除），如需请从云盘恢复。

---

## 六、复现命令

```bash
cd /root/workspace/video-chaofen
export PYTHONPATH=$PWD
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

### 6.1 新实例恢复环境与数据

```bash
# 只恢复代码 / 数据（46 个基础分片 + v3_supplement.tar），不自动启动流水线
bash /content/gdrive/MyDrive/colab/video-chaofen/resume_on_new_instance.sh --restore-only
```

### 6.2 从头复跑 V3 全流程（约 30–34 GPU 小时，单卡 RTX PRO 6000 96GB）

```bash
python3 -u scripts/test_infra_and_models.py                         # 单元测试
python3 -u scripts/run_v3_graduation_pipeline.py --mode pilot        # 可选：全链路快速冒烟
python3 -u scripts/run_v3_graduation_pipeline.py --mode formal \
    >> logs/v3/v3_formal_pipeline.log 2>&1                           # Stage 1→7，支持 --from-stage N
```

| Stage | 内容 | 关键入口 |
| :---: | :--- | :--- |
| 1 | V3 增补训练流（4,180 条） | `scripts/data_governance/build_v3_supplement.py` |
| 2 | `T=7` 多帧上限教师（540p / 720p 各 45 epoch） | `research_core/train_upper_bound.py` |
| 3 | 五档学生蒸馏（各 120 epoch，`--compile`，QAT 109–120） | `research_core/train_multi_client_gpu.py --arch-version v3` |
| 4 | 双倍率色度头（25 epoch） | `research_core/train_chroma_head.py` |
| 5 | 折叠 + 烘焙 + FP16/INT8 打包 | `research_core/fold_and_verify.py`、`client_sdk/pack_shader_weights.py` |
| 6 | GLES 3.2 校验、发送端配方、热片 Sidecar | `client_sdk/verify_compute_shader.py`、`research_core/sender_opt/*` |
| 7 | Val 评测、实测 PCHIP 阶梯、ABR 仿真 | `scripts/eval_protocol/eval_models_bdrate_and_badcases.py --baked-fp16`、`abr_simulator/simulate.py` |

### 6.3 只复现最终评测（使用已冻结权重）

```bash
# 1) 核对权重指纹
python3 - <<'EOF'
import hashlib, json, pathlib
ref = json.load(open("reports/v3/frozen_checkpoints_sha256.json"))["checkpoints"]
for name, meta in ref.items():
    h = hashlib.sha256(pathlib.Path("checkpoints/v3", name).read_bytes()).hexdigest()
    print("OK " if h == meta["sha256"] else "BAD", name)
EOF

# 2) Val 评测
for r in 540p 720p; do
  python3 -u scripts/eval_protocol/eval_models_bdrate_and_badcases.py \
    --ckpt-dir checkpoints/v3 --res $r --split val --max-frames 120 --baked-fp16 \
    --report-out reports/v3/eval_${r}_bdrate.json
done

# 3) Test 盲测（先生成 UVG 多 CRF 网格；只能在权重冻结后执行）
python3 -u scripts/data_governance/build_uvg_test_bdrate_grid.py
for r in 720p 540p; do
  python3 -u scripts/eval_protocol/eval_models_bdrate_and_badcases.py \
    --ckpt-dir checkpoints/v3 --res $r --split test --max-frames 120 --baked-fp16 \
    --report-out reports/v3/eval_test_${r}_bdrate.json
done
# 也可以：run_v3_graduation_pipeline.py --mode formal --from-stage 7 --run-final-blind-test
```

---

## 七、运维与云盘（仅复跑时需要）

项目已结项，后台流水线与守护进程不需要继续运行。复跑时的运维细节见 [`COLAB_OPS.md`](./COLAB_OPS.md)，要点如下：

```bash
bash colab_sync.sh --status    # 同步 / 保活守护进程、Pipeline、Git HEAD 与心跳
bash colab_sync.sh --verify    # 云盘原子读写自检
bash colab_sync.sh --sync      # 立即同步一次
tail -f logs/v3/v3_formal_pipeline.log
```

- **保活**：纯 SSH / VS Code 接入时，打开 [`keep_alive.ipynb`](./keep_alive.ipynb)，选择 *Existing Jupyter Server → `http://172.28.0.12:9000`* 运行，确认 `jupyter=k=1,c=1`。
- **持久化**：`src/gdrive_sync.py` 在训练中原子同步权重和日志；`colab_sync.sh` 30 s 增量 `rsync` 并每 5 分钟刷新 `git_repo_backup.tar.gz`；数据集以 tar 分片存放于云盘。
- **自动重启开关**：`logs/v3_pipeline.enabled` 存在时，`src/keepalive.py` 会自动重新拉起流水线。结项时该文件已移除，复跑时需要重新 `touch`。

---

## 八、文档索引

| 文档 | 内容 | 状态 |
| :--- | :--- | :--- |
| [`README.md`](./README.md) | 项目总览与最终结果 | ✅ 结项版 |
| [`jiaojie.md`](./jiaojie.md) | 交接文档（最终状态 + 复跑 SOP） | ✅ 已更新 |
| [`final_check.md`](./final_check.md) | 结项 / 实例结束前核查清单与历史记录 | ✅ 已更新 |
| [`V35_RUNBOOK.md`](./V35_RUNBOOK.md) | V3.5 正式运行的实际配置 | 归档 |
| [`COLAB_OPS.md`](./COLAB_OPS.md)、[`Colab多终端共享SSH与DSH使用说明.md`](./Colab多终端共享SSH与DSH使用说明.md)、[`agent-colab.md`](./agent-colab.md)、[`pro6000-2.md`](./pro6000-2.md) | Colab / 多机运维 | 归档 |
| [`idea.md`](./idea.md)、[`idea2.md`](./idea2.md)、[`idea3.md`](./idea3.md)、[`idea3.5.md`](./idea3.5.md) | 各轮算法设计（V1 → V3.5，`#301–#368`） | 归档 |
| [`低码率视频编码与超分辨率联合优化系统_项目规划书.md`](./低码率视频编码与超分辨率联合优化系统_项目规划书.md) | 立项规划书 | 归档 |
| [`paper/paper_survey_outline.md`](./paper/paper_survey_outline.md)、[`paper/list.md`](./paper/list.md) | 论文综述框架与待补实验清单 | 待续 |

---

## 九、后续工作建议

按论文投稿优先级排序（详见 [`paper/list.md`](./paper/list.md)）：

1. **扩充盲测集**：为 Xiph 2 段 Test 补齐主编码网格并登记到清单，并按 `list.md` Stage B 加入更多外部公开序列（≥ 24 段、全帧、含 Live）。
2. **同算力 SOTA 对比**（Stage E）：ESPCN / FSRCNN / ECBSR / RLFN / SPAN。
3. **系统化消融**（Stage F）：7D 先验、HyperBasis、多帧教师、各损失项、QAT。
4. **统计检验**：Wilcoxon / Bootstrap 置信区间。
5. **端侧可行性**（Stage G）：每帧读写量与 Roofline 延迟估算，条件允许时做真机测量。
6. **补充感知指标**：LPIPS / DISTS / MS-SSIM / tOF / tLP。
7. 色度头和热片 Sidecar 可以从系统中移除，或作为负结果写进论文附录。
