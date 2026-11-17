# video-chaofen（CodecSR-Client）

> **低码率视频编码与客户端实时超分辨率联合优化系统（V3 全栈工程版 · `arch_version="v3"`）**  
> 面向点播（VOD）与低延迟直播（Live VBV）场景，通过**共享 CDN 编码档位 + 2 秒分片级 7D 无碰撞先验与 $K=4$ 正交核基底 CPU 预折叠 + 端侧单帧无状态轻量 GPU 着色器（`< 420 KB` FP16 权重）**，在客户端实时恢复 1080p 画质，实现同感知画质下的下行 CDN 流量节省与弱网 QoE 提升。

---

## 零、 项目总览（一页读懂本工作）

### 0.1 我们在解决什么问题？

视频平台 CDN 下行流量是核心成本。思路是**给客户端发 540p / 720p 低分辨率码流，让手机 / PC 的 GPU 实时超分回 1080p**，用端侧闲置算力换下行带宽。真正落地有三个硬约束，现有学术方法基本都没满足：

1. **手机系统硬解（MediaCodec / VideoToolbox）不暴露运动矢量和宏块 QP**，依赖 MV / 残差的压缩视频超分方法（如 CAVSR、压缩域 VSR）没法用；
2. **端侧每帧只有几毫秒、几 GMACs 的预算**，只能跑单帧、无状态、纯 3×3 卷积链的着色器，多帧 / Transformer / 光流都不行；
3. **CDN 档位要和不开超分的老设备共用**（不能为了 SR 单独建档位，否则缓存命中下降），发送端任何改动都不能让老设备画质变差。

### 0.2 用了哪些数据集？

| 划分 | 来源 | 规模 | 用途 |
| :--- | :--- | :--- | :--- |
| **Train（基础湖）** | `Inter4K`（4K→1080p 抗混叠下采样）1,000 段 + `MCL-JCV` 30 段 + `Xiph` 19 段 + 合成屏幕/弹幕 1 段 | **1,050** 个独立源场景（按 `source_content_id` 隔离），`8,368` 条紧凑基础流 | 训练上限教师与端侧学生 |
| **Train（V3 增补，仅 Train）** | [`manifests/v3_supplement_streams.jsonl`](./manifests/v3_supplement_streams.jsonl)（[`build_v3_supplement.py`](./scripts/data_governance/build_v3_supplement.py) 生成并校验 `dedup=PASS`） | **4,180** 条流（200 段 `CRF 18–40` 全谱与 `720p HEVC Live`/`x264 CRF 32` 补缺 + 80 段矢量文字/弹幕/游戏 HUD 合成 + 60 段 `NVENC`/二压 UGC/ISP 轻噪退化） | 消除 V2 97% CRF 单点坍缩、`720p` HEVC Live 缺口及屏幕 83× 欠采样 |
| **Val** | `Xiph`：`life` / `park_joy` / `tractor` + 合成屏幕弹幕 `synth_screen_val` | 4 段 × 16 种编码 = **64 条 540p + 64 条 720p 验证流** | 选模、Badcase 诊断、三桶 ABR 阶梯标定 |
| **Test（冻结）** | `UVG` 6 段（beauty / bosphorus / honeybee / jockey / shakendry / yachtride）+ `Xiph` 2 段（in_to_tree / old_town_cross） | 8 段（后续按 [`paper/list.md`](./paper/list.md) 仅从外部未见公开序列扩充） | 全程冻结，留作论文终局出分 |

- **去重审计**：跨集合 `pHash + SSIM` 检查 `flagged_count = 0`（[`manifests/dedup_audit.json`](./manifests/dedup_audit.json)），V3 合成屏幕增广逐段通过 `is_duplicate_of_eval` 零重合校验。
- **编码网格**（[`configs/encoding_grid.yaml`](./configs/encoding_grid.yaml)）：`libx264` / `libx265` × **VOD**（`medium`、GOP 2s、`bframes=3`）与 **Live VBV**（`veryfast`、无 B 帧、VBV 限速）× `540p / 720p / 1080p`，BT.709 TV range 色彩契约。
- **离线辅助数据**：RAFT 预计算的相邻帧光流 + 前后向遮挡掩码（`compact_int8_v1`，仅训练期用，推理时零光流）。

### 0.3 用了哪些算法？为什么用？（V3 全栈）

| 模块 | V3 算法实现 | 为什么这么选 |
| :--- | :--- | :--- |
| **端侧骨干** | `L/S`: `PixelUnshuffle(÷2)` → 低分空间纯 `3×3` 卷积链 + `SPAN-Lite` 无参长跳跃 + `PixelShuffle(×4 / ×3)`；`P`: **无状态双尺度沙漏（`2-Scale Hourglass`）**（`540p/720p` 浅层 → `2×` 降入深层主干 → 回升重建）；`L` 档附带 `17×17×17` **`Seam3DLUT`** 硬件 TMU 查表；输出端 **`QPAdaptiveTrustClamp`** 软信任域钳位 | 在低分空间卷积感受野翻倍、访存减半；`Client-P` 沙漏在降算力前提下覆盖 `>64×64` HEVC CTU；软包络钳位用 4 条 ALU 指令物理封杀文字白边（Halo）与高码率掉点 |
| **重参数化与相位先验** | 范数解耦五分支 **`SeqECBRepConv2d`**（Strict-FP32 核折叠，`expand_1x1` 单位 Frobenius 归一化防 14 次幂梯度爆炸）+ **模 16 宏块/CTU 相位偏置 `phase_bias`** + `bicubic` 残差底座 + `PReLU` + **宏块保相 `D4` 八重对称增广** | 消除 Ep 31 式中期突刺塌陷；模 16 区分宏块/CTU 边界与真实边缘；`D4` 翻转/90° 转置（含光流矢量同步变换）零成本补齐 `9:16` 竖屏与 8× 多样性 |
| **7D 先验与动态核预折叠** | **7D 无碰撞先验** `[qp_norm, codec_id, is_live_vbv, log_bpp_norm, rd_complexity, is_screen_content, has_prior]` + **全栈（含 `tail`）$K=4$ 正交核基底 `HyperBasisConv3x3`**，每 2s 分片在 CPU 调用 `bake_segment_prior()` 线性合成为单套静态 `3×3` 卷积核 | 突破逐通道标量缩放上限与高码率 HEVC 反噬，同时保持端侧着色器 **0 FiLM/Basis MACs/frame** |
| **双倍率多帧上限教师与蒸馏** | `T=7` 双向光流 **`UpperBoundMultiFrameNet`**（软溅射 `invert_flow_soft_splat` 修复反向流错位 + `1.5×` 亚像素头对齐 + 逐帧包长比 $r_t$ 引导跨 I/P/B 借纹理）+ **Haar 小波高频置信蒸馏 + `1×1` 特征投影蒸馏** | 冲破单帧 `TA-Net (29.625 dB)` 封顶，在离线利用 I/P 关键帧纹理教导单帧学生 |
| **损失与训练策略** | **Strict-FP32 四尺度可微 `DifferentiableVIFNegLoss (g≤1)`** + `PhaseAwareFFTLoss`（幅度+复数相位）+ `LaplacianGatedAntiHaloEdgeLoss`（消除 33% 分位数模糊偏置）+ `BicubicNonRegressionMarginLoss` + 光度置信门控 `MultiHopTemporalLoss (Δt∈{1,2,4})` + QP 门控感知退火；**Z-Score 尖峰熔断** + `torch.compile + fused AdamW` + Phase-C 微重启（`Pure L2 + VIF-NEG`）+ **真全层 `STE-FP16 QAT`（`ema_qat`）+ `baked-FP16` 多指标 Pareto Model Soup** | 1:1 对齐 `VMAF-NEG`、压制 `bframes=3` 四帧呼吸闪烁、消灭 QAT 漏选与训推误差 |
| **全彩与端侧着色器闭环** | 双倍率 **`YGuidedChromaHead`**（`540p×2` & `720p×1.5`）+ **`client_sr_v3.comp`** 可执行 GLSL ES 3.2 Compute Shader（无头 `EGL` 校验 `PSNR > 73 dB`）+ **`CSR1` FP16 & `CSR8` 对称逐通道 NPU INT8 打包** + 热片 **`336B/2s` 实例外挂独立赛道** + `x264/x265` 双群体零劣化共享配方搜索 | 打通亮度+色度、GPU Shader + NPU INT8 与端云编码协同全栈交付 |
| **评测与 ABR 仿真** | **PCHIP + Akima** 共同区间 BD-rate（`VMAF-NEG` / `VMAF-Phone` / `PSNR-Y` / `$E_{\text{temporal}}$` / `halo`）+ **三桶内容复杂度（Easy/Medium/Hard）× 三档设备（L/S/P）** 真实网络 Trace ABR 仿真 | 用双倍率实测曲线驱动真实业务省流评估 |

### 0.4 项目演进效果与 V3 当前进度

- **V1 → V2（已完成归档）**：V2 150 轮一师五生联合蒸馏已全面收官（[`reports/round2_v2_badcase_and_bdrate.json`](./reports/round2_v2_badcase_and_bdrate.json)）：最强 `Client-P` 相对 Lanczos **+0.91 dB PSNR-Y / +4.96 VMAF-NEG**，BD-rate(VMAF-NEG vs 1080p) **`-21.38%`**（`x264 -30.93% / x265 -11.82%`），`Client-S:prior` `-13.56%`，FP16 包体 `26–141 KB`。同时暴露出 97% CRF 坍缩、HEVC CRF 22 先验反噬、屏幕内容 `halo=0.486`、`720p` 缺失导致静态 ABR `cdn_bytes_saving_pct = 0.0%` 等问题，促成 V3 全面升级。
- **V3 全栈工程验证（已通过）**：全系 10 个核心模型（`540p×2` & `720p×1.5`）均已通过 `fold_and_verify.py`（`fold=0.0`, `bake < 1e-6`, `baked_fp16_psnr > 62 dB`）、FP16 (`36–407 KB < 420 KB`) & INT8 (`26–220 KB`) 打包、以及无头 **OpenGL ES 3.2** 计算着色器逐像素对齐检验（[`reports/pilot_v3/shader_verify.json`](./reports/pilot_v3/shader_verify.json) 实测 **`73.71–75.29 dB` PSNR**）。
- **V3 正式全量训练（正在后台运行中 🔄）**：由 [`scripts/run_v3_graduation_pipeline.py`](./scripts/run_v3_graduation_pipeline.py)（`--mode formal`）统一调度 Stage 1–7：
  - **Stage 1（已完成 ✅）**：生成 `4,180` 条 V3 增补训练流，归档云盘 `v3_supplement.tar`（`6,205.5 MB`）并提交 Git（`c7616ca`）；
  - **Stage 2（进行中 🔄）**：训练 `T=7` 双向多帧上限教师 `UB-540p`（第 9 轮 Val PSNR 已达 **`29.654 dB`**，超越上代 120 轮单帧 `TA-Net` 的 `29.625 dB`）与 `UB-720p`；
  - **Stage 3–7（排队自动接续）**：`540p` 与 `720p` 双倍率 150 轮 V3 蒸馏（`--compile`）→ 双倍率 `UV` 色度头 → 折叠打包 → GLES 3.2 校验 + 发送端配方 + 热片 Sidecar → 双倍率评测与三桶 ABR 仿真。

---

## 一、 核心研发红线（Architectural Red Lines）

1. **端侧部署硬红线**：推理期保持**纯单帧无状态直筒 GPU 着色器架构**，FP16 打包权重严格 `< 500 KB`（V3 内部控制 `< 420 KB`）；不在客户端引入光流计算、多帧特征缓冲、Attention 大矩阵乘，也不依赖硬解器不暴露的运动矢量（MV）或逐宏块 QP 表。
2. **CDN 与存量兼容性红线**：坚持**共享 CDN 编码档位（`0%` 边缘缓存分裂）**与**双群体不退化刚性约束**——任何发送端下采样或编码配方优化不得让未开启超分的存量终端画质退化（`BD-rate_legacy <= 0.0%`）。
3. **指标诚实与零泄漏红线**：以 **`BD-rate (VMAF v0.6.1 NEG)`**、**`PSNR-Y`** 与遮挡感知时域一致性 **`$E_{\text{temporal}}$`** 同向净赢为准，严禁靠制造边缘过冲白边（Halo）刷高普通 VMAF；`Test` 集按 `source_content_id` 严格物理隔离并去重，严禁调参触碰或将已进 `Train` 的 `MCL-JCV` 挪入 `Test`。

---

## 二、 版本演进与 V3 全栈技术规格

### 2.1 第一轮（V1）与第二轮（V2）归档基线（64 条 540p 验证流）

第一轮产物归档于 `archive/round1_150ep/`（[`reports/round1_v1_badcase_and_bdrate.json`](./reports/round1_v1_badcase_and_bdrate.json)），第二轮产物归档于 [`reports/round2_v2_badcase_and_bdrate.json`](./reports/round2_v2_badcase_and_bdrate.json)。  
验证基线：`A1_lanczos3`（`28.368 dB` / `VMAF-NEG 57.04` / `E_temporal 0.013255`）；`A1plus_fsr1`（`26.610 dB` / `VMAF-NEG 57.07` / `E_temporal 0.018041`）。

| 版本 / 模型 (`ep 150`) | 单帧算力 | `PSNR-Y` (vs Lanc) | `VMAF-NEG` (vs Lanc) | `$E_{\text{temporal}}$` | `halo` | `BD-rate (VMAF-NEG vs Lanc)` | `BD-rate (vs 1080p)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| V1 `client_L_540p_noprior` | `1.57G` | `28.523 dB` (`+0.155`) | `58.75` (`+1.71`) | `0.013078` | `0.155` | `-8.72%` | `-11.04%` *(7对)* |
| V1 `client_S_540p_prior` | `5.23G` | `28.746 dB` (`+0.378`) | `59.85` (`+2.81`) | `0.012842` | `0.136` | `-13.97%` | `-8.17%` |
| V1 `client_P_540p_prior` | `29.41G` | `29.170 dB` (`+0.802`) | `61.64` (`+4.60`) | `0.012486` | `0.101` | `-21.06%` | `-20.16%` |
| **V2 `client_L_540p_noprior`** | `1.57G` | `28.697 dB` (`+0.329`) | `59.43` (`+2.39`) | `0.012926` | `0.137` | `-12.12%` | `-3.13%` / `-9.32%` |
| **V2 `client_L_540p_prior`** | `1.57G` | `28.685 dB` (`+0.317`) | `59.50` (`+2.45`) | `0.012848` | `0.137` | `-12.67%` | `-6.95%` / `-10.06%` |
| **V2 `client_S_540p_noprior`** | `5.23G` | `28.842 dB` (`+0.473`) | `60.33` (`+3.28`) | `0.012876` | `0.129` | `-16.18%` | `-11.22%` / `-15.15%` |
| **V2 `client_S_540p_prior`** | `5.23G` | `28.911 dB` (`+0.543`) | `60.60` (`+3.56`) | `0.012757` | `0.123` | `-17.32%` | `-13.56%` / `-16.36%` |
| **V2 `client_P_540p_prior`** | `29.41G` | **`29.278 dB`** (`+0.910`) | **`62.00`** (`+4.96`) | **`0.012429`** | **`0.094`** | **`-22.57%`** | **`-21.38%` / `-23.14%`** |

---

### 2.2 当前版本（V3，`arch_version="v3"`）端侧十模型架构与校验实测参数

依据 [`research_core/client_archs/models.py`](./research_core/client_archs/models.py) 与 V3 全流程导出/着色器校验报告（[`reports/pilot_v3/export_fold_summary.json`](./reports/pilot_v3/export_fold_summary.json)、[`shader_pack_summary.json`](./reports/pilot_v3/shader_pack_summary.json)、[`shader_verify.json`](./reports/pilot_v3/shader_verify.json)）：

| 分辨率 (`倍率`) | 模型档位 | 训练参数 (`params`) | 单帧算力 (`Deploy GMACs`) | FP16 `.bin` (`<420 KB`) | INT8 `.int8.bin` | 折叠误差 / 烘焙误差 | `Baked FP16` vs `FP32` | 无头 GLES 3.2 对齐 PSNR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`540p → 1080p (×2)`** | **`client_L_540p_noprior`** | `18.28K` | `1.568` | `38.02 KB` | `27.02 KB` | `0.0` / `0.0` | `62.84 dB` | `74.37 dB` |
| **`540p → 1080p (×2)`** | **`client_L_540p_prior`** | `70.85K` *(烘焙等效 `18.28K`)* | `1.568` | `142.18 KB` | `82.37 KB` | `0.0` / `2.38e-7` | `62.70 dB` | `74.91 dB` |
| **`540p → 1080p (×2)`** | **`client_S_540p_noprior`** | `42.47K` | `5.225` | `85.38 KB` | `47.09 KB` | `0.0` / `0.0` | `62.78 dB` | `74.35 dB` |
| **`540p → 1080p (×2)`** | **`client_S_540p_prior`** | `140.78K` *(烘焙等效 `42.47K`)* | `5.225` | `279.09 KB` | `148.98 KB` | `0.0` / `1.79e-7` | `62.75 dB` | `74.48 dB` |
| **`540p → 1080p (×2)`** | **`client_P_540p_prior`** *(双尺度沙漏)* | `205.37K` *(烘焙等效 `164.00K`)* | **`23.907`** *(较 V2 降 19%)* | `406.63 KB` | `219.60 KB` | `0.0` / `1.19e-7` | `62.83 dB` | `74.28 dB` |
| **`720p → 1080p (×1.5)`** | **`client_L_720p_noprior`** | `17.26K` | `2.555` | `36.03 KB` | `26.00 KB` | `0.0` / `0.0` | `62.55 dB` | `73.76 dB` |
| **`720p → 1080p (×1.5)`** | **`client_L_720p_prior`** | `65.53K` *(烘焙等效 `17.26K`)* | `2.555` | `131.80 KB` | `77.03 KB` | `0.0` / `1.64e-7` | `62.51 dB` | `73.83 dB` |
| **`720p → 1080p (×1.5)`** | **`client_S_720p_noprior`** | `30.57K` | `6.619` | `62.13 KB` | `35.09 KB` | `0.0` / `0.0` | `62.47 dB` | `73.71 dB` |
| **`720p → 1080p (×1.5)`** | **`client_S_720p_prior`** | `100.06K` *(烘焙等效 `30.57K`)* | `6.619` | `199.53 KB` | `108.27 KB` | `0.0` / `1.79e-7` | `62.40 dB` | `73.90 dB` |
| **`720p → 1080p (×1.5)`** | **`client_P_720p_prior`** *(双尺度沙漏)* | `135.98K` *(烘焙等效 `99.73K`)* | **`23.855`** | `269.66 KB` | `146.54 KB` | `0.0` / `6.56e-7` | `63.05 dB` | `75.29 dB` |

> 配套双倍率色度头 [`YGuidedChromaHead`](./research_core/client_archs/models.py#L626-L660)：`chroma_S_540p.bin`（`4.9 KB`）与 `chroma_S_720p.bin`（`22.8 KB`）。

---

## 三、 目录结构

```text
video-chaofen/
├── abr_simulator/
│   └── simulate.py                  # Stage 7c: 三桶内容复杂度 × 设备档位网络 Trace ABR 仿真
├── archive/round1_150ep/            # V1 150 轮历史权重、日志与报告归档
├── checkpoints/
│   ├── v3/                          # V3 正式产物：ub_{540p,720p}_*.pt、10 档学生 & chroma_*.pt
│   ├── pilot_v3/                    # V3 全流程试点验证权重
│   └── ta_540p_*.pt & client_*.pt   # V2 正式 150 轮收官检查点
├── client_sdk/
│   ├── baselines/fsr1.py            # Lanczos3 与 FSR1 端侧对照基线
│   ├── pack_shader_weights.py       # Stage 5b: 批量打包 FP16 (.bin) 与对称 INT8 (.int8.bin) 权重
│   ├── verify_compute_shader.py     # Stage 6a: 无头 EGL + OpenGL ES 3.2 编译运行与逐像素对齐校验
│   └── shaders/client_sr_v3.comp    # 可执行 GLSL ES 3.2 Compute Shader 源码与 V2 .bin 产物
├── configs/encoding_grid.yaml       # VOD / Live VBV 多码率编码与 BT.709 色彩契约配置
├── dataset/                         # 本地紧凑数据集 (gt_compact/, encoded/, raft_flow/, y_cache/, v3_supplement/)
├── logs/
│   └── v3/                          # V3 正式总控日志 v3_formal_pipeline.log 与各阶段 metrics CSV
├── manifests/
│   ├── dataset_manifest.json / encoded_streams.jsonl / streams.jsonl / dedup_audit.json
│   └── v3_supplement_streams.jsonl  # V3 Stage 1 生成的 4,180 条合规训练集增补流清单
├── outputs/v3/                      # V3 折叠模型 (*_deploy.pt) 与导出着色器权重包
├── paper/                           # 论文筹备：顶刊顶会综述框架 (paper_survey_outline.md) 与待补实验清单 (list.md)
├── reports/
│   ├── round1_v1_badcase_and_bdrate.json / round2_v2_badcase_and_bdrate.json
│   ├── pilot_v3/                    # V3 试点全套验证报告
│   └── v3/                          # V3 正式全量产出报告 (eval, fold, shader, sender_opt, hot_vod, abr)
├── research_core/
│   ├── client_archs/models.py       # V1/V2/V3 ClientSRNet, HyperBasisConv3x3, Seam3DLUT, QPAdaptiveTrustClamp, YGuidedChromaHead
│   ├── compact_storage.py           # 短 GOP MP4 解码、compact_int8_v1 RAFT 编解码与 /dev/shm 池管理
│   ├── dataset.py                   # CodecSRClipDataset, 5D/7D 无碰撞先验与分层逆频次温度采样
│   ├── export/                      # fold_and_verify.py & pack_shader_weights.py 核心逻辑
│   ├── losses_distill/losses.py     # DifferentiableVIFNegLoss, PhaseAwareFFTLoss, LaplacianGatedAntiHaloEdgeLoss, MultiHopTemporalLoss 等
│   ├── sender_opt/
│   │   ├── search_shared_recipe.py  # Stage 6b: 双群体零劣化共享编码配方帕累托寻优 (x264/x265)
│   │   └── optimize_hot_vod_sidecar.py # Stage 6c: 热片 336B/2s 分片实例级外挂独立赛道（计入总码率）
│   ├── train_upper_bound.py         # Stage 2: T=7 双向光流与包大小感知多帧上限教师训练
│   ├── train_multi_client_gpu.py    # Stage 3: V2/V3 共享教师 + RAM/VRAM 常驻一师五生联合蒸馏引擎
│   ├── train_chroma_head.py         # Stage 4: 冻结亮度主干训练双倍率 YGuidedChromaHead
│   └── upper_bound/models.py        # TANet & UpperBoundMultiFrameNet (软溅射反向光流 + 帧相对比特比先验)
├── scripts/
│   ├── run_v3_graduation_pipeline.py # V3 7 阶段全自动编排总控（幂等跳过 + 步级断点续训 + 云盘/Git 阶段收官）
│   ├── test_infra_and_models.py     # V1/V2/V3 折叠/烘焙/打包/D4 等变性/损失/CUDA torch.compile 单测
│   ├── auto_full_pipeline.py        # V2 历史全自动编排器
│   ├── data_governance/             # build_v3_supplement.py、分片打包守护与 reconcile_restored_dataset.py
│   ├── eval_protocol/               # 64 流 PCHIP+Akima BD-rate、VMAF-NEG+Phone、baked-FP16 审计脚本
│   └── offline_raft/precompute_raft.py
├── src/
│   ├── gdrive_sync.py               # 第 1 层原子文件写入与 Google Drive 同步库
│   └── keepalive.py                 # 45s 后台看门狗（支持 V3/V2 三态自愈、空载 GPU 短脉冲、23.5h 预同步）
├── tools/                           # vmaf 二进制与 vmaf_v0.6.1 / vmaf_v0.6.1neg / vmaf_4k 模型文件
├── colab_sync.sh                    # 云盘恢复、同步、30s 守护进程、状态/校验命令入口
├── keep_alive.ipynb                 # VS Code / Jupyter k=0 -> k=1 保活笔记本（附 V3 实时日志尾行）
├── colab_keepalive.ipynb            # 同款兼容副本
├── resume_on_new_instance.sh        # 新 Colab 实例单命令恢复与 V3 全量接力续训入口
└── README.md / COLAB_OPS.md / jiaojie.md / final_check.md / pro6000-2.md / idea*.md / agent-colab.md
```

---

## 四、 快速开始与 V3 全流程命令（Stage 1–7）

### 4.1 新实例一键恢复并接力 V3 全量流水线

在 Colab 挂载 Google Drive（`/content/drive` 或 `/content/gdrive`）后执行：

```bash
# 全自动恢复代码/paper/.git、4 并发解压 46 基础分片 + v3_supplement.tar、对账并接续 V3 Stage 1-7 流水线
bash /content/gdrive/MyDrive/colab/video-chaofen/resume_on_new_instance.sh

# 若仅恢复环境与数据、暂不自动启动流水线：
bash /content/gdrive/MyDrive/colab/video-chaofen/resume_on_new_instance.sh --restore-only
```

### 4.2 V3 总控与分阶段手动运行命令

```bash
cd /root/workspace/video-chaofen
export PYTHONPATH=/root/workspace/video-chaofen
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 一键启动 V3 全量正式流水线（Stage 1 -> Stage 7，支持 --from-stage N 断点切入）
mkdir -p logs/v3
touch logs/v3_pipeline.enabled
setsid -f bash -c "cd /root/workspace/video-chaofen && PYTHONPATH=/root/workspace/video-chaofen PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 -u scripts/run_v3_graduation_pipeline.py --mode formal >> logs/v3/v3_formal_pipeline.log 2>&1" </dev/null >/dev/null 2>&1

# 若需先跑全链路快速试点烟雾测试（产物隔离在 checkpoints/pilot_v3 & reports/pilot_v3）：
python3 -u scripts/run_v3_graduation_pipeline.py --mode pilot

# 单元测试（折叠、先验烘焙、12 构型打包、D4 等变性、V3 损失与 CUDA torch.compile）
python3 -u scripts/test_infra_and_models.py
```

总控脚本 [`scripts/run_v3_graduation_pipeline.py`](./scripts/run_v3_graduation_pipeline.py) 内置各阶段单步调度：
- **Stage 1**：`scripts/data_governance/build_v3_supplement.py --workers 20`（幂等跳过、云盘打包 `v3_supplement.tar`、提交 `manifests/v3_supplement_streams.jsonl`）；
- **Stage 2**：`research_core/train_upper_bound.py --res {540p,720p} --clip-len 7 --epochs 45 --resume`；
- **Stage 3**：`research_core/train_multi_client_gpu.py --res {540p,720p} --arch-version v3 --epochs 150 --compile --resume`；
- **Stage 4**：`research_core/train_chroma_head.py --res {540p,720p} --epochs 15`；
- **Stage 5**：`research_core/fold_and_verify.py` & `client_sdk/pack_shader_weights.py`（导出 FP16 + INT8）；
- **Stage 6**：`client_sdk/verify_compute_shader.py`（GLES 3.2）、`search_shared_recipe.py`、`optimize_hot_vod_sidecar.py`；
- **Stage 7**：`eval_models_bdrate_and_badcases.py --baked-fp16`（`720p` 与 `540p`）→ `abr_simulator/simulate.py`（三桶 × 设备分档仿真）。

---

## 五、 监控、保活与云盘 / Git 运维规范

### 5.1 实时状态与日志监控

```bash
cd /root/workspace/video-chaofen
bash colab_sync.sh --status                                # 查看同步/保活守护进程、Pipeline、Git HEAD 与心跳
tail -f logs/v3/v3_formal_pipeline.log                     # 查看 V3 正式总控流水线实时进度
cat logs/v3/ub_540p_metrics.csv                            # 查看 Stage 2 多帧教师各轮 PSNR / Etemp / 耗时
nvidia-smi                                                 # 查看 GPU 显存与算力利用率
```

### 5.2 四层防断连保活与 Git / 云盘协同
- **Jupyter 控制面保活（无头 SSH 必看）**：若通过纯 SSH / VS Code 接入，请打开 [`keep_alive.ipynb`](./keep_alive.ipynb)（或 [`colab_keepalive.ipynb`](./colab_keepalive.ipynb)）并选择 **Existing Jupyter Server → `http://172.28.0.12:9000` → Python 3** 运行，确认 `colab_sync.sh --status` 显示 `jupyter=k=1,c=1`，避免 ~2 小时无内核闲置回收（详见 [`COLAB_OPS.md`](./COLAB_OPS.md)）。
- **三层云盘持久化**：
  1. `src/gdrive_sync.py`：训练步内（每 `25/50` 步或 `120s`）及每轮结束通过 `_rel_to_project()` 将 `checkpoints/v3/*` 与 `logs/v3/*` 原子同步至云盘；
  2. `colab_sync.sh`：30s 后台增量 `rsync` 守护进程（覆盖 `src/research_core/scripts/reports/paper/checkpoints/logs/outputs` 及根目录文档与 `.ipynb`），并每 5 分钟原子刷新 `git_repo_backup.tar.gz`；
  3. `compact_shard_sync_daemon.py` 与 Stage 1 `v3_supplement.tar` 分片归档。
- **Git 提交规范**：代码、配置、清单与阶段报告变更应在本地 `git commit` 后运行 `bash colab_sync.sh --sync`；V3 流水线在 Stage 1、4、5、6、7 完成时也会自动提交 `manifests/v3_supplement_streams.jsonl` 与 `reports/v3` 并同步云盘。
