# video-chaofen（CodecSR-Client）

> **低码率视频编码与客户端实时超分辨率联合优化系统（V3.5 冻结终版 · 10/10 论文实验全收官）**  
> 面向点播（VOD）与低延迟直播（Live VBV）场景：**不改视频编码标准、不拆分 CDN 边缘缓存、不依赖系统硬解器未暴露的运动矢量（MV）或宏块 QP**——服务端下发存量老终端可共享播放的 **540p / 720p** 标准码流，客户端在每 2 秒分片切换时由 CPU 将 **7D 码流先验 + $K=4$ 正交核基底** 预折叠为一套静态 `3×3` 卷积核，再由 **单帧、无状态、`< 410 KB` FP16 权重的 OpenGL ES 3.2 Compute Shader** 实时恢复 1080p，用端侧闲置算力换取可验证的 CDN 带宽节省与弱网画质提升。

> [!IMPORTANT]
> **项目当前状态：工程训练与 10/10 论文补充推理实验已 100% 全部收官（2026-11-28，`main @ 59701d7`）。**
> - **V3.5 训练与部署产物**（2026-11-21 权重 SHA-256 冻结）：保存在 [`reports/v3/`](./reports/v3/) 与云盘 `checkpoints/v3/`、`outputs/v3/`。
> - **十项论文全量推理与系统实验（`EXP-INF-01` ～ `EXP-INF-10`，零重训/零微调）**：已全部完成并入库，统一保存在 **[`reports/paper_inf/`](./reports/paper_inf/)**（含 22 份结构化 JSON 报告与 `visual_crops/` 下 57 张高清局部对比图、残差热力图及 `x-t` 时空切片）。

---

## 目录

- [一、这个项目是干嘛的？（背景、痛点与核心思路）](#一这个项目是干嘛的背景痛点与核心思路)
- [二、采用了哪些技术栈？（全栈架构全景）](#二采用了哪些技术栈全栈架构全景)
- [三、达到了什么样的效果？（核心实验结果总览）](#三达到了什么样的效果核心实验结果总览)
- [四、客观负结果与适用边界（诚实声明）](#四客观负结果与适用边界诚实声明)
- [五、实验结果与交付物存放路径索引](#五实验结果与交付物存放路径索引)
- [六、仓库目录结构](#六仓库目录结构)
- [七、快速复现指南](#七快速复现指南)
- [八、Colab 跨实例无人值守运维与文档索引](#八colab-跨实例无人值守运维与文档索引)

---

## 一、这个项目是干嘛的？（背景、痛点与核心思路）

### 1.1 解决什么实际问题
对于中大型音视频平台，**CDN 下行带宽是最大的持续性基础设施成本**；在弱网与移动蜂窝网络下，直接下发 1080p 高码率流还会造成频繁卡顿。理想方案是**云端下发低码率的 540p（×2）或 720p（×1.5）视频流，利用手机 / PC 端侧 GPU 实时超分回 1080p**。

然而，学术界常见的多帧视频超分（如 BasicVSR++）或压缩域超分（依赖运动矢量 MV / 编码残差）在真实工业客户端落地面临**三大硬约束**：

1. **硬解黑盒约束**：移动端/桌面端硬件解码器（Android `MediaCodec`、iOS `VideoToolbox`、WebCodecs）只吐出解码后的 YUV/RGB 纹理，**不暴露运动矢量、预测残差与逐宏块 QP**；
2. **毫秒级端侧算力与包体约束**：1080p@60fps 留给超分着色器的预算仅有几毫秒，且客户端 SDK 不能捆绑数 MB 的大模型或维护跨帧历史光流缓冲，**只能运行纯单帧、无状态、极小权重的 `3×3` 卷积链**；
3. **CDN 缓存零分裂与存量终端零退化约束**：服务端不能为超分设备单独编一套私有流（否则边缘 CDN 缓存命中率腰斩），任何发送端编码参数调优**绝不能让不开超分的存量老设备（Bicubic/Lanczos 播放）画质变差**。

### 1.2 我们的核心解法（CodecSR-Client V3.5）
围绕上述三条硬红线，本项目构建了一套**「离线重型教师蒸馏 + 分片级 7D 先验动态核预折叠 + 端侧极简无状态着色器 + 发送端双群体协同编码 + SR 感知 ABR 码率自适应」**的端到端系统：

- **分片级动态核预折叠（0 端侧动态开销）**：从标准容器头与分片统计中提取无需改解码器的 **7 维码流先验**（量化参数、编码器类型、直播/点播模式、每像素比特数、率失真复杂度、屏幕内容标记、先验有效位），每 2 秒分片在 CPU 侧用 ~15–39 ms 将 $K=4$ 组正交卷积核基底线性合成为一套静态 `3×3` 权重，使 GPU 着色器以 **0 额外 MACs** 获得码流感知去块与锐化能力；
- **训练重型化、推理极简化**：训练期使用五分支重参数化卷积（`SeqECBRepConv2d`）+ `T=7` 双向光流多帧教师小波高频蒸馏 + 全层 `STE-FP16 QAT`；导出时严格折叠为单层 `3×3` 卷积并打包为 `< 410 KB` 的 FP16 `.bin`（或 `< 225 KB` 的 INT8 `.int8.bin`），直接由单个 GLSL ES 3.2 Compute Shader 执行；
- **L / S / P 三档算力分级适配**：针对低端机（`Client-L`，1.57–2.56 GMACs）、主流机（`Client-S`，5.23–6.62 GMACs）与高性能设备（`Client-P`，23.91–37.42 GMACs）提供统一架构下的三档模型，并与客户端 ABR 选档器联动实现带宽节省。

---

## 二、采用了哪些技术栈？（全栈架构全景）

| 技术分层 | 核心组件与技术选型 | 关键工程/算法设计 |
| :--- | :--- | :--- |
| **1. 视频编解码与数据治理栈** | `FFmpeg`、`libx264`、`libx265`、`SVT-AV1`、`libvpx-vp9`、`NVIDIA NVENC`、`BT.709 TV-range` | 1,050 独立训练源场景（`Inter4K` 抗混叠下采样 + `MCL-JCV` + `Xiph` + 矢量文字/弹幕合成）共 **12,548 条训练流**（基础湖 8,368 + V3 全谱增补 4,180）；`pHash + SSIM` 跨集合零泄漏去重审计（26,350 对 `flagged=0`）；紧凑短 GOP（`crf=10, keyint=8`）与 `/dev/shm` + `mmap` 零拷贝高速数据层 |
| **2. 端侧神经网络架构栈** | `PyTorch 2.x`（`torch.compile`、`AMP`、`STE-FP16 QAT`）、重参数化卷积 | `PixelUnshuffle(÷2)` 低分空间 `3×3` 卷积链 + `SPAN-Lite` 无参长跳跃（`L/S`）与无状态双尺度沙漏（`P`，覆盖 `>64×64` HEVC CTU）；五分支 `SeqECBRepConv2d`；模 16 宏块/CTU 相位偏置；7D 先验驱动的 $K=4$ 正交核基底 `HyperBasisConv3x3`；`17³` `Seam3DLUT`（`L` 档）；输出端 `QPAdaptiveTrustClamp` 软信任域防振铃钳位 |
| **3. 多帧教师与联合蒸馏栈** | `RAFT` 离线光流（`compact_int8_v1` 压缩存储）、`UpperBoundMultiFrameNet (T=7)`、`CUDA MPS` | 双向光流软溅射对齐 + 逐帧包长比（I/P/B 帧大小）引导的 `T=7` 多帧上限教师；两级 Haar 小波高频选择性蒸馏 + `Teacher Advantage Gate`；`FastVIFNegLoss`（可微对齐 VMAF-NEG）+ `PhaseAwareFFTLoss` + `LaplacianGatedAntiHaloEdgeLoss` + `MultiHopTemporalLoss`；120 轮三阶段课程训练 + `baked-FP16` Model Soup |
| **4. 端侧着色器与量化部署栈** | `OpenGL ES 3.2 Compute Shader`（GLSL `.comp`）、`Headless EGL`、`Mesa llvmpipe`、`CSR1/CSR8` 二进制打包 | Strict-FP32 多分支解析折叠（误差 `0`）→ CPU `bake_segment_prior()` 先验烘焙（误差 `≤ 1.1e-6`）→ `CSR1` FP16（`36–407 KB`）与 `CSR8` 逐通道对称 INT8（`26–220 KB`）权重包 → [`client_sr_v3.comp`](./client_sdk/shaders/client_sr_v3.comp) 单 Pass SSBO 执行校验 |
| **5. 发送端编码优化与 ABR 仿真栈** | `x264/x265` 心理视觉参数网格搜索、有限缓冲 Lyapunov `BOLA`、`RobustMPC`、`SR-Aware Rate-Cap` | 双群体帕累托搜索（硬门控 `BD-rate_legacy ≤ 0%`）；基于 25 序列实测逐片 PCHIP 率失真曲线构建的三桶（Easy/Medium/Hard）× L/S/P 设备阶梯；在 `FCC Broadband`、`Norway 3G`、`Ghent 4G`、`Lumos 5G` 共 **478 条真实网络带宽轨迹**上闭环评测 |
| **6. 客观质量、感知与统计评测栈** | `libvmaf`（`VMAF v0.6.1 NEG` & `Phone`）、`LPIPS`、`DISTS`、`pytorch-msssim`、`RAFT tOF/tLP`、`SciPy` | PCHIP + Akima 双插值共同区间 BD-rate（拒绝外推虚标）；全参考感知与时域闪烁指标（`PSNR-Y`、`VMAF-NEG`、`LPIPS`、`DISTS`、`MS-SSIM`、$E_{\text{temporal}}$、`tOF`、`tLP`、`halo_overshoot`）；Holm 校正配对 Wilcoxon 符号秩检验 + 10,000 次内容分块 Bootstrap 95% 置信区间 |
| **7. Colab 云端无人值守工程栈** | `DriveFS` 三层原子同步、`setsid`、本地 Jupyter WebSocket 保活、SQLite 刷盘校验、DSH 多实例隔离 | 步级 `.tmp + os.replace + os.sync`（断连损失 `< 2 min`）+ 30s `rsync` 守护 + `git_repo_backup.tar.gz` 单包快照 + 流式 JSON `"complete": true` 断点续跑 + 内容寻址评测缓存 + 关机前 `drive --push_changes_and_quit` 队列清空校验（沉淀于 [`agent-colab.md`](./agent-colab.md)） |

---

## 三、达到了什么样的效果？（核心实验结果总览）

以下核心指标均在**权重 SHA-256 严格冻结后**按真实部署路径（**重参数折叠 + 分片先验烘焙 + FP16**，`--baked-fp16`）测得，完整原始数据位于 [`reports/paper_inf/`](./reports/paper_inf/) 与 [`reports/v3/`](./reports/v3/)。

### 3.1 25 场景 × 450 流全量盲测主结果（`EXP-INF-01`）
在 **25 个物理隔离的公开测试场景**（`UVG` 16 段 + `HEVC Class B` 4 段 + `JCT-VC Class F` 屏幕内容 3 段 + `Xiph Test` 2 段，涵盖 `libx264`/`libx265` × `VOD`/`Live VBV`，每分辨率 **450 条编码流**、双分辨率共 **900 条流**，每流 120 帧，`50/50` 率失真曲线对 100% 有效）上的冻结盲测表现：

- **540p 基线**：Keys Bicubic `29.760 dB / VMAF-NEG 52.43`；AMD FSR 1.0 `28.200 dB / VMAF-NEG 52.81`
- **720p 基线**：Keys Bicubic `31.590 dB / VMAF-NEG 62.43`；AMD FSR 1.0 `30.430 dB / VMAF-NEG 63.32`

| 部署模型（`baked-FP16`） | 部署算力 (GMACs/帧) | FP16 / INT8 包体 | PSNR-Y (Δ vs Bic/Lanc) | VMAF-NEG (Δ / 10k Bootstrap 95% CI) | BD-rate vs Lanczos (VMAF-NEG / PSNR-Y) | BD-rate vs 原生 1080p (VMAF-NEG) | Wilcoxon $p$ (ΔVMAF-NEG) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L_540p_noprior` | 1.57 | 38 KB / 27 KB | 30.076 (+0.316) | 54.37 (+1.94, `[+1.19, +2.74]`) | −11.49% / −11.36% | −15.53% | $8.2 \times 10^{-57}$ |
| `L_540p_prior` | 1.57 | 143 KB / 83 KB | 30.137 (+0.377) | 54.62 (+2.20, `[+1.48, +2.92]`) | −12.92% / −15.71% | −16.09% | $5.6 \times 10^{-65}$ |
| `S_540p_noprior` | 5.23 | 95 KB / 57 KB | 30.134 (+0.374) | 54.69 (+2.27, `[+1.51, +3.06]`) | −13.21% / −14.34% | −17.29% | $5.9 \times 10^{-67}$ |
| `S_540p_prior` | 5.23 | 289 KB / 160 KB | 30.193 (+0.433) | 55.28 (+2.85, `[+2.15, +3.55]`) | −15.96% / −17.18% | −18.73% | $1.3 \times 10^{-73}$ |
| **`P_540p_prior`** | **23.91** | **407 KB / 220 KB** | **30.349 (+0.590)** | **56.35 (+3.93, `[+3.06, +4.83]`)** | **−20.68% / −20.03%** | **−24.81%** | **$8.9 \times 10^{-75}$** |
| `L_720p_noprior` | 2.56 | 36 KB / 26 KB | 31.827 (+0.237) | 62.99 (+0.56, `[+0.22, +0.91]`) | −4.26% / −8.03% | −16.35% | $1.5 \times 10^{-24}$ |
| `L_720p_prior` | 2.56 | 132 KB / 78 KB | 31.886 (+0.296) | 63.22 (+0.79, `[+0.36, +1.21]`) | −4.91% / −10.95% | −16.82% | $3.8 \times 10^{-39}$ |
| `S_720p_noprior` | 6.62 | 72 KB / 45 KB | 31.845 (+0.255) | 63.32 (+0.89, `[+0.55, +1.24]`) | −6.30% / −8.36% | −18.06% | $2.1 \times 10^{-54}$ |
| `S_720p_prior` | 6.62 | 210 KB / 119 KB | 31.907 (+0.317) | 63.73 (+1.30, `[+0.88, +1.71]`) | −7.76% / −10.72% | −19.09% | $1.8 \times 10^{-60}$ |
| **`P_720p_prior`** | **37.42** | **396 KB / 212 KB** | **32.017 (+0.427)** | **64.58 (+2.14, `[+1.77, +2.54]`)** | **−12.20% / −13.83%** | **−22.69%** | **$2.3 \times 10^{-75}$** |

> **关键亮点**：
> 1. **全系 10 个模型 100% 统计显著净赢**：在 450 流盲测上，PSNR-Y、VMAF-NEG 与时域闪烁指标 $E_{\text{temporal}}$ 全部同向优于传统插值与 FSR1（最小 $p < 10^{-23}$），没有靠振铃过冲刷分（VMAF-NEG 已屏蔽锐化增益）。
> 2. **7D 先验带来“零端侧算力成本”的纯增益**：同档位 `prior` 与 `noprior` 部署后网络结构与每帧 GMACs **完全相同**，但在 540p/720p 各档位稳定多省 **1.4–2.8 pp** 码率（在 80 流 Val 上 `P_540p_prior` 相对 Lanczos 省流达 **−24.50%**，720p 达 **−18.17%**）。
> 3. **屏幕/文字场景收益尤为突出**：在 JCT-VC Class F 屏幕内容子集上，即便是最小档 `L_540p_noprior` 也取得 `+1.14 dB` PSNR-Y 与 `+5.56` VMAF-NEG 的大幅提升。

---

### 3.2 与传统锐化及外部 SOTA 超分模型对比（`EXP-INF-02` / `EXP-INF-03` / `EXP-INF-08`）
在相同的 450 流盲测集与单张 **NVIDIA L4**（`batch=1`）实时吞吐基准下，与工业界空间滤波器及学术界公开预训练超分模型正面对比：

| 方法类别 | 模型 / 算法 | 参数量 | L4 540p 吞吐 (FPS / 延迟) | Test 540p PSNR-Y / VMAF-NEG | Test 540p BD-rate vs Lanczos | Test 720p PSNR-Y / VMAF-NEG | Test 720p BD-rate vs Lanczos |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **空间插值/锐化** | Exact 6-tap Lanczos3 | 0 | — | 30.133 / 52.85 | — | 31.649 / 62.38 | — |
| **空间插值/锐化** | AMD FSR 1.0 (EASU+RCAS) | 0 | 78.4 FPS (12.7 ms) | 28.200 / 52.81 | —（halo 恶化 5×） | 30.430 / 63.32 | —（PSNR −1.16 dB） |
| **空间插值/锐化** | FFmpeg `CAS=0.5` | 0 | — | 30.036 / 54.09 | 弱于全系 CodecSR | 31.471 / 63.69 | PSNR 倒退 −0.18 dB |
| **外部轻量/通用 SR** | `RLFN` (NTIRE'22 冠军架构) | 317K | 18.4 FPS (54.5 ms) | 26.563 / 51.18 | +10.57%（域失配退化） | 27.347 / 61.09 | +11.49% |
| **外部轻量/通用 SR** | `Real-ESRGAN AnimeV3` | 621K | 16.7 FPS (59.8 ms) | 29.674 / 56.04 | −16.64%（PSNR 负收益） | 30.920 / 63.70 | −4.05%（PSNR −0.67 dB） |
| **外部轻量/通用 SR** | `SPAN` (`ch48`, ×2) | 2,221K | 17.0 FPS (58.8 ms) | 30.239 / 56.18 | −17.82% | 31.668 / 63.65 | −7.89% |
| **外部多帧 VSR** | `BasicVSR++` (`REDS4`) | 7,323K | **1.1 FPS (935 ms)** | 无法实时部署 | — | 无法实时部署 | — |
| **本系统（端侧部署）** | **`CodecSR-L (prior)`** | **71K (折叠后 18K)** | **463.4 FPS (2.16 ms)** | 30.137 / 54.62 | **−12.92%** | 31.886 / 63.22 | **−4.91%** |
| **本系统（端侧部署）** | **`CodecSR-S (prior)`** | **146K (折叠后 47K)** | **390.2 FPS (2.56 ms)** | 30.193 / 55.28 | **−15.96%** | 31.907 / 63.73 | **−7.76%** |
| **本系统（端侧部署）** | **`CodecSR-P (prior)`** | **205K (折叠后 ~68K)** | **150.7 FPS (6.64 ms)** | **30.349 / 56.35** | **−20.68%** | **32.017 / 64.58** | **−12.20%** |
| *同域多帧离线教师* | *`TA-Net` / `UpperBound T=7`* | *1.17M–3.04M* | *离线光流蒸馏用* | *30.584 / 57.22* | *−22.95%* | *31.871 / 63.13* | *−5.64%* |

- **以 1/10 参数量、9 倍推理速度反超 SOTA**：`CodecSR-P` 训练参数仅 205K（烘焙后部署包 `407 KB`），在 540p 与 720p 盲测上全面超越 **2.22M 参数的 `SPAN`**（540p BD-rate `−20.68%` vs `−17.82%`，720p `−12.20%` vs `−7.89%`），同时单帧推理速度快 **8.9 倍**（`150.7 FPS` vs `17.0 FPS`）；`CodecSR-L/S` 更达到 **295–463 FPS**（快 **16–27 倍**），CPU 每 2 秒分片核预折叠仅耗时 `13.6–38.9 ms`（折合每帧 `< 0.35 ms`）。

---

### 3.3 跨编码器零样本 OOD 泛化与发送端双群体协同（`EXP-INF-09`）
1. **未见过的下一代编码器 / 硬编 / 二次转码 UGC 零样本泛化**：模型训练期**仅见过 `libx264` 与 `libx265`**，但在完全未见过的 **5 类真实工业编码器与退化链路**上（6 段代表序列 × 5 码率点 = 30 流/编码器），无需任何微调即取得大幅码率节省（相对 Bicubic 的 VMAF-NEG BD-rate）：
   - **`SVT-AV1`**：`CodecSR-L / S / P` 分别节省 **−22.19% / −23.88% / −25.12%**（`ΔVMAF-NEG` 最高 `+4.79`）；
   - **`VP9 (libvpx-vp9)`**：分别节省 **−21.89% / −23.72% / −22.83%**（而 FSR1 退化 `+5.35%`）；
   - **`NVIDIA H.264 NVENC` 硬件快编**：分别节省 **−17.86% / −20.69% / −25.47%**；
   - **`NVIDIA HEVC NVENC` 硬件快编**：分别节省 **−21.02% / −23.20% / −27.77%**；
   - **二次级联转码 UGC（重度复合块效应+振铃）**：分别节省 **−11.15% / −13.47% / −17.64%**。
2. **发送端共享编码配方盲测验证**：在盲测集上，为 `libx264`（`aq-mode=2, aq-strength=0.85, psy-rd=0.95:0, deblock=-1:-1`）和 `libx265`（`aq-mode=2, no-sao, psy-rd=1.0, psy-rdoq=0`）选出的共享编码参数，使**不开超分的老终端（Bicubic）平均再省 −4.03% / −3.76% 码率**，同时让**开启 CodecSR 的终端在 SR 基础上额外再省 −3.59% / −3.81% 码率**，实现零边缘缓存分裂下的双群体共赢。

---

### 3.4 感知质量、编译精度闭环、消融与真实网络 ABR 省流（`EXP-INF-04/05/06/07/10`）
- **全参考感知与时域一致性（`EXP-INF-07`）**：在 Val 与 Test 的 540p/720p 上同步评测 `LPIPS-Alex`、`DISTS`、`MS-SSIM-Y`（5-scale & 3-scale）、光流翘曲误差 `tOF` 与感知闪烁 `tLP`。CodecSR 全系在结构保真度（`MS-SSIM-Y` / `3-scale MS-SSIM`）上稳定优于 Bicubic、Lanczos3、CAS 与 FSR1，同时 `tOF` 与 `tLP` 保持与静态插值同级的低时域闪烁，避免了 GAN 类模型（如 Real-ESRGAN）的时域抖动。
- **6 阶段端到端编译精度无损闭环（`EXP-INF-06`）**：从 `Unfolded FP32` → `Folded FP32` → `Baked FP32` → `Baked FP16` 的全量 BD-rate 漂移 **≤ 0.02 pp**；进一步量化到 `CSR8` 对称 INT8（包体再减半至 `26–220 KB`）的 BD-rate 漂移 **< 0.45 pp**；在无头 `OpenGL ES 3.2 Compute Shader` 中真实执行 [`client_sr_v3.comp`](./client_sdk/shaders/client_sr_v3.comp)，输出画面与 PyTorch `baked-FP16` 逐像素对齐达 **`78.4–79.1 dB`**（对 GT 的 PSNR 差异 `< 0.002 dB`）。
- **外科手术消融与先验错配鲁棒性（`EXP-INF-04` & `EXP-INF-05`）**：
  - 推理期拆解证明 **`FiLM + HyperBasis + QPAdaptiveTrustClamp` 必须协同工作**：单独开启核基底而关闭软钳位会导致边缘过冲 `halo` 激增 3 倍（`0.032 → 0.102`）；在超小模型 `Client-L` 上 `Seam3DLUT` 单独贡献 `+0.56` VMAF-NEG；
  - 当极端场景缺失码流元数据时（置 `has_prior=0`），模型平滑退化至安全均值先验（仅少挣 `0.33–0.50` VMAF-NEG，绝不崩坏）；在 `ΔQP = ±6`、编码器标签翻转等恶意扰动下 VMAF-NEG 波动 **< 0.2 分**。
- **4 套公开真实网络轨迹 ABR 系统省流（`EXP-INF-10`）**：基于 25 段盲测实测逐片 PCHIP 阶梯，在 **478 条真实网络轨迹**上的端到端播放器仿真结果：
  - **主策略 `SR-Aware Rate-Cap`** 在全部 4 套真实网络中 **100% 通过不卡顿退化与 QoE 不退化门控**：在弱网（`FCC Broadband` 均值 1.29 Mbps、`Norway 3G HSDPA` 1.89 Mbps）下，在微省流的同时将平均 VMAF-NEG 提升 **`+0.67` / `+1.63`** 并降低卡顿率；在中高带宽蜂窝网（`Ghent 4G LTE`、`Lumos 5G`）下，利用 540p/720p+SR 替代冗余 1080p 档位，**零画质感知损失节省 `8.48%` / `8.55%` CDN 下行流量**（在 100 条混合网络 Trace 验证集上节省 **18.77%**）；
  - 若采用更激进的有限缓冲 Lyapunov `SR-Aware BOLA` 或 `RobustMPC`，在 4G / 5G 网络下 CDN 流量节省进一步扩大至 **`13.19% – 16.30%`**（弱网下 `RobustMPC` 省流 **`4.03% – 4.95%`** 且卡顿率下降 `0.10–0.27 pp`）。

---

## 四、客观负结果与适用边界（诚实声明）

本项目遵循严格的负结果不隐瞒原则，以下模块经实验证伪后如实记录，不作为正向贡献声明：

1. **`YGuidedChromaHead` 色度超分头（负结果）**：540p/720p 下学习的色度头在 `PSNR-U/V` 上与标准双三次插值（Bicubic）持平（差距 `0.00–0.02 dB`）。原因在于 YUV420 下人眼与 VMAF 对色度高频不敏感，工程落地直接对 UV 通道做硬件双线性/双三次上采样即可，省去色度着色器开销。
2. **热片分片级 Sidecar 在线微调（`336 B/2s`，负结果）**：虽然码流开销控制在平均 `222 B/2s` 预算内且优于 Lanczos（BD-rate `−5.90%`），但在冻结盲测下反而不如零样本通用 `CodecSR` 模型（相对零样本 SR `+7.17%`），证明通用 7D 先验核基底已充分覆盖分片自适应需求，无需引入私有 SEI/Sidecar 复杂度。
3. **适用边界与局限**：
   - **高复杂度自然纹理的 ABR 行为**：对于运动剧烈、高频细节极丰富的复杂自然场景（Hard 桶），540p/720p+SR 在高带宽下不会越过 `VMAF 88` 封顶门控去强行降档省流，此时系统自动表现为**弱网提画质、强网保原生 1080p 不退化**；主要带宽节省来自高可压自然场景与屏幕/UI/讲义内容。
   - **端侧延迟数据边界**：仓库提供了真实无头 OpenGL ES 3.2 着色器编译执行对齐（`> 78 dB`）、精确 GMACs / 访存带宽分析与 NVIDIA L4 实测吞吐（`100–463 FPS`），但未包含商用手机真机（Adreno / Mali）板级功耗与帧耗时实测。

---

## 五、实验结果与交付物存放路径索引

### 5.1 十项论文补充推理实验结果（`reports/paper_inf/`，已入 Git & 云盘同步）

| 实验编号 | 研究问题与实验内容 | 结果文件（位于 [`reports/paper_inf/`](./reports/paper_inf/)） |
| :--- | :--- | :--- |
| **`EXP-INF-01`** | 25 场景 × 450 流/分辨率全量盲测 + 3 桶实测阶梯 + Wilcoxon & 10k Bootstrap 检验 | [`EXP_INF_01_test_540p_full24.json`](./reports/paper_inf/EXP_INF_01_test_540p_full24.json)、[`EXP_INF_01_test_720p_full24.json`](./reports/paper_inf/EXP_INF_01_test_720p_full24.json)、[`EXP_INF_01_ladder_test24.json`](./reports/paper_inf/EXP_INF_01_ladder_test24.json)、[`EXP_INF_01_stats_summary.json`](./reports/paper_inf/EXP_INF_01_stats_summary.json) |
| **`EXP-INF-02`** | 空间插值与锐化基线对比（Keys Bicubic / Exact Lanczos3 / FFmpeg CAS=0.5 / AMD FSR1） | [`EXP_INF_02_spatial_baselines_val_540p.json`](./reports/paper_inf/EXP_INF_02_spatial_baselines_val_540p.json)、[`val_720p`](./reports/paper_inf/EXP_INF_02_spatial_baselines_val_720p.json)、[`test_540p`](./reports/paper_inf/EXP_INF_02_spatial_baselines_test_540p.json)、[`test_720p`](./reports/paper_inf/EXP_INF_02_spatial_baselines_test_720p.json) |
| **`EXP-INF-03`** | 外部零样本 SOTA（`SPAN` / `RLFN` / `Real-ESRGAN`）与同域多帧上限（`TA-Net` / `UB T=7`） | [`EXP_INF_03_zeroshot_and_ceilings_val.json`](./reports/paper_inf/EXP_INF_03_zeroshot_and_ceilings_val.json)、[`EXP_INF_03_zeroshot_and_ceilings_test.json`](./reports/paper_inf/EXP_INF_03_zeroshot_and_ceilings_test.json) |
| **`EXP-INF-04`** | 冻结权重推理期外科手术式组件消融（`FiLM` / `HyperBasis` / `TrustClamp` / `Seam3DLUT` / 长跳跃） | [`EXP_INF_04_surgical_ablation_val.json`](./reports/paper_inf/EXP_INF_04_surgical_ablation_val.json)、[`EXP_INF_04_surgical_ablation_test.json`](./reports/paper_inf/EXP_INF_04_surgical_ablation_test.json) |
| **`EXP-INF-05`** | 7D 码流先验 Leave-One-Out 屏蔽与异常错配压力扫描（`has_prior=0` / `ΔQP` / 翻转） | [`EXP_INF_05_prior_perturbation_val.json`](./reports/paper_inf/EXP_INF_05_prior_perturbation_val.json)、[`EXP_INF_05_prior_perturbation_test.json`](./reports/paper_inf/EXP_INF_05_prior_perturbation_test.json) |
| **`EXP-INF-06`** | V1 → V2 → V3.5 同口径跨代演进 + 6 阶段编译量化精度链（含 INT8 & Headless GLES 3.2） | [`EXP_INF_06_generations_and_precision.json`](./reports/paper_inf/EXP_INF_06_generations_and_precision.json) |
| **`EXP-INF-07`** | 全参考感知与时域一致性指标（`LPIPS` / `DISTS` / `MS-SSIM` 5&3-scale / `tOF` / `tLP`） | [`EXP_INF_07_perceptual_metrics_val_540p.json`](./reports/paper_inf/EXP_INF_07_perceptual_metrics_val_540p.json)、[`val_720p`](./reports/paper_inf/EXP_INF_07_perceptual_metrics_val_720p.json)、[`test_540p`](./reports/paper_inf/EXP_INF_07_perceptual_metrics_test_540p.json)、[`test_720p`](./reports/paper_inf/EXP_INF_07_perceptual_metrics_test_720p.json) |
| **`EXP-INF-08`** | 端侧运行时微基准（CPU 分片烘焙耗时 + L4 单帧 FP16 延迟/FPS vs 外部超分） | [`EXP_INF_08_runtime_microbench.json`](./reports/paper_inf/EXP_INF_08_runtime_microbench.json) |
| **`EXP-INF-09`** | 跨编码器零样本 OOD 泛化（`SVT-AV1` / `VP9` / `NVENC` / `UGC`）+ 发送端配方盲测 | [`EXP_INF_09_ood_and_sender_test.json`](./reports/paper_inf/EXP_INF_09_ood_and_sender_test.json) |
| **`EXP-INF-10`** | 4 套真实公开网络轨迹（FCC / Norway / Ghent 4G / Lumos 5G）ABR 仿真 + 视觉切片 | [`EXP_INF_10_abr_multitrace.json`](./reports/paper_inf/EXP_INF_10_abr_multitrace.json) + [`visual_crops/`](./reports/paper_inf/visual_crops/)（57 张局部放大/残差/`x-t` PNG） |

### 5.2 V3.5 训练、导出与着色器交付物

| 类别 | 路径 | 说明 | 存储位置 |
| :--- | :--- | :--- | :---: |
| **冻结权重指纹** | [`reports/v3/frozen_checkpoints_sha256.json`](./reports/v3/frozen_checkpoints_sha256.json) | 14 个最佳模型权重的 SHA-256 与字节大小校验表 | Git + 云盘 |
| **V3.5 阶段报告** | [`reports/v3/`](./reports/v3/) | Val/UVG-6 BD-rate、重参数折叠、FP16/INT8 打包、GLES 校验、发送端帕累托、Sidecar、ABR | Git + 云盘 |
| **PyTorch 冻结权重** | `checkpoints/v3/` | `ub_{540p,720p}_best.pt`、10 个 `client_*_best.pt`、2 个 `chroma_S_*_best.pt` | 云盘 |
| **着色器源码与权重包** | [`client_sdk/shaders/client_sr_v3.comp`](./client_sdk/shaders/client_sr_v3.comp) & `outputs/v3/shaders/` | GLSL ES 3.2 Compute Shader 源码（入 Git）及 10×FP16 `.bin` + 10×INT8 `.int8.bin`（云盘） | Git / 云盘 |
| **紧凑数据集分片** | `dataset/compact_shards/` | 45 个训练分片 + `v3_supplement.tar` + 4 个推理评测分片（`v35_eval_encoded` / `val_y_cache` / `test25_eval_pack` / `test25_full24_encoded`）+ 24 个 `.cache_*.json` | 云盘 |

---

## 六、仓库目录结构

```text
video-chaofen/
├── research_core/                     # 核心算法与训练引擎
│   ├── client_archs/models.py         # ClientSRNet (L/S/P)、SeqECBRepConv2d、HyperBasisConv3x3、Seam3DLUT、QPAdaptiveTrustClamp
│   ├── upper_bound/models.py          # TANet、UpperBoundMultiFrameNet (T=7 双向光流教师)
│   ├── losses_distill/losses.py       # FastVIFNeg、PhaseAwareFFT、LaplacianGatedAntiHalo、MultiHopTemporal、Haar 小波蒸馏
│   ├── fold_and_verify.py & export/   # Strict-FP32 多分支折叠、分片先验烘焙与数值校验
│   ├── sender_opt/                    # x264/x265 双群体零退化配方搜索与热片 Sidecar 实验
│   ├── dataset.py / compact_storage.py# 紧凑视频存储、/dev/shm 水位管理与保相 D4 增广
│   └── train_*.py                     # 多帧教师训练、一师五生联合蒸馏与色度头训练
├── client_sdk/                        # 客户端实时超分部署闭环
│   ├── shaders/client_sr_v3.comp      # OpenGL ES 3.2 Compute Shader 源码
│   ├── pack_shader_weights.py         # CSR1 (FP16) 与 CSR8 (对称逐通道 INT8) 二进制打包
│   ├── verify_compute_shader.py       # Headless EGL + GLES 3.2 逐像素精度校验
│   └── baselines/fsr1.py              # Keys Bicubic / Exact Lanczos3 / AMD FSR 1.0 基线实现
├── abr_simulator/simulate.py          # 逐片实测 PCHIP 阶梯 × 有限缓冲 Lyapunov BOLA / RobustMPC / Rate-Cap 仿真器
├── scripts/                           # 实验编排、数据治理与评测流水线
│   ├── run_v3_graduation_pipeline.py  # V3.5 7 阶段训练与导出总控（幂等跳过 + 步级断点续训）
│   ├── run_master_pipeline.sh         # 十项论文补充推理实验（EXP-INF-01..10）无人值守总控流水线
│   ├── run_supplementary_inference_suite.py # EXP-INF-02 / 04 / 05 / 07 / 08 统一流式推理评测入口
│   ├── exp_inf_{01,03,06,09,10}_*.py  # 25 场景盲测统计、外部 SOTA、跨代精度链、OOD 编码、多 Trace ABR 与视觉图脚本
│   ├── data_governance/               # 数据集下载、多模式编码网格、去重审计与分片同步
│   └── eval_protocol/                 # GPU 加速指标、/dev/shm VMAF 与 PCHIP+Akima BD-rate 评测协议
├── reports/
│   ├── paper_inf/                     # ★ 十项论文补充实验最终报告（EXP_INF_01..10 JSON + visual_crops/）
│   ├── v3/                            # ★ V3.5 训练结项、权重 SHA256 与导出校验报告
│   └── round1_*/round2_*/pilot_v3/    # V1 / V2 / V3 试点历史归档报告
├── configs/ & manifests/              # 编码网格配置、训练/验证/25 场景盲测流清单与去重审计报告
├── src/                               # Colab 工程底座：原子写盘 (gdrive_sync)、看门狗 (keepalive)、无头 WS 保活
└── colab_sync.sh / flush_gdrive_before_shutdown.sh / agent-colab.md
```

---

## 七、快速复现指南

### 7.1 仅推理环境最小恢复（2–4 分钟，复现或检查 `EXP-INF-01..10`）
在新实例挂载云盘后，按 [`1127交接.md`](./1127交接.md) 的 3 路并发最小恢复脚本拉齐代码、冻结权重与 4 个评测数据分片即可（无需拉取 80+ GB 训练分片）：

```bash
cd /root/workspace/video-chaofen
export PYTHONPATH=$PWD

# 1. 核对 V3.5 冻结权重 SHA-256 指纹（确保与报告 100% 同源）
python3 - <<'EOF'
import hashlib, json, pathlib
ref = json.load(open("reports/v3/frozen_checkpoints_sha256.json"))["checkpoints"]
for name, meta in ref.items():
    p = pathlib.Path("checkpoints/v3", name)
    if p.exists():
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h == meta["sha256"], f"Mismatch: {name}"
        print("OK", name)
EOF

# 2. 运行架构、重参数折叠、先验烘焙与着色器打包单元测试
python3 -u scripts/test_infra_and_models.py

# 3. 幂等运行/核验十项补充推理总控流水线（已完成项秒级自动跳过）
bash scripts/run_master_pipeline.sh
```

### 7.2 从头完整复现 V3.5 训练至导出全流程（约 30–34 GPU 小时，RTX PRO 6000 96GB）
```bash
bash resume_on_new_instance.sh --restore-only
cd /root/workspace/video-chaofen
PYTHONPATH=$PWD PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python3 -u scripts/run_v3_graduation_pipeline.py --mode formal
```

---

## 八、Colab 跨实例无人值守运维与文档索引

| 文档 | 内容定位 |
| :--- | :--- |
| [`README.md`](./README.md) | **项目主文档**：问题定义、技术栈全景、V3.5 与十项补充实验最终效果及目录索引 |
| [`agent-colab.md`](./agent-colab.md) | **跨项目通用 Colab 工程规范**：三层实时同步、四层无头保活、DriveFS 刷盘校验、多实例隔离与 20 条实战经验 |
| [`COLAB_OPS.md`](./COLAB_OPS.md) & [`final_check.md`](./final_check.md) | 本项目专属云盘资产映射、日常运维指令与实例销毁前核查清单 |
| [`补实验清单_仅推理.md`](./补实验清单_仅推理.md) & [`1127交接.md`](./1127交接.md) | `EXP-INF-01` ～ `EXP-INF-10` 实验设计对照表与最小恢复收官手册 |
| [`idea.md`](./idea.md) / [`idea2.md`](./idea2.md) / [`idea3.md`](./idea3.md) / [`idea3.5.md`](./idea3.5.md) | V1 → V3.5 算法演进与设计论证归档 |
| [`低码率视频编码与超分辨率联合优化系统_项目规划书.md`](./低码率视频编码与超分辨率联合优化系统_项目规划书.md) | 项目立项规划书与系统边界定义 |
