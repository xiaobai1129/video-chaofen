# video-chaofen（CodecSR-Client）V3 终局诊断与「一轮毕业」全量攻坚总纲（`idea3.md`）

> **文档定位与演进坐标**：
> - [`idea.md`](./idea.md)（`Idea #001 – #002`）：已解决 Stage 4 **单师多生共享前向 + 全内存 MP4 / 全显存 RAFT 常驻引擎**，将多模型 150 轮联合蒸馏压缩至单实例周期内完成；
> - [`idea2.md`](./idea2.md)（`Idea #003 – #021`）：核心微架构与损失升级（`SeqECBRepConv2d`、5D 先验 CPU 预折叠、`bicubic+PReLU`、模 8 相位偏置、小波高频蒸馏、防过冲边缘 + FP32 MS-SSIM、`T=5` 时域损失、Phase C + QAT + Dual-EMA Soup）已在 `arch_version="v2"` 全面落地，并已于 **`2026-11-17 04:54:09 UTC` 零报错完成 150 轮联合蒸馏及 Stage 5–7 重参数化折叠、`<500 KB` 着色器打包、64 流率失真审计与 ABR 仿真**（Git 提交 [`da4a7e4`](file:///root/workspace/video-chaofen/logs/auto_pipeline.log) / `8349d2e`）；
> - **本文档 `idea3.md`（`Idea #301 – #320`）**：在 V1/V2 源码逐行审计、[`reports/round1_v1_badcase_and_bdrate.json`](./reports/round1_v1_badcase_and_bdrate.json) 与 V2 终局报告 [`reports/round2_v2_badcase_and_bdrate.json`](./reports/round2_v2_badcase_and_bdrate.json) 全量对账、以及二次全仓与底层流清单 [`manifests/streams.jsonl`](./manifests/streams.jsonl) 深挖基础上，完整收敛出 **十大深层病根会诊 + 二十大攻坚方案（`#301 – #320`）+ 两条互斥化合铁律 + V3 五层「一轮毕业·不再补训」终极满配总纲**。
> - 位于项目根目录的 `*.md` 文件会被 `colab_sync.sh` 自动实时同步备份至 Google Drive。

---

## 一、 研发不可逾越的三条铁律（所有新点子前置准入红线）

1. **端侧部署硬红线**：推理期严格维持 **纯单帧无状态 GPU 计算着色器架构**，FP16 权重包 `< 500 KB`；严禁在端侧引入光流、跨帧特征缓存、Attention 大矩阵乘，或依赖硬解器不暴露的运动矢量（MV）/ 宏块级 QP 表。
2. **CDN 与存量兼容红线**：坚持 **共享 CDN 编码档位（`0%` 边缘缓存分裂）** 与 **双群体不退化刚性约束**——任何发送端下采样或编码参数优化，必须保证未开启超分的存量终端（`Lanczos/Bicubic`）`BD-rate(VMAF-NEG) <= 0.0%`。
3. **指标诚实红线**：追求 **`BD-rate (VMAF v0.6.1 NEG)`**（越负越好）、**`PSNR-Y`** 与遮挡感知时域误差 **`$E_{\text{temporal}}$`** 的同向净胜，严禁靠制造过冲白边（Halo）刷高普通 VMAF。

---

## 二、 V2（150 轮终局）全量实测成果对账与客观水平定位

### 2.1 工程折叠、5D 先验烘焙与移动端着色器打包（全部满分通过）

依据 [`reports/export_fold_summary.json`](./reports/export_fold_summary.json) 与 [`reports/shader_pack_summary.json`](./reports/shader_pack_summary.json)，5 档 `540p → 1080p (×2)` 部署权重均达到极高精度且远低于 `< 500 KB` 红线：

| 模型档位（`arch_version="v2"`） | 部署参数量 | 单帧算力 | `.bin` 包体（含张量数） | `SeqECB` 折叠最大误差 | 5D 先验 CPU 烘焙误差 | `FP16 vs FP32 PSNR` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`client_L_540p_noprior`** | `12.53K` | `1.568 GMACs` | **`26.22 KB`**（`18`） | **`0.0`** | — | `61.34 dB` |
| **`client_L_540p_prior`** *(V2 新增)* | `16.67K` | `1.568 GMACs` | **`34.68 KB`**（`22`） | **`0.0`** | **`9.31e-7`** | `60.88 dB` |
| **`client_S_540p_noprior`** | `41.12K` | `5.225 GMACs` | **`82.35 KB`**（`21`） | **`0.0`** | — | `61.48 dB` |
| **`client_S_540p_prior`** *(主力)* | `49.66K` | `5.225 GMACs` | **`99.41 KB`**（`25`） | **`0.0`** | **`1.01e-6`** | `60.64 dB` |
| **`client_P_540p_prior`** *(桌面)* | `70.58K` | `29.412 GMACs` | **`140.55 KB`**（`28`） | **`0.0`** | **`8.94e-7`** | `60.85 dB` |

### 2.2 64 条 540p 验证流完整实测总表（V2 vs V1 及传统/FSR1 基线）

评测集为 **64 条 540p 验证流**（4 个独立内容 × `libx264/libx265` × `VOD/Live` × `CRF 22–38`，数据源：[`reports/round1_v1_badcase_and_bdrate.json`](./reports/round1_v1_badcase_and_bdrate.json) 与 [`reports/round2_v2_badcase_and_bdrate.json`](./reports/round2_v2_badcase_and_bdrate.json)）：

| 模型 / 基线（`ckpt epoch`） | 单帧算力 | `PSNR-Y` | `VMAF-NEG` | `$E_{\text{temp}}$` ↓ | 过冲 `Halo` ↓ | `BD-rate` (vs Lanc) ↓ | `BD-rate` (vs 1080p, 8对) ↓ | `BD-rate` (同口径7对) ↓ | `H.264 / HEVC` (vs 1080p) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A1_lanczos3`（传统基线） | — | `28.3683 dB` | `57.042` | `0.013255` | — | `0.00%` | — | — | — |
| `A1plus_fsr1`（AMD FSR1） | `<0.5G` | `26.6102 dB` | `57.073` | `0.018041` | — | — | — | — | — |
| V1 `client_L_noprior` (`ep=150`) | `1.57G` *(标称 1.49G)* | `28.5231 dB` | `58.748` | `0.013078` | `0.15499` | `-8.717%` | `-11.040%` *(仅 7/8)* | `-11.040%` | `-18.567% / -1.005%` *(n=3)* |
| **V2 `client_L_noprior` (`ep=149`)** | **`1.57G`** | **`28.6969 dB`** | **`59.429`** | **`0.012926`** | **`0.13699`** | **`-12.122%`** | `-3.126%` *(8/8 含边缘)* | **`-14.251%`** | **`-21.998%`** / `+15.746%` |
| **V2 `client_L_prior` (`ep=140`)** | **`1.57G`** | **`28.6853 dB`** | **`59.496`** | **`0.012848`** | **`0.13675`** | **`-12.665%`** | **`-6.951%`** *(8/8)* | **`-14.669%`** | **`-21.464%`** / `+7.562%` |
| V1 `client_S_noprior` (`ep=150`) | `5.23G` *(标称 5.21G)* | `28.7311 dB` | `59.815` | `0.012948` | `0.13686` | `-13.917%` | `-6.517%` *(8/8)* | `-15.903%` | `-23.632%` / `+10.598%` |
| **V2 `client_S_noprior` (`ep=150`)** | **`5.23G`** | **`28.8417 dB`** | **`60.326`** | **`0.012876`** | **`0.12946`** | **`-16.182%`** | **`-11.216%`** *(8/8)* | **`-17.750%`** | **`-25.732%`** / `+3.300%` |
| V1 `client_S_prior` (`ep=149`) | `5.23G` *(标称 5.21G)* | `28.7461 dB` | `59.849` | `0.012842` | `0.13567` | `-13.972%` | `-8.171%` *(8/8)* | `-16.455%` | `-23.511%` / `+7.170%` |
| **V2 `client_S_prior` (`ep=150`)** | **`5.23G`** | **`28.9111 dB`** | **`60.599`** | **`0.012757`** | **`0.12301`** | **`-17.317%`** | **`-13.555%`** *(8/8)* | **`-19.034%`** | **`-25.953%`** / **`-1.157%`** |
| V1 `client_P_prior` (`ep=144`) | `29.41G` *(标称 29.36G)* | `29.1700 dB` | `61.643` | `0.012486` | `0.10117` | `-21.056%` | `-20.155%` *(8/8)* | `-22.161%` | `-30.607%` / `-9.703%` |
| **V2 `client_P_prior` (`ep=139`)** | **`29.41G`** | **`29.2780 dB`** | **`61.998`** | **`0.012429`** | **`0.09445`** | **`-22.574%`** | **`-21.378%`** *(8/8)* | **`-22.914%`** | **`-30.931%`** / **`-11.825%`** |

> **关键口径说明（关于 V2 `L:noprior` 8 对均值 `-3.126%` 的统计假象）**：V1 时 `L:noprior` 在 `synth_screen_val libx265` 上最高 `VMAF-NEG`（`82.375`）未触及 1080p 最低分（`82.469`），该对被判 `valid=False` 剔除，仅按其余 7 对求均值得到 `-11.040%`；V2 画质提升后最高分升至 `83.342`，刚跨过交叠门限 `0.873` 分，解锁第 8 对并吃下边缘段 `+74.750%` 惩罚。**在严格同口径 7 对上，V2 `L:noprior` 实为 `-14.251%`，净赢 V1 `3.21` 个百分点**！
>
> **ABR 网络 Trace 仿真终局指标（[`reports/abr_sim_summary.json`](./reports/abr_sim_summary.json)）**：100 条真实轨迹上，`avg_vmaf_neg` 由 `78.26` 提升至 **`80.22（+1.96 分）`**，重缓冲卡顿率维持 `1.024%` 零劣化；但 `cdn_bytes_saving_pct = 0.0%`（下行流量维持 `14.634 MB/min` 未下切）。

### 2.3 当前指标客观水平定位（三大硬核亮点 vs 四大核心痛点）

- **已兑现的三大亮点**：
  1. **跨代越级能效**：`1.57 GMACs`、`26.22 KB` 的 V2 `Client-L`（`28.697 dB`）几乎追平上一代 `3.3×` 算力的 V1 `Client-S`（`28.731 dB`）；全面碾压 `AMD FSR 1.0`（PSNR 高 `+2.08 ~ +2.67 dB`、`$E_{\text{temp}}$` 降 `~28%~31%`）。
  2. **四维诚实指标全同向净胜**：`PSNR-Y` ↑、`VMAF-NEG` ↑、`$E_{\text{temp}}$` ↓、`Halo` ↓ 四项全线优于 V1 与传统基线，绝无靠白边过冲刷分。
  3. **5D 先验在主力档成功破冰**：V1 中 `S:prior` 仅领先 `S:noprior` `+0.015 dB / +0.034 VMAF-NEG`；V2 中 `S:prior` 拉开了 **`+0.0694 dB` PSNR、`+0.273` VMAF-NEG、`-2.339%` (vs 1080p) BD-rate** 的真实优势，且在 `synth_screen_val` 上较 V1 暴涨 `+1.720` VMAF-NEG（`73.402 → 75.122`）。
- **暴露出的四大核心痛点**：
  1. **系统省流闭环卡在 `0.0%`**：`720p → 1080p (×1.5)` 尚未实训，且 [`empirical_sr_ladder.json`](./reports/empirical_sr_ladder.json) 用全局单阶梯算得 `540p+SR = 77.56`、推算 `720p+SR = 86.72 < vmaf_cap (88.0)`，差 `1.28` 分未触发从 `1080p` 下切。
  2. **H.264 与 HEVC 严重偏科**：`S:prior` 在 `libx264` 上对 1080p 省流高达 `-25.953%`，在 `libx265` 上仅 `-1.157%`（主要被 `synth_screen_val libx265` 的 `+24.796%` 拖累）。
  3. **终局实锤高码率 HEVC「先验反噬」**：`xiph_tractor libx265 CRF 22` 上 **`L:prior (-0.3131 dB)` 与 `S:prior (-0.1666 dB)` 掉点明显重于 `L:noprior (-0.0653 dB)` 与 `S:noprior (-0.0521 dB)`**——因 `96.3%` HEVC 训练流锁死在 `CRF 27–28` 导致 `codec_id=1 + CRF 22` 严重 OOD 误调制。
  4. **训练后半程降速与 QAT 选模漏选**：Phase B 中 `P/L` 的 `VMAF-NEG` 较 `Ep 40` 阴跌；Phase C 耗时飙至 `602–627s/轮` 却因学习率枯竭收效微弱；更严重的是按 FP32 PSNR 覆盖 `best.pt` 导致 **`L:prior (ep=140)` 与 `P:prior (ep=139)` 停在 `Ep 143` 开启 QAT 之前**！

---

## 三、 代码走查 + 终局 Badcase + 源码/清单再深挖：十大深层病根与返工级隐患会诊（Smoking Guns）

通过对全仓代码、[`round1_v1_badcase_and_bdrate.json`](./reports/round1_v1_badcase_and_bdrate.json)、[`round2_v2_badcase_and_bdrate.json`](./reports/round2_v2_badcase_and_bdrate.json)、[`sender_opt_pareto.json`](./reports/sender_opt_pareto.json)、[`abr_sim_summary.json`](./reports/abr_sim_summary.json)、[`manifests/streams.jsonl`](./manifests/streams.jsonl) 与 [`logs/formal_client_shared_gpu_540p.log`](./logs/formal_client_shared_gpu_540p.log) 的两轮交叉取证，定位出制约当前上限及会导致 V3 返工的 **10 个核心病根**：

| 编号 | 实测异常与最新 Badcase 证据 | 代码与数据层精确病根定位 | 对应攻坚方案 |
| :--- | :--- | :--- | :---: |
| **病根 1**<br>**【V2 实训惊雷】** | V2 实训至 **`Ep 31–37`（Phase A）** 时，`client_S_540p_noprior` 在 `Ep 31` EMA PSNR 单轮暴跌 **`-0.254 dB`（`28.858 → 28.604 dB`）**，紧接着 `client_S_540p_prior` 也在 `Ep 32–37` 从 `28.888 dB` 回落至 `28.771 dB`（100% 证实为系统性结构不稳定而非随机巧合）！且 QAT 未真正覆盖权重与层间激活。 | ① `research_core/client_archs/models.py#L121-L161`：`SeqECBRepConv2d` 中 `expand_3x3` 与 `expand_1x1` 两个无约束矩阵直接 `einsum` 相乘，7 层串联形成 **14 次多项式参数动力学与二次方梯度放大**；<br>② `train_multi_client_gpu.py#L1189`：`equivalent_kernel_l2_reg` 仅在 `Phase B/C`（`Ep 45+`）开启，学习率最高的 `Phase A (Ep 1–44)` 完全裸奔；且 `_compute_equivalent_weight_bias` 在 `bfloat16`（仅 7 位尾数）下做五分支加减相消；<br>③ `train_multi_client_gpu.py#L1176`：`ste_fp16(pred_flat)` **只伪量化了最终单通道输出图像**，根本未量化折叠卷积核权重与层间 FP16 特征！ | **Idea #301** |
| **病根 2**<br>**【数据分布惊雷】** | 三类典型 Badcase 全模型通病：<br>① **`xiph_tractor CRF 22` 全员 PSNR 负收益**，且 V2 终局出现 **HEVC 先验反噬**（`L:prior -0.3131 dB` vs `L:noprior -0.0653 dB`；`S:prior -0.1666 dB` vs `S:noprior -0.0521 dB`）；<br>② **`xiph_park_joy CRF 36–38`（弱网高复杂度）霸榜全部最差流**，且 `S:prior` 在 `CRF 38` 反输给 `S:noprior`（`+2.07` vs `+2.30` VMAF-NEG）甚至负于 `FSR1`（`-0.34`）；<br>③ **`synth_screen_val`（屏幕弹幕小字）`halo_overshoot` 高达 `0.486`**（自然视频的 **15 倍**！导致 `VMAF 84.04` 被 `VMAF-NEG` 扣至 `80.66`，白丢 `3.4` 分！）。 | 审计 `manifests/streams.jsonl`（占全量 5,360 条训练流的 **`97.0%`**）发现严重 **CRF 坍缩与伪相关**：<br>① `5,200` 条全量湖流仅含固定窄档：`x264 vod {26,32}`、`x265 vod {28}`、`x264 live {25}`、`x265 live {27}`！全库 **`CRF 22` 仅占 `0.37%`**，**`CRF 34/36/38` 各仅占 `0.37%`**！<br>② **`96.3%` 的 HEVC 训练流锁死在 `CRF 27–28`**，导致 `codec_id=1` 与 `QP≈28` 强伪相关，`prior_mod` 在 `HEVC CRF 22 / 38` 发生严重分布外（OOD）反噬；<br>③ `train_multi_client_gpu.py#L240` 对 `mode=="live"` 加权 `1.35x` 反而灌入了更多 `CRF 25/27` 样本；<br>④ 训练集 `is_screen_content` 仅 **`1/1050` 段（`0.30%`）**，对比验证集占 `25%`（**83 倍欠采样**）！ | **Idea #302** |
| **病根 3**<br>**【先验表达受限】** | V2 实训 `Ep 30` 显示 `L:prior` 低于 `L:noprior`；V2 150 轮终局上 `L:prior` 总体 `PSNR` 仍略低于 `L:noprior`（`28.6853` vs `28.6969 dB`），且高码率 `HEVC` 出现先验反噬。 | ① `models.py#L249-L275`：标量通道仿射 `(1+γ_c)*W_c` **只能缩放卷积核幅值，无法旋转或重构 `3×3` 空间频率响应**（无法在 `CRF 20` 负瓣锐化核与 `CRF 38` 宽低通去块核之间切换）；<br>② `models.py#L400, L441`：**`self.tail` 完全未受先验调制**，高码率洁净流无法自动衰减残差幅值防过冲；<br>③ `mlp[-1]` 全零初始化导致首层梯度鞍点；且缺少区分同等 `600 kbps` 下“复杂树叶烂片”与“清晰屏幕文字”的 **率失真复杂度残差先验**。 | **Idea #303** |
| **病根 4**<br>**【振铃与损失错位】** | `synth_screen_val` 边缘双侧出现 Gibbs 白边（`halo_overshoot = 0.486`），且 `xiph_tractor` 高码率段 VMAF 涨但 PSNR 掉 `-0.26 ~ -0.31 dB`。 | ① `models.py#L423`：`bicubic` 含 `-1/16, -9/16` 负插值瓣，在屏幕锐利阶跃边缘天生自带振铃过冲，叠加网络残差后突破局部邻域极值（对比 `client_sdk/baselines/fsr1.py#L108-L114` 有显式 `min_v..max_v` 防振铃钳位）；<br>② `losses.py#L29-L37`：`FFTFreqLoss` 仅比对幅度谱 `|FFT|` 而**丢弃相位**，在高码率细碎草地/泥土纹理上诱发错相高频，MSE 翻倍劣化；<br>③ `MultiScaleStructureLoss` 未显式建模 `VMAF-NEG` 核心的 **`g <= 1.0` 线性增益截断**。 | **Idea #304**<br>**Idea #307** |
| **病根 5**<br>**【教师与拓扑瓶颈】** | 单帧 `TA-Net` 封顶于 `29.625 dB`（V2 加载实测 `29.614 dB`）；`Client-P` 耗费 `29.4 GMACs` 却在 HEVC 大块伪影上拉不开代差。 | ① `research_core/upper_bound/models.py#L168-L170`：`UpperBoundMultiFrameNet` 尚未开训，且存在 **反向光流坐标系错位 Bug**——`flows_to_prev[:, i]` 定义在帧 `i+1` 像素网格上，直接取负号 `-flows_to_prev[:, i]` 当作帧 `i` 网格的反向流在大运动区会产生 20～40 像素错位！同时 `TANet`（`L75`）硬截断 `prior[:, :2]` 丢弃了后三维先验；<br>② `models.py#L428-L441`：`ClientSRNet` 甚至缺失最基础的特征长跳跃 `feat + f_head`；`Client-P` 在 540p 平铺 6 层，感受野仅 **`30×30` HR 像素（小于单个 `64×64` HEVC CTU！）**；<br>③ `losses.py#L245`：`MultiHopTemporalLoss` 只算到 `dt=2`，漏掉了 `T=5` 窗口内现成对齐 `bframes=3` 周期的 **`dt=4`（跨 P 帧锚点）**！ | **Idea #305**<br>**Idea #308**<br>**Idea #309** |
| **病根 6**<br>**【系统省流闭环假死】** | `reports/abr_sim_summary.json` 中 **`cdn_bytes_saving_pct = 0.0%`**；`sender_opt_pareto.json` 候选配方掉点 `+5.5%`；且全模型在 `libx265` 上 `BD-rate vs 1080p`（如 `S:prior -1.16%`）远弱于 `libx264`（`-25.95%`）。 | ① `eval_models_bdrate_and_badcases.py#L423-L449` 将极端烂片（`CRF 38`）与高码率流混算单一均值阶梯（`720p+SR = 86.72 < 88.0`），且 **`720p→1080p (×1.5)` 尚未训练**，未实现规划书第 4.5 节的“按内容复杂度分桶动态映射表”；<br>② `search_shared_recipe.py#L56-L58, L99` 存在 **`-color_range pc` 转 `yuv420p` 二次色域挤压 Bug** 与硬编码假先验 `[crf/51, 0, 0, 0.5, 1]`；<br>③ `encode_multimode.py#L127` 中 `libx265` 540p 开启默认 `SAO` + `psy-rd=2.0:psy-rdoq=1.0`，在低分端同时涂抹微边缘并注入被 `2×` 放大的 RDOQ 伪噪点。 | **Idea #310**<br>**Idea #311** |
| **病根 7**<br>**【QAT 与部署态选模脱节】** | V2 终局 `round2_v2_badcase_and_bdrate.json` 实锤 **`L:prior` 导出权重停在 `ep=140`、`P:prior` 停在 `ep=139`**，完全漏掉了 `Ep 143` 才开启的 QAT 与 `Ep 150` Model Soup！ | ① `train_multi_client_gpu.py#L1320-L1323` 严格按历史最高 FP32 `val_psnr_sr` 覆盖 `best.pt`，导致未做 QAT 的中期偶发峰值直接锁死导出检查点；<br>② `export/fold_and_verify.py#L70-L90` 虽分别校验了烘焙与 FP16，但验证选模环节从未在「**折叠 + CPU 分片烘焙 + IEEE-754 FP16 权重与半精度激活**」真机联合部署态下出分选模！ | **Idea #314**<br>**Idea #319** |
| **病根 8**<br>**【720p 数据断层与 1.5× 失配】** | 核查 [`manifests/streams.jsonl`](./manifests/streams.jsonl)：`540p` 有 `5,200` 条湖流，而 **`720p` 仅 `3,120` 条**——缺失整整两大类核心流！且 `Client-P_720p` 算力腰斩。 | ① `720p` 湖流中 **`(libx264, vod, CRF 32)` 为 `0` 条、`（libx265, live, CRF 27）` 亦为 `0` 条**（全库 3,280 条 `720p` 训练流中 `HEVC Live` 仅 30 条 = **`0.91%`**），直接开训 `720p` 必在 HEVC 直播和弱网崩盘；<br>② `upper_bound/models.py#L61-L86, L116-L119` 中 `TANet(1.5×)` 与 `UpperBoundMultiFrameNet(1.5×)` 先 `bicubic` 升 `1080p` 再卷积，与学生 `PixelUnshuffle(2)→PixelShuffle(3)` 9 相位网失配；<br>③ `models.py#L347-L355` 中 `Client-P(1.5×)` 仅在 `360p` 跑 `32ch×6`（实测仅 **`13.60 GMACs`**），不到桌面预算一半！ | **Idea #315**<br>**Idea #317** |
| **病根 9**<br>**【`0%` 几何增广、竖屏盲区与管线隐藏 Bug】** | 全仓零翻转/转置增广；全库 `1,050` 段训练源 **100% 为 `1920×1080` 横屏（`0` 条 `9:16` 竖屏）**；Phase A 存在 `33%` 样本偏置与 TV-Range 舍入偏移漏项。 | ① `train_multi_client_gpu.py#L466-L517` 仅做 `step=8` 随机裁剪，**完全未做水平/垂直翻转与 `90°` 转置**，规划书要求的 `9:16` 竖屏场景缺乏竖向运动/字幕训练覆盖；<br>② `L665-L667` Phase A 用 `list(range(num_steps * batch_size))` 配合 `% 5360`，导致前 `1,776` 条流每轮固定多采 `33%`；<br>③ `L106-L115` `apply_bt709_quant_jitter` 写成 `round(lr*219)/219` 漏掉 `16/255` TV 黑电平偏移，且缺少 `NVENC` 硬编 / 二压 UGC / 手机 ISP 感光轻噪生态退化。 | **Idea #316**<br>**Idea #318** |
| **病根 10**<br>**【`720p` 全彩 `UV` 与大满贯验收缺口】** | 仅写好 `540p` 单色度头且无训练脚本；缺可执行计算着色器源码检验、NPU `INT8` 包及 `VMAF Phone` 等规划书结项要件。 | ① `models.py#L277-L300` 的 `YGuidedChromaHead` 硬编码 `scale_factor=2.0` 仅支持 `540p`，未泛化到 `720p (640×360 → 960×540)`；<br>② `client_sdk/shaders/` 尚缺真正可编译运行的 Vulkan/GLES `.comp` 内核与逐像素对齐校验（`PSNR ≥ 45 dB`）、移动端 NPU 对称 `INT8` 包，及 `VMAF Phone` / Akima 双插值 / P90 统计。 | **Idea #319**<br>**Idea #320** |

---

## 四、 第一象限：训练稳态修复、真 FP16 QAT 与数据分布破局（根治掉点与三大 Badcase）

### Idea #301：`SeqECBRepConv2d` 双线性乘积谱解耦 + 全阶段 FP32 核空间融合 + Z-Score 梯度尖峰熔断 + 真·全层 `STE-FP16 QAT`

- **优先级**：`P0`（明日第一顺位止血修复，耗时 `< 30 分钟` 改代码，直接消除 `Ep 31` 式单轮掉 `-0.25 dB` 事故）
- **端侧每帧 GPU 算力增量**：**`0.00 GMACs`**、参数增量 **`0`**
- **核心思路与改动点**：
  1. **修复串联扩维支路的二次方梯度爆炸（[`models.py#L121-L162`](./research_core/client_archs/models.py#L121-L162)）**：
     - 对 `expand_1x1.weight` 按输入通道维做可微 **Frobenius / L2 单位范数归一化** $\hat{W}_{1\times 1} = W_{1\times 1} / (\|W_{1\times 1}\|_F + \epsilon)$，将串联支路的幅值尺度完全交由单一矩阵 `expand_3x3` 控制，从数学上把 7 层叠乘的 14 次不稳定多项式降回线性 Lipschitz 梯度流；
     - 在 `_compute_equivalent_weight_bias()` 外强制包裹 `with torch.amp.autocast("cuda", enabled=False):`，确保五分支卷积核代数相加减全程在 **Strict-FP32（23 位尾数）** 下完成，消除 `bfloat16` 抵消截断噪声。
  2. **全阶段等效折叠核正则 + 在线 Z-Score 尖峰熔断（[`train_multi_client_gpu.py#L1179-L1198`](./research_core/train_multi_client_gpu.py#L1179-L1198)）**：
     - 将 `1e-5 * stu.model.equivalent_kernel_l2_reg()` 从 `Phase B/C` 提至 **全阶段（Phase A + B + C）全程生效**；
     - 新增滑动窗口 **Loss / Grad-Norm Z-Score 熔断器（Adaptive Spike Guard）**：维护每个学生过去 50 步的 `(μ_loss, σ_loss)`，当单步异常 `loss > μ + 4.5σ` 或 `grad_norm > 5.0` 时自动跳过该步 `optimizer.step()` 与 `update_ema()`，杜绝单步脏梯度污染 EMA 权重池。
  3. **修复真·全层折叠权重与层间激活 `STE-FP16 QAT`（替换 [`train_multi_client_gpu.py#L1176`](./research_core/train_multi_client_gpu.py#L1176) 表面量化）**：
     - 在 `ClientSRNet.forward` 中新增 `qat_fp16: bool` 开关：QAT 阶段（最后 8 轮）在每一层等效融合核上执行 `w = ste_fp16(w); b = ste_fp16(b)`，并对 `phase_bias`、`PReLU` 斜率及**每一层中间激活张量 `feat = ste_fp16(feat)`** 注入精确 `IEEE-754 float16` 舍入与范围钳位，100% 镜像移动端 OpenGL ES / Vulkan `mediump / float16` 着色器逐层累加行为。
- **预期收益**：彻底根除训练中期 Loss 突刺塌陷，稳保 `Client-S/L` 收敛峰值提升 **`+0.06 ~ +0.12 dB`**，真机半精度推理与 PyTorch FP32 对齐度 `> 65 dB`。

---

### Idea #302：破除 97% 样本「CRF 单点坍缩与 HEVC 伪相关」—— 连续码率谱补齐（`CRF 18–40`）+ 编码感知矢量文字/弹幕/UI 动态合成增广

- **优先级**：`P0`（直击三大 Badcase 总病根，决定高码率不退化、弱网不崩盘、屏幕小字无白边）
- **端侧每帧 GPU 算力增量**：**`0.00 GMACs`**
- **核心思路与改动点**：
  1. **修正重要性采样 Bug + 分层温度重采样（零重编码立即可用）**：
     - 修正 [`train_multi_client_gpu.py#L239-L242`](./research_core/train_multi_client_gpu.py#L239-L242) 中误将 `streams.jsonl` 里 2,080 条 `CRF 25/27 live` 流加权的逻辑；
     - 按 `(codec, mode, crf_bucket)` 二维网格做 **逆频次温度平衡采样（Stratified Temperature Balancing）**，将 `encoded_streams.jsonl` 中完整覆盖 `CRF 22..38` 的多档位流采样权重上调，确保每个训练 Epoch 中 **`CRF <= 22`（甜点高码率）占 `≥ 18%`**、**`CRF >= 34`（极弱网烂片）占 `≥ 22%`**，立即消除 `codec_id` 与 `QP` 的伪相关。
  2. **离线极速补齐 200 段高多样性片源的全码率端点库（`CRF ∈ {18, 22, 35, 38, 40}`）**：
     - 从 `Inter4K + UVG + Xiph` 精选 200 段高纹理/高速运动/暗场/人脸代表序列，利用 48 核 CPU 与 PRO 6000 的 `4×NVENC` 补充编码 `libx264 / libx265` 的 **`CRF 18, 22`（锁死 BD-rate 高质量积分域）** 与 **`CRF 35, 38, 40`（锁死弱网抗块崩坏下限）**，磁盘增量仅 `~3.5 GB`。
  3. **编码感知屏幕文字/弹幕/游戏 HUD 合成训练库（`Codec-Aware Screen/UI Synthesis`，根治 `0.30%` 屏幕流饥饿）**：
     - 编写轻量离线合成脚本，在 80 段自然视频上随机叠加 **多字号中英文矢量字幕、滚动高对比弹幕、红蓝游戏血条/技能图标与代码/UI 窗口**，走标准 `encode_multimode.py` 编码出 `540p/720p` 真实带振铃伪影的混合流加入训练集（使屏幕/文字边缘占比从 `0.30%` 提升至 **`12% ~ 15%`**），让网络真正学会“区分编码蚊噪振铃与锐利笔画边缘”。
- **预期收益**：`synth_screen_val` 的 `halo_overshoot` 预计从 `0.48` 压降至 **`< 0.04`**（`VMAF-NEG` 跳涨 **`+2.5 ~ +4.0` 分**）；`CRF 36–38` 弱网流提升 **`+0.8 ~ +1.5` VMAF-NEG**；`CRF 22` 高码率段彻底告别负 PSNR！

---

## 五、 第二象限：端侧 `0.00 GMACs` 推理增量 · 动态核预折叠与物理防振铃包络

### Idea #303：7D 率失真复杂度解耦先验 + 全栈（含 `tail`）$K=4$ 正交空间核基底 2s CPU 预折叠（`HyperBasis-Conv3x3`）

- **优先级**：`P0`（彻底激活先验潜力，让 `L:prior / S:prior` 在全码率段大幅甩开 `noprior`）
- **端侧每帧 GPU 算力增量**：**`0.00 GMACs`**（每 2 秒换分片时在 CPU 耗时 `< 0.05 ms` 线性合成单套静态 `3×3` 核；`Client-S` FP16 体积 `~245 KB < 500 KB`）
- **核心思路与改动点**：
  1. **升级为 7D 零额外通信开销先验（100% 由现有 Manifest/分片统计直接导出）**：
     $$p = \big[\text{qp\_norm},\; \text{codec\_id},\; \text{is\_live\_vbv},\; \text{log\_bpp\_norm},\; \text{rd\_complexity},\; \text{is\_screen\_content},\; \text{has\_prior}\big]$$
     - 核心新增物理量 **`rd_complexity = clamp(log_bpp_norm + 1.8 * qp_norm - 1.1, -1, 1)`**：在给定 `QP` 下仍消耗高 `bpp` 意味着高空间纹理/大运动复杂度（如 `xiph_park_joy`），低 `bpp` 则意味着大面积平坦或屏幕文字（如 `synth_screen_val`）！仅靠 Manifest 码率与分片均值 QP 即可零成本解耦内容复杂度；
     - 同步纳入规划书第 4.3 节已定义的分片级 `is_screen_content` 标志。
  2. **从“标量通道缩放”升级为「全栈 $K=4$ 正交动态空间核基底混合（含 `head + body + tail`）」**：
     - 每层（包括最关键的 **`tail` 亚像素重建层**！）维护主干折叠核 $W_0^{(l)}$ 与 $K=4$ 组可学习 `3×3` 残差核基底 $\{\Delta W_1^{(l)}, \dots, \Delta W_4^{(l)}\}$（为控制 `Client-P` 包体，可对 $\Delta W_k$ 采用秩约束或仅在 `head + tail + 关键层` 设完整基底，确保全系 `.bin < 350 KB`）：
       $$\tilde{W}^{(l)}(p) = W_0^{(l)} + \sum_{k=1}^{4} \alpha_k^{(l)}(p)\, \Delta W_k^{(l)}, \qquad \tilde{b}^{(l)}(p) = b_0^{(l)} + \sum_{k=1}^{4} \alpha_k^{(l)}(p)\, \Delta b_k^{(l)}$$
     - 训练期施加 **基底余弦正交惩罚** $\mathcal{L}_{\text{ortho}} = \sum_{j \ne k} |\langle \widehat{\Delta W}_j, \widehat{\Delta W}_k \rangle|$，迫使 4 组基底自动分化为：**① 甜点高码率微纹理核、② 重度块效应平滑核、③ 屏幕锐利笔画抗振铃核、④ 直播无 B 帧抗闪烁核**；
     - 打破零初始化死锁：基底系数网络采用小方差非零初始化（`std=1e-2`），并在优化器中赋予独立参数组（`lr = 2.0 * base_lr`, `weight_decay = 0.0`）。
- **预期收益**：真正赋予静态直筒着色器“千片千核”的空间滤波变形能力，预计 `S:prior` 相比 `S:noprior` 拉开 **`+0.18 ~ +0.32 dB` PSNR** 与 **`+1.0 ~ +1.8` VMAF-NEG** 净胜差！

---

### Idea #304：物理级终结白边与高码率掉点 —— 基于量化步长 $Q_{\text{step}}$ 的局部邻域软包络防振铃钳位（`QP-Adaptive Soft Trust-Region Clamp`）

- **优先级**：`P0`（4 行着色器 ALU 代码、**`0` 卷积乘加**，精准借力并超越 `FSR1` 防振铃机制）
- **端侧每帧 GPU 算力增量**：**`0.000 GMACs`**（复用尾层已读取的局部 LR 像素，仅 4 条 `min/max/fma` 指令）
- **物理洞察**：
  对比 [`client_sdk/baselines/fsr1.py#L108-L114`](./client_sdk/baselines/fsr1.py#L108-L114) 与 [`models.py#L423`](./research_core/client_archs/models.py#L423)：`bicubic` 插值本身含有负权重旁瓣，遇到弹幕/文字等高对比阶跃边缘必然产生上下过冲（Gibbs 振铃），再叠加 CNN 预测残差后越界，直接触发 `VMAF-NEG` 的 ADM2 过冲重罚（`synth_screen_val` 狂扣 `3.4` 分！）。但在高 QP（`CRF 36–38`）下，真实峰值确实被量化器削平了约正比于量化步长 $Q_{\text{step}}(\text{QP}) \propto 2^{(\text{QP}-4)/6}$ 的幅度，不能像 `FSR1` 那样一刀切死卡在 `[min_4, max_4]` 内！
- **核心思路与改动点**：
  1. 在 `ClientSRNet` 尾层输出 `y_raw = base + res` 后，利用输入 `LR` 对应局部 `3×3`（或 `2×2`）邻域极值 `[y_min, y_max]`（可通过无参 `F.max_pool2d` 计算，端侧 Shader 直接复用纹理寄存器），施加 **先验驱动的可微软信任域包络**：
     $$\delta(p) = \text{softplus}(\theta_0 + \theta_1 \cdot 2^{(51 \cdot \text{qp\_norm} - 24)/6}) \cdot (1 - \sigma(\theta_2) \cdot \text{is\_screen})$$
     $$\hat{Y} = \text{clamp\_soft}\big(y_{\text{raw}},\; y_{\min} - \delta(p),\; y_{\max} + \delta(p)\big)$$
     其中 `clamp_soft(u, lo, hi)` 训练期采用温度平滑 `tanh/softplus` 软夹断以保证梯度处处可导，部署期每 2 秒在 CPU 预算出单个标量 Uniform `delta_seg = δ(p)` 下发着色器直接做硬件 `clamp()`！
  2. **自适应物理行为**：当播放 `CRF 18–24` 高码率流或屏幕文字流时，$\delta(p) \to 0.006$，**从物理上 100% 封杀一切超调白边与黑边**；当播放 `CRF 36–38` 重度模糊流时，$\delta(p)$ 随 $Q_{\text{step}}$ 自动放宽，允许网络合法恢复被量化削平的局部峰值对比度。
- **预期收益**：几乎零成本根治屏幕内容 `halo_overshoot` 并封堵高码率异常失真，单点预计贡献 **`+0.8 ~ +1.6` VMAF-NEG**（屏幕序列可达 **`+2.5+`**）。

---

### Idea #305：零开销/等算力微架构重塑 —— 补齐无参特征长跳跃（`SPAN-Lite Highway`）+ 模 16 宏块/CTU 相位编码 + `Client-P` 多尺度沙漏重构

- **优先级**：`P0`（`Client-L/S` 零算力增量；`Client-P` 算力**反降 15%** 的同时感受野**暴涨 4 倍**！）
- **核心思路与改动点**：
  1. **补齐全系模型的无参特征高速路（`0.00 GMACs` 增量）**：
     - 当前 [`models.py#L428-L441`](./research_core/client_archs/models.py#L428-L441) 中 `ClientSRNet` 是纯串联链，连 `TANet` 具备的 `feat = feat + f_head` 长跳跃都没有！在 `270p` 空间（`L/S`）引入 **`feat_out = feat_last + α * feat_head + β * feat_mid`**（通道数相同，推理期仅为寄存器级向量加法，`0` 卷积 MACs，甚至可将线性投影折叠进 `tail`），让首层提取的锐利宏块边界定位特征无损直达 `PixelShuffle` 重建头。
  2. **升级模 16 变换块/宏块周期相位偏置（`Mod-16 Block-Phase Bias`，仅 `3.5 KB`、`0.00 GMACs`）**：
     - H.264 帧间宏块为 `16×16`、HEVC CU 为 `16×16 ~ 64×64`，现行模 8（270p 下 `4×4`）无法区分“更严重的 `16×16` 宏块预测接缝”与“内部 `8×8` 子变换边界”。将 `phase_period` 升级为 `16 // unshuffle_factor`（270p 下为 `8×8×C`，`Client-S` 仅 `1,792` 个 FP16 = **`3.5 KB`**，着色器 `gid.xy & 7` 零算力查表），同步将训练随机裁剪对齐步长设为 `step = 16`。
  3. **重构 `Client-P` 为「无状态双尺度对称沙漏架构（`2-Scale Stateless Hourglass`）」（`29.4 → ~24.6 GMACs`）**：
     - 痛点：现行 `Client-P` 把 `29.4 GMACs` 全花在 `540p` 平铺 6 层 `32ch` 卷积上，有效感受野仅 **`30×30` HR 像素**，连一个 `64×64` HEVC 编码树单元（CTU）的一半都看不全！
     - 重构拓扑：`540p 浅层精锐提取 (2×Conv3x3, 24ch)` $\rightarrow$ `PixelUnshuffle(2)` 降入 `270p` 宽深主干 `(6×SeqECBRepConv, 56ch)` $\rightarrow$ `PixelShuffle(2)` 回升 `540p` 与浅层特征相加 $\rightarrow$ `1×Conv3x3(24ch)` + `tail` + `PixelShuffle(2)` 直出 `1080p`！
     - 算力与包体核算：全图纯 `Conv3x3 + PixelUnshuffle/Shuffle` 无状态着色器算子，单帧计算量降至 **`~24.6 GMACs`（比现行省 16% 算力！）**，折叠后参数约 `192K`（FP16 约 `384 KB < 500 KB` 红线），而 **HR 感受野从 `30×30` 暴涨至 `116×116` 像素**，轻松横跨整个 `64×64` HEVC 大块伪影区！
- **预期收益**：`Client-L/S` 白捡 **`+0.06 ~ +0.12 dB`**；`Client-P` 在降算力前提下预计跃升 **`+0.18 ~ +0.30 dB` PSNR / `+1.0+` VMAF-NEG**。

---

### Idea #306：借力移动端空闲硬件纹理单元 `TMU` —— 跨宏块接缝微型查找表并联支路（`Seam-3DLUT`，专救极轻档 `Client-L`）

- **优先级**：`P1`（把 [`idea2.md`](./idea2.md) 中尚未落地的 `Idea #013` 精炼聚焦于宏块接缝痛点）
- **端侧每帧 GPU 算力增量**：**`0.00` ALU 卷积 MACs**（走独立空闲的硬件 `TMU` 三线性纹理插值管线，耗时 `< 0.12 ms`，体积 `< 36 KB`）
- **核心思路与改动点**：
  - `Client-L` 仅有 `16` 通道、`1.57 GMACs`，非线性拟合容量是硬瓶颈；而手机 GPU 跑卷积时算术单元 `ALU` 满载、纹理采样插值单元 `TMU` 却大量闲置。
  - 在训练期为 `Client-L` 并联一条仅读取跨宏块边界 4 邻域像素差 `(I_0, I_{-1}-I_0, I_{+1}-I_0)`（水平与垂直对称复用同一张表）的 5 层宽 MLP，离线穷举烘焙为一张 **`17×17×17` FP16 3D 硬件纹理表（仅 `9.8 KB`！）**，结合 `mod-8` 边界坐标权重在端侧执行 2 次原生 `texture()` 三线性查表，直接为 `Client-L` 注入深层非线性阶跃去块能力。
- **预期收益**：助力 `1.57 GMACs` 的 `Client-L` 额外涨点 **`+0.10 ~ +0.20 dB`**，缩小与 `Client-S` 的体感差距。

---

## 六、 第三象限：精确对齐评测主指标、多帧双师突破天花板与跨周期时域锁相

### Idea #307：1:1 数学对齐 `VMAF v0.6.1 NEG` —— Strict-FP32 四尺度可微 `VIF-NEG` 损失（显式 `g ≤ 1.0` 截断）+ 相位一致频域损失 + 逐块「不劣于双三次」保底损失

- **优先级**：`P0`（从数学公式根源打通 `BD-rate(VMAF-NEG)` 与高码率 `PSNR-Y` 双赢）
- **端侧每帧 GPU 算力增量**：**`0.00 GMACs`**
- **核心数学洞察与改动点**：
  1. **实现精确可微四尺度 `VIF-NEG` 损失（直接复刻 Netflix `vmaf_v0.6.1neg` 核心方程）**：
     `VMAF-NEG` 之所以叫 **No Enhancement Gain (`enhn_gain_limit = 1.0`)**，是因为它在 4 个高斯金字塔尺度（`scale = 0, 1, 2, 3`）上计算局部线性回归增益 $g = \frac{\sigma_{XY}}{\sigma_X^2 + \epsilon}$ 时，**强制截断有效信号增益 $g_{\text{NEG}} = \min(g, 1.0)$**，但残差噪声方差 $\sigma_V^2 = \max(0, \sigma_Y^2 - g \sigma_{XY})$ 仍随过冲全额暴涨，局部互信息为：
     $$\text{VIF}_{\text{NEG}}^{(s)} = \frac{\sum \log_2 \!\Big(1 + \frac{\min(g, 1.0)^2 \sigma_X^2}{\sigma_V^2 + \sigma_N^2}\Big)}{\sum \log_2 \!\Big(1 + \frac{\sigma_X^2}{\sigma_N^2}\Big)}$$
     现行 `MS-SSIM` 完全没有 $g \le 1.0$ 非对称截断！在 [`losses.py`](./research_core/losses_distill/losses.py) 中用 30 行 **Strict-FP32** 高斯可分离卷积实现 4 尺度 `1 - VIF_NEG` 替代粗糙 `MS-SSIM`，让网络梯度与官方 `libvmaf` `v0.6.1neg` 严丝合缝同向对齐！
  2. **修复相位盲 `FFTFreqLoss` + QP 自适应感知权重退火**：
     - 将 [`losses.py#L29-L37`](./research_core/losses_distill/losses.py#L29-L37) 的纯幅度谱 `|FFT|` 升级为 **`0.7 * L1(log(1 + |FFT|)) + 0.3 * L1(Re/Im 归一化复数谱)`**，防止在 `xiph_tractor` 细碎纹理上合成错相高频；
     - 引入 **QP 门控感知退火系数** $w_{\text{perc}}(\text{QP}) = \text{clamp}\big(\frac{\text{QP} - 18}{14},\; 0.20,\; 1.25\big)$：在 `CRF 18–22` 高码率区自动压低边缘/频域激进项以死保像素保真度，在 `CRF 30–38` 全力释放结构恢复梯度。
  3. **逐块「不劣于双三次插值」铰链保底损失（`Non-Regression Margin Loss`）**：
     - 在每个训练样本上同步算无开销 `base`（`bicubic`）的局部块 MSE，施加：
       $$\mathcal{L}_{\text{no-reg}} = \lambda_{\text{nr}} \cdot \text{mean}\Big(\text{ReLU}\big(\text{MSE}_{\text{patch}}(\hat{Y}, Y_{\text{GT}}) - 0.995 \cdot \text{MSE}_{\text{patch}}(Y_{\text{bicubic}}, Y_{\text{GT}})\big)\Big)$$
       只要模型在任何高码率纹理块（如 `xiph_tractor CRF 22`）上敢比普通插值差，立刻收到强惩罚梯度拉回正收益区！
- **预期收益**：彻底消灭全验证集负 `d_psnr_vs_lanc` 坏点，并在同等 PSNR 下额外推高 **`VMAF-NEG` `+0.9 ~ +1.8` 分**（折合 **`-5% ~ -9%` BD-rate**）。

---

### Idea #308：突破单帧教师 `29.62 dB` 封顶 —— 修复 `UpperBoundMultiFrameNet` 反向光流错位 Bug + 帧级包长先验跨帧借纹理 + 训练期 `1×1` 特征空间蒸馏

- **优先级**：`P0`（离线 96GB 算力换端侧免费涨点的最大富矿）
- **端侧每帧 GPU 算力增量**：**`0.00 GMACs`**
- **核心思路与改动点**：
  1. **修复 [`research_core/upper_bound/models.py#L168-L170`](./research_core/upper_bound/models.py#L168-L170) 的反向光流网格错位 Bug**：
     - 现行代码直接拿定义在帧 `i+1` 坐标系上的 `-flows_to_prev[:, i]` 去采样帧 `i+1` 特征对齐到帧 `i`，在运动幅度 `> 5px` 时必然采样错位！
     - 修复方案：利用显存已常驻的前向流 $F_{i+1 \to i}$，编写 10 行无参 **置信度加权前向软溅射算子（`Softmax Forward Splatting`）** 精确反演出帧 `i` 坐标系下的反向光流 $\hat{F}_{i \to i+1}$ 与反向遮挡掩码（或在离线脚本补算反向紧凑流），确保双向传播像素级精准对齐。
  2. **注入离线天然可得的「逐帧相对包大小 / 帧类型先验」引导跨 I/P/B 借纹理**：
     - 离线训练上限教师不受端侧硬解限制！从训练 MP4 的 `av.Packet.size` 提取每帧相对比特比 $r_t = \log(\text{pkt\_bytes}_t / \overline{\text{pkt\_bytes}})$ 与完整 7D 先验喂给 `UpperBoundMultiFrameNet`（`T=7` 帧窗口）：教师一眼即可识别 `t=0, 4` 是高码率清晰 I/P 关键帧、`t=1, 2, 3` 是被高 QP 抹平的 B 帧，通过光流精准把关键帧高频真纹理搬运至 B 帧（预计上限教师 Val PSNR 从单帧 `29.62 dB` 跃升至 **`30.25 ~ 30.50 dB`**！）。
  3. **跨层多通道特征投影蒸馏（`Feature-Space Affinity / Projector KD`）**：
     - 现行蒸馏仅压缩在 `1` 通道像素输出空间（信息瓶颈极窄）。在训练期为每个学生 `body[-1]` 挂载一个轻量可学习的 `1×1 Conv (C_stu → C_teacher)` 投影头（导出时直接丢弃，**端侧 0 参数 0 算力**），直接对齐多帧上限教师预上采样前的 `96` 通道去块与边缘结构特征。
- **预期收益**：冲破单帧 `TA-Net` 天花板，给全档端侧学生带来 **`+0.15 ~ +0.28 dB` PSNR** 与更自然的弱网纹理还原。

---

### Idea #309：精准锁死 `bframes=3` 四帧金字塔周期 —— 补齐 `MultiHopTemporalLoss` 的 `Δt = 4` P 帧锚点对齐 + 多帧教师相对时域蒸馏

- **优先级**：`P1`（改动仅 20 行代码，直接压制 VOD 周期性低频呼吸闪烁）
- **端侧每帧 GPU 算力增量**：**`0.00 GMACs`**
- **核心思路与改动点**：
  1. **补完 [`losses.py#L245`](./research_core/losses_distill/losses.py#L245) 缺失的 `hop4 (Δt = 4)` 跨周期约束**：
     - [`configs/encoding_grid.yaml#L17`](./configs/encoding_grid.yaml#L17) 中 VOD 全部采用 `bframes=3`，质量呈严格的 **4 帧周期振荡（`P_0 - B_1 - b_2 - B_3 - P_4`）**；而当前 `train_multi_client_gpu.py` 虽然已加载 `clip_len = 5`（刚好包含帧 `0` 和帧 `4`！），但 `MultiHopTemporalLoss` 只算了 `dt=1` 和 `dt=2`！
     - 利用已算好的 2 跳复合流 `f2(4→2)` 与 `f2(2→0)` 一步合成 **`f4(4→0) = f2(4→2) + Warp(f2(2→0), f2(4→2))`**（掩码取四跳交集 `m4`），零额外数据读取即刻锁死跨 B 帧金字塔的 P 帧锚点相位一致性！
  2. **多帧教师时域软轨迹对齐**：对高 QP 不可逆丢失纹理区，将时域残差目标从高方差原始 `GT` 平滑过渡向 `0.5 * GT + 0.5 * Teacher_MultiFrame`，避免逼迫单帧小模型去拟合高噪序列中的不可预测帧间颗粒跳变。
- **预期收益**：遮挡感知时域闪烁误差 `$E_{\text{temporal}}$` 预计再降 **`8% ~ 15%`**（重点改善 `xiph_park_joy` 等高复杂度序列）。

---

## 七、 第四象限：激活真实业务省流闭环与端云编码协同（从 `0.0%` 到 `25%+` CDN 净节省）

### Idea #310：打通 `720p→1080p (×1.5)` 全档主力产线 + 「三桶内容复杂度 × 设备分档」动态 ABR 阶梯 —— 彻底破解 `cdn_bytes_saving_pct = 0.0%`

- **优先级**：`P0`（直接决定结项报告与系统商业价值闭环的核心战役！）
- **问题本质复盘**：
  当前 [`reports/abr_sim_summary.json`](./reports/abr_sim_summary.json) 之所以出现 `cdn_bytes_saving_pct = 0.0%`，并非超分无效，而是 [`eval_models_bdrate_and_badcases.py#L423-L449`](./scripts/eval_protocol/eval_models_bdrate_and_badcases.py#L423-L449) 把 `CRF 38` 极端弱网流与复杂运动流混入单一静态全局阶梯（算得 `540p+SR = 76.81`、未实训估算的 `720p+SR = 86.49`），刚好卡在 `vmaf_cap = 88.0` 门外 `1.5` 分！而实际上在 `synth_screen_val` 等低复杂度流上，`540p + SR` 在 `822 kbps` 就已高达 `89.76 >= 88.0`！
- **核心思路与改动点**：
  1. **实训并导出 `720p → 1080p (×1.5)` 全套教师与学生矩阵（`TA-720p` + `Client-L/S/P_720p`）**：
     - 磁盘上 `dataset/encoded/` 已现成躺着 **`3,280` 条 720p 训练流与 `64` 条 720p 验证流**，且 `ClientSRNet(scale=1.5)`（`PixelUnshuffle(2) → 360p → PixelShuffle(3)`）与 `train_multi_client_gpu.py --res 720p` 已原生就绪！明日直接拉起一炉即可补齐主力中高端省流档位（`720p+SR @ ~2000 kbps` 轻松突破 `VMAF-NEG 90 ~ 94`！）。
  2. **落地规划书第 4.5 节设计的「三桶内容复杂度 × 设备档位（L/S/P）」动态等效质量映射表**：
     - 升级 [`abr_simulator/simulate.py`](./abr_simulator/simulate.py) 与评测导出脚本：按分片级编码复杂度将内容划分为 **Easy（屏幕/动漫/访谈静态，`~35%` 流量）、Medium（常规影视/VLOG，`~45%` 流量）、Hard（高速体育/密林树叶如 `park_joy`，`~20%` 流量）** 三桶，并模拟真实终端分布（如 `25% Client-L + 55% Client-S + 20% Client-P`）与真实移动/宽带网络波动轨迹：
       - **Easy 分片**：`540p + Client-S/P` 已达 `VMAF-NEG ≥ 88.5`，ABR 直接从 `1080p (4500k)` 下切至 **`540p (1100k)`（立省 `75%` 码率！）**；
       - **Medium 分片**：`720p + Client-S/P (×1.5)` 已达 `VMAF-NEG ≥ 89.5`，ABR 从 `1080p (4500k)` 下切至 **`720p (2200k)`（立省 `51%` 码率！）**；
       - **Hard 分片**：带宽充足时诚实拉取原生 `1080p`（**0 画质妥协**），弱网时由 SR 兜底拉升 `+3~5` 分 QoE！
  3. **扩充 100% 零历史暴露的黄金外部测试集与 RD 网格端点补点（严防教师记忆泄漏！）**：
     - **【关键防泄漏修正】**：鉴于 `MCL-JCV`（30 段）已在 V1/V2 阶段被编入 `train` 且参与过现存 `ta_540p_best.pt` 教师训练，**严禁在复用旧教师或对比 V1/V2 时把曾进过 `train` 的 `MCL-JCV` 直接挪作 `Test`**（否则会构成隐式教师记忆泄漏；若要将 `MCL-JCV` 移入 `Test`，必须彻底废弃旧教师与旧权重、全链路从零随机初始化重训且不与旧版同榜混比）！
     - **最干净合规方案**：保持现有从未被任何训练或调参触碰过的 `Test`（8 段 `UVG + Xiph` 盲测序列）完全冻结，并从 **从未入库过的外部权威公开源**（如 `HEVC Class B 1080p`、`BVI-HD`、`YouTube-UGC 1080p` 及全新独立录制的横竖屏 UI 序列）经 `pHash + SSIM` 跨集去重校验后直接扩充至 `Test ≥ 24~30 段`，同时为评测网格增补 `540p/720p CRF 18` 与 `1080p CRF 42` 端点，实现 **100% 零泄漏、全版本公平可比的 PCHIP BD-rate 共同质量积分域**。
- **预期收益**：用 100% 实测模型分数驱动 ABR，预计跑出真实可审计的 **`24% ~ 35%` 会话级下行流量节省（折算全站漏斗净省 `~8% ~ 14%` CDN 带宽）** 且重缓冲卡顿率同步下降！

---

### Idea #311：修复 `sender_opt` 色域二次挤压与假先验 Bug + 攻克 `libx265` 540p/720p `SAO / Psy-RDOQ` 负向鸿沟

- **优先级**：`P1`（服务端纯转码参数收益，客户端 0 改动）
- **端侧每帧 GPU 算力增量**：**`0.00 GMACs`**
- **核心思路与改动点**：
  1. **修复 [`research_core/sender_opt/search_shared_recipe.py`](./research_core/sender_opt/search_shared_recipe.py) 两大代码 Bug**：
     - 修复 `L56-L58` 中将 TV-Range `[16, 235]` 真值当作 `-color_range pc` 输入并隐式二次压缩到 `yuv420p` 的严重色彩失配（统一改为 `-color_range tv` + `in_range=tv:out_range=tv`）；
     - 修复 `L99` 硬编码假先验 `[crf/51, 0, 0, 0.5, 1]`，改为从转码日志与码流包长实时提取真实 `segment_qp_mean` 与真实 `log_bpp_norm` 喂给 V2 模型。
  2. **专项填平 `libx265` 低分档位的 `SAO + Psy-RDOQ` 率失真深坑**：
     - 审计发现 V1 在 `libx265` 上 `vs 1080p BD-rate` 远差于 `libx264`，根源在于 [`encode_multimode.py#L127`](./scripts/data_governance/encode_multimode.py#L127) 对 `540p` 开启了默认 `sao=1` 与强 `psy-rd=2.0:psy-rdoq=1.0`——在 `540p` 上 `SAO` 抹平微结构边缘，而高 `psy-rdoq` 注入伪纹理颗粒（被超分放大 `2×` 成块状噪斑）且显著推高 `540p` 码率！
     - 在多序列（覆盖自然、运动、屏幕三类）上对 `x264` 与 `x265` 分别执行 **双群体零劣化贝叶斯/网格帕累托寻优**：联合搜索下采样核 `Bicubic(b, c)` 软抗混叠参数 + `x265: limit-sao / no-sao, psy-rd∈[0.8, 1.5], psy-rdoq∈[0.0, 0.4], aq-mode=3` + `x264: aq-mode=3, aq-strength, mbtree, deblock`，严格卡死 **`max_clip_legacy_bdrate <= 0.0%`**。
- **预期收益**：在不分裂 CDN 缓存、不伤害任何老设备的前提下，预计将 `libx265` 的 `540p/720p + SR` 率失真表现再推进 **`-5% ~ -11%` BD-rate(VMAF-NEG)**。

---

## 八、 第五象限：训练极速化、多指标模型汤、全彩 UV 与头部热片「实例级微调王炸」

### Idea #312：全链路工程与上限终局组合拳 —— `torch.compile + fused AdamW` 提速 40% + 多指标帕累托 `Model Soup` + `270p` 全彩 `UV` 修复 + Top-10% 热片「逐分片 336B 实例外挂」

- **优先级**：`P1`（提速与多指标模型汤立即上；全彩 UV 与热片 Sidecar 作为亮点拔高大招）
- **核心思路与改动点**：
  1. **训练吞吐夺回 `~135s/轮`（提速 `~40%`，省出 4 小时/轮次）**：
     - 当前 V2 单轮耗时 `~230s`（显存仅占 `77.5 / 97.9 GB`，尚有 `20 GB` 富余），主因是未开启 `torch.compile` 且 [`train_multi_client_gpu.py#L970`](./research_core/train_multi_client_gpu.py#L970) 漏传 `AdamW(..., fused=True)`！
     - 启用 `AdamW(fused=True)` + 对冻结教师（或预计算离线教师 FP16/uint8 软标签）与学生前向开启 `torch.compile(mode="default")`，单轮立降回 **`~130–145s`**。
  2. **修复 PSNR 唯上选模偏差 —— 多指标帕累托检查点与单纯形 `Greedy Model Soup`**：
     - 修正 [`train_multi_client_gpu.py#L899, L1320`](./research_core/train_multi_client_gpu.py#L899-L1320) 仅按 `val_psnr_sr` 挑 `best.pt` 的缺陷，改为综合效用分 $U = \text{PSNR}_Y + 0.12 \cdot \text{VMAF-NEG} - 60 \cdot E_{\text{temporal}}$；保存 Phase C 排名前 5 的检查点及 3 组不同衰减率 EMA，在折叠前用 Nelder-Mead / 网格搜索最优权重凸组合。
  3. **打通已写好但未开训的 `YGuidedChromaHead` 全彩 `YUV420` 评估闭环（`< 0.18 GMACs`, `3.2 KB`）**：
     - [`models.py#L277-L300`](./research_core/client_archs/models.py#L277-L300) 中 `YGuidedChromaHead` 已完美对齐 `480×270` `UV` 平面与 `270p` 亮度特征！新增 150 行轻量色度微调脚本（冻结亮度主干训 15 轮 `UV` 头），彻底消除红蓝游戏 UI 与彩色弹幕渗色，补齐 `PSNR-U/V` 与全彩真机渲染展示。
  4. **【零客户端改动的独立赛道扩展】Top-10% 热门点播「逐分片 336 字节内容自适应外挂（`Instance-Adaptive Baked FiLM`，对标 JVET NNPF / NAS）」**：
     - **神仙级巧合洞察**：V2 已经在端侧实现了 `bake_segment_prior()`——每 2 秒分片切换时，在客户端 CPU 将各层的通道仿射参数 `(\gamma_l, \beta_l)` 预先折入 `Conv3x3` 静态权重（`Client-S` 共 `6 层 × 2 × 28 = 336` 个标量）！
     - 这意味着：**客户端着色器与预折叠代码一行都不用改**！对于冷门流与直播流，客户端照常由本地 `prior_mod(p)` 生成 `(\gamma_l, \beta_l)`（`0` 额外字节）；而对于 **占全站 80% 播放流量的 Top-10% 热门点播视频**，服务端在转码编码期（编码器天然持有未压缩 1080p 源片，原理同 x265 RDO 与 JVET 内容自适应后滤波标准）顺带花 `0.15 秒/分片` 做 20 步梯度下降，求出当前 2 秒画面最优残差调制量 `(\Delta\gamma_l, \Delta\beta_l)`，以 `INT8` 量化封装进 HLS/DASH Sidecar（仅 **`336 Bytes / 2s ≈ 1.34 kbps`**，占码率 `< 0.12%`）下发，客户端 CPU 直接将其折入 `Conv3x3`！
     - **【学术诚实计费铁律】**：评测该模式时，**必须将 `1.34 kbps` Sidecar 元数据比特如实累加进测试流总码率 `es_bitrate_kbps + sidecar_kbps` 后再计算 `BD-rate`**，并单独列为“内容自适应编码协同赛道（Content-Adaptive Sidecar Track）”，绝不混充零样本盲超分主榜成绩！

---

### Idea #313：【基于 V2 `Ep 40→141` 实测曲线新发现】根治 Phase B `VMAF-NEG` 慢性倒退（`69.94 → 69.70`）—— 修正 33% 分位数欠锐化偏置 + 光度置信门控时域损失

- **优先级**：`P0`（V2 实训到 `Ep 141` 刚刚暴露的重磅规律！）
- **实测证据（[`logs/client_P_540p_prior_metrics.csv`](./logs/client_P_540p_prior_metrics.csv) & [`client_L_540p_noprior_metrics.csv`](./logs/client_L_540p_noprior_metrics.csv)）**：
  - `Client-P` 在 Phase A 结束（`Ep 40`）时 `VMAF-NEG` 已冲至 **`69.935`**，但进入 Phase B（`Ep 45–130`）后虽然 `PSNR` 微涨、`E_temp` 下降，`VMAF-NEG` 却 **连续 90 轮单调阴跌至 `69.698`（倒退 `-0.237` 分）**！`Client-L:noprior` 同样在 Phase B 从 `67.314` 跌至 `67.043`（`-0.271` 分）！
- **精确数学病根与修复方案**：
  1. **修正非对称边缘损失的「33% 分位数系统性模糊偏置」**：
     - 概率论上，对含随机恢复不确定性的自然边缘施加非对称 L1 惩罚 $w_+ = 2.0, w_- = 1.0$（[`losses.py#L70`](./research_core/losses_distill/losses.py#L70)），其贝叶斯最优解并非条件中位数，而是 **真值梯度的 $\frac{1}{1+2} = 33.3\%$ 下分位数**——导致全图自然草地/毛发边缘被系统性压低 `~15%` 锐度，直接拉低 `VMAF-NEG` 的 VIF 得分！
     - **修复**：仅在 **检测到二阶拉普拉斯符号反转（真振铃白边区）或突破局部邻域极值包络** 时激活 `2.0×` 过冲重罚；在正常单调边缘区保持对称 `1.0×` 无偏回归！
  2. **给 `MultiHopTemporalLoss` 加上「光度对齐误差门控（Photometric Flow-Confidence Gate）」**：
     - 现行 `compact_int8_v1` 光流由 `270×480` `int8` 量化后 `4×` 放大至 `1080p`（存在 `0.5~1.2 px` 亚像素量化误差），在锐利运动边缘处强征 `0.25` 高权重时域 L1 迫使网络靠“磨平高频”来降低光流错位惩罚！
     - **修复**：引入无参逐像素真值光度对齐置信度 $c_{\text{flow}} = \exp\!\big(-20 \cdot |Y_t - \text{Warp}(Y_{t-1}, F)|\big)$ 乘入 `valid_mask`：光流精准的静态背景/人脸（$|Y_t - \text{Warp}(Y_{t-1})| \approx 0 \Rightarrow c_{\text{flow}} \approx 1$）100% 锁死抗闪烁；而 `int8` 光流存在亚像素偏差的锐利运动边缘自动松绑，不伤一丝高频锐度！

---

### Idea #314：【基于 V2 `Ep 132→141` 实测曲线新发现】重构低效 Phase C（`605s/轮` 仅涨 `0.003 dB`）—— 余弦微重启 + `Charbonnier → Pure L2 + VIF-NEG` 终局精修 + 独立 `ema_qat`

- **优先级**：`P0`（立省 **2.5 小时/轮次** 空转时间，同时白捡 **`+0.08 ~ +0.15 dB`** 收官冲刺增益！）
- **实测病根诊断**：
  - V2 进入 Phase C（`Ep 132–141`, `p=256`）后单轮耗时从 `230s` 暴增至 **`605s`（10 分钟/轮）**，但 10 轮烧掉 100 分钟仅涨 **`+0.002 ~ +0.004 dB`**！
  - 原因有二：① 单周期余弦退火在 `Ep 132` 学习率已衰减至 `1.8e-5`、到 `Ep 143` 开启 QAT 时仅剩 **`3.6e-6 → 1e-6`（几乎死水，QAT 权重根本推不动）**；② `ema_slow (0.9997)` 半衰期长达 2,310 步，将大量非 QAT 旧权重混入最终导出模型；且 `Client-L/S` 感受野仅 `26~30px`，`p=192 → 256` 扩窗边际收益几乎为零。
- **核心改动点**：
  1. 保持 `lr_patch=192` 高吞吐，在 Phase C（最后 20 轮）执行 **学习率微热重启（`lr = 8e-5 → 2e-6`）**，并将主保真项由 `Charbonnier (L1 中位数估计)` 切换为 **`Pure L2 MSE (条件均值估计 = PSNR 精确最优解) + Strict-FP32 VIF-NEG`**（NTIRE 实时超分冠军标配两阶段法则）；
  2. 开启真全层 `STE-FP16 QAT` 时，从当前最优 EMA 分叉出一条专用 **`ema_qat (decay=0.992)`**，确保最终打包进 `.bin` 的半精度权重 100% 经过纯正 QAT 适应。

---

## 九、 第六象限：「一轮加满·不再返工」全仓二次深挖新揪出的六大必补漏项（`Idea #315 – #320`）与互斥化合铁律

在 V2 150 轮收官后，对 [`models.py`](./research_core/client_archs/models.py)、[`upper_bound/models.py`](./research_core/upper_bound/models.py)、[`train_multi_client_gpu.py`](./research_core/train_multi_client_gpu.py)、[`fold_and_verify.py`](./research_core/export/fold_and_verify.py)、[`manifests/streams.jsonl`](./manifests/streams.jsonl)、[`manifests/dataset_manifest.json`](./manifests/dataset_manifest.json) 与 [项目规划书](./低码率视频编码与超分辨率联合优化系统_项目规划书.md) 进行逐行交叉审查，又揪出以下 **6 个若不同步解决就会在 V3 训完后留遗憾甚至被迫返工的硬核漏项**：

### Idea #315：【720p 训练流断层补齐】补全 `streams.jsonl` 缺失的 `720p HEVC Live` 与 `CRF 18–40` 全谱档位 + 同步生成 `720p` 屏幕弹幕流

- **优先级**：`P0`（开训 `720p→1080p (×1.5)` 前的刚性数据前置条件）
- **端侧每帧 GPU 算力增量**：**`0.00 GMACs`**
- **实测数据缺口**：
  - 逐行统计 [`manifests/streams.jsonl`](./manifests/streams.jsonl) 显示：`540p` 共有 `5,200` 条湖流（`x264 live 25 / vod 26 / vod 32` + `x265 live 27 / vod 28` 五档齐备），但 **`720p` 仅有 `3,120` 条**——其中 **`(libx264, vod, CRF 32)` 为 `0` 条、`（libx265, live, CRF 27）` 亦为 `0` 条**；叠加 `encoded_streams.jsonl` 后全库 `3,280` 条 `720p` 训练流里 **`HEVC Live` 仅占 `30` 条（`0.91%`）**！
- **核心改动点**：
  1. 在离线补库阶段，**仅操作 `split="train"` 源片**，将 `540p` 与 `720p` 的 `HEVC Live`、连续码率端点 `CRF ∈ {18, 22, 32, 35, 38, 40}` 一次性补全，彻底消除 `720p` 遇 `HEVC Live` 或弱网高 `CRF` 时的分布盲区；
  2. 将 `Idea #302` 合成的 `15%` 编码感知中英文矢量文字/弹幕/游戏 UI 流同步编码 `720p` 版本入库，保证 `720p (×1.5)` 产线一次训满、无需二刷。

---

### Idea #316：【`0%` 几何增广与竖屏破局】零错位「宏块保相 + 光流矢量同步 `D4` 八重增广」（翻转 + `90°` 转置，原生覆盖 `9:16` 竖屏）

- **优先级**：`P0`（`0` 磁盘开销、`0` 端侧成本白捡 `8×` 数据多样性 + 填平 `9:16` 竖屏训练空白）
- **端侧每帧 GPU 算力增量**：**`0.00 GMACs`**
- **问题定位**：[`train_multi_client_gpu.py#L466-L517`](./research_core/train_multi_client_gpu.py#L466-L517) 仅做了 `step=8` 随机裁剪，完全没有任何翻转或旋转增广；且 [`manifests/dataset_manifest.json`](./manifests/dataset_manifest.json) 的 `1,050` 段训练源 **100% 为 `1920×1080` 横屏（`0` 条 `9:16` 竖屏）**。
- **核心数学洞察与改动点**：
  1. **宏块网格保相（Block-Grid Invariance）**：由于训练裁剪框 `lr_patch = 192` 恰好是 `8` 与 `16` 的整数倍，水平/垂直镜像坐标 $x' = 191 - x = 8(23 - k) + (7 - r)$（模 16 下 $16(11 - k) + (15 - r)$）严格将相邻宏块接缝映到相邻宏块接缝、块内像素映到块内像素，**宏块边界网格 100% 零错位**！
  2. **同步 `D4` 群变换（8 种对称操作）**：在训练批内随机抽取水平翻转、垂直翻转及主对角 `90°` 转置 `(H, W) ↔ (W, H)`（直接将横屏运镜与横排纹理转化为 `9:16` 竖屏纵向运动与竖向边缘）：
     - 同步对 `ClientSRNet` 的 `phase_bias` 做对应的翻转/转置索引（保证块内边界方位对齐）；
     - 同步对显存中抽取出的 RAFT 光流矢量场 $(u, v)$ 做精确矢量变换：**水平翻转 $\rightarrow (-u, v)$、垂直翻转 $\rightarrow (u, -v)$、主对角转置 $\rightarrow (v, u)$**（遮挡掩码同步翻转/转置），确保时域蒸馏与多帧教师 100% 几何一致。

---

### Idea #317：【`720p (×1.5)` 教师与桌面档满配】统一教师 `PixelUnshuffle(2) → PixelShuffle(3)` 亚像素重建头 + `Client-P_720p` 双尺度沙漏扩充（`13.60 → ~24.2 GMACs`）

- **优先级**：`P0`（消除 `×1.5` 教师与学生的亚像素网格错配，并解放 `Client-P_720p` 被腰斩的一半桌面算力）
- **核心改动点**：
  1. **修复 `1.5×` 教师重建头拓扑失配（[`upper_bound/models.py#L61-L86, L116-L119`](./research_core/upper_bound/models.py#L61-L86)）**：
     - 现行 `TANet(scale=1.5)` 与 `UpperBoundMultiFrameNet(scale=1.5)` 先用 `bicubic` 把 `64/96` 通道特征直接放大到 `1080p` 再跑卷积，不仅显存暴涨 `2.25×`，而且与学生网络 `PixelUnshuffle(2) → 360p → PixelShuffle(3)` 的 **9 相位亚像素网格** 失配；
     - 统一改用 `PixelUnshuffle(2) → Conv3x3 → PixelShuffle(3)` 亚像素重建头，让多帧/单帧教师与学生特征空间严格对齐，同时显存更省、细节更锐。
  2. **补足 `Client-P_720p` 桌面算力预算（[`models.py#L347-L355`](./research_core/client_archs/models.py#L347-L355)）**：
     - 现行 `Client-P` 在 `720p (×1.5)` 下被写死为仅在 `360p` 跑 `32ch × 6 层`，实测仅 **`13.603 GMACs`**（不到桌面档 `~25–29 GMACs` 预算的一半）；
     - 同步升级为 **「`720p` 浅层精细卷积 (`2×Conv3x3, 24ch`) → `PixelUnshuffle(2)` 入 `360p` 宽通道深层主干 (`6×SeqECB, 48ch`) → `PixelShuffle(3)` 出 `1080p`」双尺度无状态沙漏架构**，单帧算力对齐至 **`~24.2 GMACs`**、折叠包体仍 `< 420 KB`，吃满 `720p` 桌面档画质天花板。

---

### Idea #318：【管线除虫与真实生态退化】修复 Phase A 取模 `33%` 采样偏置 + 物理精确 `BT.709 TV↔RGB888` 往返微扰 + `10%` `NVENC`/二压 UGC/ISP 轻噪退化

- **优先级**：`P0`（消除隐性分布偏移并直接提升线上真机/硬编 UGC 兼容鲁棒性）
- **端侧每帧 GPU 算力增量**：**`0.00 GMACs`**
- **核心改动点**：
  1. **修复 Phase A 列表前段 `33%` 过采样 Bug（[`train_multi_client_gpu.py#L665-L667`](./research_core/train_multi_client_gpu.py#L665-L667)）**：
     - 原代码在 `use_importance=False` 时生成 `perm = list(range(num_steps * batch_size))`（如 `17,856`），再用 `stream_idx % n_streams`（`5,360`），导致下标 `0..1,775` 的流每轮固定被采样 `4` 次而其余流只被采样 `3` 次（固定多训 `33%`）；
     - 改为全阶段（Phase A/B/C）统一使用基于 `(codec, mode, crf_bucket)` 逆频次温度平衡的随机循环采样，100% 消除序列位置偏置。
  2. **修复 `BT.709` 往返量化公式漏底座 Bug（[`train_multi_client_gpu.py#L106-L115`](./research_core/train_multi_client_gpu.py#L106-L115)）**：
     - 现行 `apply_bt709_quant_jitter` 简写为 `round(lr * 219.0) / 219.0`，遗漏了 Limited/TV-Range `16/255` 黑电平底座偏移；
     - 改为物理精确的 `TV [16, 235] → RGB888 [0, 255] 舍入 → TV [16, 235]` 往返量化微扰，精准对齐移动端解码器与渲染管线色阶步进。
  3. **注入 `10%` 真实线上 UGC 生态退化样本**：
     - 在保持干净编码主干的同时，混入 `10%` 真实硬件编码（`NVENC H.264/HEVC`）、直播推流二次转码级联退化及轻微手机 CMOS 泊松-高斯感光噪点样本，防止模型过度特化于单一 `libx264/libx265` 软件单次压制指纹。

---

### Idea #319：【训推彻底闭环与双倍率全彩 `UV`】验证选模直接跑「折叠 + 分片烘焙 + IEEE-754 FP16」真机态 + `YGuidedChromaHead` 扩展至 `540p (×2)` 与 `720p (×1.5)`

- **优先级**：`P0`（终结 `L:prior ep=140 / P:prior ep=139` 漏选 QAT 悲剧，并一次交付全彩评估闭环）
- **端侧每帧 GPU 算力增量**：亮度选模闭环 `0.00 GMACs`；可选全彩 `UV` 头 `< 0.22 GMACs`、`< 4 KB`
- **核心改动点**：
  1. **真机部署态验证与 QAT 强制闭环选模（修复 [`train_multi_client_gpu.py#L1320-L1323`](./research_core/train_multi_client_gpu.py#L1320-L1323) 与 [`fold_and_verify.py#L70-L90`](./research_core/export/fold_and_verify.py#L70-L90)）**：
     - 针对 V2 按历史 FP32 `val_psnr_sr` 覆盖 `best.pt` 导致漏选最后 QAT/Soup 的教训：在 QAT 阶段内，每次验证直接把候选 `ema_qat`（与 `Model Soup`）执行 **「`SeqECB` 核折叠 + CPU 分片先验烘焙 + 权重与层间激活转为真 IEEE-754 FP16」** 后再在验证集上算指标，按综合效用分 $U = \text{PSNR}_Y + 0.12\cdot\text{VMAF-NEG} - 60\cdot E_{\text{temporal}}$ 挑选最终 `best.pt`，真正实现 **What You Validate Is 100% What Runs on Mobile Shader**！
     - 同步增强 `fold_and_verify.py` 增加对「烘焙后真 FP16 权重」的闭环数值比对校验门限。
  2. **双倍率 `YGuidedChromaHead` 扩展与流水线末尾全自动微调（[`models.py#L277-L300`](./research_core/client_archs/models.py#L277-L300)）**：
     - 不仅 `540p YUV420` 的 `UV`（`480×270`）与 `270p` 亮度特征 `1:1` 对齐，**`720p YUV420` 的 `UV`（`640×360`）与 `720p` 主干 `PixelUnshuffle(2)` 后的 `360p` 亮度特征同样 1:1 像素对齐**！
     - 将 `YGuidedChromaHead` 泛化支持 `scale=2.0`（`PixelShuffle(2) → 960×540 UV`）与 `scale=1.5`（`PixelUnshuffle(2) → Conv → PixelShuffle(3) → 960×540 UV`），并在两炉亮度主干收官后自动冻结主干快速微调 15 轮（约 15 分钟），一次性输出全彩 `PSNR-U/V` 与无渗色彩色字幕/UI 交付件。

---

### Idea #320：【规划书大满贯结项闭环】可执行 Vulkan/GLES Compute Shader (`.comp`) 逐像素校验 + 移动端 NPU `INT8` 导出 + `VMAF Phone` / Akima 双插值 / P90 统计

- **优先级**：`P1`（不改训练主干、在 Stage 5–7 一次补齐 [项目规划书](./低码率视频编码与超分辨率联合优化系统_项目规划书.md) 全部工程与评测验收项）
- **端侧每帧 GPU 算力增量**：**`0.00 GMACs`**
- **核心改动点**：
  1. **补齐可执行 `.comp` 着色器源码与逐像素对齐校验（Gate 6）**：在 `client_sdk/shaders/` 下落地真正可编译执行的 Vulkan / GLES 3.1 Compute Shader (`.comp`) 源码（含宏块 `mod-16` 相位偏置、尾层 `delta_seg` 软包络钳位与可选 `Seam-3DLUT` 硬件 `texture()` 查表路径），并在导出校验器中跑通与 PyTorch 真机部署态的逐像素数值对齐测试（`PSNR ≥ 45 dB`）。
  2. **同步导出移动端 NPU 对称逐通道 `INT8` 包**：基于部署权重直接产出面向移动端 NPU（NNAPI / CoreML / QNN）的对称逐通道 `INT8` 量化参数包与精度校验报告，拓宽低功耗硬件适配面。
  3. **评测脚本全维指标升级**：在 Stage 7 评测脚本中同步启用 `libvmaf` 原生 **`VMAF Phone Model`**、**PCHIP + Akima 双插值 BD-rate 交叉核验**，以及每项指标的 **均值 / 中位数 / P90 分位数** 分布统计，确保终考交付报告无任何验收盲区。

---

### 「一轮加满」必守的两大架构与指标互斥化合铁律

把上述全部特性一次性装入 V3 时，必须严格遵守两条不可违背的互斥防踩坑规则：

1. **包体互斥化合规则（`#012` 四专家库 vs `#303` 动态核基底）**：
   - **禁止** 将 4 套离散域专家直接与 $K=4$ 动态核基底做笛卡尔乘积（否则 `Client-P` `.bin` 体积将突破 `> 2 MB` 炸穿 `< 500 KB` 硬红线，且分片切换时离散专家硬跳转易引发明暗闪烁）；
   - **化合解法**：统一由连续可微的 **`7D HyperBasis-Conv3x3`** 吸收多专家分化能力——对 `Client-L/S` 全层铺满 $K=4$ 正交基底，对通道数更大的 `Client-P` 采用**通道分组 / 低秩动态基底**，保证全系 10 个模型 FP16 `.bin` 体积全部严格锁死在 **`< 420 KB`**！
2. **指标互斥化合规则（`#016` GAN 对抗判别器 vs `PSNR-Y + VMAF-NEG + E_temp` 同向净胜红线）**：
   - **坚决不挂 GAN 对抗判别器**（GAN 生成的错相高频伪纹理在 `VMAF-NEG (g ≤ 1.0)` 下不仅不加分，反而会拉爆残差噪声方差 $\sigma_V^2$ 并同时劣化 `PSNR-Y` 与 `$E_{\text{temporal}}$`）；
   - **化合解法**：用 **`T=7` 双向多帧上限教师跨 I/P/B 借真纹理 + `1×1` 特征空间蒸馏 + Strict-FP32 四尺度可微 `VIF-NEG (g ≤ 1.0)`** 取而代之，让保真度、无增强感知分与时域稳定性三者同向拉满。

---

## 十、 二十大改进点子全景收益与开销总览表

| 编号 | 改进方向简称 | 优先级 | 端侧 GPU MACs 增量 | `.bin` 包体增量 | 主攻短板 / Badcase | 预期核心指标净收益 |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **#301** | `SeqECB` 谱解耦 + FP32 核融合 + 尖峰熔断 + 真全层 FP16 QAT | `P0` | `0.00 GMACs` | `0 KB` | `Ep 31–36` 突刺掉点 & 移动端半精度误差 | 防崩盘稳涨 `+0.08 dB`，FP16 对齐 `>65 dB` |
| **#302** | 破除 97% 流 CRF 坍缩补齐 (`CRF 18–40`) + 编码感知矢量文字/弹幕合成 | `P0` | `0.00 GMACs` | `0 KB` | `CRF 22` 负优化、`CRF 38` 崩盘、屏幕 `halo=0.48` | 屏幕 `VMAF-NEG +2.5~4.0`，弱网 `+1.0+` |
| **#303** | 7D 复杂度解耦先验 + 全栈（含 `tail`）$K=4$ 正交动态核 CPU 预折叠 | `P0` | `0.00 GMACs` | `+80~150 KB` (`<420KB`) | `Client-L` 先验零增益、HEVC `CRF 22` 先验反噬 | `L/S:prior` 净胜 `+0.18~0.32 dB` / `+1.2 VMAF-NEG` |
| **#304** | 基于量化步长 $Q_{\text{step}}$ 的局部邻域软包络防振铃钳位 | `P0` | `0.00 GMACs` | `< 0.1 KB` | `synth_screen` 白边过冲、高码率细节破坏 | 过冲清零 `halo < 0.03`，`VMAF-NEG +0.8~1.6` |
| **#305** | `SPAN-Lite` 无参长跳跃 + 模 16 宏块相位 + `Client-P` 双尺度沙漏 | `P0` | `L/S: 0.00`<br>`P(540): -4.8 GMACs` | `L/S: +3KB`<br>`P: ~384KB` | 浅层边缘丢失、`Client-P` 看不全 `64×64` CTU | `L/S +0.08 dB`；`P` 降算力反涨 `+0.20~0.30 dB` |
| **#306** | 跨宏块接缝 `TMU` 硬件纹理查找表并联去块（`Seam-3DLUT`） | `P1` | `0.00` (走 TMU) | `+10~32 KB` | `1.57 GMACs` `Client-L` 非线性去块容量不足 | `Client-L` 专项拉升 `+0.10~0.20 dB` |
| **#307** | Strict-FP32 四尺度可微 `VIF-NEG (g≤1)` + 相位频域 + 双三次保底铰链损失 | `P0` | `0.00 GMACs` | `0 KB` | `VMAF-NEG` 平台期、`xiph_tractor CRF 22` 负优化 | 消灭全集负 PSNR，`BD-rate` 再优 `-5%~-9%` |
| **#308** | 修复 `UpperBoundMultiFrameNet` 光流坐标系 Bug + 帧包长先验 + `1×1` 特征蒸馏 | `P0` | `0.00 GMACs` | `0 KB` | 单帧 `TA-Net` `29.62 dB` 封顶、像素蒸馏窄瓶颈 | 教师冲 `30.3+ dB`，学生涨 `+0.15~0.28 dB` |
| **#309** | 补齐 `MultiHopTemporalLoss` `Δt=4` 跨 P 帧锚点对齐 + 多帧软轨迹蒸馏 | `P1` | `0.00 GMACs` | `0 KB` | VOD `bframes=3` 四帧周期低频明暗呼吸闪烁 | `$E_{\text{temporal}}$` 再降 `8% ~ 15%` |
| **#310** | 实训 `720p→1080p (×1.5)` 全档 + 三桶复杂度动态等效 VMAF ABR + 外部盲测集 | `P0` | 原生 `×1.5` 预算内 | `< 420 KB` | `abr_sim_summary` 省流 `0.0%`、测试集扩展 | **解锁真实 `24%~35%` 流码率节省（0 卡顿劣化）** |
| **#311** | 修复 `sender_opt` 色域二次挤压与假先验 + `libx265` `SAO/Psy-RDOQ` 帕累托寻优 | `P1` | `0.00 GMACs` | `0 KB` | `libx265` `vs 1080p` 显著弱于 `x264` | 存量 `0` 退化下 `HEVC BD-rate` 再优 `-5%~-11%` |
| **#312** | `compile+fused` 提速 40% + 多指标 Soup + 全彩 UV + 热片 `336B/2s` 实例外挂 | `P1/P2` | `0` (UV 可选 `<0.22`) | `0` (`+4KB` UV) | 训练耗时偏长、彩字渗色、热片编码协同上限 | 训练快 `40%`；热片计入码率再涨 **`+0.35~0.65 dB`** |
| **#313** | 消除非对称边缘损失 33% 分位数模糊偏置 + 光度置信门控时域损失 | `P0` | `0.00 GMACs` | `0 KB` | V2 Phase B `Client-P/L` `VMAF-NEG` 单调阴跌 `-0.25` | 挽回并反超 **`+0.4 ~ +0.8` VMAF-NEG** |
| **#314** | Phase C 学习率微重启 + `L1 → Pure L2 + VIF-NEG` 切换 + 独立 `ema_qat` | `P0` | `0.00 GMACs` | `0 KB` | Phase C `605s/轮` 低效空转、QAT 学习率枯竭 | 省时 `2.5h` + 收官冲刺 **`+0.08 ~ +0.15 dB`** |
| **#315** | 补齐 `streams.jsonl` 缺失的 `720p HEVC Live` / `x264 CRF32` 与全谱端点 + 720p 屏幕流 | `P0` | `0.00 GMACs` | `0 KB` | `720p` 缺 `HEVC Live`（仅 `0.91%`）与 `CRF 32` 断层 | 彻底避免 `720p` 训完后 HEVC 直播崩盘返工 |
| **#316** | 零错位「宏块保相 + 光流同步 `D4` 八重增广」（翻转 + `90°` 转置，覆盖 `9:16` 竖屏） | `P0` | `0.00 GMACs` | `0 KB` | 零几何增广、`100%` 横屏训练导致的竖屏盲区 | 白拿 `8×` 数据多样性 + 原生 `9:16` 竖屏泛化 |
| **#317** | 修复 `1.5×` 教师亚像素头错配 + `Client-P_720p` 双尺度沙漏满配（`13.6 → ~24.2G`） | `P0` | `P(720): ~24.2G` | `P(720) < 420KB` | `1.5×` 教师与学生相位失配、`720p` 桌面算力闲置 | 充分释放 `720p×1.5` 旗舰画质与特征蒸馏效果 |
| **#318** | 修复 Phase A 前段 `33%` 过采样偏置 + 精确 `TV↔RGB888` 舍入 + `10%` `NVENC`/UGC 退化 | `P0` | `0.00 GMACs` | `0 KB` | Phase A 采样不均、漏 `16/255` 底座、硬编 UGC 弱 | 消除样本偏置并提升真机 `NVENC`/二压鲁棒性 |
| **#319** | 「折叠+烘焙+IEEE-754 FP16」真机闭环选模 + 双倍率（`540p/720p`）`YGuidedChromaHead` | `P0` | `0` (UV `<0.22`) | `< 4 KB` (UV) | `ep=140/139` 漏选 QAT、`720p` 缺彩色 UV 输出 | 100% 训推对齐选模 + 双倍率全彩 `PSNR-U/V` 闭环 |
| **#320** | 可执行 `.comp` 着色器逐像素校验 + NPU `INT8` 导出 + `VMAF Phone` / Akima / P90 | `P1` | `0.00 GMACs` | `0 KB` | 规划书着色器源码校验、NPU 与 Phone 指标缺口 | 一次满足全部工程与学术验收指标，彻底毕业 |

---

## 十一、 第三轮（V3）「一轮毕业·不再补训」五层终极满配总纲与作战路线图

### 11.1 五层终极满配全家桶架构（一次集成、不再补训）

| 架构层级 | 一轮加满的全部升级项（严格恪守单帧无状态、`< 500 KB` 与 0 数据泄漏） |
| :--- | :--- |
| **1. 数据与增广层**<br>*(根除偏科与 OOD)* | ① 补齐 `540p & 720p` 缺失的 `HEVC Live`、`x264 CRF32` 与连续码率端点 `CRF ∈ {18, 22, 32, 35, 38, 40}`（**#302, #315**）；<br>② 在 `train` 源片上合成 `15%` 编码感知中英文矢量字幕/弹幕/游戏 UI 流 + `10%` `NVENC`/二压 UGC/ISP 轻噪退化流（**#302, #318**）；<br>③ 全阶段 `(codec, mode, crf)` 温度平衡无偏采样 + **宏块保相 & 光流同步 `D4` 八重增广（含 `9:16` 竖屏泛化）** + 精确 `BT.709 TV↔RGB888` 往返微扰（**#316, #318**）。 |
| **2. 多帧导师与蒸馏层**<br>*(突破 `29.62 dB` 天花板)* | ① 修复 `UpperBoundMultiFrameNet` 反向光流软溅射对齐与 `1.5×` 亚像素重建头，注入逐帧包长比 $r_t$ + 7D 先验训出 **`540p` & `720p` 双倍率 `30.3+ dB` 双向多帧上限教师**（**#308, #317**）；<br>② **双空间蒸馏**：Haar 小波高频置信蒸馏 + 训练期专属 `1×1 Conv` 高层特征投影蒸馏（导出剥离，端侧 0 开销）（**#308**）。 |
| **3. 端侧微架构与全彩层**<br>*(零/等算力降维打击)* | ① 全量覆盖 **`540p (×2)` + `720p (×1.5)`** × **`L:noprior, L:prior, S:noprior, S:prior, P:prior`** 共 **10 个端侧交付模型**（**#310**）；<br>② **7D 率失真复杂度解耦先验 + 全栈（含 `tail`）$K=4$ 正交动态核基底 2s CPU 预折叠**（`Client-P` 用低秩/分组基底控体积 `< 420 KB`）（**#303**）；<br>③ **尾层基于量化步长 $Q_{\text{step}}$ 的局部邻域软包络防振铃钳位**（4 条指令物理清零白边与高码率掉点）（**#304**）；<br>④ `SPAN-Lite` 无参长跳跃 + **模 16 宏块/CTU 相位偏置** + **`Client-P` 双倍率无状态沙漏重构** + `Client-L` 可选 `<12 KB` `Seam-3DLUT` 硬件查表（**#305, #306, #317**）；<br>⑤ 主干收官后自动冻结微调 15 轮双倍率 **`YGuidedChromaHead` 全彩 `UV` 头**（**#312, #319**）。 |
| **4. 损失、QAT 与选模层**<br>*(消除掉点/阴跌/漏选)* | ① `SeqECB` 串联支路谱归一化 + 全程 Strict-FP32 核融合 + 全阶段核正则 + Z-Score 熔断 + `torch.compile + fused AdamW`（**#301, #312**）；<br>② **Strict-FP32 四尺度可微 `VIF-NEG (g≤1)`** + 复数相位 FFT + 拉普拉斯二阶门控无偏边缘损失 + QP 自适应感知退火 + **逐块双三次不退化铰链损失** + **光度置信门控 `Δt∈{1,2,4}` 时域损失**（**#307, #309, #313**）；<br>③ Phase C 保持 `p=192` 做学习率微重启切 `Pure L2 + VIF-NEG` + 独立 `ema_qat`，**直接以「折叠+烘焙+真 IEEE-754 FP16」部署态跑验证与 Top-5 单纯形 `Model Soup` 选模**（**#314, #319**）。 |
| **5. 端云协同与大满贯交付**<br>*(打穿 25%+ 省流闭环)* | ① 修复 `sender_opt` 色域与先验 Bug，产出 `x264 / x265 (no-sao/低 rdoq)` 双群体零劣化共享配方（**#311**）；<br>② 落地可执行 `.comp` 着色器源码逐像素对齐校验 + 移动端 NPU `INT8` 包导出 + Top-10% 热片 **`336B/2s` 实例外挂独立赛道**（计入码率）（**#312, #320**）；<br>③ 补齐零泄漏外部 `Test` 盲测集与 `CRF 18 / 42` 端点，完整输出 `VMAF-NEG`、`VMAF-Phone`、`PSNR-Y/U/V`、`$E_{\text{temporal}}$`、PCHIP/Akima 双核验与 **「三桶复杂度 × 设备档位」真实 Trace ABR 省流报告**（**#310, #320**）。 |

### 11.2 分步实施作战路线图

1. **Step 0：V2（150 轮）收官归档与全量对账（已完成 ✅）**
   - V2 150 轮 Stage 4–7 已于 `2026-11-17 04:54:09 UTC` 零报错收官并同步 Git / Google Drive，产出 [`round2_v2_badcase_and_bdrate.json`](./reports/round2_v2_badcase_and_bdrate.json)、[`export_fold_summary.json`](./reports/export_fold_summary.json)、[`shader_pack_summary.json`](./reports/shader_pack_summary.json) 与 [`abr_sim_summary.json`](./reports/abr_sim_summary.json)，完成本文第二节全部 V1 vs V2 对账与病根锁定。
2. **Wave 1：全仓代码除虫 + 合规双倍率补库 + 双倍率多帧上限导师开炉**
   - **代码一次性改造**：合并落地 **`Idea #301, #303, #304, #305, #306, #307, #308, #309, #311, #312.1, #313, #314, #316, #317, #318, #319`** 全套稳态、损失、D4 增广、7D `HyperBasis`、沙漏、`Q_step` 防振铃、Phase C 微重启与真机 FP16 选模闭环；通过 `test_infra_and_models.py` 数值与算力/包体红线单元测试；
   - **合规双倍率补流（严守仅操作 `train` 源片！）**：落地 **`Idea #302 + #315`**，补全 `540p & 720p` 的 `HEVC Live`、`CRF 18–40` 端点、15% 编码感知矢量弹幕/UI 流与 10% `NVENC`/UGC 流，同步完成光流预计算与 `dedup_audit` 零重合核验；
   - **双倍率多帧上限导师训练**：训出 **`540p (×2)` 与 `720p (×1.5)` 双倍率 `30.3+ dB` 双向多帧上限教师**（同步升级 720p 亚像素单帧/多帧头）。
3. **Wave 2：30 轮快速校验 + V3 双倍率十模型联合满配决战 + 全彩 `UV` 微调**
   - 先跑短程校验确认 7D 先验在 `CRF 22 HEVC` 彻底消除反噬、屏幕序列 `halo < 0.04`、`Model Soup / ema_qat` 正确在 QAT 末期选出 `best.pt`；
   - 一炉拉满 **`540p (×2)` 五档学生** + 一炉拉满 **`720p (×1.5)` 五档学生**，每炉收官后自动冻结主干 15 轮训完 **`YGuidedChromaHead` 全彩 `UV` 头**。
4. **Wave 3：端云编码配方、可执行着色器导出与冻结 `Test` 盲测终考大满贯**
   - 运行修复后的 `sender_opt` 帕累托寻优产出 `x264 / x265` 双群体零劣化共享配方；
   - 完成全系 10 模型 `SeqECB` 折叠、`.comp` 计算着色器逐像素对齐校验、NPU `INT8` 导出、`VMAF-NEG + VMAF-Phone + PSNR-Y/U/V` 与 **三桶内容复杂度 × 设备档位真实 ABR 省流仿真**（激活 `24%~35%` 流码率节省）；
   - 在**完全冻结的零泄漏外部 `Test` 盲测集（扩展至 `≥ 24–30` 段）** 上一次性出分，并单独分列评估 Top-10% 热片 `336B/2s` 实例外挂独立赛道，完成项目彻底毕业！

---

## 十二、 学术诚信与零数据泄漏刚性审计规范（Academic Integrity Checklist）

为确保本项目完全符合 CVPR / IEEE TIP / TCSVT 顶会顶刊最严苛的学术审查标准，第三轮全流程严格执行以下五条合规铁律：

1. **训练 / 验证 / 测试物理隔离铁律（已核验 `0` 交集）**：
   - 经代码级核查 [`manifests/dataset_manifest.json`](./manifests/dataset_manifest.json) 与 [`manifests/dedup_audit.json`](./manifests/dedup_audit.json)：`train`（1,050 段）、`val`（4 段：`xiph_life, xiph_park_joy, synth_screen_val, xiph_tractor`）与 `test`（8 段：`xiph_in_to_tree, xiph_old_town_cross, uvg_*`）按独立 `source_content_id` 严格物理隔离，跨集重叠数为 **`0`**，且全部通过 `pHash <= 8` 与 `SSIM >= 0.85` 双重近似重复筛查（`flagged_count = 0`）。
2. **仅基于 `Val` 诊断调整 `Train` 分布属于 100% 标准科研范式（Data-Centric AI）**：
   - 本次所有 Badcase 分析均 **100% 来自验证集 `split="val"`**（从未运行、查看或接触过 `split="test"` 任何结果）。发现训练集缺失极端 CRF 档位或缺少通用屏幕文字类别后，**仅利用已在 `train` 内的源视频补编缺失的 CRF 档位、或用独立开源字体与随机文本在 `train` 视频上合成通用弹幕/字幕增广**，与 BSRGAN / Real-ESRGAN / BasicVSR++ 构建退化模型的做法完全一致，正当且必要。
3. **严禁跨轮次“旧训转新测”隐式泄漏（`MCL-JCV` 防护锁）**：
   - 任何曾在 V1/V2 进入过 `train`（或参与过教师网络训练）的视频（如已入 `train` 的 `MCL-JCV`），**只要复用既有教师或与 V1/V2 同表对比，就绝不能挪入 `Test`**！扩充 `Test` 必须且只能引入**从未进入过本仓库任何训练阶段的全新外部公开测试序列**，并在入库前强制跑通 `dedup_audit` 跨集查重。
4. **合成增广资产独立性锁**：
   - `Idea #302` 合成屏幕/弹幕训练数据时，严禁提取或模仿 `synth_screen_val` 的具体文案、排版或图案；一律使用独立程序化随机布局与公开语料叠加在 `train` 源片上，确保学到的是“通用笔画抗振铃物理规律”而非特定模板记忆。
5. **编码端内容自适应分支（`Idea #312.4`）透明计费与分榜报告锁**：
   - 服务端转码期利用源片优化 `336B/2s` 分片参数属于工业界/学术界公认的“内容自适应后滤波（JVET NNPF / NAS）”范式（编码端天然拥有源片），但在论文与报告中**必须 ① 将 `336B/2s` 元数据比特全额计入码率 `R` 计算 `BD-rate`，且 ② 单独作为“端云实例协同赛道”分列汇报**，与纯端侧泛化超分主赛道严格区分、绝不混报。
