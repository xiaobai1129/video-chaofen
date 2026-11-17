# video-chaofen（CodecSR-Client）V3 深度诊断与明日攻坚脑暴库（`idea3.md`）

> **文档定位与演进坐标**：
> - [`idea.md`](./idea.md)（`Idea #001 – #002`）：已解决 Stage 4 **单师多生共享前向 + 全内存 MP4 / 全显存 RAFT 常驻引擎**，将多模型 150 轮联合蒸馏压缩至单实例周期内完成；
> - [`idea2.md`](./idea2.md)（`Idea #003 – #021`）：核心微架构与损失升级（`SeqECBRepConv2d`、5D 先验 CPU 预折叠、`bicubic+PReLU`、模 8 相位偏置、小波高频蒸馏、防过冲边缘 + FP32 MS-SSIM、`T=5` 时域损失、Phase C + QAT + Dual-EMA Soup）已在 `arch_version="v2"` 落地并正在实训中；
> - **本文档 `idea3.md`（`Idea #301 – #312`）**：基于对 **当前全部 V2 源码逐行审查**、**第一轮 64 流全量 Badcase 审计报告（[`reports/round1_v1_badcase_and_bdrate.json`](./reports/round1_v1_badcase_and_bdrate.json)）**、**正在运行的 V2 实时训练日志（`Ep 1–32`）** 以及 **训练流清单底层分布（`manifests/streams.jsonl`）** 的联合深挖，揪出了 **6 个此前未暴露的硬核病根与代码级隐患**，并系统性头脑风暴出 **12 个明日可直接落地的性能突破方案**。
> - 位于项目根目录的 `*.md` 文件会被 `colab_sync.sh` 自动实时同步备份至 Google Drive。

---

## 一、 研发不可逾越的三条铁律（所有新点子前置准入红线）

1. **端侧部署硬红线**：推理期严格维持 **纯单帧无状态 GPU 计算着色器架构**，FP16 权重包 `< 500 KB`；严禁在端侧引入光流、跨帧特征缓存、Attention 大矩阵乘，或依赖硬解器不暴露的运动矢量（MV）/ 宏块级 QP 表。
2. **CDN 与存量兼容红线**：坚持 **共享 CDN 编码档位（`0%` 边缘缓存分裂）** 与 **双群体不退化刚性约束**——任何发送端下采样或编码参数优化，必须保证未开启超分的存量终端（`Lanczos/Bicubic`）`BD-rate(VMAF-NEG) <= 0.0%`。
3. **指标诚实红线**：追求 **`BD-rate (VMAF v0.6.1 NEG)`**（越负越好）、**`PSNR-Y`** 与遮挡感知时域误差 **`$E_{\text{temporal}}$`** 的同向净胜，严禁靠制造过冲白边（Halo）刷高普通 VMAF。

---

## 二、 代码走查 + 最新 Badcase + V2 实训日志：六大深层病根会诊（Smoking Guns）

通过对全仓代码、[`round1_v1_badcase_and_bdrate.json`](./reports/round1_v1_badcase_and_bdrate.json)、[`sender_opt_pareto.json`](./reports/sender_opt_pareto.json)、[`abr_sim_summary.json`](./reports/abr_sim_summary.json) 及 V2 实时日志 [`logs/formal_client_shared_gpu_540p.log`](./logs/formal_client_shared_gpu_540p.log) 的交叉取证，定位出制约当前性能上限的 **6 个核心病根**：

| 编号 | 实测异常与最新 Badcase 证据 | 代码与数据层精确病根定位 | 对应攻坚方案 |
| :--- | :--- | :--- | :---: |
| **病根 1**<br>**【V2 实训惊雷】** | V2 实训至 **`Ep 31–37`（Phase A）** 时，`client_S_540p_noprior` 在 `Ep 31` EMA PSNR 单轮暴跌 **`-0.254 dB`（`28.858 → 28.604 dB`）**，紧接着 `client_S_540p_prior` 也在 `Ep 32–37` 从 `28.888 dB` 回落至 `28.771 dB`（100% 证实为系统性结构不稳定而非随机巧合）！且 QAT 未真正覆盖权重与层间激活。 | ① `research_core/client_archs/models.py#L121-L161`：`SeqECBRepConv2d` 中 `expand_3x3` 与 `expand_1x1` 两个无约束矩阵直接 `einsum` 相乘，7 层串联形成 **14 次多项式参数动力学与二次方梯度放大**；<br>② `train_multi_client_gpu.py#L1189`：`equivalent_kernel_l2_reg` 仅在 `Phase B/C`（`Ep 45+`）开启，学习率最高的 `Phase A (Ep 1–44)` 完全裸奔；且 `_compute_equivalent_weight_bias` 在 `bfloat16`（仅 7 位尾数）下做五分支加减相消；<br>③ `train_multi_client_gpu.py#L1176`：`ste_fp16(pred_flat)` **只伪量化了最终单通道输出图像**，根本未量化折叠卷积核权重与层间 FP16 特征！ | **Idea #301** |
| **病根 2**<br>**【数据分布惊雷】** | 三类典型 Badcase 全模型通病：<br>① **`xiph_tractor CRF 22`（高码率自然纹理）全员 PSNR 负收益**（`S:prior -0.261 dB`, `P:prior -0.147 dB`）；<br>② **`xiph_park_joy CRF 36–38`（弱网高复杂度）霸榜全部最差流**，且 `S:prior` 在 `CRF 38` 反输给 `S:noprior`（`+2.07` vs `+2.30` VMAF-NEG）甚至负于 `FSR1`（`-0.34`）；<br>③ **`synth_screen_val`（屏幕弹幕小字）`halo_overshoot` 高达 `0.486`**（自然视频的 **15 倍**！导致 `VMAF 84.04` 被 `VMAF-NEG` 扣至 `80.66`，白丢 `3.4` 分！）。 | 审计 `manifests/streams.jsonl`（占全量 5,360 条训练流的 **`97.0%`**）发现严重 **CRF 坍缩与伪相关**：<br>① `5,200` 条全量湖流仅含固定窄档：`x264 vod {26,32}`、`x265 vod {28}`、`x264 live {25}`、`x265 live {27}`！全库 **`CRF 22` 仅占 `0.37%`**，**`CRF 34/36/38` 各仅占 `0.37%`**！<br>② **`96.3%` 的 HEVC 训练流锁死在 `CRF 27–28`**，导致 `codec_id=1` 与 `QP≈28` 强伪相关，`prior_mod` 在 `HEVC CRF 22 / 38` 发生严重分布外（OOD）误判；<br>③ `train_multi_client_gpu.py#L240` 对 `mode=="live"` 加权 `1.35x` 反而灌入了更多 `CRF 25/27` 样本；<br>④ 训练集 `is_screen_content` 仅 **`1/1050` 段（`0.30%`）**，对比验证集占 `25%`（**83 倍欠采样**）！ | **Idea #302** |
| **病根 3**<br>**【先验表达受限】** | V2 实训 `Ep 30` 显示：`L:prior`（`28.742 dB`）仍低于 `L:noprior`（`28.768 dB`）；`S:prior` 的 `VMAF-NEG`（`67.74`）仍低于 `S:noprior`（`67.94`）。 | ① `models.py#L249-L275`：标量通道仿射 `(1+γ_c)*W_c` **只能缩放卷积核幅值，无法旋转或重构 `3×3` 空间频率响应**（无法在 `CRF 20` 负瓣锐化核与 `CRF 38` 宽低通去块核之间切换）；<br>② `models.py#L400, L441`：**`self.tail` 完全未受先验调制**，高码率洁净流无法自动衰减残差幅值防过冲；<br>③ `mlp[-1]` 全零初始化导致首层梯度鞍点；且缺少区分同等 `600 kbps` 下“复杂树叶烂片”与“清晰屏幕文字”的 **率失真复杂度残差先验**。 | **Idea #303** |
| **病根 4**<br>**【振铃与损失错位】** | `synth_screen_val` 边缘双侧出现 Gibbs 白边（`halo_overshoot = 0.486`），且 `xiph_tractor` 高码率段 VMAF 涨但 PSNR 掉 `-0.26 dB`。 | ① `models.py#L423`：`bicubic` 含 `-1/16, -9/16` 负插值瓣，在屏幕锐利阶跃边缘天生自带振铃过冲，叠加网络残差后突破局部邻域极值（对比 `client_sdk/baselines/fsr1.py#L108-L114` 有显式 `min_v..max_v` 防振铃钳位）；<br>② `losses.py#L29-L37`：`FFTFreqLoss` 仅比对幅度谱 `|FFT|` 而**丢弃相位**，在高码率细碎草地/泥土纹理上诱发错相高频，MSE 翻倍劣化；<br>③ `MultiScaleStructureLoss` 未显式建模 `VMAF-NEG` 核心的 **`g <= 1.0` 线性增益截断**。 | **Idea #304**<br>**Idea #307** |
| **病根 5**<br>**【教师与拓扑瓶颈】** | 单帧 `TA-Net` 封顶于 `29.625 dB`；`Client-P` 耗费 `29.4 GMACs` 却在 HEVC 大块伪影上拉不开代差。 | ① `research_core/upper_bound/models.py#L168-L170`：`UpperBoundMultiFrameNet` 尚未开训，且存在 **反向光流坐标系错位 Bug**——`flows_to_prev[:, i]` 定义在帧 `i+1` 像素网格上，直接取负号 `-flows_to_prev[:, i]` 当作帧 `i` 网格的反向流在大运动区会产生 20～40 像素错位！同时 `TANet`（`L75`）硬截断 `prior[:, :2]` 丢弃了后三维先验；<br>② `models.py#L428-L441`：`ClientSRNet` 甚至缺失最基础的特征长跳跃 `feat + f_head`；`Client-P` 在 540p 平铺 6 层，感受野仅 **`30×30` HR 像素（小于单个 `64×64` HEVC CTU！）**；<br>③ `losses.py#L245`：`MultiHopTemporalLoss` 只算到 `dt=2`，漏掉了 `T=5` 窗口内现成对齐 `bframes=3` 周期的 **`dt=4`（跨 P 帧锚点）**！ | **Idea #305**<br>**Idea #308**<br>**Idea #309** |
| **病根 6**<br>**【系统省流闭环假死】** | `reports/abr_sim_summary.json` 中 **`cdn_bytes_saving_pct = 0.0%`**；`sender_opt_pareto.json` 候选配方掉点 `+5.5%`；且全模型在 `libx265` 上 `BD-rate vs 1080p`（`-8.2%`）远弱于 `libx264`（`-23.5%`）。 | ① `eval_models_bdrate_and_badcases.py#L423-L449` 将极端烂片（`CRF 38`）与高码率流混算单一均值阶梯（`86.49 < 88.0`），且 **`720p→1080p (×1.5)` 尚未训练**，未实现规划书第 4.5 节的“按内容复杂度分桶动态映射表”；<br>② `search_shared_recipe.py#L56-L58, L99` 存在 **`-color_range pc` 转 `yuv420p` 二次色域挤压 Bug** 与硬编码假先验 `[crf/51, 0, 0, 0.5, 1]`；<br>③ `encode_multimode.py#L127` 中 `libx265` 540p 开启默认 `SAO` + `psy-rd=2.0:psy-rdoq=1.0`，在低分端同时涂抹微边缘并注入被 `2×` 放大的 RDOQ 伪噪点。 | **Idea #310**<br>**Idea #311** |

---

## 三、 第一象限：训练稳态修复、真 FP16 QAT 与数据分布破局（根治掉点与三大 Badcase）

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

## 四、 第二象限：端侧 `0.00 GMACs` 推理增量 · 动态核预折叠与物理防振铃包络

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

## 五、 第三象限：精确对齐评测主指标、多帧双师突破天花板与跨周期时域锁相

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

## 六、 第四象限：激活真实业务省流闭环与端云编码协同（从 `0.0%` 到 `25%+` CDN 净节省）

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

## 七、 第五象限：训练极速化、多指标模型汤、全彩 UV 与头部热片「实例级微调王炸」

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

## 八、 十四大改进点子全景收益与开销总览表

| 编号 | 改进方向简称 | 优先级 | 端侧 GPU MACs 增量 | `.bin` 包体增量 | 主攻短板 / Badcase | 预期核心指标净收益 |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **#301** | `SeqECB` 谱解耦 + FP32 核融合 + 尖峰熔断 + 真全层 FP16 QAT | `P0` | `0.00 GMACs` | `0 KB` | `Ep 31–36` 突刺掉点 & 移动端半精度误差 | 防崩盘稳涨 `+0.08 dB`，FP16 对齐 `>65 dB` |
| **#302** | 破除 97% 流 CRF 坍缩补齐 (`CRF 18–40`) + 编码感知矢量文字/弹幕合成 | `P0` | `0.00 GMACs` | `0 KB` | `CRF 22` 负优化、`CRF 38` 崩盘、屏幕 `halo=0.48` | 屏幕 `VMAF-NEG +2.5~4.0`，弱网 `+1.0+` |
| **#303** | 7D 复杂度解耦先验 + 全栈（含 `tail`）$K=4$ 正交动态核 CPU 预折叠 | `P0` | `0.00 GMACs` | `+80~150 KB` (`<350KB`) | `Client-L` 先验零增益（`16ch` 通道饥饿）、HEVC OOD | `L/S:prior` 净胜 `+0.18~0.32 dB` / `+1.2 VMAF-NEG` |
| **#304** | 基于量化步长 $Q_{\text{step}}$ 的局部邻域软包络防振铃钳位 | `P0` | `0.00 GMACs` | `< 0.1 KB` | `synth_screen` 白边过冲、高码率细节破坏 | 过冲清零 `halo < 0.03`，`VMAF-NEG +0.8~1.6` |
| **#305** | `SPAN-Lite` 无参长跳跃 + 模 16 宏块相位 + `Client-P` 双尺度沙漏 | `P0` | `L/S: 0.00`<br>`P: -4.8 GMACs` | `L/S: +3KB`<br>`P: ~384KB` | 浅层边缘丢失、`Client-P` 看不全 `64×64` CTU | `L/S +0.08 dB`；`P` 降算力反涨 `+0.20~0.30 dB` |
| **#306** | 跨宏块接缝 `TMU` 硬件纹理查找表并联去块（`Seam-3DLUT`） | `P1` | `0.00` (走 TMU) | `+10~32 KB` | `1.57 GMACs` `Client-L` 非线性去块容量不足 | `Client-L` 专项拉升 `+0.10~0.20 dB` |
| **#307** | Strict-FP32 四尺度可微 `VIF-NEG (g≤1)` + 相位频域 + 双三次保底铰链损失 | `P0` | `0.00 GMACs` | `0 KB` | `VMAF-NEG` 平台期、`xiph_tractor CRF 22` `-0.26dB` | 消灭全集负 PSNR，`BD-rate` 再优 `-5%~-9%` |
| **#308** | 修复 `UpperBoundMultiFrameNet` 光流坐标系 Bug + 帧包长先验 + `1×1` 特征蒸馏 | `P0` | `0.00 GMACs` | `0 KB` | 单帧 `TA-Net` `29.62 dB` 封顶、像素蒸馏窄瓶颈 | 教师冲 `30.3+ dB`，学生涨 `+0.15~0.28 dB` |
| **#309** | 补齐 `MultiHopTemporalLoss` `Δt=4` 跨 P 帧锚点对齐 + 多帧软轨迹蒸馏 | `P1` | `0.00 GMACs` | `0 KB` | VOD `bframes=3` 四帧周期低频明暗呼吸闪烁 | `$E_{\text{temporal}}$` 再降 `8% ~ 15%` |
| **#310** | 实训 `720p→1080p (×1.5)` 全档 + 三桶复杂度动态等效 VMAF ABR + 外部盲测集 | `P0` | 原生 `×1.5` 预算内 | `< 350 KB` | `abr_sim_summary` 省流 `0.0%`、测试集扩展 | **解锁真实 `24%~35%` 流码率节省（0 卡顿劣化）** |
| **#311** | 修复 `sender_opt` 色域二次挤压与假先验 + `libx265` `SAO/Psy-RDOQ` 帕累托寻优 | `P1` | `0.00 GMACs` | `0 KB` | `libx265` `vs 1080p` 显著弱于 `x264` | 存量 `0` 退化下 `HEVC BD-rate` 再优 `-5%~-11%` |
| **#312** | `compile+fused` 提速 40% + 多指标 Soup + `270p` 全彩 UV + 热片 `336B/2s` 实例外挂 | `P1/P2` | `0` (UV 可选 `<0.18`) | `0` (`+3KB` UV) | 训练耗时偏长、彩字渗色、热片编码协同上限 | 训练快 `40%`；热片计入码率再涨 **`+0.35~0.65 dB`** |
| **#313** | 消除非对称边缘损失 33% 分位数模糊偏置 + 光度置信门控时域损失 | `P0` | `0.00 GMACs` | `0 KB` | V2 Phase B `Client-P/L` `VMAF-NEG` 单调阴跌 `-0.25` | 挽回并反超 **`+0.4 ~ +0.8` VMAF-NEG** |
| **#314** | Phase C 学习率微重启 + `L1 → Pure L2 + VIF-NEG` 切换 + 独立 `ema_qat` | `P0` | `0.00 GMACs` | `0 KB` | Phase C `605s/轮` 低效空转、QAT 学习率枯竭 | 省时 `2.5h` + 收官冲刺 **`+0.08 ~ +0.15 dB`** |

---

## 九、 第三轮（V3）立即实施作战路线图

1. **Step 0：当前 V2（150 轮）自动收官归档与对账（约 1 小时内自动跑完）**
   - 等待当前 `Ep 142→150` 及 `auto_full_pipeline.py` Stage 5–7 自动收官生成 `reports/round2_v2_badcase_and_bdrate.json`，归档 V2 权重与报告至 `archive/round2_150ep/`，建立完整 V1 vs V2 实测对照表。
2. **Wave 1：代码除虫 + 零泄漏数据重平衡 + 多帧上限导师开炉（约 2.5～3.5 小时）**
   - **训练器与损失升级**：一次性合入 **`Idea #301 + #304 + #307 + #309 + #313 + #314 + #312.1`**（修复 `SeqECB` 谱解耦、真全层 FP16 QAT、光度门控时域损失、无偏防振铃包络、可微 `VIF-NEG`、Phase C `L1→L2` 微重启与 `compile + fused AdamW`）；同步修复 **`Idea #311`**（`sender_opt` 色域与先验 Bug）；
   - **合规数据补库（仅操作 `train` 源片！）**：落地 **`Idea #302`**（在严守 `train` 源片边界下补齐 200 段 `CRF 18/22/35/38/40` 全码率流 + 80 段独立开源字体/随机语料合成的 `train` 文字弹幕流，跑 `dedup_audit` 确认与 `val/test` 零重合）；
   - **多帧上限导师训练**：落地 **`Idea #308`**（修复 `UpperBoundMultiFrameNet` 反向光流软溅射对齐，训出 `30.3+ dB` 多帧教师，并训 `TA-720p`）。
3. **Wave 2：30 轮同批零方差快筛 + V3 全量双倍率（`540p×2` & `720p×1.5`）决战**
   - 同批验证 **`Idea #303`（7D 先验 + $K=4$ `HyperBasis-Conv3x3`）+ `Idea #305`（`SPAN-Lite` 长跳跃 + 模 16 相位 + `Client-P` 沙漏）+ `Idea #306`（`Client-L Seam-3DLUT`）**；
   - 锁定 V3 黄金配置训完 `540p (×2)` 与 `720p (×1.5)` 全档位，完成全彩 `UV` 头微调、动态三桶 ABR 真实省流仿真（**`Idea #310`**），最后在**完全冻结的盲测集 `Test`** 上一次性出分收官！

---

## 十、 学术诚信与零数据泄漏刚性审计规范（Academic Integrity Checklist）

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
