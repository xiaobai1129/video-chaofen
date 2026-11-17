# CodecSR-Client 论文筹备文档：顶刊顶会综述 · 论文框架 · 待补实验清单

> **文档定位**：基于本仓库截至 `8349d2e`（V2 全量 150 Epoch 收官 + `idea3.md` V3 诊断）的全部实测产物，为投稿 **SCI 一区期刊**（首选 IEEE TCSVT / IEEE TMM / IEEE TIP / IEEE TBC）准备的论文筹备总纲。
> - **第一部分**：相关顶刊顶会文献综述（按研究脉络分 8 组，标注与本工作的关系与差异）；
> - **第二部分**：论文定位、目标期刊与大致框架（含标题候选、摘要草稿、贡献点、章节-数据映射、图表规划）；
> - **第三部分**：现有实测结果盘点（可直接进论文的数据）；
> - **第四部分**：投稿前还需补齐的实验清单（按 P0/P1/P2 优先级，含目的、做法、指标、算力估计与代码就绪度）；
> - **第五部分**：执行路线、学术诚信与风险提示。
>
> ⚠️ **引用说明**：下列文献的作者/年份/会议信息依据公开资料整理，正式写作前请逐条在 Google Scholar / DBLP 核对 BibTeX，并补充 **2025–2026 年最新**的同方向论文（尤其 CVPR/ICCV/ECCV 2025、TCSVT/TMM 2025–2026 的压缩视频超分与端侧超分工作），以免审稿人质疑文献陈旧。

---

## 第一部分：相关顶刊顶会文献综述

### 1.0 研究脉络总览

```mermaid
flowchart LR
    A["压缩视频质量增强<br/>MFQE / STDF / RFDA"] --> C["压缩感知视频超分<br/>COMISR / FTVSR / CAVSR"]
    B["通用视频超分<br/>EDVR / BasicVSR++ / RVRT"] --> C
    D["轻量/实时单帧超分<br/>ESPCN / ECBSR / RLFN / SPAN / LUT"] --> E["端侧实时视频超分<br/>MAI 挑战赛 / FSR1"]
    F["条件调制与退化先验<br/>SRMD / AdaFM / FBCNN / FiLM"] --> G["本工作 CodecSR-Client<br/>分片先验预折叠 + 编码结构感知重参数化<br/>+ 一师多生蒸馏 + SR 感知 ABR"]
    C --> G
    E --> G
    H["神经增强流媒体系统<br/>NAS / NEMO / SRAVS / SRVC"] --> G
    I["码率阶梯与发送端优化<br/>Dynamic Optimizer / CAR / NNPF SEI"] --> G
    J["质量评测与时域一致性<br/>VMAF-NEG / BD-rate / RAFT warping error"] --> G
```

### 1.1 压缩视频质量增强（Compressed Video Quality Enhancement, CVQE）

| 文献 | 发表 | 核心思想 | 与本工作关系 / 差异 |
| :--- | :--- | :--- | :--- |
| Yang et al., *Multi-Frame Quality Enhancement for Compressed Video* (MFQE) | CVPR 2018 | 利用峰值质量帧（PQF）辅助增强非峰值帧 | 揭示了 I/P/B 帧质量周期性波动；我们的 `MultiHopTemporalLoss` 与 `idea3 #309 (Δt=4)` 正是针对此周期，但只在训练期利用，推理期单帧 |
| Guan et al., *MFQE 2.0* | IEEE TPAMI 2021 | 改进 PQF 检测 + 多尺度融合 | 同上；多帧方案在移动端不可部署（需光流/缓存） |
| Deng et al., *STDF: Spatio-Temporal Deformable Fusion* | AAAI 2020 | 可变形卷积做时空融合 | 可作为离线上限教师候选；DCN 不能落地到 GLES/Vulkan 着色器 |
| Zhao et al., *RFDA: Recursive Fusion and Deformable Attention* | ACM MM 2021 | 递归融合 + 可变形时空注意力 | 同上，属离线上限 |
| Jiang et al., *FBCNN: Towards Flexible Blind JPEG Artifacts Removal* | ICCV 2021 | 预测质量因子 QF 并以其作可调先验 | **与我们的码率先验思路最接近**；差异：我们先验来自 Manifest 下发（非盲预测），且可预折叠为静态卷积核，0 推理开销 |

### 1.2 压缩感知视频超分（Compressed / Codec-Aware VSR）

| 文献 | 发表 | 核心思想 | 与本工作关系 / 差异 |
| :--- | :--- | :--- | :--- |
| Li et al., *COMISR: Compression-Informed Video Super-Resolution* | ICCV 2021 | 双向循环 + 拉普拉斯增强 + 压缩感知训练 | 代表"压缩退化下的 VSR"起点；循环结构不满足端侧无状态红线，作为对比上限 |
| Chen et al., *Compressed Domain Deep Video Super-Resolution* | IEEE TIP 2021 | 利用码流中 MV、残差等压缩域信息 | 依赖 MV/残差——**移动端硬解（MediaCodec/VideoToolbox）不暴露**，这正是我们改用 Manifest 级分片先验的动机 |
| Qiu et al., *FTVSR: Spatiotemporal Frequency-Transformer for Compressed VSR* | ECCV 2022 | DCT 频域 Transformer 处理压缩伪影 | 频域视角与我们的 Haar 小波高频蒸馏 / FFT 损失相通；但 Transformer 远超端侧预算 |
| Wang et al., *CAVSR: Compression-Aware Video Super-Resolution* | CVPR 2023 | 压缩编码器估计压缩等级 + 调制 + 利用 MV/残差 | **最直接的对标工作**：同样"压缩等级感知调制"；差异：① 我们的先验从服务端分片元数据零成本获取；② 调制在 CPU 每 2s 预折进卷积核，推理期 0 FiLM MACs；③ 面向 1.6–29 GMACs 端侧着色器而非服务器 GPU |
| Yang et al., *NTIRE 2022 Challenge on Super-Resolution and Quality Enhancement of Compressed Video* | CVPRW 2022 | 压缩视频 SR+增强 benchmark | 提供评测范式参考；可选用其 LDV 数据做额外泛化测试 |
| Chan et al., *RealBasicVSR* | CVPR 2022 | 真实世界退化下的 VSR，图像预清洗 | 退化建模范式参考（我们使用真实 x264/x265 编码而非合成退化） |

### 1.3 通用视频超分（离线上限 / 教师候选）

| 文献 | 发表 | 要点 | 在本文中的角色 |
| :--- | :--- | :--- | :--- |
| Wang et al., *EDVR* | CVPRW 2019 | PCD 可变形对齐 + TSA 融合 | 多帧上限参照 |
| Chan et al., *BasicVSR* / *BasicVSR++* | CVPR 2021 / CVPR 2022 | 双向传播 + 二阶网格传播 + 光流引导可变形对齐 | **推荐作为"离线多帧上限"对照**（重训在我们的压缩数据上），量化单帧学生与多帧上限的差距 |
| Liang et al., *VRT* / *RVRT* | IEEE TIP 2024 / NeurIPS 2022 | 视频复原 Transformer / 循环 Transformer | 可选上限参照 |
| Teed & Deng, *RAFT* | ECCV 2020 (Best Paper) | 全对相关体迭代光流 | 我们离线预计算训练期光流与遮挡掩码 |

### 1.4 轻量化 / 实时 / 端侧超分

| 文献 | 发表 | 要点 | 与本工作关系 |
| :--- | :--- | :--- | :--- |
| Shi et al., *ESPCN* | CVPR 2016 | 亚像素卷积 PixelShuffle | 我们尾部 PixelShuffle 的源头；**必须作为同算力基线** |
| Dong et al., *FSRCNN* | ECCV 2016 | 低分辨率空间计算 + 反卷积 | 同上，经典轻量基线 |
| Hui et al., *IMDN* | ACM MM 2019 | 信息多蒸馏块 | 轻量 SISR 基线（含 split/concat，着色器不友好） |
| Kong et al., *RLFN* | CVPRW 2022 (NTIRE ESR 冠军) | 残差局部特征网络 | `TA-Net` 结构参考；作为 S/P 档同算力对比 |
| Zhang et al., *ECBSR: Edge-oriented Convolution Block for Real-time SR on Mobile* | ACM MM 2021 | 多分支（含 Sobel/Laplacian）训练期重参数化 → 单 3×3 卷积 | **我们 `SeqECBRepConv2d` 的直接前身**；差异：我们增加 1×1→3×3 串联扩维分支、Identity+Laplacian 分支、全层覆盖 head/body/tail、核空间融合前向（省 ~6× 激活显存）、并与先验预折叠联合 |
| Ding et al., *RepVGG* / *DBB (Diverse Branch Block)* | CVPR 2021 / CVPR 2021 | 结构重参数化通用范式 | 理论基础 |
| Ayazoglu, *XLSR* | CVPRW 2021 (MAI) | 量化鲁棒的极轻 SR | 端侧量化鲁棒性参照（我们用 STE-FP16 QAT） |
| Ignatov et al., *Real-Time Video Super-Resolution on Smartphones, Mobile AI 2021 Challenge* | CVPRW 2021 | 真机 NPU/GPU 实时视频 SR 挑战 | **审稿人会要求类似的真机延迟测量** |
| Wan et al., *SPAN: Swift Parameter-free Attention Network* | CVPRW 2024 (NTIRE 2024 ESR 冠军) | 无参注意力 + 重参数化 | **必须对比的最新高效 SR 基线**；`idea3 #305` 的长跳跃设计参考 |
| Jo & Kim, *SR-LUT* / Li et al., *MuLUT* / Ma et al., *SPLUT* | CVPR 2021 / ECCV 2022 / ECCV 2022 | 查找表实现超分 | 极低算力路线参照；`idea2 #013 / idea3 #306 Seam-3DLUT` 的出发点 |
| Bilecen & Ayazoglu, *Bicubic++* | CVPRW 2023 | 面向极致速度的 SR | 极轻档对比 |
| AMD, *FidelityFX Super Resolution 1.0 (EASU+RCAS)* | GPUOpen 2021 | 空间着色器放大 + 锐化 | **工业界零成本守门员基线**（已实现于 `client_sdk/baselines/fsr1.py`） |

### 1.5 条件调制、退化先验与动态卷积

| 文献 | 发表 | 要点 | 与本工作关系 |
| :--- | :--- | :--- | :--- |
| Perez et al., *FiLM* | AAAI 2018 | 特征逐通道仿射调制 | 我们 V1 的调制方式；V2 将其改为可预折叠形式 |
| Zhang et al., *SRMD* | CVPR 2018 | 退化图作为额外输入 | 退化先验输入范式 |
| He et al., *AdaFM* / *CResMD* | CVPR 2019 / ECCV 2020 | 可调退化强度的调制层 | "按退化等级连续调制"的理论支撑 |
| Yang et al., *CondConv* / Chen et al., *Dynamic Convolution* | NeurIPS 2019 / CVPR 2020 | 样本相关的卷积核线性组合 | `idea3 #303 HyperBasis-Conv3x3`（K 组核基底按先验混合后 CPU 预折叠）的理论来源；我们的区别在于"每 2s 分片折叠一次"而非每样本动态 |

### 1.6 知识蒸馏、模型汤与量化感知训练

| 文献 | 发表 | 要点 | 与本工作关系 |
| :--- | :--- | :--- | :--- |
| Hinton et al., *Distilling the Knowledge in a Neural Network* | NIPS-W 2015 | 软标签蒸馏 | 基础 |
| Lee et al., *Learning with Privileged Information for Efficient Image SR* | ECCV 2020 | 教师可访问特权信息（HR） | 我们"多帧/光流教师 → 单帧学生"的特权信息蒸馏思想 |
| He et al., *FAKD: Feature-Affinity Based KD for Efficient SR* | ICIP 2020 | 特征亲和蒸馏 | `idea3 #308` 特征投影蒸馏参考 |
| Wortsman et al., *Model Soups* | ICML 2022 | 权重平均提升泛化 | 我们 Dual-EMA Model Soup |
| Jacob et al., *Quantization and Training of NNs for Efficient Integer-Arithmetic-Only Inference* | CVPR 2018 | QAT 基础 | STE-FP16 QAT |

### 1.7 时域一致性

| 文献 | 发表 | 要点 | 与本工作关系 |
| :--- | :--- | :--- | :--- |
| Lai et al., *Learning Blind Video Temporal Consistency* | ECCV 2018 | 光流 warping error 作为时域一致性指标与损失 | 我们的 $E_{\text{temporal}}$ 与遮挡感知时域损失的来源；差异：我们约束"相对真值的时域残差"，不惩罚真实运动 |
| Chu et al., *TecoGAN* | ACM TOG 2020 | tOF / tLP 时域指标 | 可补充 tOF/tLP 作为额外时域指标 |

### 1.8 神经增强视频流媒体系统（网络/移动系统顶会）

| 文献 | 发表 | 要点 | 与本工作关系 / 差异 |
| :--- | :--- | :--- | :--- |
| Yeo et al., *NAS: Neural Adaptive Content-aware Internet Video Delivery* | OSDI 2018 | 下发内容专属 SR 模型 + 集成 ABR | 开创"客户端 SR 换带宽"；差异：NAS 需下载内容专属大模型且依赖桌面 GPU；我们是通用小模型 + 分片级先验，<150 KB |
| Yeo et al., *NEMO* | MobiCom 2020 | 移动端只对锚帧做 SR，利用编码依赖复用 | 移动端实时性的代表方案；依赖解码器内部信息（自研解码器），**与系统硬解不兼容**——我们的路线完全兼容硬解 |
| Kim et al., *LiveNAS* | SIGCOMM 2020 | 直播上行在线学习增强 | 上行场景，属我们"非目标"边界 |
| Yeo et al., *NeuroScaler* | SIGCOMM 2022 | 可扩展的神经增强直播 | 服务端规模化增强，场景互补 |
| Zhang et al., *SRAVS: Improving QoE by Adaptive Video Streaming with Super-Resolution* | INFOCOM 2020 | SR 感知 ABR 联合决策 | **SR-aware ABR 的直接对标**；我们新增"共享档位 + 双群体不退化约束 + 设备分档" |
| Khani et al., *SRVC: Efficient Video Compression via Content-Adaptive Super-Resolution* | ICCV 2021 | 低分码流 + 在线更新的内容自适应 SR 模型参数流 | 与 `idea3 #312.4`（336 B/2s 分片外挂）思想相近；必须把 Sidecar 字节计入码率 |
| Dasari et al., *Swift: Adaptive Video Streaming with Layered Neural Codecs* | NSDI 2022 | 分层神经编解码 + ABR | 神经编解码路线，需端侧神经解码器，与存量标准硬解生态不兼容 |
| Sivaraman et al., *Gemino* | NSDI 2024 | 低码率视频会议的神经超分/重建 | 会议场景参照 |
| Mao et al., *Pensieve* / Yin et al., *MPC* / Spiteri et al., *BOLA* | SIGCOMM 2017 / SIGCOMM 2015 / INFOCOM 2016 | 经典 ABR 算法 | ABR 仿真需对比的标准策略 |
| Yan et al., *Puffer: Learning in situ* | NSDI 2020 | 真实流媒体 Trace 与 ABR 评估平台 | 可作为 ABR 仿真的真实带宽 Trace 来源 |

### 1.9 码率阶梯、发送端协同与标准化

| 文献 | 发表 | 要点 | 与本工作关系 |
| :--- | :--- | :--- | :--- |
| Netflix, *Per-Title Encode Optimization* / Katsavounidis, *Dynamic Optimizer* | Netflix Tech Blog 2015 / 2018 | 按内容选择分辨率-码率凸包 | 我们的 A1 基线（多分辨率 + Lanczos 凸包）即剥离此收益 |
| Afonso, Zhang & Bull, *Video Compression Based on Spatio-Temporal Resolution Adaptation (ViSTRA)* | IEEE TCSVT 2019 | 编码前降分辨率 + 解码后 CNN 上采样 | **TCSVT 同领域最直接的前作**；差异：ViSTRA 面向服务端重建，我们面向端侧着色器实时 + 共享档位 |
| Sun & Chen, *CAR: Learned Image Downscaling for Upscaling using Content Adaptive Resampler* | IEEE TIP 2020 | 可学习下采样与上采样联合 | 发送端可学习下采样（规划书 `CodecDown-Net`）参照，但须满足双群体不退化 |
| ITU-T H.274 (VSEI) *Neural-Network Post-Filter Characteristics / Activation SEI* | ITU-T 2023 | 标准化的神经后滤波器 SEI 信令 | **为"服务端下发先验 / 参数 Sidecar"提供标准化依据**；我们的分片先验可映射到 NNPFC/NNPFA SEI 或 HLS/DASH Manifest |
| AV1 Frame Super-Resolution / VVC RPR | AOM 2018 / ITU-T H.266 2020 | 编码器内置的超分/参考帧重采样 | 编码标准内的降分辨率工具，需新解码器；我们兼容 H.264/HEVC 存量硬解 |

### 1.10 质量评测方法

| 文献 | 发表 | 要点 | 与本工作关系 |
| :--- | :--- | :--- | :--- |
| Li et al., *VMAF* / Netflix *VMAF NEG (No Enhancement Gain)* | Netflix Tech Blog 2016 / 2020 | 融合感知指标 / 抑制增强刷分版本 | 主指标；NEG 版限制锐化刷分 |
| Siniukov et al., *Hacking VMAF and VMAF NEG: Vulnerability to Different Preprocessing Methods* | AICCC 2021 | 预处理可刷高 VMAF，NEG 也有漏洞 | **支撑我们"指标诚实红线"**：同时报 PSNR-Y、halo_overshoot、$E_{\text{temporal}}$，并需补主观实验 |
| Bjøntegaard, *Calculation of Average PSNR Differences between RD-Curves* (VCEG-M33) | ITU-T VCEG 2001 | BD-rate | 主报告采用 PCHIP 变体 |
| Herglotz et al., *Beyond Bjøntegaard: Limits of Video Compression Performance Comparisons* | ICIP 2022 | BD-rate 插值与区间问题 | 支撑我们"共同质量区间 + PCHIP + 拒绝外推"的协议 |
| ITU-T P.910 / ITU-R BT.500 | ITU | 主观质量评测方法 | 补主观实验时遵循 |

### 1.11 研究空白（Research Gap）总结 —— 论文 Introduction 的核心论点

1. **压缩感知 VSR（COMISR / CAVSR / FTVSR）**效果强，但依赖多帧、MV/残差或 Transformer，**无法在移动端系统硬解 + GPU 着色器管线中实时部署**；
2. **端侧实时 SR（ECBSR / SPAN / MAI 方案）**多在干净 bicubic 退化上训练，**对真实 H.264/HEVC 混合压缩伪影缺乏码率感知**，在高 CRF 上易放大块效应、产生 halo；
3. **神经增强流媒体系统（NAS / NEMO / SRAVS）**要么下发内容专属大模型，要么依赖自研解码器，**忽视 CDN 共享档位与存量非 SR 终端不退化**的工业约束；
4. **评测上**普遍只报 PSNR 或普通 VMAF，**缺少对增强刷分（halo）与时域闪烁的联合诚实评测**。

> **本文定位**：在"系统硬解 + 单帧无状态着色器 + 共享 CDN 档位"三重工业约束下，首次系统性地提出 **可预折叠的分片级编码先验 + 编码结构感知重参数化骨干 + 一师多生频域/时域蒸馏** 的端侧压缩视频超分框架，并以 VMAF-NEG BD-rate、PSNR-Y、遮挡感知时域误差与 halo 指标联合诚实评测。

---

## 第二部分：论文定位、目标期刊与大致框架

### 2.1 目标期刊建议（以投稿当年中科院分区 / JCR 分区为准）

| 梯队 | 期刊 | 匹配理由 | 难度与要求 |
| :--- | :--- | :--- | :--- |
| **首选** | **IEEE Transactions on Circuits and Systems for Video Technology (TCSVT)** | 视频编码 + 超分 + 系统的主阵地；ViSTRA 等同类工作发表于此 | 需完整 RD 对比、消融、复杂度分析；真机数据加分 |
| **首选** | **IEEE Transactions on Multimedia (TMM)** | 多媒体系统 + 流媒体 + 端侧，强调系统完整性与 QoE | 需 ABR/QoE 与主观实验 |
| 冲刺 | **IEEE Transactions on Image Processing (TIP)** | 方法创新要求高 | 需更强的方法学创新（如 V3 的 HyperBasis 预折叠 + VIF-NEG 损失）与大规模 SOTA 对比 |
| 备选 | **IEEE Transactions on Broadcasting (TBC)** | 广播/流媒体分发、码率阶梯、CDN 节省高度契合 | 偏工程，需 ABR 与比特节省数据 |
| 备选 | **IEEE Transactions on Mobile Computing (TMC)** | 若强化真机延迟/功耗/温控与 ABR | 需大量真机实验 |
| 保底 | Pattern Recognition / Expert Systems with Applications / Engineering Applications of AI / Knowledge-Based Systems | JCR Q1，接收面广 | 需在方法叙述上更"算法化" |

> **建议路线**：以 **TCSVT** 为主投版本（方法 + 系统 + 评测平衡），若真机与 ABR 数据非常扎实可转投 **TMM**；方法部分若 V3 带来显著额外收益，可考虑 TIP。

### 2.2 标题候选

1. **CodecSR: Prior-Baked Re-parameterizable Super-Resolution for Bandwidth-Efficient Client-Side Video Streaming on Mobile GPUs**
2. *Zero-Overhead Codec-Aware Super-Resolution for Shared-Ladder Adaptive Video Streaming*
3. *Segment-Prior Folding: Real-Time Compression-Aware Video Super-Resolution under Shared CDN Ladders*
4. 中文工作名：**面向共享码率阶梯的端侧零开销编码感知实时视频超分辨率**

### 2.3 摘要草稿（英文，待补实验后更新数字）

> Client-side super-resolution (SR) promises to trade abundant terminal GPU cycles for scarce CDN bandwidth by streaming low-resolution renditions and restoring 1080p on the device. However, practical deployment faces three coupled constraints that existing compressed-video SR methods ignore: (i) mobile hardware decoders expose neither motion vectors nor block-level QP maps, (ii) the per-frame budget on mobile GPUs only admits stateless, single-frame plain convolutions of a few GMACs, and (iii) CDN renditions must be shared with legacy non-SR viewers. We present **CodecSR**, a codec-aware client SR framework built around three ideas. First, a **collision-free segment-level codec prior** (QP, codec, rate-control mode, bits-per-pixel) delivered via the streaming manifest modulates every layer, and is **algebraically pre-folded into static convolution weights on the CPU once per 2-s segment**, yielding codec awareness with zero per-frame modulation cost. Second, a **codec-structure-aware re-parameterizable backbone** combines five-branch sequential edge-oriented blocks with a learnable macroblock-phase bias and collapses exactly into a plain 3×3 convolutional chain. Third, a **one-teacher multi-student distillation** scheme with Haar-wavelet high-frequency confidence distillation, an asymmetric anti-halo edge loss and a multi-hop occlusion-aware temporal loss computed from offline optical flow trains a family of L/S/P models (1.6–29.4 GMACs, 26–141 KB FP16) in a single run. On H.264/HEVC VOD and live-VBV streams, CodecSR reduces the bitrate required to match native-1080p VMAF-NEG by up to **21.4%** and outperforms Lanczos and AMD FSR 1.0 by **up to 22.6% / 4.9 VMAF-NEG**, while simultaneously improving PSNR-Y and temporal stability and reducing overshoot halos. [On-device latency / ABR saving / subjective results TBD.]

### 2.4 核心贡献点（Contributions，写作时控制为 3–4 条）

| # | 贡献 | 已有证据 | 需补证据 |
| :---: | :--- | :--- | :--- |
| **C1** | **问题建模与诚实评测协议**：形式化"系统硬解 + 单帧着色器 + 共享档位 + 双群体不退化"约束下的端侧压缩视频超分问题；建立按 `source_content_id` 隔离、pHash+SSIM 去重的无泄漏数据协议与"VMAF-NEG BD-rate + PSNR-Y + $E_{\text{temporal}}$ + halo"联合评测 | `dataset_manifest.json`、`dedup_audit.json`（0 flagged）、`eval_models_bdrate_and_badcases.py` | 冻结 Test 集全量评测、主观实验 |
| **C2** | **可预折叠分片级编码先验（Pre-Foldable Segment Prior, PFSP）**：5D 无碰撞先验 + 全层仿射调制，在 CPU 每分片一次精确折叠进卷积核，0 FiLM MACs/frame | 折叠误差 `≤1.01e-6`；V2 `S:prior` 对比 `S:noprior`：`+0.069 dB / +0.27 VMAF-NEG / BD-rate(vs 1080p) -13.56% vs -11.22%` | 先验粒度消融（无/分片/逐帧）、先验错配鲁棒性、与 per-frame FiLM / CAVSR 式盲估计对比 |
| **C3** | **编码结构感知重参数化骨干**：5 分支 `SeqECBRepConv2d`（3×3、1×1→3×3、1×1、1×1→Sobel、Identity+Laplacian）+ 模 8 宏块相位偏置 + bicubic 残差底座 + PixelUnshuffle 空间折叠，L/S/P 三档 | 折叠误差 `0.0`；全档 `.bin 26–141 KB`；V1→V2 全档提升 | **逐组件消融**、与 ECBSR / RepVGG / SPAN / RLFN 同算力对比 |
| **C4** | **一师多生频域-时域蒸馏训练框架**：共享 TA-Net 单次前向同时蒸馏 5 个学生；Haar 小波高频置信蒸馏 + 非对称防过冲边缘损失 + 多跳遮挡感知时域损失 + 三阶段课程 + STE-FP16 QAT + Dual-EMA Soup | V2 150 Epoch 全档收敛；halo 下降、$E_{\text{temporal}}$ 下降 | 逐损失消融；一师多生 vs 独立训练（精度与耗时）|
| （C5，可选） | **SR 感知 ABR 与部署验证**：设备分档 × 内容复杂度动态等效质量阶梯；真机延迟/功耗 | 当前 ABR 仿真 `0.0%` 节省（静态单均值阶梯） | **必须补**：内容分桶 ABR + 真机测量 |

### 2.5 论文章节框架与数据映射

> 图例：✅ 已有可用数据 · ⚠️ 部分已有需扩充 · ❌ 尚缺需补实验

#### I. Introduction（约 1.5 页）
- 背景：CDN 下行成本、低分下发 + 端侧超分的工业实践；
- 三大约束（硬解无 MV/QP、端侧单帧着色器预算、共享档位与存量终端）；
- 现有方法不足（1.11 节四点 Gap）；
- 本文方法概述 + Fig.1（系统总览：服务端编码→Manifest 先验→CDN→客户端硬解→CPU 分片折叠→GPU 着色器→上屏）；
- 贡献列表 C1–C4。

#### II. Related Work（约 1.5 页）
- A. Compressed video enhancement & compressed VSR（1.1–1.3）；
- B. Efficient and on-device SR（1.4）；
- C. Conditional modulation and distillation（1.5–1.6）；
- D. Neural-enhanced video streaming（1.8–1.9）。

#### III. Problem Formulation and System Overview（约 1 页）
- A. 部署约束形式化：单帧无状态、每帧 MACs 预算 $B_{\text{tier}}$、FP16 包体 < 500 KB、先验仅可来自分片元数据；
- B. 共享档位与双群体不退化约束（$\text{BD-rate}_{\text{legacy}} \le 0$）；
- C. 评测目标：VMAF-NEG BD-rate vs 原生 1080p 编码、vs Lanczos/FSR1；
- D. 覆盖率漏斗 ROI 模型（$\Delta_{\text{CDN}} \approx r_{\text{eligible}} r_{\text{active}} r_{\text{shift}} s - c_{\text{cache}}$）。✅（规划书 1.3）

#### IV. Proposed Method（约 4 页）
- **A. Codec-Structure-Aware Re-parameterizable Backbone** ✅
  - PixelUnshuffle 空间折叠（270p 特征空间，感受野翻倍、访存减半）；
  - `SeqECBRepConv2d` 5 分支定义与代数折叠推导（公式 + Fig.2 训练态/部署态对比）；
  - 模 8 宏块相位偏置（phase period = 8 / unshuffle）；
  - Catmull-Rom bicubic 全局残差 + 逐通道 PReLU；
  - Table I：L/S/P 三档配置、参数量、GMACs、`.bin` 体积。
- **B. Pre-Foldable Segment Prior (PFSP)** ✅
  - 5D 先验 $p=[q, c, v, b, h]$ 定义与"无碰撞 Dropout"设计；
  - 调制器预测每层 $(\gamma_l,\beta_l)$，折叠公式 $\tilde W_l = (1+\gamma_l)\odot W_l,\ \tilde b_l = (1+\gamma_l)\odot b_l + \beta_l$（含 phase bias 处理）；
  - 复杂度分析：每 2s CPU 一次（< 0.05 ms），每帧 0 FiLM MACs；
  - 与 SEI/NNPFC、HLS `EXT-X-DATERANGE`、DASH 事件流的映射。
- **C. One-Teacher Multi-Student Distillation** ✅
  - TA-Net（~1.11 M 参数，540p 全分辨率单帧助教）；
  - 损失：Charbonnier + FFT + Wavelet-HF Confidence Distill（Phase A）→ + Anti-Halo Edge + FP32 MS-SSIM + Multi-Hop Occlusion-aware Temporal（Phase B）→ 大 Patch + STE-FP16 QAT + Dual-EMA Soup（Phase C）；
  - 数据课程：宏块对齐裁剪、纹理能量竞标采样、难例重要性采样、BT.709 往返扰动；
  - GPU/RAM 常驻训练引擎（作为实现细节/附录）。
- **D. Deployment Pipeline** ⚠️
  - 折叠 → FP16 打包 → GLES/Vulkan Compute 着色器；CPU 分片折叠；温控降级。（需真机实现与数据）

#### V. Experimental Setup（约 1.5 页）
- **A. Datasets** ⚠️：Train 1,050 段（Inter4K 1,000 + MCL-JCV 30 + Xiph 19 + 合成屏幕 1）；Val 4 段；Test 8 段（UVG 6 + Xiph 2）→ **需扩充 Test**；
- **B. Encoding configurations** ✅：x264/x265 × VOD(CRF 22–38, GOP 2s, bframes=3) / Live-VBV(veryfast, 无 B 帧)；540p/720p/1080p；BT.709 TV range；
- **C. Metrics** ✅：PSNR-Y、VMAF v0.6.1、VMAF-NEG、BD-rate(PCHIP, 共同区间)、$E_{\text{temporal}}$（RAFT 遮挡感知）、halo_overshoot、flat_mse；
- **D. Baselines** ❌：Bicubic / Lanczos3 / FSR1 + 同数据重训的 ESPCN / FSRCNN / ECBSR / RLFN / SPAN / （LUT 方案）+ 离线上限 BasicVSR++ / CAVSR；
- **E. Implementation details** ✅：RTX PRO 6000 96 GB，150 Epoch，三阶段，EMA，batch 等。

#### VI. Results（约 5 页）
- **A. Main RD results**（Table II + Fig.3 RD 曲线）⚠️ Val 已有，Test 缺；
- **B. Comparison with SOTA at iso-complexity**（Table III + Fig.4 质量-GMACs Pareto 图）❌；
- **C. Ablation studies**（Table IV–VI）⚠️ 仅有 prior/noprior 与 V1→V2 整包对比；
- **D. Breakdown analysis**：按 codec / mode / CRF / 内容类型（Fig.5 柱状图）✅；
- **E. Temporal stability & halo analysis**（x-t 切片图 Fig.6、halo 统计）⚠️；
- **F. On-device performance**（Table VII：多机型延迟 P50/P99、功耗、温升）❌；
- **G. Streaming simulation**（Fig.7：节省字节 vs QoE vs 卡顿）⚠️ 需重做；
- **H. Subjective evaluation**（Fig.8：MOS / 偏好率）❌；
- **I. Visual comparison**（Fig.9：局部放大对比）❌（需出图）。

#### VII. Discussion & Limitations
- x265 低分档 + 屏幕内容 vs 原生 1080p 仍有正 BD-rate（诚实报告）；
- 极高 CRF + 高复杂度运动（park_joy CRF 38）收益有限；
- Y-only 与色度；HDR、AV1/VVC 未覆盖；DRM 内容旁路。

#### VIII. Conclusion

### 2.6 图表规划清单

| 编号 | 内容 | 数据来源 | 状态 |
| :--- | :--- | :--- | :---: |
| Fig.1 | 端到端系统总览（服务端 → Manifest 先验 → CDN → 硬解 → CPU 折叠 → 着色器） | 规划书 4.1 节 mermaid 重绘 | 需重绘 |
| Fig.2 | `SeqECBRepConv2d` 训练态 5 分支 → 部署态单 3×3；PFSP 折叠示意 | `models.py` | 需绘制 |
| Fig.3 | RD 曲线（VMAF-NEG / PSNR-Y vs kbps），每内容 × codec | `round2_v2_badcase_and_bdrate.json` + Test 结果 | ⚠️ |
| Fig.4 | 质量（BD-rate 或 ΔVMAF-NEG）– GMACs Pareto 图（含 SOTA 基线） | 待补 SOTA | ❌ |
| Fig.5 | 按 CRF / codec / mode / 内容 增益分解 | 现有报告 `by_crf/by_codec/by_mode/by_clip` | ✅ |
| Fig.6 | 时域 x-t 切片 / 帧间差分可视化 | 需出图脚本 | ❌ |
| Fig.7 | ABR 仿真：字节节省 – QoE – 卡顿 | 需重做内容分桶 ABR | ❌ |
| Fig.8 | 主观实验结果 | 需组织 | ❌ |
| Fig.9 | 视觉对比（屏幕文字 halo、块效应、纹理） | 需出图 | ❌ |
| Table I | 模型档位配置与复杂度 | `export_fold_summary.json`、`shader_pack_summary.json` | ✅ |
| Table II | 主结果（vs Lanczos / FSR1 / 1080p） | 现有 Val + 待补 Test | ⚠️ |
| Table III | 同算力 SOTA 对比 | 待补 | ❌ |
| Table IV | 骨干组件消融 | 待补 | ❌ |
| Table V | 先验消融（粒度/形式/鲁棒性） | 部分（prior vs noprior） | ⚠️ |
| Table VI | 损失与训练策略消融 | 待补 | ❌ |
| Table VII | 真机延迟 / 功耗 | 待补 | ❌ |

---

## 第三部分：现有实测结果盘点（可直接进论文）

### 3.1 V2 主结果（64 条 540p 验证流，`reports/round2_v2_badcase_and_bdrate.json`）

基线：`A1_lanczos3`（`28.368 dB` / VMAF-NEG `57.04` / $E_{\text{temp}}$ `0.013255`）；`A1plus_fsr1`（`26.610 dB` / `57.07` / `0.018041`）。

| 模型（V2, ep150） | GMACs | `.bin` | PSNR-Y (Δ vs Lanc) | VMAF-NEG (Δ vs Lanc) | $E_{\text{temp}}$ | halo | BD-rate VMAF-NEG vs Lanc | BD-rate PSNR vs Lanc | BD-rate VMAF-NEG vs 1080p（均值 / 中位数） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L:noprior` | 1.568 | 26.2 KB | 28.697 (+0.329) | 59.43 (+2.39) | 0.012926 | 0.1370 | −12.12% | −14.37% | −3.13% / −9.32% |
| `L:prior` | 1.568 | 34.7 KB | 28.685 (+0.317) | 59.50 (+2.45) | 0.012848 | 0.1368 | −12.67% | −13.79% | −6.95% / −10.06% |
| `S:noprior` | 5.225 | 82.4 KB | 28.842 (+0.473) | 60.33 (+3.28) | 0.012876 | 0.1295 | −16.18% | −18.27% | −11.22% / −15.15% |
| `S:prior` | 5.225 | 99.4 KB | 28.911 (+0.543) | 60.60 (+3.56) | 0.012757 | 0.1230 | −17.32% | −19.43% | −13.56% / −16.36% |
| **`P:prior`** | 29.412 | 140.6 KB | **29.278 (+0.910)** | **62.00 (+4.96)** | **0.012429** | **0.0945** | **−22.57%** | **−25.24%** | **−21.38% / −23.14%** |

**分 codec 的 BD-rate(VMAF-NEG) vs 原生 1080p 均值**（论文需诚实呈现）：

| 模型 | libx264 | libx265 | 仅自然内容（剔除合成屏幕） |
| :--- | :---: | :---: | :---: |
| `L:noprior` | −22.00% | +15.75% | −15.41% |
| `L:prior` | −21.46% | +7.56% | −15.91% |
| `S:noprior` | −25.73% | +3.30% | −18.03% |
| `S:prior` | −25.95% | −1.16% | −19.29% |
| `P:prior` | **−30.93%** | **−11.82%** | **−21.70%** |

> 关键发现：① 全档模型在按 codec / 模式 / CRF / 内容分组的均值上，VMAF-NEG 与 PSNR-Y 均正向超越 Lanczos（唯一例外为 `L:prior` 在 `xiph_tractor` 上 PSNR `−0.004 dB`），整体均值也全面超越 FSR1（仅 `park_joy CRF 38` 等个别极端流与 FSR1 基本持平）；② `P` 档在所有 8 个（内容 × codec）对上 vs 原生 1080p 均为负 BD-rate；③ 先验在 S 档稳定带来增益（S:prior > S:noprior 全指标），L 档 16 通道下先验收益微弱（PSNR 略降、VMAF-NEG 略升）——与 `idea3` 病根 3（通道仿射表达受限）一致，是 V3 `HyperBasis` 的动机；④ x265 + 屏幕内容 vs 原生 1080p 是主要短板（`L:noprior +74.75%`）。

### 3.2 V1 → V2 对比（整包升级，可作为"V2 组件整体有效性"的初步证据）

| 模型 | PSNR-Y V1→V2 | VMAF-NEG V1→V2 | $E_{\text{temp}}$ V1→V2 | halo V1→V2 | BD-rate vs Lanc V1→V2 | BD vs 1080p 自然内容 V1→V2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `L:noprior` | 28.523→28.697 (+0.174) | 58.75→59.43 (+0.68) | 0.013078→0.012926 | 0.155→0.137 | −8.72%→−12.12% | −12.96%→−15.41% |
| `S:noprior` | 28.731→28.842 (+0.111) | 59.82→60.33 (+0.51) | 0.012948→0.012876 | 0.137→0.129 | −13.92%→−16.18% | −16.79%→−18.03% |
| `S:prior` | 28.746→28.911 (+0.165) | 59.85→60.60 (+0.75) | 0.012842→0.012757 | 0.136→0.123 | −13.97%→−17.32% | −17.50%→−19.29% |
| `P:prior` | 29.170→29.278 (+0.108) | 61.64→62.00 (+0.36) | 0.012486→0.012429 | 0.101→0.094 | −21.06%→−22.57% | −21.04%→−21.70% |

> ⚠️ V1→V2 同时改了架构、损失、课程与 QAT，**只能证明整包有效，不能替代逐组件消融**。

### 3.3 部署可行性数据（`reports/export_fold_summary.json`、`shader_pack_summary.json`）

- 重参数化折叠最大绝对误差：全档 `0.0`；CPU 先验烘焙误差：`≤ 1.01e-6`；
- FP16 vs FP32 输出 PSNR：`60.64–61.48 dB`（导出时测）；
- 着色器权重包：`26.22 / 34.68 / 82.35 / 99.41 / 140.55 KB`（全部 `≪ 500 KB`）；
- TA-Net 教师 Val PSNR：`29.618 dB`（120 Epoch）；训练峰值显存 `82.8 GB`。

### 3.4 系统层现状（需要在补实验中解决）

- ABR 仿真（`abr_sim_summary.json`）：SR 感知 ABR 平均 VMAF-NEG `78.26 → 80.22`（+1.96），但 **`cdn_bytes_saving_pct = 0.0%`**（静态单均值阶梯中 540p+SR=77.56、720p+SR=86.72，均未跨 88 阈值；720p 模型尚未训练，为估算值）；
- 发送端配方搜索（`sender_opt_pareto.json`）：仅 2 个候选、1 个片段，激进配方使存量 Lanczos 用户 BD-rate `+5.52%` 被双群体门限拒绝——可作为"双群体约束必要性"的示例，但规模不足。

---

## 第四部分：投稿前需补齐的实验清单

> 📌 **细化版工作包计划**（每项实验的步骤、代码改动、命令、产出路径、验收标准与 GPU 预算）见 [`experiment_plan_detailed.md`](./experiment_plan_detailed.md)，进度勾选见 [`experiment_tracker.md`](./experiment_tracker.md)。

> 优先级定义：**P0 = 不做大概率被拒**；**P1 = 显著提升录用概率/档次**；**P2 = 锦上添花或放入后续工作**。
> 算力估计以单卡 RTX PRO 6000 96 GB 为准；"一师多生赛马"指利用 `train_multi_client_gpu.py` 在同一次运行中挂多个学生变体。

### 4.1 P0：必做实验

#### E1. 冻结测试集上的终局评测 + 测试集扩充（对应 C1）
- **为什么**：当前全部数字来自 **4 段 Val（64 流）**，且 Val 参与了选模（best.pt / Model Soup）与 Badcase 驱动的迭代——审稿人会直接质疑过拟合验证集；评测仅取 **前 30 帧**，也需改为全序列。
- **做法**：
  1. 在现有 8 段 Test（UVG 6 + Xiph 2）上编码全部 540p/720p/1080p × x264/x265 × VOD/Live 网格（当前 `streams.jsonl` 中 Test 只有固定窄档 CRF，需按 `encoding_grid.yaml` 重编码完整 CRF 22–38）；
  2. 引入 **从未入库**的外部序列扩充至 ≥ 24 段：HEVC CTC Class B（5 段）、UVG 其余序列、BVI-HD / BVI-DVC 中与训练集无重叠的源、YouTube-UGC 1080p、自采竖屏/UI 序列；入库前跑 `build_manifest_and_dedup.py` 去重；
  3. **严禁**把已进 train 的 MCL-JCV 移入 Test（见 `idea3` 学术诚信 3）；
  4. 全序列（不截 30 帧）计算 VMAF / VMAF-NEG / PSNR-Y / $E_{\text{temp}}$ / halo，输出均值、中位数、P90 最差、有效共同区间对数。
- **指标**：Table II 全部列。
- **算力**：编码 CPU 数小时；评测 GPU < 2 h。代码：`eval_models_bdrate_and_badcases.py` 已就绪，需加 `--split test --max-frames -1`。

#### E2. 同数据、同算力的 SOTA 对比（对应 C3/C4）
- **为什么**：目前只对比了 Lanczos / FSR1（非学习方法）。顶刊必须对比近年学习型轻量 SR 与压缩感知 VSR。
- **做法**（所有学习型基线 **在我们的同一压缩训练集上重训**，同样 Y 通道 ×2、同样 Epoch 预算；有官方代码的直接改输入通道）：
  - **端侧同算力组**（按 L ≈ 1.6 / S ≈ 5.2 / P ≈ 29 GMACs 三档对齐，调宽度/深度到 iso-MACs）：ESPCN、FSRCNN、ECBSR、RLFN、SPAN（或其轻量版）、（可选）IMDN、Bicubic++、SR-LUT/MuLUT；
  - **离线上限组**（不受端侧约束，证明"单帧学生 vs 多帧上限"的差距与性价比）：BasicVSR++、CAVSR（若代码可得）或 COMISR；
  - **工业基线**：Bicubic、Lanczos3、FSR1（已有）。
- **指标**：BD-rate(VMAF-NEG / PSNR-Y) vs Lanczos 与 vs 1080p、$E_{\text{temp}}$、halo、GMACs、参数量、着色器可部署性（是否含不可折叠算子）。
- **产出**：Table III + Fig.4 Pareto 图。
- **算力**：一师多生引擎可一次挂 4–6 个基线学生，约 2–3 轮 × 每轮 ~10 h；BasicVSR++ 独立训练 ~1–2 天。
- **代码**：需新增 `research_core/baselines_learned/`（各基线定义 + 适配 `train_multi_client_gpu.py` 的学生接口）。

#### E3. 系统化消融实验（对应 C2/C3/C4）
- **为什么**：当前只有 prior vs noprior 与 V1→V2 整包对比，无法支撑每个贡献点。
- **做法**：以 **`Client-S`**（主力档）为主、`Client-L` 为辅，缩短为 **60 Epoch 快速协议**（保留三阶段比例），**每个变体 3 个随机种子**报告均值 ± 标准差；利用一师多生引擎一次挂 5–6 个变体同批训练（同数据顺序，低方差对比）。

  | 消融组 | 变体 | 回答的问题 |
  | :--- | :--- | :--- |
  | **骨干 A1** | Plain 3×3 / RepVGG 分支 / ECB 原版 / **SeqECB 5 分支** | SeqECB 各分支（串联扩维、Sobel、Laplacian）的贡献 |
  | **骨干 A2** | 无 phase bias / **mod-8** / mod-16（`idea3 #305`） | 宏块相位偏置是否有效 |
  | **骨干 A3** | bilinear 底座 / **bicubic 底座**；LeakyReLU / **PReLU** | 零开销微改动的收益 |
  | **骨干 A4** | 540p 直算 vs **PixelUnshuffle 270p 折叠**（同 GMACs） | 空间折叠的感受野-访存收益 |
  | **先验 B1** | 无先验 / 仅 QP / QP+codec / **完整 5D** | 先验各维度贡献 |
  | **先验 B2** | 逐帧 FiLM（在线计算）/ **分片级预折叠** / 逐帧精确 QP（Oracle） | 预折叠是否等价于在线调制；分片粒度相对逐帧的损失 |
  | **先验 B3** | 训练时先验 Dropout 0% / **15%** / 30%；推理时先验缺失 / 错配（QP ±6、codec 错标） | 鲁棒性与"无碰撞 Dropout"设计的必要性 |
  | **蒸馏 C1** | GT-only / GT + 像素蒸馏 / **GT + Wavelet-HF 置信蒸馏** | 小波高频蒸馏贡献 |
  | **损失 C2** | 逐项去除：FFT / Anti-Halo Edge / MS-SSIM / Multi-Hop Temporal（及 dt=1 only vs dt=1,2） | 各损失对 VMAF-NEG / PSNR / $E_{\text{temp}}$ / halo 的影响 |
  | **训练 C3** | 无 Phase C / 无 QAT / 无 Model Soup；一师多生 vs 每学生独立训练 | 训练策略与联合蒸馏的精度/耗时 |

- **产出**：Table IV / V / VI。
- **算力**：约 10 组 × 5–6 变体/批 ≈ 4–6 批 × 60 Epoch（~4 h/批）≈ 1–1.5 天；3 种子 × → 3–4 天。

#### E4. 真机部署：延迟 / 功耗 / 温升 / 数值对齐（对应 C5，支撑"实时端侧"主张）
- **为什么**：论文核心主张是"移动端 GPU 实时"，**当前仓库只有 FP16 权重包，没有着色器内核和任何真机测量**。审稿人一定会问。
- **做法**：
  1. 实现 GLES 3.1 / Vulkan Compute 着色器（每层 3×3 卷积 + PReLU + phase bias + PixelShuffle + bicubic 残差，FP16）；最省事路线是先用 **ncnn / MNN Vulkan** 导出跑通（折叠后为纯 Conv 链，导出简单），再手写融合着色器做优化版；
  2. 测试机 ≥ 3 台：Adreno 7xx 旗舰、Mali-G7xx 中端、较旧中端机；可选 Apple A/M 系列（Metal）与 PC 核显/独显；
  3. 测：540p→1080p 单帧 GPU 耗时 P50/P99、30 分钟连续播放整机功耗增量、温升与是否降频；对照 FSR1 着色器与 bilinear；
  4. 数值对齐：着色器输出 vs PyTorch FP32 的逐像素 PSNR（目标 > 50 dB），排查 FP16 下溢与边界 padding。
- **产出**：Table VII；与 Table I 合并成"质量-延迟-功耗"Pareto。
- **工作量**：工程 1–2 周（不需要 GPU 训练）。

#### E5. 720p→1080p（×1.5）全档训练与评测
- **为什么**：规划书主打双倍率；ABR 省流（E6）依赖 720p+SR 的实测分数（当前为估算值）。
- **做法**：`TA-720p` + `Client-L/S/P_720p`（`PixelUnshuffle(2)→360p→PixelShuffle(3)`）；数据已有 3,280 条 720p 训练流 + 64 条验证流；`train_multi_client_gpu.py --res 720p` 已就绪。
- **算力**：TA ~0.5 天 + 学生 150 Epoch ~10–12 h。

#### E6. 内容分桶 × 设备分档的 SR 感知 ABR 仿真（修复 0% 节省）
- **为什么**：当前静态单均值阶梯导致 `cdn_bytes_saving_pct = 0.0%`，这是论文"省带宽"叙事的硬伤。
- **做法**：
  1. 用 E1/E5 的 **Test 集实测**分数，按分片复杂度（bpp/QP 推导的 `rd_complexity`）分 Easy/Medium/Hard 三桶，每桶 × 设备档（L/S/P）建立等效 VMAF-NEG 映射表；
  2. 真实带宽 Trace：FCC 宽带、Norway HSDPA 3G、Lumos5G / 4G LTE、Puffer；
  3. 对比策略：标准 BOLA / MPC / （可选）Pensieve vs 各自的 SR 感知版本；固定 VMAF-NEG 目标阈值做"封顶下切"；
  4. 指标：会话平均字节、平均/最低 VMAF-NEG、卡顿率、质量切换次数、QoE 线性模型分；再代入覆盖率漏斗给出全站净节省区间。
- **产出**：Fig.7 + 一张 ABR 表。
- **代码**：`abr_simulator/simulate.py` 需重构支持分桶阶梯与多 Trace。

#### E7. 统计可靠性与 BD-rate 协议稳健性
- **做法**：主结果报 3 种子均值 ± std；BD-rate 同时给 PCHIP 与 Akima 交叉核验；报告每对（内容 × codec）的分布（箱线图）、有效共同区间对数；对主要结论做配对 Wilcoxon 检验。
- **算力**：主要是重复评测，低。

### 4.2 P1：强烈建议补齐

#### E8. 主观质量评测（Subjective Study）
- **为什么**：VMAF / VMAF-NEG 均可被刷分（Siniukov et al.），halo 与闪烁需人眼验证；TMM/TCSVT 审稿人常要求。
- **做法**：遵循 ITU-T P.910，手机端播放，≥ 15–20 名非专家受试者，DSCQS 或两两比较（2AFC）；对比 Lanczos / FSR1 / 最强 SOTA 基线 / Ours(S, P) / 原生 1080p；统计 MOS / 偏好率与 95% 置信区间，可选计算 BD-MOS。
- **工作量**：1 周组织 + 伦理/知情同意说明。

#### E9. V3 方法增强（选择性纳入，作为方法学亮点）
- 依据 `idea3.md`，挑选 **与论文叙事一致、且可消融验证**的改进纳入主方法：
  - **`#303` HyperBasis-Conv3x3**（K=4 核基底按先验混合，CPU 预折叠）——直接强化 C2，解决 L 档先验无增益问题；
  - **`#304` QP 自适应软信任域防振铃钳位**（0 MACs）——直接强化"诚实指标"，解决屏幕 halo；
  - **`#307` 可微 VIF-NEG 损失 + 相位一致 FFT + 不劣于双三次保底损失**——解决高码率 PSNR 负收益（`xiph_tractor`）；
  - **`#301 / #313 / #314`** 训练稳定性修复（作为实现细节，不作为贡献点）；
  - **`#302`** 训练数据 CRF 重平衡与合成文字增广（只动 train，见学术诚信）。
- 每项纳入都要在 E3 的消融表中有对应行；未带来显著收益的放入附录或删除。

#### E10. 泛化与鲁棒性
- 未见编码器：SVT-AV1、NVENC H.264/HEVC、二次转码（UGC 级联）；未见 CRF（18、40）；
- 先验错配/缺失（与 E3-B3 合并）；
- 内容类型：竖屏人像、动画、游戏 UI、暗场。
- **产出**：一张泛化表 + 讨论。

#### E11. 复杂度与效率全面分析
- 参数量、GMACs、着色器包体、**内存带宽/特征图读写量**（端侧真正瓶颈）、CPU 分片折叠耗时；
- 训练效率：一师多生 vs 独立训练的总 GPU 小时（已有 `~172 s/epoch` 等数据，见 `idea.md`）。

#### E12. 单帧学生 vs 多帧上限差距分析
- 修复并训练 `UpperBoundMultiFrameNet`（`idea3 #308` 的光流坐标 Bug），量化"单帧 + 时域训练约束"与"多帧推理"的差距，论证单帧设计的性价比（结合 E4 延迟数据）。

### 4.3 P2：锦上添花 / 后续工作

| 编号 | 内容 | 说明 |
| :--- | :--- | :--- |
| E13 | 发送端双群体零劣化编码配方搜索（修复 `sender_opt` 色域与假先验 Bug 后扩大到多内容、多参数） | 可写成一小节或附录，展示"双群体约束"的实用价值 |
| E14 | 色度 UV 恢复（`YGuidedChromaHead`）与 PSNR-U/V | 彩色字幕 / 游戏 UI 场景 |
| E15 | 内容自适应 Sidecar 赛道（`idea3 #312.4`，336 B/2s，**比特必须计入码率**） | 单独分榜，可作为扩展讨论或下一篇论文 |
| E16 | Seam-3DLUT（`idea3 #306`） | L 档专项，若有效可并入 |
| E17 | 10-bit HDR、AV1/VVC 码流 | Limitations 中说明 |

### 4.4 补实验总览表

| 编号 | 实验 | 优先级 | 支撑贡献 | 主要产出 | 估计耗时 | 代码就绪度 |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| E1 | 冻结 Test 全量评测 + 扩充外部 Test | **P0** | C1 | Table II、Fig.3 | 2–3 天 | 评测脚本就绪，需编码与扩库 |
| E2 | 同数据同算力 SOTA 对比 | **P0** | C3/C4 | Table III、Fig.4 | 4–6 天 | 需新增基线模型适配 |
| E3 | 系统化消融（3 种子） | **P0** | C2/C3/C4 | Table IV–VI | 3–4 天 | 需加开关参数 |
| E4 | 真机延迟/功耗/温升/数值对齐 | **P0** | C5 | Table VII | 1–2 周（工程） | 仅有权重包，需写着色器 |
| E5 | 720p×1.5 全档 | **P0** | C3/C5 | Table II 扩展 | 1–1.5 天 | 已就绪 |
| E6 | 内容分桶 SR 感知 ABR | **P0** | C5 | Fig.7 | 2–3 天 | 需重构 simulator |
| E7 | 统计可靠性 | **P0** | 全部 | 误差棒、检验 | 1 天 | 低 |
| E8 | 主观实验 | P1 | C1 | Fig.8 | 1 周 | 需搭建播放评分工具 |
| E9 | V3 方法增强（#303/#304/#307 等） | P1 | C2/C4 | 新方法 + 消融 | 3–5 天 | `idea3.md` 已设计 |
| E10 | 泛化与鲁棒性 | P1 | C2 | 泛化表 | 2 天 | 需补编码 |
| E11 | 复杂度/带宽分析 | P1 | C3 | 表格 | 0.5 天 | 低 |
| E12 | 多帧上限差距 | P1 | C4 | 上限对照 | 2 天 | 需修 Bug |
| E13–E17 | 发送端 / 色度 / Sidecar / LUT / HDR | P2 | 扩展 | 附录 | — | 部分就绪 |

---

## 第五部分：执行路线、学术诚信与风险

### 5.1 建议执行顺序

```mermaid
flowchart TD
    W0["Wave 0：冻结评测协议<br/>扩充外部 Test、重编码完整 CRF 网格（E1 数据准备）"] --> W1
    W1["Wave 1：方法定型<br/>V3 选择性改进 E9 + 训练稳定性修复<br/>30–60 Epoch 快筛"] --> W2
    W2["Wave 2：并行训练<br/>最终方法 540p/720p 全档（E5）<br/>+ SOTA 基线重训（E2）<br/>+ 消融 3 种子（E3）"] --> W3
    W3["Wave 3：一次性 Test 出分（E1/E7）<br/>+ 内容分桶 ABR（E6）"] --> W5
    W4["并行工程线：着色器实现与真机测量（E4）<br/>+ 主观实验准备（E8）"] --> W5
    W5["Wave 4：写作<br/>图表生成、初稿、内审、投稿 TCSVT/TMM"]
```

> **关键原则**：方法定型（Wave 1）只看 Val；**Test 只在 Wave 3 跑一次**。若根据 Test 结果再改方法，需引入新的未见保留集复核。

### 5.2 学术诚信清单（投稿前逐项核查）

- [ ] Train / Val / Test 按 `source_content_id` 物理隔离，`dedup_audit` 对新增 Test 重跑且 `flagged_count = 0`；
- [ ] 已进入 train 的 MCL-JCV 不出现在任何 Test 表中；
- [ ] 所有基线在同一训练数据、同一评测协议下重训/评测，超参调优机会对等；
- [ ] BD-rate 只在共同质量区间内积分，报告无效对数，不外推；
- [ ] 同时报告 VMAF-NEG、PSNR-Y、$E_{\text{temp}}$、halo；不只挑有利指标；
- [ ] x265 屏幕内容等负面结果在正文或 Limitations 中如实报告；
- [ ] 若使用 Sidecar 内容自适应参数，其比特计入码率并单独分榜；
- [ ] 数据集许可：Inter4K 等仅用于学术研究，论文中注明；代码与模型开源计划写入论文。

### 5.3 主要风险与对策

| 风险 | 影响 | 对策 |
| :--- | :--- | :--- |
| Val 仅 4 段，Test 结果可能低于 Val | 主结果数字缩水 | 提前扩充 Test；论文以 Test 为准；Val 只用于开发 |
| SOTA 基线（如 SPAN）在同算力下与我们接近 | 方法创新性被质疑 | 强调"先验预折叠 + 编码结构感知"在高 CRF / Live / 屏幕内容上的分项优势；配合消融证明增益来源 |
| 真机延迟超预算（尤其 P 档 29 GMACs 在手机上） | "实时"主张不成立 | P 档定位为平板/PC；手机主推 L/S；必要时采用 `idea3 #305` 的 P 档沙漏重构（降 16% 算力） |
| ABR 节省仍然偏低 | 系统价值叙事变弱 | 采用内容分桶阶梯 + 720p×1.5；同时强调 QoE 提升（弱网下 +2~5 VMAF-NEG） |
| 方法过于"工程堆叠" | TIP 等期刊认为创新不足 | 贡献聚焦为 3 个可清晰表述的模块（PFSP / 编码感知 RepBlock / 频域-时域一师多生蒸馏），其余放实现细节 |

### 5.4 与仓库文件的对应关系（写作时引用）

| 论文内容 | 仓库来源 |
| :--- | :--- |
| 问题背景、ROI 漏斗、系统架构 | [`低码率视频编码与超分辨率联合优化系统_项目规划书.md`](../低码率视频编码与超分辨率联合优化系统_项目规划书.md) |
| 骨干与先验实现 | [`research_core/client_archs/models.py`](../research_core/client_archs/models.py) |
| 损失函数 | [`research_core/losses_distill/losses.py`](../research_core/losses_distill/losses.py) |
| 训练引擎 | [`research_core/train_multi_client_gpu.py`](../research_core/train_multi_client_gpu.py) |
| 教师 / 上限网络 | [`research_core/upper_bound/models.py`](../research_core/upper_bound/models.py) |
| 评测协议 | [`scripts/eval_protocol/`](../scripts/eval_protocol/) |
| V1 / V2 结果 | [`reports/round1_v1_badcase_and_bdrate.json`](../reports/round1_v1_badcase_and_bdrate.json)、[`reports/round2_v2_badcase_and_bdrate.json`](../reports/round2_v2_badcase_and_bdrate.json) |
| 折叠与着色器打包 | [`reports/export_fold_summary.json`](../reports/export_fold_summary.json)、[`reports/shader_pack_summary.json`](../reports/shader_pack_summary.json) |
| 改进思路与病根诊断 | [`idea.md`](../idea.md)、[`idea2.md`](../idea2.md)、[`idea3.md`](../idea3.md) |
