# CodecSR-Client 论文筹备文档：顶刊顶会综述 · 论文框架 · 待补实验清单

> **文档定位**：基于本仓库演进至 **`main @ c7616ca`（V2 150 Epoch 收官 + V3 全栈代码实现、无头 GLES 3.2 着色器验证与正式 7 阶段训练运行中）** 的全部实测产物，为冲刺 **SCI 一区 Top（首投 IEEE TCSVT）** 与稳保 **高对口中科院二区（IEEE TBC / TCE / ACM TOMM）** 准备的调研与论文框架文档。
> - **第一部分**：相关顶刊顶会文献综述（按研究脉络分 10 组，标注与本工作 V3 的关系与差异）；
> - **第二部分**：论文定位、目标期刊与 V3 论文框架（含标题候选、摘要草稿、贡献点、章节-数据映射、图表规划）；
> - **第三部分**：现有实测结果盘点（V1/V2 全量结果 + V3 全矩阵折叠/打包/GLES 3.2 着色器对齐数据）；
> - **第四部分**：论文补充实验完成归档（十项实验汇总见 [`项目结项总结.md`](../项目结项总结.md) 与 [`reports/paper_inf/`](../reports/paper_inf/)）；
> - **第五部分**：学术诚信与风险提示。
>
> ⚠️ **引用说明**：下列文献的作者/年份/会议信息依据公开资料整理，正式写作前请逐条在 Google Scholar / DBLP 核对 BibTeX，并补充 **2025–2026 年最新**的同方向论文（尤其 CVPR/ICCV/ECCV 2025、TCSVT/TMM/TBC 2025–2026 的压缩视频超分、JVET NNPF 与端侧超分工作），以免审稿人质疑文献陈旧。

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
| Ignatov et al., *Real-Time Video Super-Resolution on Smartphones, Mobile AI 2021 Challenge* | CVPRW 2021 | 真机 NPU/GPU 实时视频 SR 挑战 | 审稿人关注端侧延迟；我们虽不做真机压测，但已实现真实 **OpenGL ES 3.2 Compute Shader (`client_sr_v3.comp`)** 并通过无头 `EGL` 逐像素对齐（`> 73 dB`）+ FP16/INT8 打包 + Roofline 延迟区间估算（`list.md` Stage G） |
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
| Siniukov et al., *Hacking VMAF and VMAF NEG: Vulnerability to Different Preprocessing Methods* | AICCC 2021 | 预处理可刷高 VMAF，NEG 也有漏洞 | **支撑我们"指标诚实红线"**：同时报 PSNR-Y、halo_overshoot、$E_{\text{temporal}}$、LPIPS / DISTS（本文不做主观实验，以多指标交叉验证替代） |
| Bjøntegaard, *Calculation of Average PSNR Differences between RD-Curves* (VCEG-M33) | ITU-T VCEG 2001 | BD-rate | 主报告采用 PCHIP 变体 |
| Herglotz et al., *Beyond Bjøntegaard: Limits of Video Compression Performance Comparisons* | ICIP 2022 | BD-rate 插值与区间问题 | 支撑我们"共同质量区间 + PCHIP + 拒绝外推"的协议 |
| ITU-T P.910 / ITU-R BT.500 | ITU | 主观质量评测方法 | 本文不做主观实验，在 Limitations 中说明 |

### 1.11 研究空白（Research Gap）总结 —— 论文 Introduction 的核心论点

1. **压缩感知 VSR（COMISR / CAVSR / FTVSR）**效果强，但依赖多帧、MV/残差或 Transformer，**无法在移动端系统硬解 + GPU 着色器管线中实时部署**；
2. **端侧实时 SR（ECBSR / SPAN / MAI 方案）**多在干净 bicubic 退化上训练，**对真实 H.264/HEVC 混合压缩伪影缺乏码率感知**，在高 CRF 上易放大块效应、产生 halo；
3. **神经增强流媒体系统（NAS / NEMO / SRAVS）**要么下发内容专属大模型，要么依赖自研解码器，**忽视 CDN 共享档位与存量非 SR 终端不退化**的工业约束；
4. **评测上**普遍只报 PSNR 或普通 VMAF，**缺少对增强刷分（halo）与时域闪烁的联合诚实评测**。

> **本文定位**：在"系统硬解 + 单帧无状态着色器 + 共享 CDN 档位"三重工业约束下，首次系统性地提出 **可预折叠的分片级编码先验 + 编码结构感知重参数化骨干 + 一师多生频域/时域蒸馏** 的端侧压缩视频超分框架，并以 VMAF-NEG BD-rate、PSNR-Y、遮挡感知时域误差与 halo 指标联合诚实评测。

---

## 第二部分：论文定位、目标期刊与大致框架

### 2.1 目标期刊建议（以投稿当年中科院分区 / JCR 分区为准）

| 梯队 | 期刊 | 中科院参考分区 | 匹配理由与投稿策略 |
| :--- | :--- | :---: | :--- |
| **✅ 冲刺一区（首投）** | **IEEE Transactions on Circuits and Systems for Video Technology (TCSVT)** | **一区 Top** | 视频编码 + 超分 + 流媒体系统的主阵地；ViSTRA 等同类工作发表于此；完整 BD-rate、消融、GLES 3.2 验证与 Roofline 估算即可支撑，不强制真机压测与主观实验 |
| **高配冲刺** | **IEEE Transactions on Image Processing (TIP)** | **一区 Top** | 若 V3 的 7D `HyperBasis` 预折叠 + 可微 `VIF-NEG` 损失 + `T=7` 蒸馏在同算力 SOTA 上拉开显著代差，可考虑冲刺 |
| **✅ 黄金二区（高契合主力备选）** | **IEEE Transactions on Broadcasting (TBC)** | **二区** *(JCR Q1)* | 视频编码、码率阶梯、VMAF-NEG、ABR 流媒体分发**绝对对口期刊**；对共享 CDN 档位 + 双群体约束 + 离线仿真高度认可，不强制主观实验 |
| **黄金二区（端侧/消费电子）** | **IEEE Transactions on Consumer Electronics (TCE)** | **二区** | 极契合“系统硬解兼容性 + `< 420 KB` OpenGL ES 3.2 着色器 + NPU INT8 + Roofline 可部署分析”，审稿周期较快 |
| **二区多媒体/视频专刊** | **ACM TOMM** / **Signal Processing: Image Communication** / **JVCIR** | **二区 / 三区** | 多媒体系统与视频编码老牌期刊，可作为 TBC 之后的稳妥备选 |
| **谨慎考量** | **IEEE TMM** *(一区 Top)* | **一区 Top** | 同样偏多媒体系统但通常期待用户主观实验，且对无主观实验稿件门槛高于 TCSVT/TBC |

> **投稿策略**：先以 **IEEE TCSVT（冲刺一区）** 为首选；若更求稳或根据 V3 终局同算力 SOTA 差距选择二区路线，**IEEE TBC / IEEE TCE** 是最契合本课题的黄金二区期刊。

### 2.2 标题候选

1. **CodecSR: Segment-Prior Basis Folding and Codec-Aware Super-Resolution for Shared-Ladder Video Streaming**
2. *Zero-Overhead 7D Codec-Prior Kernel Folding for Real-Time Client Video Super-Resolution on Mobile GPUs*
3. *Baked-Basis Super-Resolution: Bridging Hardware-Decoder Streaming and Stateless Shader Execution*
4. 中文工作名：**面向共享码率阶梯的端侧零开销分片先验核折叠实时视频超分辨率**

### 2.3 摘要草稿（V3 全栈版，待补终局 Test 数字）

> Client-side super-resolution (SR) trades abundant terminal GPU cycles for scarce CDN bandwidth by streaming lower-resolution renditions and restoring 1080p on-device. However, practical deployment is bounded by three coupled constraints ignored by conventional compressed-video SR: (i) mobile hardware decoders conceal motion vectors and block-level QP maps, (ii) per-frame shader budgets prohibit multi-frame recurrence, optical flow, or large attention matrices, and (iii) CDN renditions must remain shared with legacy non-SR viewers. We present **CodecSR (V3)**, a stateless, single-frame client SR framework spanning `540p→1080p (×2)` and `720p→1080p (×1.5)` across L/S/P device tiers (`1.6–23.9 GMACs`, `36–407 KB` FP16). First, a **collision-free 7D segment-level codec prior** (`QP`, codec, rate-control mode, bits-per-pixel, RD complexity, screen flag) modulates full-stack **$K=4$ orthogonal spatial kernel bases (`HyperBasis-Conv3x3`)** and is **algebraically pre-folded into a single static 3×3 convolution per layer on the CPU once per 2-s segment**, achieving content- and rate-adaptive filtering with zero runtime modulation MACs. Second, a **codec-structure-aware re-parameterizable backbone** integrates norm-decoupled five-branch `SeqECB` blocks, a **Mod-16 macroblock/CTU phase bias**, a 2-scale stateless hourglass for the P-tier, an optional `Seam3DLUT` hardware-texture branch for the L-tier, and a **QP-adaptive soft trust-region clamp** that eliminates text ringing halos at `0` convolution MACs. Third, we distill students from a **packet-size-aware T=7 bidirectional multi-frame teacher** via feature-projection and Haar-wavelet KD, paired with a **strict-FP32 differentiable 4-scale VIF-NEG loss**, `D4` block-grid-preserving augmentation, and **baked-FP16 QAT + Pareto Model Soup**. Executed natively in compiled **OpenGL ES 3.2 compute shaders** (`> 73 dB` pixel alignment vs. PyTorch FP16), CodecSR jointly improves `BD-rate (VMAF-NEG)`, `PSNR-Y`, temporal stability, and ringing halos while unlocking bucketed SR-aware ABR traffic savings under zero cache splitting. [Final frozen Test BD-rate, SOTA comparison, and trace-driven ABR savings TBD.]

### 2.4 核心贡献点（V3 Contributions，控制为 4 条）

| # | 贡献 | 已有证据 | 需补证据 |
| :---: | :--- | :--- | :--- |
| **C1** | **问题建模与防泄漏诚实评测体系**：形式化“系统硬解 + 单帧着色器 + 共享档位 + 双群体不退化”工业约束；建立按 `source_content_id` 隔离、pHash+SSIM 零重合数据协议与 `VMAF-NEG / VMAF-Phone / PSNR-Y / E_temporal / halo` 多维诚实评测 | `dataset_manifest.json`、`dedup_audit.json`、`v3_supplement_streams.jsonl`（`dedup=PASS`）、`eval_models_bdrate_and_badcases.py` | 扩充冻结 Test（`≥ 24` 段）、补 `CRF 18/42` 端点、LPIPS / DISTS / tOF |
| **C2** | **7D 分片先验正交核基底预折叠（`HyperBasis-Conv3x3`）与零开销防振铃钳位**：从 V2 标量通道仿射跃升为全栈（含 `tail`）$K=4$ 正交空间核基底每 2s CPU 预折叠（0 运行时调制 MACs）+ 基于 $Q_{\text{step}}$ 的局部邻域软包络钳位 | 全 10 模型 `fold=0.0`, `bake<1e-6`, `.bin 36–407 KB < 420 KB` | 先验维度/基底数消融（7D+Basis4 vs 5D+ScalarFiLM vs none）、先验扰动曲线 |
| **C3** | **编码结构感知可折叠骨干与双端执行校验**：范数解耦 5 分支 `SeqECB` + 模 16 宏块/CTU 相位 + `SPAN-Lite` 长跳跃 + `P` 档双尺度沙漏 + 真实编译 **OpenGL ES 3.2** `.comp` 计算着色器与 NPU `INT8` 包 | V1→V2 全档净胜；V3 `client_sr_v3.comp` 无头 `EGL` 校验 `73.7–75.3 dB` | **逐组件消融**、同算力 SOTA 基线（ESPCN/ECBSR/RLFN/SPAN）对比、Roofline 延迟估算 |
| **C4** | **`T=7` 多帧包长先验蒸馏、`VIF-NEG` 对齐损失与三桶 SR 感知 ABR 闭环**：软溅射反向光流修复的多帧教师 + 特征/小波蒸馏 + 可微 `VIF-NEG (g≤1)` + 光度门控 `Δt∈{1,2,4}` 时域损失 + `baked-FP16` QAT/Soup + 双倍率三桶 ABR | `UB-540p` 教师 Ep 9 已达 `29.654 dB`（超上代 TA-Net）；V3 正式全量 Stage 2–7 运行中 | V3 正式 540p/720p 终局分数、三桶 ABR 真实 Test 省流闭环、蒸馏/损失消融 |

### 2.5 论文章节框架与数据映射（V3 版）

> 图例：✅ 已有可用数据 · 🔄 V3 正式全量训练运行中 · ⚠️ 部分已有需扩充 · ❌ 尚缺需补实验

#### I. Introduction（约 1.5 页）
- 背景：CDN 下行成本、低分下发 + 端侧超分；三大硬约束与 1.11 节四点 Research Gap；V3 方法与 Fig.1 系统总览；贡献 C1–C4。

#### II. Related Work（约 1.5 页）
- A. Compressed video enhancement & compressed VSR（1.1–1.3）；B. Efficient SR & re-parameterization（1.4）；C. Conditional modulation, dynamic kernels & distillation（1.5–1.6）；D. Neural-enhanced streaming & standardization（1.8–1.9）。

#### III. Problem Formulation and System Overview（约 1 页）
- A. 部署约束形式化（单帧无状态、MACs 预算、`FP16 < 500 KB`、仅分片元数据先验）；B. 共享档位与双群体不退化约束；C. 评测指标与防刷分协议；D. 覆盖率漏斗 ROI 模型。✅

#### IV. Proposed Method（V3，约 4 页）
- **A. Codec-Structure-Aware Re-parameterizable Backbone & Trust Clamp** ✅
  - `PixelUnshuffle` 空间折叠 + `SPAN-Lite` 无参长跳跃 + `Client-P` 2-Scale Hourglass（覆盖 `64×64` CTU）；
  - 范数解耦 `SeqECBRepConv2d` 与 Strict-FP32 代数折叠（Fig.2）；
  - **Mod-16 宏块/CTU 相位偏置** + `Seam3DLUT`（L 档可选 TMU 支路）+ **`QPAdaptiveTrustClamp`** 软包络防振铃；
  - Table I：V3 `540p (×2)` & `720p (×1.5)` 全档参数量、GMACs、`.bin` / `.int8.bin` 体积。
- **B. Pre-Foldable 7D HyperBasis Prior (`HyperBasis-Conv3x3`)** ✅
  - 7D 率失真复杂度解耦先验定义与无碰撞 Dropout；
  - 全栈（含 `tail`）$K=4$ 正交空间核基底混合与 2s CPU 预折叠推导（每帧 0 调制 MACs）+ 与 VSEI / HLS / DASH 信令映射。
- **C. Packet-Aware Multi-Frame Distillation & VMAF-NEG Aligned Training** 🔄
  - `T=7` 双向多帧上限教师（软溅射反向光流修复 + 逐帧包大小比 $r_t$ + 7D 先验）；
  - 双空间蒸馏（`1×1` 特征投影 KD + Haar 小波高频置信蒸馏）；
  - 损失函数：Charbonnier → Phase-C `Pure L2`、Strict-FP32 4-Scale `DifferentiableVIFNegLoss (g≤1)`、`PhaseAwareFFTLoss`、`LaplacianGatedAntiHaloEdgeLoss`、`BicubicNonRegressionMarginLoss`、光度门控 `MultiHopTemporalLoss (Δt∈{1,2,4})`；
  - `D4` 宏块保相增广（含 `9:16` 竖屏）+ 分层温度采样 + Z-Score 熔断 + 真全层 `STE-FP16 QAT` + `baked-FP16` Pareto Model Soup。
- **D. Deployment Verification & Edge Feasibility** ✅/⚠️
  - 折叠 → FP16/INT8 打包 → 真实编译 **OpenGL ES 3.2 Compute Shader**（`client_sr_v3.comp`）逐像素对齐校验（`> 73 dB`）+ CPU 折叠耗时 + 特征读写量与 Roofline 延迟区间估算（不做真机实测）。

#### V. Experimental Setup（约 1.5 页）
- **A. Datasets** ⚠️：Train 基础 1,050 段 + V3 合规增补 `4,180` 流；Val 4 段（64+64 流）；Test 8 段 → **需扩充 Test 至 ≥ 24 段**；
- **B. Encoding configurations & Metrics** ✅：`x264/x265 × VOD/Live × 540p/720p/1080p`（补 `CRF 18/42`），`VMAF-NEG / VMAF-Phone / PSNR-Y/U/V / E_temp / halo / LPIPS / DISTS / tOF / tLP`；
- **C. Baselines & Implementation details** ❌/🔄：Bicubic / Lanczos3 / FSR1 + 同数据重训的 `ESPCN / FSRCNN / ECBSR / RLFN / SPAN` + 多帧上限 `UpperBoundMultiFrameNet`。

#### VI. Results（约 5 页）
- **A. Main RD results**（`540p×2` & `720p×1.5`，Table II + Fig.3 RD 曲线）🔄/⚠️；
- **B. Comparison with SOTA at iso-complexity**（Table III + Fig.4 Pareto 图）❌；
- **C. Ablation studies**（Table IV–VI：骨干 / 先验 / 损失 / 训练策略）❌；
- **D. Breakdown analysis & Chromaticity**（按 codec/mode/CRF/内容 + `PSNR-U/V`）🔄；
- **E. Temporal stability & anti-halo analysis**（Fig.6 x-t 切片 + halo 统计）⚠️；
- **F. Deployability analysis**（Table VII：GLES 3.2 对齐 + FP16/INT8 + 读写字节 + Roofline 估算延迟）⚠️；
- **G. Bucketed SR-Aware Streaming simulation**（Fig.7 三桶 ABR 省流/QoE/卡顿）🔄；
- **H. Visual comparison & prior-perturbation robustness**（Fig.8/Fig.9）❌。

#### VII. Discussion & Limitations & VIII. Conclusion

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
| Fig.8 | 视觉对比（屏幕文字 halo、块效应、纹理） | 需出图 | ❌ |
| Fig.9 | 先验缺失 / 错配鲁棒性曲线 | 待补 | ❌ |
| Table I | 模型档位配置与复杂度 | `export_fold_summary.json`、`shader_pack_summary.json` | ✅ |
| Table II | 主结果（vs Lanczos / FSR1 / 1080p） | 现有 Val + 待补 Test | ⚠️ |
| Table III | 同算力 SOTA 对比 | 待补 | ❌ |
| Table IV | 骨干组件消融 | 待补 | ❌ |
| Table V | 先验消融（粒度/形式/鲁棒性） | 部分（prior vs noprior） | ⚠️ |
| Table VI | 损失与训练策略消融 | 待补 | ❌ |
| Table VII | FP16 着色器仿真与 Roofline 估算延迟 | 待补 | ❌ |
| Table VIII | 泛化（SVT-AV1 / NVENC / 级联转码） | 待补 | ❌ |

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

### 3.4 系统层现状（V2 基准；V3 最终结果见 §3.6）

- V2 ABR 仿真（`abr_sim_summary.json`）：SR 感知 ABR 平均 VMAF-NEG `78.26 → 80.22`（+1.96），但 **`cdn_bytes_saving_pct = 0.0%`**（静态单均值阶梯中 540p+SR=77.56、720p+SR=86.72，均未跨 88 阈值；720p 模型当时尚未实训）；
- V2 发送端配方搜索（`sender_opt_pareto.json`）：激进配方使存量 Lanczos 用户 BD-rate `+5.52%` 被双群体门限拒绝——验证了双群体约束必要性。

### 3.5 V3 全栈工程实测数据与训练进度（`reports/pilot_v3/` & `logs/v3/`）

- **10 档端侧部署模型全校验通过**（`540p×2` & `720p×1.5` × `L:noprior, L:prior, S:noprior, S:prior, P:prior`）：
  - `fold_max_abs_err = 0.0`，CPU 分片先验烘焙误差 `1.19e-7 ~ 6.56e-7`（远低于 `1e-5`）；
  - `baked_fp16_vs_fp32_psnr = 62.40 – 63.05 dB`；
  - FP16 `.bin` 包体 `36.03 – 406.63 KB`（全部 `< 420 KB`），NPU INT8 `.int8.bin` `26.00 – 219.60 KB`；
  - **真实无头 OpenGL ES 3.2 Compute Shader 执行校验**（`client_sr_v3.comp` on Mesa llvmpipe）：10 个模型端侧着色器输出与 PyTorch FP16 对齐 PSNR 达 **`73.71 – 75.29 dB`**（`max_abs_err ≤ 0.000789`）；
  - 双倍率色度头 `chroma_S_540p.bin` (`4.9 KB`) 与 `chroma_S_720p.bin` (`22.8 KB`) 打包打通。
- **V3 正式全量训练进度（`2026-11-17`）**：Stage 1（`4,180` 条 train-only 增补流，`dedup=PASS`）已完成并归档云盘；Stage 2 多帧上限教师 `UB-540p` 在第 9 轮已达 **`29.654 dB`**（已超越上代 120 轮单帧教师 `29.625 dB`），后续 Stage 3–7 全量结果将在跑完后写入 `reports/v3/`。

### 3.6 V3.5 最终结果（2026-11-21 结项，`reports/v3/`，baked-FP16 部署路径，120 帧）

> 完整表格见 [`../README.md`](../README.md) §1，这里只列写论文时最常引用的数字。§3.5 是试点数据，以本节为准。

| `Client-P` | Val ΔPSNR / ΔVMAF-NEG vs Lanczos | Val BD-rate vs Lanczos | UVG 盲测 ΔPSNR / ΔVMAF-NEG | UVG 盲测 BD-rate vs Lanczos | UVG 盲测 BD-rate vs 原生 1080p |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 540p → 1080p | +1.317 dB / +4.91 | −24.50% | +0.243 dB / +2.13 | −10.40% | −35.46% |
| 720p → 1080p | +1.186 dB / +3.28 | −18.17% | +0.203 dB / +1.49 | −7.31% | −27.10% |

- 部署：10 模型 fold=0、bake ≤ 1.1e-6、baked-FP16 vs FP32 61.1–61.7 dB，FP16 36–407 KB / INT8 26–220 KB，GLES 3.2（Mesa llvmpipe）对齐 73.7–75.2 dB；`P_720p` 为 37.4 GMACs。
- 系统：SR-Aware Rate-Cap 省流 18.77%（RobustMPC 22.23%），VMAF-NEG +1.06、卡顿率 −0.17 pp；省流全部来自 Easy（屏幕）桶，Medium / Hard 为 0%。
- 发送端：x264 / x265 共享配方老设备 BD-rate 最差 −0.15% / −0.01%，SR 设备 −2.99% / −2.78%。
- 负结果：色度头未超过 bicubic；热片 Sidecar 相对零样本 SR BD-rate +7.17%；`L_720p_noprior` 盲测 BD-rate vs Lanczos +0.45%。
- 局限：盲测只有 UVG 6 段 × 120 帧（2 段 Xiph Test 只有 CRF18/42 端点流，未参与），无 SOTA 对比 / 消融 / 真机。

---

## 第四部分：论文补充实验完成归档

> 📌 投稿所需的全部十项补充实验（`EXP-INF-01` ～ `EXP-INF-10`）已于 `2026-11-28` 100% 收官，结构化报告统一存放在 **[`../reports/paper_inf/`](../reports/paper_inf/)**，完整量化结论归档见 **[`../项目结项总结.md`](../项目结项总结.md)** 与 **[`../README.md`](../README.md)**。

**实验边界总结**：V3.5 全部实现并冻结权重 SHA-256；只使用公开数据集与离线仿真，**不做真机测试、不做主观实验、不采集自有视频**；首投目标 **IEEE TCSVT**；Val / Test 均已补齐 CRF 18 / 42 网格端点（`50/50` 曲线对有效）。

| `list.md` 阶段 | 内容 | 对应论文部分 |
| :--- | :--- | :--- |
| Stage A | 基础设施：随机种子、学生变体语法、Test / 全帧评测、新增客观指标 | — |
| Stage B | 公开外部测试序列扩充（≥ 24 段）+ 统一编码网格 | V-A/B，Table II |
| Stage C | V3 方法实现与快筛，产出 `final_method.yaml` | IV |
| Stage D | 最终方法 540p×2（3 seeds）+ 720p×1.5 全量训练 | VI-A，Table II |
| Stage E | 同数据同算力 SOTA 对比（R0 / R1 两套 recipe） | VI-B，Table III，Fig.4 |
| Stage F | 系统化消融（骨干 / 先验 / 损失 / 训练策略 / 先验扰动） | VI-C，Table IV–VI，Fig.9 |
| Stage G | 部署可行性仿真：复杂度与读写量、FP16 着色器算术仿真、Roofline 估算延迟 | IV-D、VI-F，Table I / VII |
| Stage H | 冻结 Test 一次性出分、BD-rate 稳健性、统计检验、泛化 | VI-A/D/E，Table VIII |
| Stage I | 内容分桶 × 设备分档 SR 感知 ABR 仿真 | VI-G，Fig.7 |
| Stage J | 图表与 LaTeX 写作 | 全文 |

---

## 第五部分：学术诚信与风险

### 5.1 学术诚信清单（投稿前逐项核查）

- [ ] Train / Val / Test 按 `source_content_id` 物理隔离，`dedup_audit` 对新增 Test 重跑且 `flagged_count = 0`；
- [ ] 已进入 train 的 MCL-JCV 不出现在任何 Test 表中；
- [ ] Test 只在冻结模型后跑一次，此前所有选模、调参只用 Val；
- [ ] 所有基线在同一训练数据、同一评测协议下重训/评测，超参调优机会对等；
- [ ] BD-rate 只在共同质量区间内积分，报告无效对数，不外推；
- [ ] 同时报告 VMAF-NEG、PSNR-Y、$E_{\text{temp}}$、halo、LPIPS / DISTS；不只挑有利指标；
- [ ] 端侧延迟为解析 / Roofline **估算**，论文措辞不得写成"实测"，并在 Limitations 中说明真机验证留作后续工作；
- [ ] x265 屏幕内容等负面结果在正文或 Limitations 中如实报告；
- [ ] 若使用 Sidecar 内容自适应参数，其比特计入码率并单独分榜；
- [ ] 数据集许可：Inter4K 等仅用于学术研究，论文中注明；代码与模型开源计划写入论文。

### 5.2 主要风险与对策

| 风险 | 影响 | 对策 |
| :--- | :--- | :--- |
| Val 仅 4 段，Test 结果可能低于 Val | 主结果数字缩水 | 扩充 Test；论文以 Test 为准；Val 只用于开发 |
| SOTA 基线（如 SPAN）在同算力下与我们接近 | 方法创新性被质疑 | 强调"先验预折叠 + 编码结构感知"在高 CRF / Live / 屏幕内容上的分项优势；R0/R1 双 recipe 区分架构与训练贡献；消融证明增益来源 |
| 没有真机与主观实验 | 审稿人质疑"实时"与感知质量 | 用算子兼容性 + 逐层 FP16 仿真 + 特征读写量 + Roofline 区间估算论证可部署性；用 VMAF-NEG + halo + LPIPS/DISTS + tOF/tLP 多指标代替主观实验；措辞保守 |
| ABR 节省仍然偏低 | 系统价值叙事变弱 | 采用内容分桶阶梯 + 720p×1.5；同时强调弱网 QoE 提升 |
| 方法过于"工程堆叠" | 审稿人认为创新不足 | 贡献聚焦为 3 个可清晰表述的模块（可预折叠先验 + HyperBasis / 编码感知 RepBlock + 防振铃钳位 / 频域-时域一师多生蒸馏），其余放实现细节 |
| 单卡算力不足 | 实验做不完 | 按 `list.md` 第 2 节的砍项顺序取舍（先砍 BasicVSR++ 与多帧教师） |

### 5.3 与仓库文件的对应关系（写作时引用）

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
| 演进脉络、十项补充实验与负结果复盘 | [`项目结项总结.md`](../项目结项总结.md)、[`reports/paper_inf/`](../reports/paper_inf/) |
