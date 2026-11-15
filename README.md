# CodecSR-Client (`video-chaofen`)：低码率视频编码与端侧实时超分辨率联合优化系统

> **核心定位**：**服务端共享低分档位编码 + 客户端播放器 GPU 着色器实时超分（540p→1080p / 720p→1080p）+ SR 感知 ABR 码率决策**  
> **离线研发算力底座**：NVIDIA RTX PRO 6000 Blackwell (96GB GDDR7) / A100 + 多核 CPU 编码池  
> **文档分工导航**：  
> - **项目全景规划（v2.0 工业级详细设计）**：[`低码率视频编码与超分辨率联合优化系统_项目规划书.md`](./低码率视频编码与超分辨率联合优化系统_项目规划书.md)  
> - **本项目 Colab 同步、分片恢复与续训运维**：[`COLAB_OPS.md`](./COLAB_OPS.md)  
> - **跨项目通用 Colab 工程规范**：[`agent-colab.md`](./agent-colab.md)

---

## 一、 项目背景与解决的核心痛点

### 1.1 业务与行业背景
在点播（VOD）与互动/游戏直播场景下，公网 CDN 下行带宽与峰值流量是核心刚性支出。单纯升级新一代视频编码器（如 H.266/VVC、AV1）虽能降低同画质码率，但服务端转码 CPU/算力成本成倍上升，且存量移动终端硬件解码覆盖有限。

本项目采用 **端云协同“低分辨率下发 + 端侧实时超分”** 路线：
- **服务端零改动兼容存量用户**：保持一套标准共享编码档位（如 `360p / 540p / 720p / 1080p`，保住 100% CDN 边缘缓存命中率），仅随分片封装极轻量的编码先验元数据；
- **客户端带宽置换与弱网 QoE 双收益**：高带宽白名单终端通过 **SR 感知 ABR** 主动下切拉取 `540p` 或 `720p` 低码率流，硬解后调用轻量化 GPU 着色器实时重建 `1080p` 画面，在跨越公网最后一跳实质性削减 CDN 下行字节；原本受限弱网只能拉 `540p` 的用户则获得显著清晰度提升与更低卡顿率。

### 1.2 真实压缩视频端侧超分的四大技术难点
1. **混合编码伪影与锐化放大冲突**：真实码流同时包含分块效应（Blocking）、振铃、量化抹除与帧间预测残差，直接套用干净 Bicubic 退化训练的超分网络会把压缩伪影一同放大。
2. **严苛的端侧带宽与功耗红线**：手机及轻薄本 GPU 显存带宽与散热比数据中心低 2～3 个数量级，单帧耗时必须控制在 `3~5 ms`（30fps）以内，且不能因过多特征通道读写引起热降频。
3. **编码周期性量化误差导致的时域闪烁**：I/P/B 帧与分片级 QP 波动会导致相邻帧恢复细节呼吸跳变；而客户端硬解（`MediaCodec` / `VideoToolbox` / `D3D11VA`）并不向应用层暴露运动矢量（MV）或宏块 QP 表。
4. **传统插值与零成本锐化的画质瓶颈**：`Lanczos3` 与移动端强空间基线 **AMD FSR 1.0 (`EASU+RCAS`)** 缺乏针对 H.264/HEVC 压缩块效应与高频丢失的重构能力。

---

## 二、 核心研究目标与双轨研发原则

1. **客观压缩效率与真机交付指标**：
   - 以 **`BD-rate (VMAF v0.6.1 NEG)`** 为主评价指标，配合 `PSNR-Y`、标准/手机版 `VMAF v0.6.1` 与 **遮挡感知时域稳定性误差 $E_{\text{temporal}}$** 综合衡量；
   - 端侧 `Client-L / S / P` 模型需在真实压缩编码流上稳定超越 `Lanczos3` 与 **AMD FSR 1.0**，并在真机 GPU 预算与真实网络带宽 Trace 的 ABR 仿真中实现下行字节降幅与卡顿率不劣化。
2. **严格的“双轨研发”红线**：
   - **离线质量探索轨（仅运行于 RTX PRO 6000 96GB 等工作站）**：跑高参数量双向多帧上限模型（`UpperBoundMultiFrameNet`）、离线高精度 **RAFT 光流与前后向遮挡掩码预计算**、单帧大容量助教网络（`TA-Net`）以及 **CUDA MPS 单卡多路并发矩阵搜索**；
   - **端侧迁移部署轨（交付至客户端播放器）**：严禁引入光流计算、多帧特征缓冲或数据中心专属重型算子；端侧始终为**极轻单帧直筒卷积网络 + 整数网格像素重排 + 轻量 FiLM 先验调制**。

---

## 三、 系统总体架构与核心算法设计

### 3.1 端云闭环运行架构

```mermaid
flowchart LR
    subgraph Cloud["服务端转码与分片侧信息"]
        RAW["高清片源 / 直播源"] --> LADDER["共享多档编码 (x264 / x265)<br/>VOD CRF & Live VBV"]
        RAW --> META["分片级先验统计<br/>segment_qp_mean / codec_id"]
        LADDER --> CDN(("公网 CDN 缓存分发<br/>(共享档位，0 缓存分裂)"))
        META --> CDN
    end

    subgraph Client["客户端播放器 SDK (GPU Shader)"]
        CDN --> ABR{"SR 感知 ABR 决策器<br/>按等效 VMAF 主动封顶拉低档"}
        ABR --> DEC["终端硬解 YUV 零拷贝输出<br/>读取 Y 平面 + 分片先验"]
        DEC --> SR["Client-L / S / P 超分着色器<br/>×2 (540p→1080p) / ×1.5 (720p→1080p)"]
        SR --> OUT["UV 双三次插值合成 RGB 上屏"]
    end
```

### 3.2 分档端侧网络（`ClientSRNet`）与整数网格双倍率
统一实现于 [`research_core/client_archs/models.py`](./research_core/client_archs/models.py) 与 [`research_core/upper_bound/models.py`](./research_core/upper_bound/models.py)：

| 模型档位 | 运行域与定位 | 特征空间与核心结构 | 参数量（折叠后） | 单帧计算量 (@540p) |
| :--- | :--- | :--- | :---: | :---: |
| **`TA-Net`** | **离线 Stage 3 单帧助教** | `540p` 全分辨率 `10×SPABBlock(C=64)`（3 卷积+通道注意力）+ `FiLM` | `~1.11 M` | `~575 GMACs` |
| **`Client-L`** | **中端手机轻量档** | `PixelUnshuffle(÷2)` 进 `270p` 空间 `4×Conv(16)` + `PixelShuffle(×4)` | **`11.5 K`** | **`1.49 GMACs`** |
| **`Client-S`** | **旗舰手机主力档** | `PixelUnshuffle(÷2)` 进 `270p` 空间 `5×RepConv3x3(28)` + `FiLM` + `PixelShuffle(×4)` | **`40.2 K`** | **`5.21 GMACs`** |
| **`Client-P`** | **桌面 / 平板高端档** | `540p` 全分辨率 `6×RepConv3x3(32)` + `FiLM` + `PixelShuffle(×2)` | **`56.6 K`** | **`29.36 GMACs`** |

- **空域折叠加速感受野翻倍**：`Client-L/S` 在输入端用 `PixelUnshuffle(÷2)` 将 `960×540` 折叠为 `480×270×4`，等效感受野翻倍直接覆盖 H.264/HEVC `16×16`/`32×32` 宏块边界，同时特征图内存读写量降至 `1/4`。
- **原生整数网格 `×1.5` 倍率（`720p → 1080p`）**：采用 **`PixelUnshuffle(÷2)`（`1280×720 → 640×360`）→ 主干卷积 → `PixelShuffle(×3)`（`→ 1920×1080`）**，避免分数倍重采样导致的模糊与网格锯齿。

### 3.3 关键算法创新点
1. **结构重参数化（`RepConv3x3`）**：
   - 训练期并联四条线性分支：**`Conv3x3 + Conv1x1 + Identity + 可学习通道缩放 3×3 拉普拉斯高频核`**，强化网络对高频细节与边缘振铃修复的梯度表达；
   - 导出阶段通过 `switch_to_deploy()` 在代数上**无损合并为单个 `Conv2d(C, C, 3, 1, 1)`**，推理期额外开销严格为 **0**。
2. **训推一致的分片级编码先验调制（`FiLMConditioner`）**：
   - 仅依赖从服务端 Manifest/SEI 下发的二维分片级先验 `[segment_qp_norm, codec_id]`（规避端侧硬解无法读取 MV / 逐帧 QP 表的问题），通过轻量两层 MLP 映射为通道仿射调制 `(1 + γ) ⊙ feat + β` 插入骨干网络中段，零初始化近恒等起步，自适应不同码率压缩强度与编码标准。
3. **两阶段复合损失与“训练期光流遮挡约束 + 端侧零状态推理”**（[`research_core/losses_distill/losses.py`](./research_core/losses_distill/losses.py)）：
   - **Phase A（前 `1/3` Epoch）**：`CharbonnierLoss + 0.05 × FFTFreqLoss`，在空域与二维傅里叶频谱振幅域同步建立高保真基础；
   - **Phase B（后 `2/3` Epoch）**：叠加 `0.1 × EdgeGradientLoss + 0.25 × OcclusionTemporalLoss`——利用离线预计算的相邻帧 **RAFT 光流**与前后向一致性遮挡掩码 $M_{\text{valid}}$，对连续短片段（$T=3$）施加**相对真值时域残差约束**，仅抑制模型额外制造的呼吸闪烁；端侧推理仍保持**纯单帧无状态**，零跨帧显存读写与切镜拖影风险。
4. **输出像素空间置信度加权蒸馏（`ConfidenceWeightedDistillLoss`）**：
   - 离线训练期将 `TA-Net` 推理切分为微批（`chunk=64`）输出软标签 $Y_T$，计算教师相对真值的像素误差置信度 $w = \exp(-15 |Y_T - Y_{\text{GT}}|)$ 引导小模型忽略教师偶发失误区域；
   - 由于蒸馏损失仅作用在最终超分输出空间（不强绑中间特征维度），**日常修改学生模型结构或损失设计时无需重新训练教师网络**。
5. **着色器权重导出与 SR 感知 ABR 仿真（Stage 5–7）**：
   - [`research_core/fold_and_verify.py`](./research_core/fold_and_verify.py) 折叠验证训练/部署一致性误差 → [`client_sdk/pack_shader_weights.py`](./client_sdk/pack_shader_weights.py) 打包紧凑 FP16 着色器权重二进制包（`client_sdk/shaders/*.bin`） → [`abr_simulator/simulate.py`](./abr_simulator/simulate.py) 基于真实/合成带宽波动 Trace 仿真**共享档位 SR 感知封顶选档策略**（当低分辨率+SR 等效 `VMAF-NEG` 已达满意阈值 `vmaf_cap` 时主动封顶节省流量）。

---

## 四、 无泄漏数据治理与仓库目录结构

### 4.1 内容级防泄漏数据集与紧凑本地存储
- 所有样本通过 [`scripts/data_governance/build_manifest_and_dedup.py`](./scripts/data_governance/build_manifest_and_dedup.py) 按 **`source_content_id`** 先划分 `train / val / test` 并执行关键帧 pHash/SSIM 跨库去重审计，杜绝同源片源与编码变体跨越集合泄漏；
- 已构建覆盖 `Xiph`、`Inter4K`、`MCL-JCV`、`UVG` 及合成屏幕弹幕序列的 **`1,062` 个独立视频片段、共计 `8,368` 条多档位多模式编码流**（`manifests/dataset_manifest.json` + `manifests/streams.jsonl`），同时覆盖 **VOD CRF** 与 **Live VBV 无 B 帧低延迟** 两类真实分发模式；
- 原始高清真值与离线 RAFT 光流经 [`research_core/compact_storage.py`](./research_core/compact_storage.py) 转存为全范围短 GOP（`crf=10, keyint=8`）H.264 与 `compact_int8_v1`（`int8` 光流 + `packbits` 位图掩码），并支持 NVMe + `/dev/shm` 分级水位缓存与 `mmap=True` 零拷贝多进程加载。

### 4.2 代码与目录结构

```text
video-chaofen/
├── README.md                              # 项目背景、算法架构、代码结构与实验工作流（本文件）
├── COLAB_OPS.md                           # 本项目 Colab 实时同步、分片恢复与续训运维手册
├── agent-colab.md                         # 跨项目通用 Colab 工程规范（沉淀自多项目实践）
├── 低码率视频编码与超分辨率联合优化系统_项目规划书.md
│
├── research_core/                         # 核心算法研发与训练/导出模块
│   ├── client_archs/models.py             # Client-L/S/P 网络拓扑、RepConv3x3 重参数化、FiLM 与精确 MAC 统计
│   ├── upper_bound/models.py              # 离线 TA-Net 助教与双向多帧 UpperBoundMultiFrameNet
│   ├── losses_distill/losses.py           # Charbonnier、FFTFreq、EdgeGradient、遮挡时域损失与置信度蒸馏损失
│   ├── compact_storage.py                 # 短 GOP MP4 紧凑编码、int8+packbits RAFT 与 /dev/shm 安全水位池
│   ├── dataset.py                         # CodecSRClipDataset 多进程高性能采样与零拷贝加载器
│   ├── train_ta.py                        # Stage 3：TA-Net 教师网络训练（支持步级原子断点续训）
│   ├── train_client.py                    # Stage 4：Client-L/S/P 蒸馏训练 + VMAF-NEG/PSNR/E_temp 验证
│   ├── fold_and_verify.py                 # Stage 5：RepConv3x3 结构折叠与 FP16 对齐验证
│   └── export/                            # 重参数化导出与着色器二进制打包底层实现
│
├── client_sdk/                            # 端侧基线与着色器部署资产
│   ├── baselines/fsr1.py                  # AMD FSR 1.0 (EASU + RCAS) 与 Lanczos3 对照基线
│   ├── pack_shader_weights.py             # Stage 6：将折叠权重打包为 client_sdk/shaders/*.bin
│   └── shaders/                           # 导出的端侧着色器权重与打包清单
│
├── abr_simulator/                         # Stage 7：SR 感知 ABR 离散事件带宽仿真器
│   └── simulate.py
│
├── scripts/                               # 数据治理、评测协议、MPS 并发矩阵与总控编排脚本
│   ├── auto_full_pipeline.py              # 无人值守多阶段总控（数据入库 → Stage 3 → Stage 4 MPS → Stage 5–7）
│   ├── launch_formal_stage4_mps.sh        # Stage 4 四路学生模型 CUDA MPS 并发蒸馏启动脚本（含显存自适应）
│   ├── launch_mps_matrix.sh               # 早期轻量 Matrix 验证脚本
│   ├── data_governance/                   # 下载、pHash 去重、多模式编码、紧凑入库、分片守护与恢复对账脚本
│   ├── offline_raft/precompute_raft.py    # 训练期光流与前后向遮挡掩码离线预计算
│   └── eval_protocol/                     # libvmaf (v0.6.1/NEG) 与时域误差黄金评测协议
│
├── configs/encoding_grid.yaml             # VOD/Live 多分辨率多档位编码网格配置
├── manifests/                             # 内容级数据集清单与 8,368 条编码流索引
├── tools/vmaf_models/                     # 锁定的 VMAF v0.6.1 / v0.6.1neg 模型配置
└── src/                                   # 云盘原子同步 (gdrive_sync.py) 与防断连看门狗 (keepalive.py)
```

---

## 五、 快速开始与日常算法迭代工作流

### 5.1 全流程自动运行（总控编排）
在数据集入库并完成前置准备后，总控编排脚本会依次幂等推进全阶段：
1. 数据湖紧凑入库与分片备份（`scripts/data_governance/ingest_full_lake.py`）
2. **Stage 3**：训练离线教师网络 [`research_core/train_ta.py`](./research_core/train_ta.py)（`ta_540p_best.pt`）
3. **Stage 4**：通过 [`scripts/launch_formal_stage4_mps.sh`](./scripts/launch_formal_stage4_mps.sh) 在 CUDA MPS 下并发蒸馏 4 组学生模型（`S_prior` / `S_noprior` / `L_noprior` / `P_prior`）
4. **Stage 5–7**：自动依次运行结构重参数折叠验证、FP16 着色器权重打包与 ABR 带宽 Trace 仿真

```bash
cd /root/workspace/video-chaofen
PYTHONPATH=. python3 -u scripts/auto_full_pipeline.py
```

### 5.2 日常只改学生算法：直接跳过 Stage 1–3！
由于数据集分片与教师网络 `checkpoints/ta_540p_best.pt` 均已就绪，且蒸馏损失完全作用在最终输出像素空间（不依赖中间层通道结构）：
- **只修改端侧学生模型结构、FiLM 调制方式或蒸馏/时域损失函数时**，**无需重跑数据入库/光流计算（Stage 1–2）与教师训练（Stage 3）**，只需从 **Stage 4** 开始实验并在结束后重跑几分钟的 **Stage 5–7** 即可。

1. **单卡快速验证对比（约 30～45 分钟观察收敛与 PSNR/VMAF 趋势）**：
   ```bash
   cd /root/workspace/video-chaofen
   PYTHONPATH=. python3 -u research_core/train_client.py \
       --tier S --res 540p --epochs 30 --batch-size 224 --lr-patch 192 \
       --samples-per-epoch 4096 --num-workers 6 --vmaf-every 10 \
       --ta-ckpt checkpoints/ta_540p_best.pt
   ```
2. **正式 4 路 CUDA MPS 蒸馏矩阵**：
   ```bash
   bash scripts/launch_formal_stage4_mps.sh
   ```
3. **重参数折叠导出、着色器打包与 ABR 仿真（Stage 5–7）**：
   ```bash
   cd /root/workspace/video-chaofen
   PYTHONPATH=. python3 -u research_core/fold_and_verify.py
   PYTHONPATH=. python3 -u client_sdk/pack_shader_weights.py
   PYTHONPATH=. python3 -u abr_simulator/simulate.py
   ```

> **提示**：仅当你需要升级教师模型本身、扩展 `720p (×1.5)` 教师权重时，才需重跑 [`research_core/train_ta.py`](./research_core/train_ta.py) 生成对应 `ta_720p_best.pt`。若是在全新 Colab 实例恢复环境准备运行实验，请参阅 [`COLAB_OPS.md`](./COLAB_OPS.md)。
