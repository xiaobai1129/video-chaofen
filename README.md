# video-chaofen（CodecSR-Client）

> **低码率视频编码与客户端实时超分辨率联合优化系统（V2 全量升级版 · `arch_version="v2"`）**  
> 面向点播（VOD）与低延迟直播（Live VBV）场景，通过**共享 CDN 编码档位 + 2 秒分片级无碰撞先验 + 端侧单帧无状态轻量 GPU 着色器（`< 500 KB` FP16 权重）**，在客户端实时恢复 1080p 画质，实现同感知画质下的下行 CDN 流量节省与弱网 QoE 提升。

---

## 一、 核心研发红线（Architectural Red Lines）

1. **端侧部署硬红线**：推理期保持**纯单帧无状态直筒 GPU 着色器架构**，FP16 打包权重严格 `< 500 KB`；不在客户端引入光流计算、多帧特征缓冲、Attention 大矩阵乘，也不依赖硬解器不暴露的运动矢量（MV）或逐宏块 QP 表。
2. **CDN 与存量兼容性红线**：坚持**共享 CDN 编码档位（`0%` 边缘缓存分裂）**与**双群体不退化刚性约束**——任何发送端下采样或编码配方优化不得让未开启超分的存量终端画质退化。
3. **指标诚实红线**：以 **`BD-rate (VMAF v0.6.1 NEG)`**、**`PSNR-Y`** 与遮挡感知时域一致性 **`$E_{\text{temporal}}$`** 同向净赢为准，严禁靠制造边缘过冲白边（Halo）刷高普通 VMAF。

---

## 二、 版本演进与 V2 核心技术架构

### 2.1 第一轮（V1）归档基线（64 条 540p 验证流）

第一轮 150 Epoch 全量产物已归档至 [`archive/round1_150ep/`](./archive/round1_150ep/)，完整审计报告见 [`reports/round1_v1_badcase_and_bdrate.json`](./reports/round1_v1_badcase_and_bdrate.json)。  
验证基线：`A1_lanczos3`（`28.368 dB` / `VMAF-NEG 57.04` / `E_temporal 0.013255`）；`A1plus_fsr1`（`26.610 dB` / `VMAF-NEG 57.07` / `E_temporal 0.018041`）。

| V1 模型 (`ep 150`) | `PSNR-Y` (vs Lanc) | `VMAF-NEG` (vs Lanc) | `$E_{\text{temporal}}$` | `BD-rate (VMAF-NEG vs Lanc)` | `BD-rate (vs 1080p)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`client_L_540p_noprior`** | `28.523 dB` (`+0.155`) | `58.75` (`+1.71`) | `0.013078` | `-8.717%` | `-11.040%` |
| **`client_S_540p_noprior`** | `28.731 dB` (`+0.363`) | `59.81` (`+2.77`) | `0.012948` | `-13.917%` | `-6.517%` |
| **`client_S_540p_prior`** | `28.746 dB` (`+0.378`) | `59.85` (`+2.81`) | `0.012842` | `-13.972%` | `-8.171%` |
| **`client_P_540p_prior`** | `29.170 dB` (`+0.802`) | `61.64` (`+4.60`) | `0.012486` | `-21.056%` | `-20.155%` |

---

### 2.2 当前版本（V2，`arch_version="v2"`）核心升级

V2 已将 [`idea2.md`](./idea2.md) 中的 Batch-1 与核心算法升级全部工程落地，并通过端到端 3-Epoch 试跑验收（[`reports/pilot_v2_fold_summary.json`](./reports/pilot_v2_fold_summary.json)、[`reports/pilot_v2_shader_summary.json`](./reports/pilot_v2_shader_summary.json)）：

#### 1. 五档端侧模型矩阵（`540p → 1080p, ×2`；架构同时支持 `720p → 1080p, ×1.5`）

| 模型档位 | 空间配置 (`unshuffle / ch / body / shuffle`) | 部署参数量 (`deploy`) | 单帧计算量 (`540p→1080p`) | FP16 着色器包体 (`.bin`) |
| :--- | :--- | :---: | :---: | :---: |
| **`client_L_540p_noprior`** | `2× / 16ch / 4 blocks / 4×` | `12.53K` | `1.568 GMACs` | `26.22 KB` |
| **`client_L_540p_prior`** | `2× / 16ch / 4 blocks / 4×` + 5D 先验 | `16.67K`（烘焙后等效静态核） | `1.568 GMACs` | `34.68 KB` |
| **`client_S_540p_noprior`** | `2× / 28ch / 5 blocks / 4×` | `41.12K` | `5.225 GMACs` | `82.35 KB` |
| **`client_S_540p_prior`** | `2× / 28ch / 5 blocks / 4×` + 5D 先验 | `49.66K`（烘焙后等效静态核） | `5.225 GMACs` | `99.41 KB` |
| **`client_P_540p_prior`** | `1× / 32ch / 6 blocks / 2×` + 5D 先验 | `70.58K`（烘焙后等效静态核） | `29.412 GMACs` | `140.55 KB` |

#### 2. 零推理开销微架构升级（[`research_core/client_archs/models.py`](./research_core/client_archs/models.py)）
- **五分支串并联重参数化 `SeqECBRepConv2d` 全层覆盖**：同时覆盖 `head`、所有 `body` 块（解锁 `Client-L` 全层重参数化）与 `tail`（`zero_init_out=True` 且禁用恒等跳跃）；包含标准 `3×3`、`1×1 → 3×3` 串联扩维收缩（`expand_ratio=2`）、`1×1`、`1×1 → 固定 Sobel-X/Y` 宏块边界方向支路及 `Identity + Laplacian` 支路。训练期在卷积核空间融合前向降低 ~6× 激活显存，部署时精确代数折叠为单层 `Conv2d(3×3)`（试点折叠最大绝对误差 `0.0`）。
- **Catmull-Rom `bicubic` 残差底座 + 逐通道 `PReLU`**：全局跳跃插值由 `bilinear` 升级为 `bicubic`，全层激活由固定 `LeakyReLU(0.1)` 升级为逐通道可学习 `nn.PReLU(channels, init=0.1)`。
- **模 8 宏块物理网格相位偏置（`phase_bias`）**：首层注入周期 `phase_period = 8 // unshuffle_factor`（270p 空间为 `4×4×C`，540p 空间为 `8×8×C`）的可学习周期偏置，配合训练裁剪 `step = 8` 坐标对齐，精准区分宏块接缝伪影与块内真实边缘。
- **无碰撞 5D 分片先验 + CPU 预折叠（`bake_segment_prior`）**：
  - 5D 先验向量定义于 [`research_core/dataset.py`](./research_core/dataset.py) `encode_stream_prior_5d()`：
    `[qp_norm, codec_id, is_live_vbv, log_bpp_norm, has_prior]`（Dropout 时置 `[0.0, 0.0, 0.0, log_bpp_norm, 0.0]`，避免与真实样本碰撞）。
  - `PreFoldablePriorModulator` 预测 `head` 与所有 `body` 层的仿射参数 `(\gamma_l, \beta_l)`；在 2 秒分片切换时于 CPU 调用 `bake_segment_prior()` 预先折叠进各层 `Conv3x3` 权重、偏置与 `phase_bias`（验证误差 `5.96e-8 < 1e-5`），端侧着色器实现 **`0.00` FiLM MACs/frame**。

#### 3. 损失函数、三阶段数据课程与半精度鲁棒性
- **损失组合（[`research_core/losses_distill/losses.py`](./research_core/losses_distill/losses.py)）**：
  - **Phase A（前 ~30% Epoch，默认 `Ep 1–44`）**：`CharbonnierLoss + 0.05 * FFTFreqLoss + 0.35 * WaveletHFDistillLoss`（`2×2` Haar 小波高频子带 `LH/HL/HH` 置信蒸馏，`ll_weight=0.15, hf_weight=1.0`）。
  - **Phase B（~30%–88% Epoch，默认 `Ep 45–131`）**：叠加 `0.10 * AsymmetricAntiHaloEdgeLoss`（对超越真值梯度的过冲施加 `2.0×` 惩罚，对齐 VMAF-NEG ADM2）、`0.06 * MultiScaleStructureLoss`（Strict-FP32 3 尺度 `1 - MS-SSIM_Y`）、`0.25 * MultiHopTemporalLoss`（`T=5` 窗口 `dt=1` 与链式 `dt=2` 光流 Warp + 遮挡交集掩码 + 二阶运动加速度平滑）以及 `1e-5 * equivalent_kernel_l2_reg`。
  - **Phase C（最后 ~12% Epoch，默认 `Ep 132–150`）**：`lr_patch` 由 `192` 放大至 `256`（Batch 减半、步数翻倍）进行大视野微调；最后 ~5% 轮次（`Ep 143–150`）开启 `STE-FP16 QAT`（试点导出 `fp16_vs_fp32_psnr` 达 `62.82–62.89 dB`）；第 150 轮结束自动执行 **Dual-EMA Model Soup**（`decay=0.999` 与 `0.9997` 权重凸组合寻优）。
- **极速 GPU/RAM 常驻引擎（[`research_core/train_multi_client_gpu.py`](./research_core/train_multi_client_gpu.py)）**：
  - 全量训练 MP4 比特流常驻 Host RAM（`~20.6 GiB`）、全量紧凑 RAFT 光流常驻 GPU VRAM（`~37.7 GiB`）、全量 64 条 `T=5` 验证流常驻 GPU VRAM（`~9.0 GiB`），单次共享 `TA-Net`（`checkpoints/ta_540p_best.pt`）教师前向同时蒸馏全 5 档学生，`Client-P` 采用 `micro_bs=96`（Phase C `48`）高频步进；
  - 集成 70% 两候选梯度能量竞标裁剪、Phase B/C 难例流（`CRF >= 30` 或 `live`）`1.35×` 重要性采样与 `10%` BT.709 8-bit 往返微扰。

> 注：[`idea2.md`](./idea2.md) 中的 `Idea #006`（`UpperBoundMultiFrameNet` 已在 [`research_core/upper_bound/models.py`](./research_core/upper_bound/models.py) 就绪待离线重训）、`Idea #011/#017`（720p 全量开训与测试集重切/网格补点）以及 `Idea #012/#013/#016/#020`（4 域专家库、3D-LUT 查表支路、感知辅助教师、NVENC/SVT-AV1 退化扩充）列为下一波进阶扩展任务。

---

## 三、 目录结构

```text
video-chaofen/
├── abr_simulator/
│   └── simulate.py                  # Stage 7: 网络带宽 Trace 下 SR-Aware ABR 省流/卡顿仿真
├── archive/round1_150ep/            # V1 150 轮历史权重、日志与报告归档
├── checkpoints/                     # 教师权重 ta_540p_{best,latest}.pt 与 V2 学生双频原子断点
├── client_sdk/
│   ├── baselines/fsr1.py            # Lanczos3 与 FSR1 端侧对照基线
│   ├── pack_shader_weights.py       # Stage 6: 批量打包 <500KB FP16 .bin 着色器权重包
│   └── shaders/                     # 打包输出的 .bin 权重与 shader_pack_manifest.json
├── configs/encoding_grid.yaml       # VOD / Live VBV 多码率编码与 BT.709 色彩契约配置
├── dataset/                         # 本地紧凑数据集 (gt_compact/, encoded/, raft_flow/, y_cache/)
├── logs/                            # 无缓冲训练日志、*_metrics.csv、keepalive 心跳与流水线状态标记
├── manifests/                       # dataset_manifest.json / encoded_streams.jsonl / streams.jsonl / dedup_audit.json
├── outputs/exported/                # Stage 5 折叠并校验后的 *_deploy.pt
├── reports/                         # 评测、BD-rate、Badcase、ABR 仿真与 SenderOpt Pareto 报告
├── research_core/
│   ├── client_archs/models.py       # V1/V2 ClientSRNet, SeqECBRepConv2d, PreFoldablePriorModulator, YGuidedChromaHead
│   ├── compact_storage.py           # 短 GOP MP4 解码、compact_int8_v1 RAFT 编解码与 /dev/shm 池管理
│   ├── dataset.py                   # CodecSRClipDataset & 5D 无碰撞先验 encode_stream_prior_5d
│   ├── export/                      # fold_and_verify.py & pack_shader_weights.py 核心逻辑
│   ├── fold_and_verify.py           # Stage 5: Rep 参数折叠、CPU 先验烘焙校验 (<1e-5) 与 FP16 对齐校验
│   ├── losses_distill/losses.py     # Charbonnier, FFT, WaveletHFDistill, AsymmetricAntiHaloEdge, FP32 MS-SSIM, MultiHopTemporal
│   ├── sender_opt/search_shared_recipe.py  # Idea #010: 双群体零劣化共享 CDN 编码配方寻优
│   ├── train_multi_client_gpu.py    # Stage 4 V2 主引擎：共享 TA-Net + RAM/VRAM 常驻 5 学生联合蒸馏
│   ├── train_ta.py                  # Stage 3: TA-Net 540p/720p 教师训练
│   └── upper_bound/models.py        # TANet & UpperBoundMultiFrameNet (RAFT 双向多帧上限网)
├── scripts/
│   ├── auto_full_pipeline.py        # 全自动编排器 (Gate 检查 -> Stage 1-3 幂等跳过 -> Stage 4 -> Stage 5-7 -> Git/云盘收官)
│   ├── launch_formal_stage4_mps.sh  # Stage 4 V2 联合蒸馏启动脚本（支持 --legacy-mps 回退）
│   ├── data_governance/             # 数据集下载、入库、去重、分片打包守护进程与恢复对账 reconcile_restored_dataset.py
│   ├── eval_protocol/               # 64 流全指标 PCHIP BD-rate、VMAF-NEG 与 Badcase 审计脚本
│   └── offline_raft/precompute_raft.py  # 离线 RAFT 光流与遮挡掩码预计算
├── src/
│   ├── gdrive_sync.py               # 第 1 层原子文件写入与 Google Drive 同步库（默认指向 video-chaofen）
│   └── keepalive.py                 # 45s 后台看门狗、空载子进程 GPU 短脉冲与 23.5h 预同步
├── tools/                           # vmaf 二进制与 vmaf_v0.6.1 / vmaf_v0.6.1neg 模型文件
├── colab_sync.sh                    # 云盘恢复、同步、30s 守护进程、状态/校验命令入口
├── colab_keepalive.ipynb            # VS Code / Jupyter k=0 -> k=1 保活笔记本
├── resume_on_new_instance.sh        # 新 Colab 实例单命令恢复与自动开跑入口
├── jiaojie.md / idea2.md / COLAB_OPS.md / agent-colab.md
└── README.md
```

---

## 四、 快速开始与全流程命令（Stage 1–7）

### 4.1 新实例一键恢复并启动 V2 全自动流水线

在 Colab 挂载 Google Drive（`/content/drive` 或 `/content/gdrive`）后执行：

```bash
# 全自动恢复工作区、4 并发解压 46 个数据集分片、对账清单并拉起 Stage 4 -> Stage 5-7 全流程
bash /content/gdrive/MyDrive/colab/video-chaofen/resume_on_new_instance.sh

# 若仅恢复环境与数据、暂不自动启动流水线：
bash /content/gdrive/MyDrive/colab/video-chaofen/resume_on_new_instance.sh --restore-only
```

### 4.2 分阶段手动运行命令

```bash
cd /root/workspace/video-chaofen
export PYTHONPATH=/root/workspace/video-chaofen

# Stage 4: 启动 V2 一师五生共享教师联合蒸馏（150 Epochs，默认 L:prior,L:noprior,S:noprior,S:prior,P:prior）
bash scripts/launch_formal_stage4_mps.sh

# Stage 5: 参数重参数化折叠、CPU 5D 先验烘焙等价性校验 (<1e-5) 与 FP16 对齐检查
python3 -u research_core/fold_and_verify.py

# Stage 5 (可选扩展): 发射端双群体零劣化共享编码配方 Pareto 搜索
python3 -u research_core/sender_opt/search_shared_recipe.py --out reports/sender_opt_pareto.json

# Stage 6: 打包端侧 <500KB FP16 着色器权重二进制文件 (.bin)
python3 -u client_sdk/pack_shader_weights.py

# Stage 7: 64 条 540p 验证流全指标 PCHIP BD-rate、Badcase 审计与标定 ABR 阶梯导出
python3 -u scripts/eval_protocol/eval_models_bdrate_and_badcases.py \
    --report-out reports/round2_v2_badcase_and_bdrate.json \
    --ladder-out reports/empirical_sr_ladder.json

# Stage 7: 基于实测标定阶梯运行 SR-Aware ABR 网络 Trace 仿真
python3 -u abr_simulator/simulate.py
```

---

## 五、 监控、保活与云盘 / Git 运维规范

### 5.1 实时状态与日志监控

```bash
cd /root/workspace/video-chaofen
bash colab_sync.sh --status                                # 查看同步/保活守护进程、Pipeline、Git HEAD 与心跳
tail -f logs/formal_client_shared_gpu_540p.log             # 查看 Stage 4 V2 实时训练与验证指标
tail -f logs/auto_pipeline.log                             # 查看总控流水线阶段推进状态
nvidia-smi                                                 # 查看 GPU 显存与算力利用率
```

### 5.2 四层防断连保活与 Git 协同
- **Jupyter 控制面保活（无头 SSH 必看）**：若通过纯 SSH / VS Code 接入且 `colab_sync.sh --status` 显示 `jupyter=k=0,c=0`，请打开 [`colab_keepalive.ipynb`](./colab_keepalive.ipynb) 并选择 **Existing Jupyter Server → `http://172.28.0.12:9000` → Python 3** 运行以保持 `kernels=1`，避免 ~2 小时闲置回收（详见 [`COLAB_OPS.md`](./COLAB_OPS.md) 与 [`agent-colab.md`](./agent-colab.md) 经验 10）。
- **三层云盘持久化**：`src/gdrive_sync.py`（步内每 `25` 步 / `120s` 与每轮结束原子同步）、`colab_sync.sh` 30s 增量 `rsync` 守护进程（同时每 5 分钟刷新 `git_repo_backup.tar.gz`），以及 `compact_shard_sync_daemon.py` 分片归档。
- **Git 提交规范**：代码、配置与报告变更均应在本地 `git commit` 后运行 `bash colab_sync.sh --sync` 将 `.git` 与 `git_repo_backup.tar.gz` 原子同步至 Google Drive；Stage 5–7 收官时 `scripts/auto_full_pipeline.py` 也会自动提交导出产物与评测报告。
