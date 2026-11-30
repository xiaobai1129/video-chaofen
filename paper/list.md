# CodecSR-Client 论文待补实验清单（list.md）

> [!IMPORTANT]
> **2026-11-28 收官更新**：本清单对应的全部核心论文补充实验已按“零重训/仅推理”方案（详见 [`../补实验清单_仅推理.md`](../补实验清单_仅推理.md)）完成 **`EXP-INF-01` ～ `EXP-INF-10` 10 / 10 全量收官**，所有报告统一存放在 [`../reports/paper_inf/`](../reports/paper_inf/)，核心数字汇总见 [`../README.md`](../README.md) §3。下方保留早期规划存档供对照。

> **本文件是唯一的实验执行清单**：每一项都写明「为什么做 → 改哪些代码 → 怎么跑 → 产出放哪 → 怎样算完成 → GPU 时长」，按顺序逐项完成并勾选即可。
> 综述、论文框架与现有结果盘点见 [`paper_survey_outline.md`](./paper_survey_outline.md)。
> 当前代码基准：`main @ 77bc9b1`（**2026-11-21 工程结项**：V3.5 正式 7 阶段全量流水线已跑完，权重 SHA256 已冻结，UVG 6 段多 CRF 盲测已出分，最终数字见 [`../README.md`](../README.md) §1）。
> 结项状态：Stage C / D ✅；Stage H 仅完成 UVG 6 段的初版盲测（H2 子集）；Stage I 在 Val 实测阶梯上完成初版；**Stage B / E / F / G / J 未执行**，留给论文阶段继续。
>
> 状态图例：`[ ]` 未开始 · `[~]` 进行中 · `[x]` 完成 · `[-]` 放弃（注明原因）

---

## 0. 已确定的边界与决策

| 项目 | 决策 |
| :--- | :--- |
| **V3 改进** | **已全量实现并启动正式全量训练**（`idea3.md` `#301–#320`）；现阶段主要补齐外部冻结 Test、同算力 SOTA 对比与核心消融实验 |
| **实验形式** | **只做数据集训练 + 离线仿真**；不做真机测试、不做主观实验、不采集任何自有视频 |
| **数据** | 只使用公开数据集（现有 Train + `v3_supplement` / Val / 外部公开测试序列） |
| **算力** | **单台 RTX PRO 6000 96GB**（可按 [`pro6000-2.md`](../pro6000-2.md) 视情况开第 2 台实例并行分担 Stage B/E/F）；CPU 编码与统计分析可并行 |
| **目标期刊** | **冲刺一区：IEEE TCSVT**（方法 + 编码系统 + 离线评测均衡）；**黄金二区备选：IEEE TBC / IEEE TCE / ACM TOMM** |
| **BD-rate 网格端点** | **补**：Val 与 Test 统一增加 540p/720p/1080p 的 `CRF 18`，1080p 额外增加 `CRF 42`（扩大与原生 1080p 的共同质量区间，消除 x265 组合"有效区间过窄 / 无效"的问题，审稿更稳） |
| **替代真机的证据** | 端侧可部署性用**真实着色器执行 + 解析与仿真**证明：参数量 / GMACs / FP16+INT8 包体 / 每帧特征读写量 / 算子兼容性 / **真实无头 OpenGL ES 3.2 `.comp` 着色器编译执行对齐（`> 73 dB`）** / 基于公开 GPU 规格的 Roofline 延迟估算（论文中明确写"估算"） |
| **替代主观实验的证据** | 增补客观感知与时域指标：`LPIPS`、`DISTS`、`VMAF-Phone`、`MS-SSIM`、`tOF / tLP`，与现有 `VMAF-NEG / PSNR-Y / E_temporal / halo` 一起报告 |

> ⚠️ **论文措辞约束**：没有真机数据，就不能写"在手机上实测 X ms"。统一写成"满足移动端着色器部署约束（纯 3×3 卷积链、FP16、< 500 KB），按公开 GPU 规格估算单帧延迟约 X ms"，并在 Limitations 中说明真机验证留作工作。

---

## 1. 统一约定（所有条目都遵守）

| 项目 | 约定 |
| :--- | :--- |
| 数据划分 | 按 `source_content_id` 隔离；**Test 只在 H2 跑一次**，之前所有选模、调参只看 Val |
| 训练协议 | **Full**：150 Epoch（V3：Phase B 起 Ep 45、Phase C 起 Ep 128、QAT 最后 12 轮）；**Short**：60 Epoch（Phase B 起 Ep 18、Phase C 起 Ep 51、QAT 最后 5 轮），用于论文消融 |
| 随机种子 | **务实精简方案（与 TCSVT / CAVSR / ECBSR 惯例一致）**：主结果与核心 SOTA / 消融统一采用 **确定性单种子（`seed=0`）**；统计显著性通过在 **≥ 24 段冻结 Test × 16+ 编码流（~380+ 流）上执行逐流配对 Wilcoxon 符号秩检验（Holm 校正）与 10,000 次内容块 Bootstrap 95% CI** 给出（若审稿需要可对主表补第 2/3 seed） |
| 评测帧数 | 快筛可用 `--max-frames 30`；论文出分（Val 终版 + Test）用全部帧（每段 120 帧） |
| 主指标 | BD-rate(VMAF-NEG) 与 BD-rate(PSNR-Y)（vs Lanczos / vs FSR1 / vs 原生 1080p），PCHIP + 共同质量区间、不外推；辅以 VMAF、PSNR-Y、`E_temporal`、halo、LPIPS、DISTS、VMAF-Phone、tOF/tLP |
| 结果目录 | `reports/paper/<条目编号>/`：`summary.json` + 逐流 `records.csv` + `cmd.txt`（运行命令）+ git commit hash |
| checkpoint | `checkpoints/paper/<条目编号>/<tier>_<res>_<prior>__<variant>__s<seed>_{best,latest}.pt` |
| 日志 | `logs/paper/<条目编号>/` |
| Git | 每个条目的代码改动单独提交，前缀 `paper(<编号>):` |

---

## 2. 单卡执行顺序与 GPU 预算

```mermaid
flowchart LR
    A["Stage A<br/>基础设施"] --> B["Stage B<br/>测试集与编码网格"]
    A --> C["Stage C<br/>V3 实现与快筛"]
    C --> D["Stage D<br/>最终方法全量训练"]
    C --> F["Stage F<br/>消融"]
    A --> E["Stage E<br/>SOTA 基线"]
    B --> H["Stage H<br/>Test 终局出分"]
    D --> H
    E --> H
    F --> H
    D --> G["Stage G<br/>部署可行性仿真"]
    H --> I["Stage I<br/>ABR 仿真"]
    H --> J["Stage J<br/>图表与写作"]
    G --> J
    I --> J
```

**当前 V3 全量完成后，待补 GPU 串行队列（精简版，约 `80 ~ 95` GPU 小时 ≈ 3.5–4 个 GPU 日）**：

| 顺序 | 条目 | GPU 小时（估） | 说明与同期可并行的 CPU 工作 |
| :---: | :--- | :---: | :--- |
| 0 | **当前 V3 正式 7 阶段全量（`C1–C9`, `D1/D2` 1 seed, `X1–X3`）** | `~42–48` *(运行中 🔄)* | 已涵括 `T=7` 双向多帧上限教师（兼作多帧上限对照）、`540p`/`720p` V3 全模型、双倍率色度、`sender_opt`、`hot_vod` 与三桶 ABR |
| 1 | A 系列变体/指标基础设施 + Val 复现 | `~2` | B1 下载整理公开 Test 序列（≥ 24 段） |
| 2 | B2/B3 Test 网格编码、光流与基线 RD | `~3` | 48 vCPU 编码 Test 与 Val 新增 `CRF 18 / 42` 端点 |
| 3 | E 核心同算力 SOTA 基线（`ESPCN / FSRCNN / ECBSR / RLFN / SPAN`, R1 主对比 + S 档 R0） | `~28–36` | `UpperBoundMultiFrameNet (T=7)` 直接担任多帧离线上限对照，无需重训 `BasicVSR++` |
| 4 | F 核心消融矩阵（Short 60-Ep 一师多生单种子 + 推理先验扰动 F10） | `~28–32` | 骨干 / 先验粒度 / 损失 / QAT 一次同批对比；I 仿真器按 Test 实测分桶 |
| 5 | G 部署分析（G1 读写量 + G3 Roofline 延迟估算）+ H 冻结 Test 出分与 H5 泛化 | `~18` | H4 Wilcoxon/Bootstrap 统计检验、J 图表与 LaTeX 写作 |
| | **V3 跑完后剩余必做合计** | **~80–95 h** | 较原 220–275h 路线省下 >60% 重复训练（若双机并行 Stage B/E/F 可进一步缩短至 2 天内） |

---

## Stage A：基础设施（P0）

- [ ] **A1 训练随机种子**
  - **为什么**：主结果与消融需要多 seed 均值 ± 标准差；现有训练脚本没有 seed 参数。
  - **改动**：`research_core/train_multi_client_gpu.py` 新增 `--seed`，统一设置 `random / numpy / torch / cuda` 及数据采样 RNG；checkpoint 写入 `seed`。
  - **验收**：同 seed 跑 2 Epoch，loss 曲线差异 < 1e-3（记录 cudnn 非确定性带来的残差）。

- [ ] **A2 学生变体语法（一次运行同时训练多个变体）**
  - **为什么**：快筛、消融、SOTA 对比都依赖"一师多生赛马"降低单卡成本和对比方差。
  - **改动**：
    - `train_multi_client_gpu.py`：`parse_student_specs()`（约 L145）支持 `<tier>:<prior|noprior>[:key=val;key=val]`；`StudentSlot` 增加 `variant` 与逐学生 `loss_cfg`；checkpoint 写入 `variant`；新增 `--config <yaml>` 读取方法级开关；
    - `research_core/client_archs/models.py`：`ClientSRNet.__init__` / `build_client_model()` 增加可选参数，默认值保持 V2 行为（旧 checkpoint 兼容）；
    - `research_core/fold_and_verify.py`：不可折叠变体（`prior=film_post`、非 ours 基线）跳过折叠并标注 `foldable=false`；
    - `scripts/eval_protocol/eval_models_bdrate_and_badcases.py`：`instantiate_model_from_ckpt()` 读取 `variant` 重建模型。
  - **需支持的键**：

    | 键 | 取值（默认加粗） | 用途 |
    | :--- | :--- | :--- |
    | `rep` | `plain` / `repvgg` / `ecb` / **`seqecb`** | 骨干消融 |
    | `pb` | `0` / `8` / `16`（V3 定型后的默认值） | 相位偏置消融 |
    | `base` | `bilinear` / **`bicubic`** | 底座消融 |
    | `act` | `lrelu` / **`prelu`** | 激活消融 |
    | `space` | **`unshuffle`** / `direct` | 空间折叠消融 |
    | `prior` | `none` / `qp` / `qp_codec` / `full5d` / **`full7d`** / `film_post` | 先验消融（`full7d` 为 V3 #303） |
    | `basis` | `0` / **`4`** | HyperBasis 核基底数（V3 #303） |
    | `clamp` | `0` / **`1`** | QP 自适应软钳位（V3 #304） |
    | `skip` | `0` / **`1`** | 长跳跃（V3 #305） |
    | `pdrop` | `0` / **`0.15`** / `0.3` | 先验 Dropout |
    | `distill` | `gt` / `pixel` / **`wavelet`** / `wavelet+feat` | 蒸馏方式（`feat` 为 V3 #308 特征蒸馏） |
    | `loss` | 去除项列表：`-fft` `-halo` `-ssim` `-vifneg` `-noreg` `-temp`；`temp=dt1` / `temp=dt12` | 损失消融 |
    | `phc` / `qat` / `soup` | `0` / **`1`** | 训练策略消融 |
    | `arch` | **`ours`** / `espcn` / `fsrcnn` / `ecbsr` / `rlfn` / `span` / `imdn` / `bicubicpp` | SOTA 基线 |
    | `w` / `d` | 整数 | 基线宽度 / 深度（iso-MACs） |
  - **验收**：`scripts/test_infra_and_models.py` 新增单测——默认变体与 V2 checkpoint 输出逐像素一致；每种 `rep`/`basis` 折叠误差 < 1e-5；每个变体 `count_params_and_macs()` 正确。

- [ ] **A3 评测脚本扩展**
  - **为什么**：现有评测只支持 Val（约 L353 写死 `split == "val"`）、默认截 30 帧、只看整目录 checkpoint，且缺少论文需要的逐流记录和额外指标。
  - **改动**（`scripts/eval_protocol/eval_models_bdrate_and_badcases.py` 与 `metrics.py`）：
    - `--split {val,test}`、`--max-frames 0`（全部帧）、`--ckpt-glob`、`--records-out`（逐流 CSV）；
    - `--prior-perturb {none,missing,qp+3,qp-3,qp+6,qp-6,codec_flip,mode_flip}`（F 系列推理期鲁棒性）；
    - BD-rate 同时输出 PCHIP 与 Akima 结果、有效共同区间对数；
    - 新增指标：`LPIPS`（AlexNet，Y 复制为 3 通道）、`DISTS`、`MS-SSIM`、`VMAF-Phone`（libvmaf `phone_model`）、`tOF / tLP`（TecoGAN 定义）。
  - **验收**：V2 checkpoint 在 Val、`--max-frames 30` 下复现 `reports/round2_v2_badcase_and_bdrate.json`（误差 < 0.01）。**此阶段不在 Test 上评测任何模型**，只用随机初始化模型冒烟 Test 数据通路。

- [ ] **A4 基线评测脚本支持 Test**
  - **改动**：`scripts/eval_protocol/eval_baselines.py` 增加 `--split test`，生成 Test 的 Lanczos / FSR1 / 原生 1080p RD 数据（`load_native_1080p_rd()` 依赖它）；同样输出 A3 新增指标。

- [ ] **A5 论文结果脚本骨架**（`paper/scripts/`）
  - `collect_results.py`（汇总 `reports/paper/**/summary.json` → `paper/results/all_results.csv`）、`make_tables.py`（LaTeX 表 → `paper/tables/`）、`make_figures.py`（RD 曲线 / Pareto / 分组柱状图 / ABR 图 → `paper/figures/`）、`stats_tests.py`（见 H4）。
  - **验收**：用 V2 现有报告生成一版 Val 主表与分组柱状图草稿。

**Stage A GPU**：~2 h。

---

## Stage B：测试集扩充与统一编码网格（P0）

- [ ] **B1 公开外部测试序列入库**
  - **为什么**：现有 Test 只有 8 段（UVG 6 + Xiph 2），内容单一，且没有屏幕内容；审稿人会质疑测试规模。
  - **候选（全部公开、从未进入本仓库训练）**：

    | 来源 | 序列 | 数量 |
    | :--- | :--- | :---: |
    | UVG（已有） | Beauty, Bosphorus, HoneyBee, Jockey, ShakeNDry, YachtRide | 6 |
    | UVG（新增） | ReadySteadyGo, CityAlley, FlowerFocus, FlowerKids, FlowerPan, Lips, RaceNight, RiverBank, SunBath, Twilight | ≤ 10 |
    | Xiph（已有） | in_to_tree, old_town_cross | 2 |
    | HEVC CTC Class B | Kimono, ParkScene, Cactus, BasketballDrive, BQTerrace | 5 |
    | JCT-VC SCC 公开测试序列（1080p 屏幕内容） | 选 3–4 段（桌面 / 网页 / 控制台 / 地图类） | 3–4 |

  - **规则**：MCL-JCV 已在 train，**不得**进 Test；不使用任何自采视频；统一转为 `1920×1080 yuv420p 8-bit`，截取 120 帧，保持原生帧率。
  - **改动 / 运行**：更新 `manifests/dataset_manifest.json`（`split="test"`，填 `source_dataset / license_type / native_fps / perceptual_hash_keyframes`）；运行 `scripts/data_governance/build_manifest_and_dedup.py` 对 train + val 去重。
  - **产出**：`manifests/dedup_audit_test_v2.json`。
  - **验收**：`flagged_count = 0`（被标记的序列直接剔除）；Test ≥ 24 段。

- [ ] **B2 统一编码网格（含 CRF 18 / 42 端点）**
  - **网格**：`{540p, 720p, 1080p} × {libx264, libx265}` × VOD `CRF {18, 22, 26, 30, 34, 38}`（1080p 额外 `CRF 42`）+ Live VBV `CRF {26, 32, 36}`。
  - **改动**：
    - `configs/encoding_grid.yaml`：VOD `crfs` 加 18，新增 `extra_crfs_1080p: [42]`；
    - `scripts/data_governance/encode_multimode.py`：新增 `--splits`（当前约 L201 跳过 test，需可选开启）、读取 yaml 中的 CRF 列表（当前 L196–L197 写死）。
  - **运行**：对 **Val 与 Test** 全部段按新网格编码（Val 只需补新增 CRF 档）。
  - **验收**：每条码流解码帧数、PTS 与源一致；BT.709 / TV range 日志核验通过。
  - **注意**：Val 网格变化后，V2 的 Val 数字需在新网格下重算一次（A3 完成后执行），作为后续所有对比的统一基准。

- [ ] **B3 Test 缓存、光流与基线 RD**
  - 生成 Test 的 GT / LR Y 缓存（`dataset/y_cache/`）、`scripts/offline_raft/precompute_raft.py` 预计算 Test 光流与遮挡掩码（用于 `E_temporal`）；
  - 运行 A4：`eval_baselines.py --split test`（只涉及 Lanczos / FSR1 / 原生 1080p，允许提前跑）。
  - **产出**：`reports/paper/B3/test_baselines_rd.csv`。

**Stage B GPU**：~3 h（RAFT + 基线 VMAF）；CPU 编码约 8–12 h（48 vCPU）。

---

## Stage C：V3 方法实现（已合入主干 ✅）

> **进度说明**：`C1–C9` 已全部合入 `arch_version="v3"` 主干并通过全流程试点与无头 GLES 3.2 验证（`reports/pilot_v3/`）；原 `C.2` 快筛由当前运行中的 V3 全量一次到位替代，对应消融验证并入 **Stage F**。

### C.1 实现清单（按 `idea3.md` 编号）

- [x] **C1 训练稳定性与真 FP16 QAT（`#301`、`#312.1`、`#313`、`#314`）** —— 已实现于 `models.py` / `train_multi_client_gpu.py` / `losses.py`
  - `models.py`：`expand_1x1` 权重 Frobenius 归一化；`_compute_equivalent_weight_bias()` 外包 `autocast(enabled=False)` 强制 FP32；
  - `train_multi_client_gpu.py`：等效核 L2 正则全阶段开启；`AdaptiveSpikeGuard` 50 步 Z-score 跳步；全层 STE-FP16 QAT；`AdamW(fused=True)` + `torch.compile`；Phase C 学习率微重启 `8e-5 → 2e-6`、主保真项 `Charbonnier → L2`、独立 `ema_qat (0.992)`；`baked-FP16` 多指标效用分选模与 Top-5 Pareto Soup；
  - `losses.py`：`LaplacianGatedAntiHaloEdgeLoss`（仅振铃区 2× 惩罚）与光度门控 `MultiHopTemporalLoss`。

- [x] **C2 训练数据重平衡（`#302`）** —— **Stage 1 已跑完 ✅（`c7616ca`）**
  - `research_core/dataset.py` 与 `train_multi_client_gpu.py`：按 `(codec, mode, crf_bucket)` 逆频次温度平衡采样 `compute_stratified_stream_weights()`；
  - `scripts/data_governance/build_v3_supplement.py`：已仅针对 `split="train"` 生成 `4,180` 条增补流（200 段 `CRF 18–40` + `720p HEVC Live`/`x264 CRF 32` + 80 段独立矢量弹幕/UI 合成 `dedup=PASS` + 60 段 `NVENC`/二压 UGC/ISP 噪点），已归档云盘 `v3_supplement.tar`（`6,205.5 MB`）。

- [x] **C3 7D 先验 + K=4 HyperBasis 核基底（`#303`）** —— 已实现并校验通过 ✅
  - `research_core/dataset.py`：`encode_stream_prior_7d()`（含 `rd_complexity` 与 `is_screen_content`）；
  - `models.py`：`HyperBasisConv3x3` + `V3HyperPriorModulator` + 正交惩罚 + 独立参数组 + `bake_segment_prior()`；
  - `fold_and_verify.py` / `pack_shader_weights.py`：10 模型全校验 `fold=0.0`、`bake<1e-6`、`.bin 36–407 KB < 420 KB`。

- [x] **C4 QP 自适应软信任域防振铃钳位（`#304`）** —— 已实现于 `QPAdaptiveTrustClamp` ✅
  - `models.py`：以 LR 局部 3×3 极值加先验驱动 `δ(p)` 做软信任域钳位，部署期 CPU 预计算 `baked_delta`。

- [x] **C5 零开销微架构（`#305`）** —— 已实现于 `ClientSRNet(arch_version="v3")` ✅
  - `models.py`：L/S 档无参长跳跃 `feat + skip_alpha·f_head + skip_beta·f_mid`；Mod-16 周期相位偏置 + D4 对称群；`Client-P` 双尺度沙漏拓扑（`540p: 23.91 GMACs`, `720p: 23.86 GMACs`）。

- [x] **C6 对齐 VMAF-NEG 的损失（`#307`）** —— 已实现于 `losses.py` ✅
  - `DifferentiableVIFNegLoss`（Strict-FP32 4 尺度 `g ≤ 1.0`）、`PhaseAwareFFTLoss`、QP 门控 `w_perc(QP)`、`BicubicNonRegressionMarginLoss`。

- [~] **C7 多帧上限教师与特征蒸馏（`#308`）** —— **代码已落地，`UB-540p` 正在 Stage 2 正式训练中 🔄**
  - `research_core/upper_bound/models.py`：`invert_flow_soft_splat()` 修复反向光流坐标错位；`UpperBoundMultiFrameNet` 接入 `frame_rel_bits` 与 7D 先验，`T=7`；`FeatureProjectorDistillLoss` `1×1` 特征投影蒸馏；
  - 兼作论文 Stage E 的同数据"多帧离线上限"对照（替代 `E3 BasicVSR++`）。

- [x] **C8 时域 Δt=4 约束（`#309`）** —— 已实现于 `MultiHopTemporalLoss(hop4_weight=0.20)` ✅

- [x] **C9 720p 产线准备（`#310` 前半）** —— `models.py` ×1.5、`UpperBoundMultiFrameNet(1.5×)` 亚像素头与 `train_multi_client_gpu.py --res 720p` 均已就绪并纳入 V3 总控流水线 ✅

### C.2 快筛批次（[-] 已由 V3 全量直跑 + Stage F 消融吸收，节省 ~30 GPU h）

- [-] 原 `Q1–Q4` 短程快筛已合并进当前 V3 全量主训；各组件的贡献验证统一在 **Stage F（Short 60-Epoch 一师多生消融矩阵）** 一次完成。

---

## Stage D：最终方法全量训练（✅ 已完成，2026-11-21）

> 实际执行为 V3.5 的 120 epoch 黄金三阶段方案（见 [`../V35_RUNBOOK.md`](../V35_RUNBOOK.md)），以下 D1–D3 均已完成，结果见 `reports/v3/` 和 [`../README.md`](../README.md) §1。

- [x] **D1 540p → 1080p（×2）五档 V3 Full**（实际 120 epoch；`run_v3_graduation_pipeline.py --mode formal` Stage 3a 自动执行）
  - 学生：`L:prior, L:noprior, S:noprior, S:prior, P:prior`；教师：`checkpoints/v3/ub_540p_best.pt`（45 epoch，最佳 Val `29.870 dB`）；
  - 输出：`checkpoints/v3/client_*_540p_*_{best,latest}.pt`、`logs/v3/`。

- [x] **D2 720p → 1080p（×1.5）**（`run_v3_graduation_pipeline.py --mode formal` Stage 2b + 3b 自动执行）
  - 教师：`checkpoints/v3/ub_720p_best.pt`（`T=7` 多帧上限教师）；
  - 学生：`L:prior, L:noprior, S:noprior, S:prior, P:prior`，实际 120 epoch（教师 `ub_720p_best.pt` 最佳 Val `30.985 dB`），直接读取基础湖 + `v3_supplement` 补齐后的 `720p` 全谱流。

- [x] **D3 折叠、打包与 Val 终版评测**（`run_v3_graduation_pipeline.py --mode formal` Stage 5–7 自动执行）
  - `fold_and_verify.py` → `pack_shader_weights.py`（FP16 + INT8）→ `verify_compute_shader.py`（GLES 3.2）→ `eval_models_bdrate_and_badcases.py --baked-fp16`（540p & 720p），产出 `reports/v3/`。

---

## Stage E：同数据、同算力 SOTA 对比（P0）

- [ ] **E1 基线网络实现与 iso-MACs 配置**
  - 新建 `research_core/baselines_learned/{espcn,fsrcnn,ecbsr,rlfn,span,imdn,bicubicpp}.py`，统一接口 `forward(y_lr, prior=None) -> y_hr`，提供 `iso_macs_config(tier)`；通过 A2 的 `arch=` 接入训练引擎；
  - 配置（540×960 输入、×2；粗算，以 `count_params_and_macs()` 核验并调到目标 ±10%）：

    | 档位（目标 GMACs） | 基线与建议配置 | 粗算 GMACs | 可折叠为纯 3×3 链 |
    | :--- | :--- | :---: | :---: |
    | L（~1.6） | ESPCN-tiny（LR 空间 3×3：1→24→12→4）；ECBSR-M4C8 | ~1.7；~1.4 | 是；是 |
    | S（~5.2） | ESPCN-32（1→32→32→4）；ECBSR-M4C16；FSRCNN-s；RLFN-tiny；SPAN-tiny；Bicubic++ | ~5.5；~5.2；~5；~5；~5；~1–2 | 是；是；部分；否；否；是 |
    | P（~29） | ECBSR-M6C32（与我们 P 档同宽同深，SeqECB vs ECB 的干净对照）；RLFN；SPAN；IMDN-tiny | ~29.4；~29；~29；~29 | 是；否；否；否 |

- [ ] **E2 基线训练（Full 150 Epoch，1 seed，两套 recipe）**
  - **R0**：原论文式 L1/Charbonnier，无教师、无时域损失；**R1**：与 `final_method.yaml` 完全相同的损失 / 蒸馏 / 课程 / QAT；
  - 对比逻辑：`Ours + R1` vs `Baseline + R1` → 架构贡献；`Baseline + R1` vs `Baseline + R0` → 训练框架的通用增益（附加卖点）；
  - 批次：

    | 状态 | 批次 | 学生 | GPU（估） |
    | :---: | :--- | :--- | :---: |
    | [ ] | E2-L | ESPCN-tiny, ECBSR-M4C8 × {R0, R1} | ~6 h |
    | [ ] | E2-S1 | ESPCN-32, ECBSR-M4C16, FSRCNN-s × {R0, R1} | ~9 h |
    | [ ] | E2-S2 | RLFN-tiny, SPAN-tiny, Bicubic++ × {R0, R1} | ~9 h |
    | [ ] | E2-P1 | ECBSR-M6C32, RLFN × {R0, R1} | ~13 h |
    | [ ] | E2-P2 | SPAN, IMDN-tiny × {R0, R1} | ~13 h |

  - **注意**：R0 与 R1 损失不同，可借助 A2 的逐学生 `loss_cfg` 放在同一运行里；若显存不足则拆批。

- [ ] **E3 多帧离线上限（P1，可跳过）**
  - BasicVSR++（官方 / mmagic 实现，Y 通道，压缩数据重训，T=15）；新建 `research_core/baselines_learned/train_basicvsrpp.py` 读取同一 `streams.jsonl` 与 Y 缓存；~30 h。若跳过，用 C7 的多帧上限网 + TA-Net 作为上限对照。
  - CAVSR / COMISR：仅在论文中引用并说明不满足端侧约束，不复现。

- **产出**：`reports/paper/E/val_full.json`（Test 在 H2 统一出分）；每个基线附参数量、GMACs、包体、是否可部署为纯着色器。

---

## Stage F：系统化消融（P0）

- **协议**：主体 `Client-S:prior`，先验相关行同时跑 `Client-L:prior`；Short 协议 × 2 seeds（写成贡献点的行补第 3 seed）；每批第一个学生都是 **Full 模型**（`final_method.yaml`），以同批 Full 为参照计算 Δ，消除批次漂移；最终报 Test（H2），Val 放附录。

| 状态 | 批次 | 学生（均相对 Full 只改一项） | 回答的问题 | GPU（2 seeds） |
| :---: | :--- | :--- | :--- | :---: |
| [ ] | **F1 骨干** | Full / `rep=plain` / `rep=repvgg` / `rep=ecb` / `pb=0` / `pb=8` | SeqECB 新分支、相位偏置及周期 | ~6 h |
| [ ] | **F2 零开销结构** | Full / `base=bilinear` / `act=lrelu` / `space=direct` / `skip=0` / `clamp=0` | 底座、激活、空间折叠、长跳跃、软钳位 | ~6 h |
| [ ] | **F3 先验** | Full / `prior=none` / `prior=qp` / `prior=qp_codec` / `prior=full5d` / `basis=0`（+ 对应 L 档 3 个） | 先验维度、7D vs 5D、HyperBasis vs 标量仿射 | ~8 h |
| [ ] | **F4 先验形式与鲁棒训练** | Full / `prior=film_post` / `pdrop=0` / `pdrop=0.3` | 可折叠设计是否损失精度（并记录 film_post 每帧额外 MACs）；Dropout 必要性 | ~5 h |
| [ ] | **F5 蒸馏与损失 I** | Full / `distill=gt` / `distill=pixel` / `loss=-fft` / `loss=-halo` / `loss=-vifneg` | 蒸馏与频域/边缘/VIF-NEG 损失 | ~6 h |
| [ ] | **F6 损失 II 与训练策略** | Full / `loss=-noreg` / `loss=-temp` / `loss=temp=dt1` / `loss=temp=dt12` / `qat=0` | 保底损失、时域损失与多跳、QAT（另测导出 FP16 后掉点） | ~6 h |
| [ ] | **F7 训练策略 II** | Full / `phc=0` / `soup=0` /（若 C7 采用）`distill=wavelet` vs `wavelet+feat` | Phase C、Model Soup、特征蒸馏 | ~5 h |
| [ ] | **F8 第 3 seed** | 对写成贡献点的行补 seed 2 | 统计显著性 | ~12 h |
| [ ] | **F9 一师多生 vs 独立训练** | 5 个学生各自单独训练（Short，1 seed）vs 联合训练 1 次 | 精度是否一致、GPU 小时节省多少（效率贡献） | ~10 h |
| [ ] | **F10 推理期先验扰动（无需训练）** | Full 模型在 Val/Test 上跑 A3 `--prior-perturb` 全部选项 | 先验缺失 / 错配下的退化曲线 | ~2 h |

- **产出**：`reports/paper/F/ablation_summary.json` → 论文 Table IV（骨干）/ Table V（先验）/ Table VI（损失与训练）；每行报 PSNR-Y、VMAF-NEG、BD-rate(VMAF-NEG vs Lanczos)、`E_temporal`、halo、LPIPS、GMACs、包体，均值 ± std。
- **验收**：每个写成贡献点的组件，去掉后至少一个主指标显著变差（H4 配对检验 p < 0.05）；不显著的降级为实现细节。

**Stage F GPU**：~66 h。

---

## Stage G：端侧部署可行性仿真（P0，替代真机测试）

- [ ] **G1 解析复杂度表**
  - 新建 `paper/scripts/complexity_analysis.py`：对每个模型（我们的 L/S/P × 540p/720p、全部 SOTA 基线）计算参数量、GMACs、FP16 包体、**每帧特征图读写字节数**（逐层 `H×W×C×2B` 读 + 写 + 权重读取），以及**算子兼容性**（是否只含 Conv3x3 / PReLU / Add / PixelShuffle / PixelUnshuffle / Clamp / 纹理采样，可否单 pass 融合）；
  - FSR1（EASU+RCAS）按其公开着色器的每像素 ALU 与纹理采样次数折算，作为工业基线参照。
  - **产出**：`reports/paper/G/complexity.json` → 论文 Table I / 复杂度列。

- [x] **G2 真实 OpenGL ES 3.2 Compute Shader 无头校验 & 逐层 FP16 对齐**
  - **已落地超越原计划的真实执行校验**：`client_sdk/shaders/client_sr_v3.comp` + `client_sdk/verify_compute_shader.py` 通过 `libEGL.so.1 + libGLESv2.so.2` 编译真实 GLSL ES 3.2 Compute Shader 并在 SSBO 上执行，V3 10 模型均已实测与 PyTorch FP16 对齐 **`73.71–75.29 dB` PSNR**（`reports/pilot_v3/shader_verify.json`；正式 V3 权重将在 Stage 6a 自动复验至 `reports/v3/shader_verify.json`）；
  - 若需对比有无 QAT 的半精度漂移（F6 的 `qat=0`），可补充 `paper/scripts/fp16_shader_emulation.py` 在 Test 全帧上报告与 FP32 的质量差（验收：< 0.05 dB / 0.1 VMAF-NEG）。

- [ ] **G3 Roofline 延迟估算**
  - 用 G1 的 MACs 与读写字节，结合**公开 GPU 规格**（代表性移动 GPU 的 FP16 峰值吞吐与内存带宽，引用厂商或权威评测公开数据）计算 `t ≈ max(MACs×2 / (FLOPS_peak × η_c), Bytes / (BW × η_m))`，效率因子 `η` 取 30% / 50% / 70% 三档给出区间；
  - 同时在本机 RTX PRO 6000 上测 batch=1、FP16、540p→1080p 的 PyTorch（可选 TensorRT）推理耗时，作为**各模型相对速度**参考（不代表移动端绝对延迟）；
  - **产出**：`reports/paper/G/latency_estimate.json` → 论文"质量–估算延迟"Pareto 图；正文措辞统一为"估算"。

- [ ] **G4 CPU 分片先验折叠开销**
  - 在本机 CPU 单线程测 `bake_segment_prior()`（含 C3 HyperBasis 合成）每分片耗时，并按 FLOP 数折算到移动端 CPU 的量级；说明每 2s 一次、远低于帧预算。

**Stage G GPU**：~2 h。

---

## Stage H：冻结 Test 终局出分与统计（P0）

- [ ] **H1 冻结模型清单**：`paper/configs/frozen_models.json`（D1 / D2 / E / F 全部 checkpoint 路径 + sha256 + 配置），冻结后不再改动。

- [ ] **H2 Test 全帧一次性出分**
  ```bash
  python3 -u scripts/eval_protocol/eval_models_bdrate_and_badcases.py \
      --split test --res 540p --max-frames 0 \
      --ckpt-glob "checkpoints/paper/{D1,E,F}/*_best.pt" \
      --report-out reports/paper/H/test_540p.json \
      --records-out reports/paper/H/test_540p_records.csv
  # 720p：--res 720p，ckpt 取 D2
  ```
  - 产出主表（Table II）、SOTA 表（Table III）、消融表（Table IV–VI）的 Test 版本，以及按 codec / mode / CRF / 内容类型（自然、运动、暗场、屏幕）的分组结果。
  - **若 Test 与 Val 差异较大**：不得据此回头改方法，如实报告并在 Discussion 中分析。

- [ ] **H3 BD-rate 稳健性**：每对（内容 × codec × 分辨率）PCHIP 与 Akima 并列；报告有效共同区间对数 / 总对数，无效对单列不计均值；主表同时给均值与中位数。

- [ ] **H4 统计检验**（`paper/scripts/stats_tests.py`）
  - 多 seed 均值 ± std；
  - Ours vs 每个基线、Full vs 每个消融变体：逐流 ΔVMAF-NEG / ΔPSNR-Y 的 Wilcoxon 符号秩检验，Holm 校正；
  - 平均 BD-rate 按内容段 bootstrap 10,000 次给 95% CI。

- [ ] **H5 泛化与鲁棒性（只评测，不回流训练）**
  - 未见编码器：SVT-AV1（preset 8，5 档 CRF，码率区间与 x264 对齐）、NVENC H.264/HEVC（本机 RTX PRO 6000 编码，VBR 5 档）；SVT-AV1 的先验分别按"缺失（has_prior=0）"与"映射为 HEVC"两种方式报告；
  - 级联转码：1080p CRF 23 → 解码 → 540p 再编码；
  - 编码与评测只针对 Test 源片的 540p。
  - **产出**：`reports/paper/H/generalization.json`（附录或正文泛化表）。

**Stage H GPU**：~16 h（VMAF 是主要耗时，可多进程并行）。

---

## Stage I：内容分桶 × 设备分档 SR 感知 ABR 仿真（P0，纯离线仿真）

- [ ] **I1 等效质量表（全部来自 H2 的 Test 实测，禁止估算值）**
  - 每个 Test 段、每个分辨率（540p / 720p / 1080p）、每种端侧处理（Lanczos、FSR1、Ours-L/S/P）的码率–VMAF-NEG PCHIP 曲线；
  - 按分片 `log_bpp` + `segment_qp_mean`（即 `rd_complexity`）把 Test 段三分位划为 Easy / Medium / Hard；
  - 产出 `reports/paper/I/sr_ladder_bucketed.json`（桶 × 设备档 {none, L, S, P} × 档位 → 等效质量）。

- [ ] **I2 仿真器重构**（`abr_simulator/simulate.py`）
  - 分片级会话（2s 分片，按桶比例从 Test 段抽样；默认 Easy 35% / Medium 45% / Hard 20%，并做敏感性分析）；
  - **共享码率阶梯**（SR 与非 SR 用户共用同一阶梯，0% 缓存分裂）；
  - ABR 策略：Rate-based、BOLA、RobustMPC（必做），各自的 SR 感知版本（质量函数替换为等效质量表）+ 质量封顶策略（满足目标 VMAF-NEG 如 90 / 93 时选最低码率档）；
  - 公开带宽 Trace：FCC 宽带、Norway HSDPA（3G）、Lumos5G（5G）、Ghent 4G/LTE，每类 ≥ 100 条；
  - 设备分布情景：保守（L 50% / S 40% / P 10%）、中性（25 / 55 / 20）、乐观（10 / 50 / 40）、无 SR 对照；
  - QoE：`Σq − λ·rebuf − μ·Σ|Δq|`，`q` 用 VMAF-NEG，`λ, μ` 取 MPC 文献常用值并做敏感性分析。

- [ ] **I3 结果与漏斗**
  - 指标：会话下载字节、平均 / 最低 VMAF-NEG、卡顿率、切换次数、QoE；
  - 主结论形式："QoE 不劣化（配对检验）前提下，会话级下行字节节省 X%（95% CI）"；代入规划书 1.3 节覆盖率漏斗给出全站净节省区间；
  - 双群体论证：只改客户端选档、阶梯与编码不变，非 SR 用户画质不受影响；
  - **产出**：`reports/paper/I/abr_results.json` → Fig.7。

**Stage I**：纯 CPU，代码约 3 天，仿真数小时。

---

## Stage J：图表与写作

- [ ] **J1 图表**（脚本在 `paper/scripts/`，输出 `paper/figures/`、`paper/tables/`）

  | 图表 | 内容 | 数据 |
  | :--- | :--- | :--- |
  | Fig.1 | 系统总览（服务端编码 → Manifest 先验 → CDN → 硬解 → CPU 分片折叠 → 着色器） | 手绘（draw.io / TikZ） |
  | Fig.2 | SeqECB 训练态 → 部署态折叠；PFSP / HyperBasis 预折叠示意 | 手绘 |
  | Fig.3 | RD 曲线（VMAF-NEG / PSNR-Y vs kbps） | H2 |
  | Fig.4 | 质量 vs GMACs / 估算延迟 Pareto（含 SOTA） | E + G + H2 |
  | Fig.5 | 按 CRF / codec / mode / 内容的增益分解 | H2 |
  | Fig.6 | 时域 x-t 切片与帧差可视化 | H2 输出 |
  | Fig.7 | ABR：字节节省 vs QoE vs 卡顿 | I3 |
  | Fig.8 | 局部放大视觉对比（屏幕文字 halo、块效应、纹理各 1 例） | H2 输出 |
  | Fig.9 | 先验扰动鲁棒性曲线 | F10 |
  | Table I | 模型配置与复杂度（含特征读写量、包体） | G1 |
  | Table II | 主结果（540p / 720p，vs Lanczos / FSR1 / 1080p） | H2 |
  | Table III | 同算力 SOTA 对比（R0 / R1） | E + H2 |
  | Table IV–VI | 消融（骨干 / 先验 / 损失与训练） | F + H2 |
  | Table VII | FP16 仿真与估算延迟 | G2 + G3 |
  | Table VIII | 泛化（AV1 / NVENC / 级联） | H5 |

- [ ] **J2 LaTeX 初稿**（`paper/latex/`，`IEEEtran`）：Method → Experiments → Introduction / Related Work → Abstract / Conclusion。
- [ ] **J3 参考文献**：`paper/latex/refs.bib`，逐条在 DBLP / Google Scholar 核对，补充 2025–2026 年最新压缩视频超分与高效超分工作。
- [ ] **J4 审稿意见预演自查**
  - [ ] 是否在同算力、同数据下对比了最新轻量 SR（SPAN / RLFN / ECBSR 等）？
  - [ ] 没有真机数据时，端侧可部署性论证是否充分（算子兼容、FP16 仿真、Roofline 估算、措辞为"估算"）？Limitations 是否说明？
  - [ ] 先验从哪里来？真实系统能否拿到？先验缺失 / 错配时如何？
  - [ ] Test 是否从未用于调参？是否与训练集去重？
  - [ ] BD-rate 是否在共同区间内？是否报告无效对？
  - [ ] VMAF 是否可能被刷分？是否报告 halo、LPIPS / DISTS 与时域指标？
  - [ ] 带宽节省是否基于实测质量？是否考虑共享阶梯与非 SR 用户？
  - [ ] 消融是否有多 seed 与显著性检验？
  - [ ] 代码与模型是否开源？
- [ ] **J5 投稿 IEEE TCSVT**。

---

## P2 可选扩展（已纳入 V3 正式流水线或按需补充）

- [~] **X1 发送端双群体零劣化配方搜索（`#311`）**：`research_core/sender_opt/search_shared_recipe.py` 已修复 `-color_range tv` 与真实先验，将在 Stage 6b 自动运行。
- [~] **X2 色度 UV 恢复（`#312.3`）**：`research_core/train_chroma_head.py` 已支持 `540p×2` & `720p×1.5`，将在 Stage 4 自动训练并导出 `.bin`。
- [~] **X3 内容自适应 Sidecar 赛道（`#312.4`）**：`research_core/sender_opt/optimize_hot_vod_sidecar.py` 已落地（`336 B / 2s` 计入总码率），将在 Stage 6c 自动评测。
- [x] **X4 Seam-3DLUT（`#306`）**：已集成至 V3 `Client-L`（`models.py`），如需验证其消融增益可并入 Stage F。
- [x] **X5 多指标 Pareto Model Soup（`#312.2`）**：已集成至 `train_multi_client_gpu.py` (`apply_v3_qat_model_soup`)，以 `baked-FP16` 多指标效用分挑选最优融合权重。
