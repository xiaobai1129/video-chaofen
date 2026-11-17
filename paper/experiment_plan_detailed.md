# CodecSR-Client 论文补充实验与工作细化计划（Experiment & Work Breakdown Plan）

> **上游文档**：[`paper_survey_outline_experiments.md`](./paper_survey_outline_experiments.md)（综述 / 论文框架 / 补实验总览 E1–E17）。
> **本文档作用**：把 E1–E17 拆成**可直接动手的工作包（Work Package, WP）**，每个工作包写清：目的 → 前置依赖 → 具体步骤 → 要改/新增的代码文件 → 运行命令草案 → 产出物路径 → 验收标准 → 预估耗时。
> **进度跟踪**：配套勾选清单见 [`experiment_tracker.md`](./experiment_tracker.md)。
> **基线代码版本**：`main @ 0f67dc4`（V2 150 Epoch 收官）。

---

## 0. 总体安排

### 0.1 工作包总览与依赖关系

```mermaid
flowchart TD
    P0["WP0 统一实验协议与基础设施<br/>(seed / 学生变体语法 / 结果目录 / Test 评测通路)"]
    D1["WP1 测试集扩充与全网格编码<br/>(E1 数据)"]
    M1["WP2 V3 方法快筛与定型<br/>(E9)"]
    T1["WP3 最终方法全量训练<br/>540p×2 + 720p×1.5 (E5)"]
    B1["WP4 同数据同算力 SOTA 对比<br/>(E2)"]
    A1["WP5 系统化消融 (E3)"]
    G1["WP6 泛化与鲁棒性 (E10)"]
    U1["WP7 多帧上限差距 (E12)"]
    EV["WP8 冻结 Test 终局评测 + 统计 (E1/E7)"]
    AB["WP9 内容分桶 SR 感知 ABR (E6)"]
    DV["WP10 真机部署与测量 (E4/E11)"]
    SJ["WP11 主观实验 (E8)"]
    WR["WP12 图表生成与论文写作"]
    P2["WP13 P2 扩展 (E13–E17，可选)"]

    P0 --> D1
    P0 --> M1
    M1 --> T1
    M1 --> A1
    P0 --> B1
    D1 --> EV
    T1 --> EV
    B1 --> EV
    A1 --> EV
    D1 --> G1
    T1 --> G1
    P0 --> U1
    EV --> AB
    T1 --> DV
    EV --> SJ
    EV --> WR
    AB --> WR
    DV --> WR
    SJ --> WR
    T1 --> P2
```

### 0.2 分阶段时间线（以单台 RTX PRO 6000 96GB Colab 实例 + 1 名工程师并行做端侧为基准）

| 阶段 | 工作包 | GPU 时长估计 | 日历时间估计 | 阶段出口（Gate） |
| :--- | :--- | :---: | :---: | :--- |
| **Stage A：协议与基础设施** | WP0、WP1（编码部分） | ~2 h | 3–4 天 | Test 评测通路跑通；变体语法 / seed 单测通过；Test 全网格编码完成 |
| **Stage B：方法定型** | WP2 | ~25–35 h | 4–5 天 | 选定最终方法配置（只看 Val），写入 `paper/configs/final_method.yaml` |
| **Stage C：大规模训练** | WP3、WP4、WP5、WP7（可与 WP6 编码并行） | ~240–280 h | 6–12 天（2 台实例并行约 6–7 天） | 全部模型 checkpoint 齐备、Val 评测完成 |
| **Stage D：终局出分** | WP8、WP6、WP9 | ~15–20 h | 3–4 天 | Test 一次性出分完成，统计检验完成，ABR 结果完成 |
| **并行线** | WP10（真机）、WP11（主观实验准备） | — | 2–3 周（与 B–D 并行） | 真机表格与主观结果齐备 |
| **Stage E：写作** | WP12 | — | 2–3 周 | 初稿 → 内审 → 投稿 |

> 粗算：**GPU 约 280–340 小时**（WP4 按 1 seed 计；明细见附录 B），约 12–14 个 24h 实例·天；若 2 台实例并行，日历约 **5–7 周**完成全部 P0/P1 实验与初稿，单实例约 8–10 周。

### 0.3 统一约定（所有工作包必须遵守）

| 项目 | 约定 |
| :--- | :--- |
| **数据划分** | Train 1,050 段 / Val 4 段 / Test 8 段（+ WP1 新增外部段）按 `source_content_id` 隔离；**Test 只在 WP8 跑一次**，之前任何选模、调参只看 Val |
| **随机种子** | 主结果与消融均 **3 个种子 `{0, 1, 2}`**，报告均值 ± 标准差 |
| **训练协议** | **Full 协议**：150 Epoch（Phase B 起 Ep 45、Phase C 起 Ep 132、QAT 最后 8 轮）；**Short 协议**：60 Epoch（Phase B 起 Ep 18、Phase C 起 Ep 53、QAT 最后 3 轮），用于快筛与消融 |
| **评测帧数** | Val 快筛可用 `--max-frames 30`；**论文出分（Val 终版 + Test）一律用全部帧（`--max-frames 0` = 全部 120 帧）** |
| **主指标** | BD-rate(VMAF-NEG)、BD-rate(PSNR-Y)（vs Lanczos、vs FSR1、vs 原生 1080p），PCHIP + 共同质量区间、不外推；辅以 VMAF、PSNR-Y、$E_{\text{temporal}}$、halo_overshoot、flat_mse |
| **结果目录** | `reports/paper/<WP编号>/<实验名>/`，每个实验一个 `summary.json` + 原始逐流 `records.csv` + 运行命令 `cmd.txt` + git commit hash |
| **checkpoint 命名** | `checkpoints/paper/<WP>/<tier>_<res>_<prior>__<variant>__s<seed>_{best,latest}.pt` |
| **日志** | 训练日志 `logs/paper/<WP>/...`；每个实验在 [`experiment_tracker.md`](./experiment_tracker.md) 勾选并记录结果路径 |
| **Git** | 每个工作包的代码改动单独提交，commit message 前缀 `paper(WPx):` |

---

## WP0：统一实验协议与基础设施（前置，P0）

**目的**：现有训练 / 评测脚本只支持"固定 5 个学生 + Val 评测"，没有 seed 控制，也不支持架构/损失变体和 Test 评测。所有后续实验都依赖这一步。

### WP0.1 训练脚本支持随机种子
- **改动**：[`research_core/train_multi_client_gpu.py`](../research_core/train_multi_client_gpu.py) 新增 `--seed`，统一设置 `random / numpy / torch / cuda` 种子与数据采样 RNG；checkpoint 内写入 `seed`。
- **验收**：同 seed 跑 2 个 Epoch，两次 loss 曲线差异 < 1e-3（cudnn.benchmark 带来的非确定性允许微小差异，记录在案）。

### WP0.2 学生变体语法（一次运行挂多个变体"赛马"）
- **现状**：`parse_student_specs()`（L145）只解析 `tier:prior`。
- **新语法**：`<tier>:<prior|noprior>[:key=val;key=val...]`，例如
  ```text
  S:prior:rep=plain, S:prior:rep=ecb, S:prior:rep=seqecb, S:prior:pb=0, S:prior:base=bilinear, S:prior:act=lrelu
  ```
- **需要支持的变体键**：

  | 键 | 取值 | 作用位置 |
  | :--- | :--- | :--- |
  | `rep` | `plain` / `repvgg` / `ecb` / `seqecb`（默认） | `ClientSRNet` 中 body/head/tail 的卷积块类型 |
  | `pb` | `0` / `8`（默认）/ `16` | `phase_bias` 开关与周期 |
  | `base` | `bilinear` / `bicubic`（默认） | 全局残差插值 |
  | `act` | `lrelu` / `prelu`（默认） | 激活函数 |
  | `space` | `unshuffle`（默认，L/S）/ `direct` | 是否 PixelUnshuffle 折叠到 270p（同 GMACs 调宽度） |
  | `prior` | `none` / `qp` / `qp_codec` / `full5d`（默认）/ `film_post`（V1 式激活后 FiLM，不可折叠） | 先验维度与调制形式 |
  | `pdrop` | `0` / `0.15`（默认）/ `0.3` | 先验 Dropout 概率 |
  | `distill` | `gt` / `pixel` / `wavelet`（默认） | 蒸馏方式 |
  | `loss` | 去除项列表，如 `-fft`、`-halo`、`-msssim`、`-temp`、`temp=dt1` | 每个学生独立损失配置 |
  | `phc` / `qat` / `soup` | `0` / `1` | 关闭 Phase C / QAT / Model Soup |
  | `arch` | `ours` / `espcn` / `fsrcnn` / `ecbsr` / `rlfn` / `span` / `imdn` / `bicubicpp` …（WP4） | 替换为基线网络 |
  | `w` / `d` | 整数 | 基线网络宽度 / 深度（用于 iso-MACs） |
- **改动文件**：
  - [`research_core/client_archs/models.py`](../research_core/client_archs/models.py)：`ClientSRNet.__init__` 增加上述可选参数（默认值 = 当前 V2 行为，保证旧 checkpoint 兼容）；`build_client_model(**variant)`；
  - `research_core/train_multi_client_gpu.py`：`parse_student_specs` 返回 `variant` 字典；`StudentSlot` 增加 `variant` 与 `loss_cfg`；损失计算按学生的 `loss_cfg` 组合；checkpoint 写入 `variant`；
  - [`scripts/eval_protocol/eval_models_bdrate_and_badcases.py`](../scripts/eval_protocol/eval_models_bdrate_and_badcases.py)：`instantiate_model_from_ckpt()` 读取 `variant` 重建模型；
  - [`research_core/fold_and_verify.py`](../research_core/fold_and_verify.py)：对 `film_post`、基线网络等不可折叠变体跳过折叠并在报告中标注 `foldable=false`。
- **验收**：`scripts/test_infra_and_models.py` 新增单测——默认变体输出与 V2 checkpoint 逐像素一致；每种 `rep` 折叠误差 < 1e-5；每种变体 `count_params_and_macs` 输出正确。

### WP0.3 评测脚本支持 Test 集、全帧与多 checkpoint 目录
- **改动**：`eval_models_bdrate_and_badcases.py` 新增
  - `--split {val,test}`（当前 L353 写死 `split == "val"`）；
  - `--max-frames 0` 表示全部帧；
  - `--ckpt-glob`（指定一组 checkpoint，而非整个目录）；
  - `--records-out`：输出逐流 CSV（供统计检验与作图）；
  - 输出中增加 `per_stream` 原始记录与 `bdrate_detail` 中的 Akima 交叉核验值。
- **配套**：[`scripts/eval_protocol/eval_baselines.py`](../scripts/eval_protocol/eval_baselines.py) 同样支持 `--split test`，生成 Test 集的 Lanczos / FSR1 / 原生 1080p RD 数据（`load_native_1080p_rd()` 依赖它）。
- **Test 集离线 RAFT**：[`scripts/offline_raft/precompute_raft.py`](../scripts/offline_raft/precompute_raft.py) 对 Test GT 预计算光流与遮挡掩码（用于 $E_{\text{temporal}}$）。
- **验收**：用当前 V2 checkpoint 在 **Val** 上 `--max-frames 30` 复现 `round2_v2_badcase_and_bdrate.json` 的数字（误差 < 0.01）。**此时不要对 Test 跑模型评测**，只验证 Test 的数据加载通路（可用随机初始化模型冒烟）。

### WP0.4 结果汇总与作图脚本骨架
- 新建 `paper/scripts/`：
  - `collect_results.py`：扫描 `reports/paper/**/summary.json`，汇总为 `paper/results/all_results.csv`；
  - `make_tables.py`：从汇总 CSV 生成 LaTeX 表格（`paper/tables/*.tex`）；
  - `make_figures.py`：RD 曲线、Pareto、分解柱状图等（`paper/figures/*.pdf`）。
- **验收**：用 V2 现有报告生成一版 Table II（Val 版）与 Fig.5 草图。

**WP0 预计耗时**：编码 2–3 天，GPU < 2 h。

---

## WP1：测试集扩充与全网格编码（E1 数据部分，P0）

**目的**：现有 Test 只有 8 段，且 `streams.jsonl` 里 Test 只有固定窄档 CRF；[`encode_multimode.py`](../scripts/data_governance/encode_multimode.py) L201 会**跳过 test split**。论文需要 ≥ 24 段、覆盖多类内容、编码网格与 Val 一致的冻结测试集。

### WP1.1 候选外部测试源（必须从未进入本仓库任何训练阶段）

| 来源 | 候选序列 | 数量 | 内容类型 | 备注 |
| :--- | :--- | :---: | :--- | :--- |
| **UVG（已有 6 段）** | Beauty, Bosphorus, HoneyBee, Jockey, ShakeNDry, YachtRide | 6 | 自然 / 高帧率 | 已在 Test |
| **UVG（其余序列）** | ReadySteadyGo, CityAlley, FlowerFocus, FlowerKids, FlowerPan, Lips, RaceNight, RiverBank, SunBath, Twilight | ≤ 10 | 自然 / 运动 / 暗场 | 需下载 1080p 8-bit YUV |
| **Xiph（已有 2 段）** | in_to_tree, old_town_cross | 2 | 自然 | 已在 Test |
| **HEVC CTC Class B** | Kimono, ParkScene, Cactus, BasketballDrive, BQTerrace | 5 | 自然 / 体育 / 复杂纹理 | 标准测试序列，审稿人熟悉 |
| **屏幕内容（SCC）** | JCT-VC SCC 1080p 序列（如 Desktop / Console / WebBrowsing / Map 类）或自制 PPT / 代码 / 弹幕录屏 | 3–4 | 屏幕 / 文字 | 弥补屏幕内容测试缺口；禁止复用 `synth_screen_val` 的模板 |
| **竖屏 / UGC（可选）** | 自采 9:16 人像、手机实拍 UGC（裁剪/缩放至 1080p） | 2–4 | 竖屏 / 噪声 | 需注明拍摄来源与授权 |

> **硬性规则**：MCL-JCV 已进入 train，**不可**进 Test；所有新增序列入库前必须跑 [`build_manifest_and_dedup.py`](../scripts/data_governance/build_manifest_and_dedup.py)（pHash ≤ 8 且 SSIM ≥ 0.85 判重）对 **train + val** 去重，`flagged_count` 必须为 0，否则剔除该序列。

### WP1.2 步骤
1. 下载候选序列 → 转为 `1920×1080 yuv420p 8-bit y4m`，与现有 Test 一样截取 **120 帧**（与 train/val 处理一致；高帧率序列按原生帧率保留，不重采样）；
2. 更新 `manifests/dataset_manifest.json`（`split="test"`，填 `source_dataset / license_type / native_fps / perceptual_hash_keyframes`）；
3. 运行去重审计，产出 `manifests/dedup_audit_test_v2.json`；
4. 修改 `encode_multimode.py`：增加 `--splits test` 参数，取消对 test 的跳过；可选增加 `--extra-crfs`（见 WP1.3）；
5. 对**全部 Test 段**按与 Val 相同的网格编码：`{540p, 720p, 1080p} × {libx264, libx265} × {VOD CRF 22/26/30/34/38, Live CRF 26/32/36}` = 每段 48 条；
6. 生成 GT Y 缓存（`dataset/y_cache/gt_<cid>_120.pt`）、LR Y 缓存与 RAFT 光流；
7. 运行 `eval_baselines.py --split test`，生成 Lanczos / FSR1 / 原生 1080p 的 Test RD 数据（**这一步不涉及我们的模型，允许提前跑**）。

### WP1.3 （决策项）是否增补 BD-rate 网格端点
- `idea3 #310` 建议给 540p/720p 增加 CRF 18、给 1080p 增加 CRF 42，以扩大与原生 1080p 的共同质量区间（当前 x265 部分组合共同区间很窄）。
- **建议**：增加，但必须 **Val 与 Test 同时增加**，并在论文中写明网格。若增加，Val 也需重编码并重跑 V2 基线评测以保持一致。

### WP1.4 产出与验收
- `manifests/dataset_manifest.json`（Test ≥ 24 段）、`manifests/dedup_audit_test_v2.json`（0 flagged）、`manifests/encoded_streams.jsonl`（新增 Test 条目）；
- `reports/paper/WP1/test_baselines_rd.csv`；
- **验收**：每条编码流的解码帧数、PTS 与源一致；BT.709 色彩参数日志核验通过。

**预计耗时**：下载与整理 1–2 天；编码（~30 段 × 48 条，48 vCPU）约 4–8 h；RAFT 约 1 h。

---

## WP2：V3 方法快筛与定型（E9，P1，但决定最终方法，必须在大规模训练前完成）

**目的**：决定论文的"最终方法"包含哪些 V3 改进。**只看 Val**。

### WP2.1 先修 Bug / 稳定性（不作为贡献点，直接合入）
| 来源 | 内容 | 改动位置 |
| :--- | :--- | :--- |
| `idea3 #301` | `expand_1x1` 权重归一化；`_compute_equivalent_weight_bias` 强制 FP32；等效核 L2 正则全阶段开启；loss/grad Z-score 跳步；真·全层 STE-FP16 QAT（权重 + 层间激活） | `models.py` L121–L198、`train_multi_client_gpu.py` 训练步 |
| `idea3 #312.1` | `AdamW(fused=True)` + `torch.compile` 提速 | `train_multi_client_gpu.py` L970 附近 |
| `idea3 #313` | 非对称边缘损失仅在振铃区激活 2× 惩罚；时域损失乘光度置信门控 | `losses.py` L50–L76、L197–L267 |
| `idea3 #314` | Phase C 学习率微重启、`L1 → L2` 切换、独立 `ema_qat` | `train_multi_client_gpu.py` |
| `idea3 #311` | `sender_opt` 色域 `-color_range tv` 与真实先验 | `sender_opt/search_shared_recipe.py` |
| `idea3 #308.1` | `UpperBoundMultiFrameNet` 反向光流坐标错位 | `upper_bound/models.py` L168–L170（供 WP7） |

### WP2.2 数据重平衡（`idea3 #302`，只动 train）
1. 修正 Live 流 1.35× 重要性采样误加权（`train_multi_client_gpu.py` L239–L242），改为按 `(codec, mode, crf_bucket)` 逆频次温度平衡采样；
2. 从 train 源片中选 200 段，补编码 `CRF {18, 22, 35, 38, 40}`（x264/x265，540p/720p/1080p）；
3. 编写 `scripts/data_governance/synth_screen_overlay.py`：在 80 段 train 视频上用**开源字体 + 随机语料 + 程序化布局**叠加字幕 / 弹幕 / UI，再走标准编码流程；屏幕类训练占比提升至 12–15%；
4. 对新增训练数据跑去重审计（对 val/test）。

### WP2.3 方法候选快筛（Short 协议 60 Epoch，`Client-S:prior` + `Client-L:prior`，2 seeds）

| 批次 | 学生变体（一次运行同时训练） | 比较对象 |
| :--- | :--- | :--- |
| **Q1：修复 + 数据** | ① V2 原样 ② V2 + WP2.1 修复 ③ V2 + WP2.1 + WP2.2 数据 | 确认修复与数据重平衡的收益 |
| **Q2：先验增强** | ③ 基础上：④ + `#303` 7D 先验 ⑤ + `#303` 7D + K=4 HyperBasis ⑥ + `#304` QP 自适应软钳位 ⑦ ⑤+⑥ | 先验/钳位的收益，尤其 L 档 |
| **Q3：损失与骨干** | 最佳 Q2 基础上：⑧ + `#307` VIF-NEG 损失 ⑨ + `#307` 不劣于双三次保底损失 ⑩ + `#305` 长跳跃 + 模 16 相位 ⑪ + `#309` Δt=4 | 损失与零开销骨干改动 |
| **Q4：P 档拓扑（可选）** | `Client-P` 原版 vs `#305` 双尺度沙漏（~24.6 GMACs） | P 档是否换拓扑 |

- **数据加载注意**：Q1 中 ① ② 用原训练分布，③ 用重平衡分布——两种分布不能在同一次运行里混（共享数据批次），需分两次运行，或在 WP0.2 中支持"按学生的采样权重"。**建议分两次运行**，更简单可靠。
- **纳入判据（写进论文的方法必须满足）**：在 Val 上 2 个 seed 均值 **≥ +0.05 dB PSNR-Y 或 ≥ +0.3 VMAF-NEG**，且其余指标（$E_{\text{temporal}}$、halo、任一 CRF 分组）**无显著退化**；端侧约束不破（包体 < 500 KB、GMACs 不超档位预算）。
- **产出**：`reports/paper/WP2/screening_summary.json`、`paper/configs/final_method.yaml`（最终方法的全部开关与超参）。

### WP2.4 Short 协议有效性验证
- 用 Q1 的 ① 与 ③ 各跑一次 Full 150 Epoch（可与 WP3 合并），检查 Short / Full 的排序一致性；若排序不一致，消融（WP5）必须改用 Full 协议。

**预计耗时**：代码 2–3 天；补编码 + 合成数据 ~1 天；快筛 4 批 × 2 seeds × ~3–4 h ≈ 25–35 GPU 小时。

---

## WP3：最终方法全量训练（E5，P0）

**目的**：产出论文主结果所用的全部模型。

### WP3.1 540p → 1080p（×2）
- 学生：`L:noprior, L:prior, S:noprior, S:prior, P:prior`（与 V2 对齐，方便与 V1/V2 同表）；
- Full 协议 150 Epoch × **3 seeds**（seed 0 可复用 WP2.4 的运行，若配置一致）；
- 教师：若 WP2 决定使用多帧上限教师（WP7）蒸馏，则需在 WP7 完成后再开训；否则沿用 `ta_540p_best.pt`。
- **命令草案**：
  ```bash
  python3 -u research_core/train_multi_client_gpu.py --res 540p \
      --students "L:noprior,L:prior,S:noprior,S:prior,P:prior" \
      --config paper/configs/final_method.yaml --epochs 150 --seed 0 \
      --ckpt-dir checkpoints/paper/WP3 --log-dir logs/paper/WP3
  ```

### WP3.2 720p → 1080p（×1.5）
1. 训练 `TA-720p`：`python3 -u research_core/train_ta.py --res 720p --epochs 120`；验收：Val PSNR 显著高于 Lanczos 与 FSR1；
2. 学生 `L/S/P × prior/noprior`（×1.5 架构：`PixelUnshuffle(2) → 360p → PixelShuffle(3)`，`models.py` L346 分支已存在），Full 协议 × 3 seeds（时间紧时 720p 可只跑 1 seed，论文注明）；
3. 训练数据：已有 3,280 条 720p 训练流 + 64 条验证流。

### WP3.3 折叠、打包与 Val 终版评测
- `fold_and_verify.py`（折叠误差 < 1e-5、先验烘焙误差 < 1e-5、FP16 对齐）→ `pack_shader_weights.py`（包体 < 500 KB）；
- Val 全帧评测（`--split val --max-frames 0`）。

### 产出与验收
- `checkpoints/paper/WP3/*`、`outputs/exported/paper/*`、`client_sdk/shaders/paper/*`、`reports/paper/WP3/val_full.json`；
- **验收**：全档 Val 指标不低于 V2（同一评测协议下）；540p 与 720p 均满足 `P > S > L > FSR1/Lanczos` 的 Pareto 阶梯。

**预计耗时**：540p 3 seeds × ~10–12 h ≈ 33 h；TA-720p ~12 h；720p 学生 1–3 seeds × ~12 h。合计 **~60–80 GPU 小时**。

---

## WP4：同数据、同算力 SOTA 对比（E2，P0）

**目的**：回答审稿人"为什么不用现成的轻量 SR / 压缩视频 SR"。

### WP4.1 基线清单与 iso-MACs 配置（540p 输入、×2、Y 通道）

> 下表 GMACs 为按 `540×960` 输入的粗算，实际以 `count_params_and_macs()` 核验并微调宽/深到 **目标档位 ±10%** 以内。

| 档位（目标 GMACs） | 基线 | 建议配置 | 粗算 GMACs | 可否折叠为纯 3×3 链 |
| :--- | :--- | :--- | :---: | :---: |
| **L（~1.6）** | ESPCN-tiny | LR 空间 3×3: 1→24→12→4 + PixelShuffle(2) | ~1.7 | 是 |
| | ECBSR-M4C8 | LR 空间 4 个 ECB 块，8 通道 | ~1.4 | 是 |
| | SR-LUT / MuLUT | 官方配置（查表，~0 MACs） | ~0 | 否（LUT） |
| **S（~5.2）** | ESPCN-32 | LR 空间 3×3: 1→32→32→4 | ~5.5 | 是 |
| | ECBSR-M4C16 | 4 块，16 通道 | ~5.2 | 是 |
| | FSRCNN-s | d/s/m 调小到 ~5 GMACs | ~5 | 部分（反卷积） |
| | RLFN-tiny / SPAN-tiny | 通道数调至 ~5 GMACs | ~5 | 否（含注意力/激活门控等） |
| | Bicubic++ | 官方配置 | ~1–2 | 是 |
| **P（~29）** | ECBSR-M6C32 | 6 块，32 通道（540p 直算） | ~29.4 | 是 |
| | RLFN | 通道数调至 ~29 GMACs | ~29 | 否 |
| | SPAN | 通道数调至 ~29 GMACs | ~29 | 否（无参注意力需额外算子） |
| | IMDN-tiny | 通道数调至 ~29 GMACs | ~29 | 否（split/concat） |
| **离线上限**（不限算力） | TA-Net（我们的教师） | 现成 | ~575 | — |
| | BasicVSR++ | 官方配置，Y 通道，压缩数据重训 | >1,000 | — |
| | CAVSR / COMISR | 若官方代码可得则重训；否则仅引用并说明 | >1,000 | — |
| **非学习** | Bicubic、Lanczos3、FSR1 | 现成 | ~0 | — |

> 注：ECBSR-M6C32 与我们 P 档同宽同深，是最干净的"SeqECB vs ECB"对照；ECBSR-M4C16 与 S 档 GMACs 几乎相同，但没有 PixelUnshuffle 空间折叠，是"空间折叠"的天然对照。

### WP4.2 训练方案（两套 recipe，区分"架构贡献"与"训练方法贡献"）
- **R0（原论文 recipe）**：L1 / Charbonnier 损失 + 我们的数据 + 相同 Epoch，不用教师与时域损失；
- **R1（我们的 recipe）**：与最终方法完全相同的损失、蒸馏、课程、QAT；
- 所有轻量基线都跑 R0 与 R1（模型小，挂在一师多生引擎里一次 5–6 个，代价低）；BasicVSR++ 只跑其官方 recipe。
- **对比逻辑**：`Ours-arch + R1` vs `Baseline-arch + R1` → 架构贡献；`Baseline + R1` vs `Baseline + R0` → 训练方法的通用增益（这也是一个卖点：我们的训练框架对其他架构同样有效）。

### WP4.3 代码
- 新建 `research_core/baselines_learned/{espcn,fsrcnn,ecbsr,rlfn,span,imdn,bicubicpp}.py`，统一接口 `forward(y_lr, prior=None) -> y_hr`，并提供 `iso_macs_config(tier)`；
- 通过 WP0.2 的 `arch=` 键接入训练引擎；
- BasicVSR++：基于官方 / mmagic 实现，写独立训练脚本 `research_core/baselines_learned/train_basicvsrpp.py`（读取同一 `streams.jsonl` 与 Y 缓存，T=15 片段）。

### WP4.4 运行批次（Short 还是 Full 协议：主表用 Full，1 seed 起步；时间允许补到 3 seeds）
| 批次 | 学生 | 预计 GPU |
| :--- | :--- | :---: |
| B-L | ESPCN-tiny, ECBSR-M4C8（× R0/R1） | ~8 h |
| B-S | ESPCN-32, ECBSR-M4C16, FSRCNN-s, RLFN-tiny, SPAN-tiny, Bicubic++（分两批 × R0/R1） | ~20 h |
| B-P | ECBSR-M6C32, RLFN, SPAN, IMDN-tiny（× R0/R1） | ~25 h |
| B-UB | BasicVSR++ | ~24–36 h |
| SR-LUT/MuLUT | 官方代码重训 | ~6 h |

### 产出与验收
- `reports/paper/WP4/val_full.json`（Val）→ WP8 统一在 Test 出分；
- 每个基线附：参数量、GMACs、可否部署到纯着色器、包体；
- Table III、Fig.4（ΔVMAF-NEG / BD-rate vs GMACs 的 Pareto 图）。

**预计耗时**：代码 3–4 天；GPU ~80–100 h（1 seed）。

---

## WP5：系统化消融（E3，P0）

**目的**：逐项证明每个贡献点的作用。**以 WP2 定型的最终方法为"Full 模型"**，每次只去掉/替换一个组件。

### WP5.1 协议
- 主体：`Client-S:prior`；先验相关消融同时跑 `Client-L:prior`（L 档是先验争议点）；
- Short 协议 60 Epoch × **3 seeds**（若 WP2.4 发现 Short/Full 排序不一致，改 Full）；
- 同一次运行内的变体共享数据顺序（一师多生赛马），seed 之间换数据顺序；
- 统一评测：Val 全帧 + WP8 中 Test 全帧（消融表最终报 Test，Val 放附录）。

### WP5.2 消融矩阵

| 表 | 编号 | 变体（相对 Full 模型） | 变体语法示例 | 回答的问题 |
| :--- | :--- | :--- | :--- | :--- |
| **Table IV 骨干** | A1-a | 纯 3×3 卷积（无重参数化） | `rep=plain` | 重参数化本身的收益 |
| | A1-b | RepVGG 式（3×3 + 1×1 + Identity） | `rep=repvgg` | — |
| | A1-c | ECB 原版（ECBSR） | `rep=ecb` | SeqECB 新增分支的收益 |
| | A1-d | **SeqECB（Full）** | 默认 | — |
| | A2-a | 无相位偏置 | `pb=0` | 宏块相位偏置收益 |
| | A2-b | 模 16 相位（若 Full 用模 8，反之亦然） | `pb=16` | 周期选择 |
| | A3-a | bilinear 底座 | `base=bilinear` | 零开销改动 |
| | A3-b | LeakyReLU | `act=lrelu` | 零开销改动 |
| | A4 | 540p 直算（同 GMACs，调窄通道） | `space=direct` | PixelUnshuffle 空间折叠收益 |
| **Table V 先验** | B1-a | 无先验 | `prior=none` | 先验总收益 |
| | B1-b | 仅 QP | `prior=qp` | 各维度贡献 |
| | B1-c | QP + codec | `prior=qp_codec` | — |
| | B1-d | **完整先验（Full）** | 默认 | — |
| | B2 | V1 式激活后 FiLM（不可折叠，每帧有额外 MACs） | `prior=film_post` | 可折叠设计是否损失精度；记录每帧额外 MACs |
| | B3-a/b/c | 先验 Dropout 0 / 0.15 / 0.3 | `pdrop=0` 等 | 鲁棒训练的必要性 |
| | B4（推理期，无需训练） | 推理时先验缺失（has_prior=0）/ QP 偏移 ±3、±6 / codec 错标 / mode 错标 | 评测脚本加 `--prior-perturb` | 先验错配鲁棒性（画曲线） |
| | B5（可选） | 逐帧精确 QP（Oracle） | 需从编码日志提取逐帧 QP | 分片粒度相对逐帧的损失 |
| **Table VI 训练** | C1-a | 只用 GT（无教师） | `distill=gt` | 蒸馏收益 |
| | C1-b | 像素蒸馏 | `distill=pixel` | 小波高频蒸馏收益 |
| | C2-a | 去 FFT 损失 | `loss=-fft` | — |
| | C2-b | 去防过冲边缘损失 | `loss=-halo` | 对 halo、VMAF-NEG 的作用 |
| | C2-c | 去 MS-SSIM / VIF-NEG | `loss=-msssim` | — |
| | C2-d | 去时域损失 | `loss=-temp` | 对 $E_{\text{temporal}}$ 的作用 |
| | C2-e | 时域只用 dt=1 | `loss=temp=dt1` | 多跳的收益 |
| | C3-a | 无 Phase C | `phc=0` | — |
| | C3-b | 无 QAT（并测 FP16 部署后掉点） | `qat=0` | QAT 对真机半精度的必要性 |
| | C3-c | 无 Model Soup | `soup=0` | — |
| | C4 | 每个学生独立训练 vs 一师多生联合 | 单学生运行 ×5 vs 联合运行 ×1 | 精度是否相同、GPU 小时节省多少 |
| **V3 新增组件**（若 WP2 纳入） | D-x | 逐个去除 `#303 / #304 / #305 / #307 / #309` | `hyperbasis=0`、`clamp=0` 等 | 每个 V3 改进的贡献 |

### WP5.3 运行批次编排（每批 5–6 个 S 档学生，Short 协议约 3 h/批）
| 批次 | 学生（均为 S:prior，第一个为 Full 对照） | 种子 |
| :--- | :--- | :---: |
| AB-1 | Full, rep=plain, rep=repvgg, rep=ecb, pb=0, pb=16 | ×3 |
| AB-2 | Full, base=bilinear, act=lrelu, space=direct, prior=film_post, pdrop=0 | ×3 |
| AB-3 | Full, prior=none, prior=qp, prior=qp_codec, pdrop=0.3 + 同组 L 档 2 个 | ×3 |
| AB-4 | Full, distill=gt, distill=pixel, loss=-fft, loss=-halo, loss=-msssim | ×3 |
| AB-5 | Full, loss=-temp, loss=temp=dt1, phc=0, qat=0, soup=0 | ×3 |
| AB-6 | V3 组件逐个去除（视 WP2 结果） | ×3 |
| AB-C4 | 单学生独立训练 5 次（仅 1 seed，用于效率对比） | ×1 |

> 每批都包含一个 Full 对照，用于检查批次间漂移；分析时以"同批 Full"为参照计算 Δ。

### 产出与验收
- `reports/paper/WP5/ablation_summary.json`、Table IV–VI；
- 每行报：PSNR-Y、VMAF-NEG、BD-rate(VMAF-NEG vs Lanczos)、$E_{\text{temporal}}$、halo、GMACs、包体，均值 ± std；
- **验收**：每个写进贡献点的组件，去掉后至少一个主指标显著下降（配对检验 p < 0.05，见 WP8.3）；不显著的组件在论文中降级为"实现细节"或删除。

**预计耗时**：代码（大部分在 WP0.2）+ 推理期扰动脚本 1 天；GPU ≈ 6 批 × 3 seeds × 3 h + C4 ~15 h ≈ **70 GPU 小时**。

---

## WP6：泛化与鲁棒性（E10，P1）

**目的**：证明模型不是只在 x264/x265 + 训练 CRF 档上有效。

### WP6.1 未见编码器 / 未见码率 / 级联转码（仅 Test 源片，540p 输入）
| 子实验 | 编码设置 | 先验处理 |
| :--- | :--- | :--- |
| G1 SVT-AV1 | `libsvtav1` preset 8，CRF 映射到与 x264 相近码率区间（5 档） | `codec_id` 未见：① 视为缺失（has_prior=0）② 映射到 HEVC，两种都报 |
| G2 NVENC | `h264_nvenc` / `hevc_nvenc`，VBR 5 档（在有 NVENC 的实例上编码） | codec_id 正常 |
| G3 极端 CRF | x264/x265 CRF 18、40、42 | 正常 |
| G4 级联转码（UGC） | 1080p CRF 23 → 解码 → 540p 再编码（模拟平台二次转码） | 正常 |

### WP6.2 内容类型分组
- 按 Test 段打标签：自然 / 运动 / 暗场 / 屏幕文字 / 竖屏 / UGC，分组报告 Δ 指标（与 WP8 共用评测记录，只需分组统计）。

### 产出
- `reports/paper/WP6/generalization.json`、一张泛化表（附录或正文）；
- **注意**：G1–G4 的编码流只用于评测，**不能**回流训练。

**预计耗时**：编码 ~6–10 h（CPU）；评测 ~3 h GPU。

---

## WP7：单帧学生 vs 多帧上限差距（E12，P1）

**目的**：量化"端侧单帧 + 训练期时域约束"与"离线多帧推理"之间的差距，论证单帧设计的性价比；如果多帧教师显著更强，还可作为更好的蒸馏教师（`idea3 #308`）。

### 步骤
1. 修复 `research_core/upper_bound/models.py` L168–L170 的反向光流坐标错位（离线补算反向 RAFT 流，或用前向软溅射反演）；
2. `TANet` 中 `prior[:, :2]` 截断改为使用完整先验（L75）；
3. 训练 `UpperBoundMultiFrameNet`（T=7，含逐帧包大小先验）与 BasicVSR++（WP4 B-UB 共用）；
4. 评测：Val/Test 上与 TA-Net、Ours-P/S/L 对比 PSNR / VMAF-NEG / $E_{\text{temporal}}$；
5. （可选）以多帧上限作为教师重蒸馏 S 档 1 次，看学生是否受益——若受益显著，需回到 WP3 决定是否换教师（**会推迟 WP3，必须在 Stage B 内决定**）。

### 产出
- `reports/paper/WP7/upper_bound.json`；论文中一张"质量–复杂度"对照表（含 575 GMACs 的 TA-Net 与 >1 TMACs 的多帧网）。

**预计耗时**：代码 1–2 天；GPU ~30 h。

---

## WP8：冻结 Test 终局评测与统计检验（E1/E7，P0）

**前置**：WP1、WP3、WP4、WP5 全部完成，所有模型配置冻结（写入 `paper/configs/frozen_models.json`，含 checkpoint 路径与 sha256）。

### WP8.1 一次性出分
```bash
python3 -u scripts/eval_protocol/eval_models_bdrate_and_badcases.py \
    --split test --res 540p --max-frames 0 \
    --ckpt-glob "checkpoints/paper/WP{3,4,5}/*_best.pt" \
    --report-out reports/paper/WP8/test_540p.json \
    --records-out reports/paper/WP8/test_540p_records.csv
# 720p 同理（--res 720p）
```
- 产出：主表（Table II）、SOTA 表（Table III）、消融表（Table IV–VI）的 Test 版本；
- 同时输出按 codec / mode / CRF / 内容类型的分组结果（Fig.5）。

### WP8.2 BD-rate 稳健性
- 每对（内容 × codec × 分辨率）同时计算 PCHIP 与 Akima BD-rate，报告两者差异；
- 报告有效共同区间对数 / 总对数；无效对单独列出，不计入均值；
- 主表同时给均值与中位数。

### WP8.3 统计检验（新建 `paper/scripts/stats_tests.py`）
- **种子方差**：所有模型 3 seeds 均值 ± std；
- **配对检验**：Ours vs 每个基线、Full vs 每个消融变体，在逐流（内容 × codec × mode × CRF）的 ΔVMAF-NEG、ΔPSNR-Y 上做 **Wilcoxon 符号秩检验**，报告 p 值（Holm 校正多重比较）；
- **Bootstrap 置信区间**：对平均 BD-rate 按内容段重采样 10,000 次，给 95% CI。

### WP8.4 若 Test 结果与 Val 差异很大
- 不允许根据 Test 回头改方法；如实报告；在 Discussion 中分析原因（内容分布差异等）。
- 如确需迭代，必须再引入一组新的未见保留集复核（并在论文中说明）。

**预计耗时**：GPU ~10–15 h（全帧、~30 段 × 48 流 × 数十个模型，VMAF 为主要瓶颈，可多实例并行）；分析 1–2 天。

---

## WP9：内容分桶 × 设备分档的 SR 感知 ABR 仿真（E6，P0）

**目的**：解决 `cdn_bytes_saving_pct = 0.0%`，给出可信的带宽节省与 QoE 数据。

### WP9.1 输入数据（全部来自 WP8 的 Test 实测，禁止用估算值）
- 每个 Test 段、每个分辨率（360p 可选 / 540p / 720p / 1080p）、每种端侧处理（Lanczos、FSR1、Ours-L/S/P）的 **码率–VMAF-NEG 曲线**（PCHIP 插值）；
- 由曲线得到在给定**码率阶梯**下每个档位的等效质量。

### WP9.2 内容复杂度分桶
- 特征：分片 `log_bpp` 与 `segment_qp_mean`（即 `idea3 #303` 的 `rd_complexity`），全部来自编码统计，可在服务端计算；
- 按 Test 段的复杂度三分位划为 Easy / Medium / Hard，并记录各桶的段数；
- 构建 **"桶 × 设备档（none/L/S/P）× 档位"等效质量表** `reports/paper/WP9/sr_ladder_bucketed.json`。

### WP9.3 仿真器重构（[`abr_simulator/simulate.py`](../abr_simulator/simulate.py)）
1. **分片级会话**：每个会话由若干 2s 分片组成，分片按桶比例（默认 Easy 35% / Medium 45% / Hard 20%，另做敏感性分析）从 Test 段抽样；
2. **码率阶梯**：采用统一共享阶梯（如 360p/540p/720p/1080p，码率取自 Test 编码的典型值或固定 VBR 阶梯），**SR 用户与非 SR 用户共享同一阶梯**（满足 0% 缓存分裂）；
3. **ABR 策略**：
   - 标准：Rate-based、BOLA、RobustMPC（必做），Pensieve（可选，需训练）；
   - SR 感知版：同一算法，但质量函数替换为"桶 × 设备档"的等效质量；外加**质量封顶策略**：在满足目标 VMAF-NEG（如 90 / 93）的前提下选最低码率档；
4. **带宽 Trace**：FCC 宽带、Norway HSDPA（3G）、Lumos5G（5G）、4G/LTE（如 Ghent）、Puffer 公开数据中至少 4 类，每类 ≥ 100 条；
5. **设备分布情景**：保守（L 50% / S 40% / P 10%）、中性（25/55/20）、乐观（10/50/40），以及"无 SR"对照；
6. **QoE 模型**：$QoE = \sum_t q_t - \lambda \cdot \text{rebuf} - \mu \cdot \sum_t |q_t - q_{t-1}|$，$q$ 用 VMAF-NEG，$\lambda, \mu$ 取 MPC / Pensieve 文献常用值并做敏感性分析。

### WP9.4 指标与产出
- 每会话下载字节、平均/最低 VMAF-NEG、卡顿率、切换次数、QoE；
- **主结论形式**："在 QoE 不劣化（配对检验）的前提下，会话级下行字节节省 X%（95% CI）"；
- 将会话级节省代入覆盖率漏斗（规划书 1.3 节）给出全站净节省区间；
- Fig.7：各 Trace 类别 × 策略的"字节节省 vs QoE"散点/柱状图；`reports/paper/WP9/abr_results.json`。

### WP9.5 双群体检查
- SR 感知 ABR 只改变客户端选档，阶梯与编码不变，因此非 SR 用户画质不受影响（在论文中明确论证）；
- 若同时采用 WP13 的发送端配方，则需额外报告非 SR 用户的 BD-rate（必须 ≤ 0）。

**预计耗时**：代码 3 天；仿真 CPU 数小时。

---

## WP10：真机部署与测量（E4 + E11，P0，独立工程线）

**目的**：支撑"移动端 GPU 实时"的核心主张。**这条线不依赖 GPU 训练，可从现在就开始**（先用 V2 折叠模型开发，WP3 完成后替换权重重测）。

### WP10.1 测试设备矩阵（需确认实际可用设备）
| 类别 | 建议机型（任选同级） | GPU | 用途 |
| :--- | :--- | :--- | :--- |
| 旗舰 Android | 骁龙 8 Gen 2 / Gen 3 | Adreno 740 / 750 | S / P 档主测 |
| 次旗舰 / 中端 Android | 天玑 8xxx / 9xxx 或骁龙 7 系 | Mali-G6xx/G7xx / Adreno 7xx 中端 | L / S 档 |
| 老旧中端 Android | 骁龙 865 / 870 级 | Adreno 650 | L 档下限 |
| iOS（可选） | iPhone 14 / 15 | Apple GPU（Metal） | 跨平台验证 |
| PC（可选） | 核显（Intel Iris Xe / AMD 780M）+ 中端独显 | — | P 档 |

### WP10.2 实现路径（两步走）
1. **快速路线（先拿到数据）**：折叠后的 deploy 模型 → ONNX → **ncnn（pnnx 转换）Vulkan 后端**，FP16 存储与计算；写 Android 基准 App，读入 540p Y 平面序列，循环推理，记录 GPU 时间；
2. **正式路线（论文主数据）**：手写 **Vulkan Compute（或 GLES 3.1）融合着色器**：
   - 每层 3×3 卷积 + PReLU（+ phase bias）融合为一个 dispatch，FP16（`float16_t` / `mediump`）；
   - PixelUnshuffle / PixelShuffle 用索引重排实现，不额外拷贝；
   - bicubic 残差底座用硬件纹理采样或 4-tap 计算；
   - 权重从 `client_sdk/shaders/*.bin` 读取；先验每 2s 在 CPU 端调用折叠逻辑（移植 `bake_segment_prior` 到 C++）后更新权重 buffer；
   - FSR1（EASU+RCAS）使用 AMD 官方开源着色器作为对照。

### WP10.3 播放器集成（用于功耗与端到端验证）
- ExoPlayer / MediaCodec 硬解 540p H.264/HEVC → `ImageReader` / `AHardwareBuffer` → Vulkan 取 Y 平面 → SR → 与上采样后的 UV 合成 → 上屏；
- 回退路径：仅能拿到 RGB 纹理时，着色器中按 BT.709 反算 Y。

### WP10.4 测量项目
| 指标 | 方法 | 对照 |
| :--- | :--- | :--- |
| 单帧 GPU 耗时 P50 / P99 | Vulkan `vkCmdWriteTimestamp` / GL `GL_TIME_ELAPSED`，预热 100 帧后连续 3,000 帧 | bilinear、FSR1、等算力基线（ECBSR / ESPCN 着色器版） |
| 端到端每帧延迟 | 解码输出 → 上屏时间戳 | 同上 |
| 30 分钟整机功耗增量 | `BatteryManager` 电流采样（或外接功率计，如 Monsoon），亮度/音量/网络固定 | 原生 1080p 硬解播放、540p + bilinear |
| 温升与降频 | `thermal_zone`、`PowerManager.getThermalHeadroom()`、GPU 频率日志 | 同上 |
| 内存带宽 / 特征读写量 | 理论计算（每层特征图 FP16 读写量）+ 可用时用厂商 profiler（Snapdragon Profiler / Arm Streamline） | — |
| 数值一致性 | 着色器输出 vs PyTorch FP32 deploy 模型逐像素 PSNR，测试多档 QP 与边界 | 目标 > 50 dB |
| CPU 分片折叠耗时 | ARM CPU 上 `bake_segment_prior` C++ 实现计时 | 目标 < 1 ms / 分片 |

### WP10.5 验收（对应规划书预算）
- 旗舰机：S 档 540p→1080p **≤ 5 ms**（P99），L 档 ≤ 4 ms；中端机 L 档 ≤ 4 ms；P 档在 PC / 平板 ≤ 3–5 ms；
- 30 分钟整机功耗增量 **≤ 15%**，不触发降频（或降频后自动降档且无卡顿）；
- 若某档不达标：如实报告，并在论文中把该档定位到更高端设备（例如 P 档只推荐 PC / 平板）。

### 产出
- `client_sdk/android_bench/`（基准 App 源码）、`client_sdk/shaders_glsl/`（着色器源码）、`reports/paper/WP10/device_results.json`；
- Table VII、"质量–延迟–功耗" Pareto 图。

**预计耗时**：ncnn 快速路线 3–5 天；手写着色器 + 播放器集成 1–2 周；测量 3–5 天。

---

## WP11：主观实验（E8，P1）

**目的**：用人眼验证 VMAF-NEG 结论，尤其是 halo 与闪烁。

### WP11.1 实验设计（ITU-T P.910 / P.913）
- **方法**：DCR（带隐藏参考的损伤等级评分，5 分制）为主；对 Ours vs 最强基线额外做两两比较（2AFC 偏好）；
- **刺激**：从 Test 中选 8–10 段（覆盖自然 / 运动 / 屏幕文字 / 暗场 / 竖屏），每段 2 个码率点（中、低）；
- **条件**：540p + Lanczos、540p + FSR1、540p + 最强 SOTA 基线（同档）、540p + Ours-S、540p + Ours-P、同码率原生 1080p、原始参考（隐藏）；
- 规模：约 10 段 × 2 码率 × 6 条件 = 120 个刺激 + 重复项，分 2 个 ≤ 25 分钟的会话；
- **显示**：统一型号手机（6.1–6.7 英寸，亮度固定，室内标准照明，观看距离约 30–40 cm）；播放全帧（片段 4–5 秒，可循环一次）；
- **受试者**：≥ 20 名非专家（BT.500 建议 ≥ 15），视力/色觉筛查；签署知情同意（必要时走学校伦理审批）。

### WP11.2 工具
- 新建 `paper/subjective/`：刺激生成脚本（把各方法输出编码为近无损 1080p 播放文件）、随机化播放与打分 App 或网页（本地离线），结果 CSV 记录。

### WP11.3 分析
- 受试者筛选（P.913 / BT.500 outlier rejection）；MOS / DMOS 与 95% CI；方法间配对检验；
- MOS 与 VMAF / VMAF-NEG / PSNR 的相关性（PLCC / SRCC），佐证"VMAF-NEG 更可信"；
- Fig.8。

**预计耗时**：准备 1 周（可与 Stage C 并行）；执行 3–5 天；分析 2 天。

---

## WP12：图表生成与论文写作

### WP12.1 图表（脚本放 `paper/scripts/`，输出 `paper/figures/` 与 `paper/tables/`）
| 图表 | 脚本 | 数据来源 |
| :--- | :--- | :--- |
| Fig.1 系统总览 | 手绘（draw.io / TikZ） | 规划书 4.1 |
| Fig.2 SeqECB 折叠 + PFSP 示意 | 手绘 | `models.py` |
| Fig.3 RD 曲线 | `make_figures.py --rd` | WP8 records |
| Fig.4 Pareto（质量 vs GMACs / 延迟） | `make_figures.py --pareto` | WP4 + WP8 + WP10 |
| Fig.5 分组增益柱状图 | `make_figures.py --breakdown` | WP8 |
| Fig.6 时域 x-t 切片 / 帧差 | 新建 `make_temporal_viz.py` | 选 2–3 段 Test 输出 |
| Fig.7 ABR 结果 | `make_figures.py --abr` | WP9 |
| Fig.8 主观结果 | `make_figures.py --mos` | WP11 |
| Fig.9 局部放大视觉对比 | 新建 `make_visual_crops.py` | 屏幕文字 halo / 块效应 / 纹理各 1 例 |
| Table I–VII | `make_tables.py` | 各 WP 汇总 |

### WP12.2 写作
- 模板：IEEE Transactions LaTeX（`IEEEtran`），放 `paper/latex/`；
- 顺序：Method（III–IV）→ Experiments（V–VI）→ Introduction / Related Work → Abstract / Conclusion；
- 参考文献：在 `paper/latex/refs.bib` 中按综述文档整理，**逐条在 DBLP / Google Scholar 核对**，并补充 2025–2026 年最新工作；
- 内审：至少 1 轮组内通读 + 1 轮对照审稿意见清单（见下）。

### WP12.3 审稿意见预演清单（写完后逐条自查）
- [ ] 是否和最新轻量 SR（SPAN 等）在**同算力、同数据**下比较？
- [ ] 是否有真机延迟 / 功耗？是否与 FSR1 在同一设备上比较？
- [ ] 先验从哪里来？真实系统能否拿到？先验错了怎么办？
- [ ] Test 是否从未用于调参？是否与训练集去重？
- [ ] BD-rate 计算是否在共同区间内？是否报告无效对？
- [ ] VMAF 是否被刷分？是否有 halo 指标与主观实验？
- [ ] 带宽节省是否基于实测质量而非估算？是否考虑共享阶梯与非 SR 用户？
- [ ] 每个组件的消融是否有统计显著性？
- [ ] 代码与模型是否开源？

---

## WP13：P2 扩展（可选，视时间）

| 编号 | 内容 | 要点 |
| :--- | :--- | :--- |
| E13 | 发送端双群体零劣化配方搜索 | 修 Bug 后在 ≥ 6 段 × x264/x265 上搜索 `aq-mode / deblock / psy-rd / SAO / 下采样核`，硬约束非 SR 用户 BD-rate ≤ 0；作为一小节或附录 |
| E14 | 色度 UV 恢复 | 冻结 Y 主干，训练 `YGuidedChromaHead` 15 轮；报 PSNR-U/V 与彩色字幕视觉对比 |
| E15 | 内容自适应 Sidecar 赛道 | 336 B / 2s 参数**计入码率**后计算 BD-rate，单独分榜 |
| E16 | Seam-3DLUT（L 档） | 若 L 档 ≥ +0.1 dB 可并入方法 |
| E17 | HDR / AV1 / VVC | 写入 Limitations / Future Work |

---

## 附录 A：需要新增 / 修改的代码清单汇总

| 文件 | 类型 | 所属 WP | 内容 |
| :--- | :--- | :---: | :--- |
| `research_core/train_multi_client_gpu.py` | 修改 | WP0/2 | `--seed`、`--config`、学生变体语法、逐学生损失配置、V3 修复 |
| `research_core/client_archs/models.py` | 修改 | WP0/2 | 变体参数（rep/pb/base/act/space/prior）、V3 组件 |
| `research_core/losses_distill/losses.py` | 修改 | WP2 | `#307` VIF-NEG、相位 FFT、保底损失；`#313` 修复；`#309` Δt=4 |
| `research_core/fold_and_verify.py` | 修改 | WP0 | 变体折叠与不可折叠标注 |
| `research_core/baselines_learned/*.py` | 新增 | WP4 | ESPCN / FSRCNN / ECBSR / RLFN / SPAN / IMDN / Bicubic++ / BasicVSR++ |
| `research_core/upper_bound/models.py` | 修改 | WP7 | 光流坐标修复、完整先验 |
| `scripts/eval_protocol/eval_models_bdrate_and_badcases.py` | 修改 | WP0/5/8 | `--split`、全帧、`--ckpt-glob`、`--records-out`、`--prior-perturb`、Akima |
| `scripts/eval_protocol/eval_baselines.py` | 修改 | WP1 | `--split test` |
| `scripts/data_governance/encode_multimode.py` | 修改 | WP1/2/6 | `--splits`、`--extra-crfs`、SVT-AV1 / NVENC / 级联转码 |
| `scripts/data_governance/synth_screen_overlay.py` | 新增 | WP2 | 编码感知文字/弹幕/UI 合成 |
| `abr_simulator/simulate.py` | 重构 | WP9 | 分片级会话、分桶阶梯、BOLA / MPC / Rate-based、多 Trace、QoE |
| `client_sdk/android_bench/`、`client_sdk/shaders_glsl/` | 新增 | WP10 | 基准 App 与着色器 |
| `paper/scripts/*.py` | 新增 | WP0/8/12 | 结果汇总、统计检验、作图、出表 |
| `paper/subjective/` | 新增 | WP11 | 主观实验工具 |
| `paper/configs/final_method.yaml`、`frozen_models.json` | 新增 | WP2/8 | 方法配置与冻结清单 |

## 附录 B：GPU 预算汇总（单卡 RTX PRO 6000）

| 工作包 | GPU 小时（估） |
| :--- | :---: |
| WP0 | < 2 |
| WP1（RAFT 等） | ~2 |
| WP2 快筛 | 25–35 |
| WP3 全量训练（540p 3 seeds + 720p） | 60–80 |
| WP4 SOTA（1 seed） | 80–100 |
| WP5 消融（3 seeds） | ~70 |
| WP6 泛化评测 | ~3 |
| WP7 多帧上限 | ~30 |
| WP8 Test 出分 | 10–15 |
| **合计** | **~280–340**（WP4 补到 3 seeds 再加 ~100–150） |

> 若只有单实例，建议优先级：WP0 → WP1 → WP2 → WP3(seed0) → WP5 → WP4 → WP3(seed1,2) → WP7；多实例可让 WP4 与 WP5 并行。

## 附录 C：待决策事项（开工前需确认）

1. **最终方法是否纳入 V3 改进**：建议按 WP2 的判据决定（推荐纳入 `#303 / #304 / #307` 及稳定性修复）；
2. **是否增补 CRF 18 / 42 网格端点**（WP1.3），若增补，Val 与 Test 一起重编码；
3. **真机设备**：实际能拿到哪些手机 / PC（决定 WP10 的设备矩阵）；
4. **主观实验**：是否具备组织 ≥ 20 名受试者与伦理审批的条件；
5. **算力**：可同时使用几台 96GB 实例（决定 WP4 / WP5 是否并行、能否全部 3 seeds）；
6. **目标期刊**：TCSVT（方法 + 系统均衡）还是 TMM（更重系统 / QoE），会影响 WP9 / WP10 / WP11 的投入比例。
