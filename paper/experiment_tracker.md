# CodecSR-Client 论文实验进度跟踪表（Experiment Tracker）

> 配套详细计划：[`experiment_plan_detailed.md`](./experiment_plan_detailed.md)。每完成一项，勾选并在"结果/备注"中填写结果路径、commit hash 与关键数字。
> 状态图例：`[ ]` 未开始 · `[~]` 进行中 · `[x]` 完成 · `[-]` 放弃（注明原因）

---

## 待决策事项（开工前）

- [ ] D1 最终方法是否纳入 V3 改进（依 WP2 判据）
- [ ] D2 是否增补 CRF 18 / 42 网格端点（Val + Test 同步）
- [ ] D3 真机设备清单确认
- [ ] D4 主观实验条件（受试者 ≥ 20、伦理审批）
- [ ] D5 可用 96GB 实例数量
- [ ] D6 首投期刊（TCSVT / TMM）

---

## Stage A：协议与基础设施

| 状态 | 编号 | 任务 | 结果 / 备注 |
| :---: | :--- | :--- | :--- |
| [ ] | WP0.1 | `train_multi_client_gpu.py` 增加 `--seed` 与可复现性检查 | |
| [ ] | WP0.2 | 学生变体语法 + `ClientSRNet` 变体参数 + 逐学生损失配置 + 单测 | |
| [ ] | WP0.3 | 评测脚本 `--split test` / `--max-frames 0` / `--ckpt-glob` / `--records-out`；`eval_baselines.py --split test`；Val 复现 V2 数字 | |
| [ ] | WP0.4 | `paper/scripts/` 汇总、出表、作图骨架 | |
| [ ] | WP1.1 | 外部测试源下载与整理（UVG 其余、HEVC Class B、SCC、竖屏/UGC） | |
| [ ] | WP1.2 | 更新 manifest + 去重审计（`flagged_count = 0`） | |
| [ ] | WP1.3 | `encode_multimode.py --splits test`，Test 全网格编码（每段 48 条） | |
| [ ] | WP1.4 | Test GT/LR Y 缓存 + RAFT + `eval_baselines.py --split test` | |

## Stage B：方法定型（只看 Val）

| 状态 | 编号 | 任务 | 结果 / 备注 |
| :---: | :--- | :--- | :--- |
| [ ] | WP2.1 | 稳定性 / Bug 修复合入（#301 #312.1 #313 #314 #311 #308.1） | |
| [ ] | WP2.2 | 数据重平衡：采样修正 + CRF 18/22/35/38/40 补编码 + 文字/弹幕合成 + 去重 | |
| [ ] | WP2.3-Q1 | 快筛：V2 / +修复 / +数据（2 seeds） | |
| [ ] | WP2.3-Q2 | 快筛：7D 先验 / HyperBasis / QP 软钳位 | |
| [ ] | WP2.3-Q3 | 快筛：VIF-NEG / 保底损失 / 长跳跃+模16 / Δt=4 | |
| [ ] | WP2.3-Q4 | （可选）P 档双尺度沙漏 | |
| [ ] | WP2.4 | Short vs Full 协议排序一致性验证 | |
| [ ] | WP2.5 | 写出 `paper/configs/final_method.yaml` | |

## Stage C：大规模训练

| 状态 | 编号 | 任务 | 结果 / 备注 |
| :---: | :--- | :--- | :--- |
| [ ] | WP3.1-s0 | 540p×2 五档 Full 150 Epoch，seed 0 | |
| [ ] | WP3.1-s1 | seed 1 | |
| [ ] | WP3.1-s2 | seed 2 | |
| [ ] | WP3.2-TA | TA-720p 训练 | |
| [ ] | WP3.2-stu | 720p×1.5 学生（1–3 seeds） | |
| [ ] | WP3.3 | 折叠 / 打包 / Val 全帧评测 | |
| [ ] | WP4.3 | 基线网络代码 + iso-MACs 配置核验 | |
| [ ] | WP4-B-L | L 档基线（R0/R1） | |
| [ ] | WP4-B-S | S 档基线（R0/R1） | |
| [ ] | WP4-B-P | P 档基线（R0/R1） | |
| [ ] | WP4-B-UB | BasicVSR++ 离线上限 | |
| [ ] | WP4-LUT | SR-LUT / MuLUT | |
| [ ] | WP5-AB1 | 消融：重参数化分支 / 相位偏置（×3 seeds） | |
| [ ] | WP5-AB2 | 消融：底座 / 激活 / 空间折叠 / film_post / pdrop=0（×3） | |
| [ ] | WP5-AB3 | 消融：先验维度 / pdrop=0.3 / L 档先验（×3） | |
| [ ] | WP5-AB4 | 消融：蒸馏方式 / FFT / halo / MS-SSIM（×3） | |
| [ ] | WP5-AB5 | 消融：时域 / dt1 / Phase C / QAT / Soup（×3） | |
| [ ] | WP5-AB6 | 消融：V3 组件逐个去除（×3） | |
| [ ] | WP5-AB-C4 | 一师多生 vs 独立训练（效率） | |
| [ ] | WP5-B4 | 推理期先验扰动曲线 | |
| [ ] | WP7 | 多帧上限：光流修复 + 训练 + 对照 | |

## Stage D：终局出分

| 状态 | 编号 | 任务 | 结果 / 备注 |
| :---: | :--- | :--- | :--- |
| [ ] | WP8.0 | 冻结模型清单 `paper/configs/frozen_models.json`（含 sha256） | |
| [ ] | WP8.1 | Test 全帧一次性出分（540p / 720p） | |
| [ ] | WP8.2 | PCHIP vs Akima、有效区间统计 | |
| [ ] | WP8.3 | 种子方差 / Wilcoxon（Holm）/ Bootstrap CI | |
| [ ] | WP6 | 泛化：SVT-AV1 / NVENC / 极端 CRF / 级联转码 / 内容分组 | |
| [ ] | WP9.2 | 内容分桶等效质量表 | |
| [ ] | WP9.3 | ABR 仿真器重构（BOLA / MPC / Rate-based + 多 Trace） | |
| [ ] | WP9.4 | ABR 结果 + 覆盖率漏斗估算 | |

## 并行线：真机与主观实验

| 状态 | 编号 | 任务 | 结果 / 备注 |
| :---: | :--- | :--- | :--- |
| [ ] | WP10.1 | 设备矩阵确认 | |
| [ ] | WP10.2a | ncnn Vulkan 快速基准 | |
| [ ] | WP10.2b | 手写 Vulkan/GLES 融合着色器 + FSR1 对照 | |
| [ ] | WP10.3 | 播放器集成（MediaCodec → SR → 上屏） | |
| [ ] | WP10.4a | 延迟 P50/P99 | |
| [ ] | WP10.4b | 30 分钟功耗 / 温升 | |
| [ ] | WP10.4c | 数值一致性（> 50 dB）与 CPU 折叠耗时 | |
| [ ] | WP11.1 | 主观实验设计与伦理 | |
| [ ] | WP11.2 | 刺激生成与评分工具 | |
| [ ] | WP11.3 | 实验执行（≥ 20 人） | |
| [ ] | WP11.4 | MOS 分析与指标相关性 | |

## Stage E：写作

| 状态 | 编号 | 任务 | 结果 / 备注 |
| :---: | :--- | :--- | :--- |
| [ ] | WP12.1 | Fig.1–9、Table I–VII | |
| [ ] | WP12.2 | LaTeX 初稿（Method → Experiments → Intro/RW → Abstract） | |
| [ ] | WP12.3 | 参考文献核对 + 2025–2026 新文献补充 | |
| [ ] | WP12.4 | 审稿意见预演自查 + 组内内审 | |
| [ ] | WP12.5 | 投稿 | |

## 可选 P2

| 状态 | 编号 | 任务 | 结果 / 备注 |
| :---: | :--- | :--- | :--- |
| [ ] | E13 | 发送端双群体配方搜索 | |
| [ ] | E14 | 色度 UV 恢复 | |
| [ ] | E15 | 内容自适应 Sidecar 赛道 | |
| [ ] | E16 | Seam-3DLUT | |
