# video-chaofen（CodecSR-Client）灵感与待落地优化库（Idea Backlog）

> **历史归档说明（V1 底座已合入主干）**：本文档中的 `Idea #001 – #002`（共享教师联合蒸馏 + 内存 MP4 / GPU 常驻光流引擎）已完整合入并演进为 [`research_core/train_multi_client_gpu.py`](./research_core/train_multi_client_gpu.py)，目前项目已全面进入 **V3 全栈阶段**，最新文档请看 [`README.md`](./README.md) 与 [`idea3.md`](./idea3.md)。
>
> 本文件用于沉淀研发过程中产生的**高价值奇思妙想、性能突破方案与算法演进思路**，避免灵光一现被遗忘，方便在下一轮实验或新 Colab 实例中直接按清单逐条落地。  
> 位于项目根目录的 `*.md` 文件会自动被 `colab_sync.sh` 与后台同步守护进程实时备份至 Google Drive。

---

## Idea #001：Stage 4 单进程“一师带多生（Shared-Teacher Multi-Student）”联合蒸馏架构

- **状态**：`[已在 2.0 分支落地运行]`（实现于 [`research_core/train_multi_client.py`](./research_core/train_multi_client.py) 与 [`scripts/launch_formal_stage4_v2.sh`](./scripts/launch_formal_stage4_v2.sh)）
- **优先级**：`P0`（可直接将 Stage 4 四路并发蒸馏耗时从 `~33–34.5 小时` 压缩至 **`~9–11 小时`**，提速 **`~3 倍`**）
- **提出背景**：在排查能否通过调大 `batch_size` 吃满 RTX PRO 6000 96GB 显存来给 Stage 4 提速时，通过对运行中实例的底层硬件与计算量联合诊断，发现真正的时间黑洞并不在学生网络本身，而在**教师网络重复推理与视频重复解码**。

### 1. 实测瓶颈诊断证据
- **为什么单纯放大 Batch Size 到 80+ GB 提速不到 3%？**
  - 实时 0.5s 间隔采样显示：当前 4 路 CUDA MPS 并发训练虽仅占 **`48,933 / 97,887 MiB`（约 `50%` 显存）**，但 GPU SM 核心利用率已连续 10 次 **`100%` 满载**（主频 `2407~2415 MHz`，功耗 `442~465 W`），GDDR7 显存控制器带宽利用率已达 **`79%~85%`**。
  - 在算力/带宽已饱和的前提下，翻倍 Batch 只会把每轮步数减半、单步耗时翻倍，单轮总耗时几乎不变；反而会减少每轮梯度更新次数（`80 步 → 40 步`）导致小模型掉点，并在 `Ep 50` 进入 Phase B（叠加边缘损失与光流 `grid_sample`）时压缩显存安全垫。
- **真正被浪费的 80%+ 算力去哪了？**
  - 计算量极端不对称：教师 `TA-Net` 单帧计算量高达 **`~575 GMACs`**，而端侧学生 `Client-L / S / P` 仅 **`1.49 / 5.21 / 29.36 GMACs`**（教师是学生的 **`20~385 倍`**）。
  - 当前 MPS 方案启动了 **4 个互相隔离的进程**（[`research_core/train_client.py`](./research_core/train_client.py) × 4）：每一步训练中，**4 个进程各自独立解码同一批视频（CPU `iowait` 实测 `26%~28%`）、各自独立把同一个 `TA-Net` 重复前向算了 4 遍**。GPU 超过 `80%` 的满载周期都在重复算教师推理。

### 2. 下一轮落地方案（零精度损失 + 断点无缝兼容）
新增一个单进程多学生联合训练入口（例如 `research_core/train_multi_client.py`），**把“数据加载 + 教师打标”公共底座彻底去重**：

1. **单 DataLoader + 单次 `TA-Net` 前向共享软标签**：
   - 全进程仅保留 **1 组 DataLoader**（`num_workers=10~12`，共享 1 份 `/dev/shm` 与系统页缓存），每步只解码一次 `(lr, gt, flow, valid_mask, prior)`；
   - `TA-Net` 教师网络在 `torch.no_grad()` + `bfloat16`（微批 `chunk=64`）下**仅前向计算 1 次**，产出共享软标签 `t_seq`。
2. **多学生模型共享特征批次、独立优化更新**：
   - 在同一个主循环中同时托管多个学生配置列表（既可以是 `L / S_prior / S_noprior / P` 四档同训，也可以是以后改算法时把 **4～6 组对比实验**塞进一轮同跑——全部吃到完全一致的随机裁剪批次，消融对比方差更低）；
   - 每个学生模型保持完全独立的 `(model_k, ema_k, optimizer_k, scheduler_k)`，依次拿共享的 `(lr, gt, flow, valid_mask, prior, t_seq)` 独立算 Loss、独立反向传播与步进，**数学效果与 4 个进程各自训练 100% 等价**。
3. **针对高分辨率 `Client-P` 的异构子批梯度累加（控显存 ~25–30 GB）**：
   - 主批次可统一取 `batch_size=224`；
   - `Client-L` 和 `Client-S` 直接吃完整批次 `224` 一次反向；
   - 540p 全分辨率的 `Client-P` 内部自动按 `sub_batch=112` 切成 2 个子批，执行 `(loss / 2).backward()` 累加梯度后再 `optimizer_P.step()`，既保证大 Batch 等效梯度统计，又把整机总显存压在 `~25–30 GB` 极安全水位（哪怕换到 40GB A100 也能直接跑）。
4. **验证期传统基线同步去重**：
   - 验证集中 `Lanczos3` 与 `AMD FSR 1.0` 的 `PSNR / E_temporal / VMAF-NEG` 计算在每个验证 Epoch **只算 1 次并缓存共享**（现行 4 进程方案每次评估都要把强基线和耗时最久的 `libvmaf` 重跑 4 遍）。
5. **100% 检查点格式向后兼容（支持任意时刻热接力与 Stage 5–7 直出）**：
   - 每个学生仍各自按 [`research_core/train_client.py`](./research_core/train_client.py) 完全一致的字段结构读写 `checkpoints/client_{tag}_latest.pt`、`checkpoints/client_{tag}_best.pt` 及 `logs/client_{tag}_metrics.csv`；
   - 因此既可以从当前 MPS 跑出来的断点直接无缝热切换续训，训完后也可零改动直接衔接 [`research_core/fold_and_verify.py`](./research_core/fold_and_verify.py)、[`client_sdk/pack_shader_weights.py`](./client_sdk/pack_shader_weights.py) 与 [`abr_simulator/simulate.py`](./abr_simulator/simulate.py)。

### 3. 预期收益
- **速度收益**：砍掉 `3/4` 重复的视频解码与 `3/4` 教师重型推理，4 模型 `150 Epochs` 全量蒸馏预计从 **`~33–34.5 小时` 降至 `~9–11 小时`**——**单次 Colab 实例生命周期内（不用跨天切实例）即可一气呵成跑完全部 Stage 4 + Stage 5–7**；
- **研发提效**：未来做算法消融实验时，可以一次挂载 **4～6 个学生网络变体**在同一批次上公平赛马，几乎以 **“单模型的训练时间成本”换取“全组消融矩阵结果”**。

---

## 后续点子记录模板（复制追加到下方）

```markdown
## Idea #00X：<点子标题>

- **状态**：`[待下一轮应用]`
- **优先级**：`P0 / P1 / P2`
- **背景与痛点**：...
- **核心思路与改动点**：...
- **预期收益与验证指标**：...
```

---

## Idea #002：96GB 显存时空换速深度加速（GPU RAFT 解包 + 热 GT 显存池 + B×T 融合 + torch.compile）

- **状态**：`[已在 2.0 分支落地运行]`
- **优先级**：`P0`
- **背景与痛点**：在 96GB RTX PRO 6000（48 核 CPU / 176GB RAM）环境下，Idea #001 初版仅占用 `11.39 GiB` 显存（约 `84 GiB` 显存闲置）；同时 10 个 worker 仍需每步重复执行 CPU `uint8->float32`、`np.unpackbits` RAFT 解包、Phase A 无效 RAFT 加载以及 `1.55 GB/batch` 跨进程 IPC 与 3 帧 Python 循环开销，导致训练耗时仍受限于 CPU 供给与碎片化核启动。
- **核心思路与改动点**：
  1. **GPU 批量 RAFT 位解包与 `/dev/shm` 扩容**（`research_core/compact_storage.py`）：新增 `extract_raft_batch_gpu` 在 CUDA 上向量化完成位移位解包与双线性/最近邻缩放（与 CPU `extract_raft_window` 误差 `0.0`），`SHM_LR_MIN_FREE_BYTES` 降至 `20 GiB` 为热 LR 流腾出额外 `/dev/shm`；
  2. **紧凑 uint8 IPC 与热 GT 旁路**（`research_core/dataset.py`）：启用 `return_uint8_compact` 降低跨进程 IPC 传输量、Phase A 完全跳过 RAFT、`skip_gt_cids` 命中显存池时免除 CPU GT 解码，单 worker `decode_threads=1` 配合 `28` workers 并行拉满供给；
  3. **96GB 显存池化 + 计算图融合**（`research_core/train_multi_client.py`）：预加载全量训练集紧凑 RAFT（~`37.7 GiB`）及按流频次排序的 `18 GiB` 热 GT `uint8` 张量进显存；将 `(B, T)` 展平为 `(B*T)` 结合 `torch.compile(mode="default")`、`TF32`、`cudnn.benchmark`、`AdamW(fused=True)` 与 `_foreach_*` EMA；单步预计算共享教师置信度与 Phase B 时序目标差值；`Client-P` 在 `>=80GB` 显存下取消微批切分（`p_sub_batch=0`），验证集采用 `val_batch_size=8` 保持精确 VMAF `1/4` 抽样对齐。
- **预期收益与验证指标**：在不修改模型结构、损失公式、学习率调度及评估协议的前提下，显著压低单步与端到端训练时间（目标显存峰值 `< 90 GiB`），并保持与基线一致的 PSNR / E_temp / VMAF-NEG 精度曲线。
- **双机 Round-1 实测复盘（150 Epochs 定论）**：[`research_core/train_multi_client_gpu.py`](./research_core/train_multi_client_gpu.py) 采用“全量训练 MP4 驻 Host RAM + RAFT 驻 GPU VRAM + `Client-P micro_bs=112` 双步更新”方案，单轮仅 **`~172s`**（显存 `54.4 GB`），显著快于 `28-worker IPC + p_sub_batch=0` 的 **`~250s`**（显存 `82.6 GB`），且将 `Client-P` 最终验证 PSNR 从 `29.372 dB` 推高至 **`29.414 dB`**（`+0.042 dB`）。主干合入后正式统一以 `train_multi_client_gpu.py` 路线及高频小步策略作为 V2（`idea2.md`）唯一训练底座。
