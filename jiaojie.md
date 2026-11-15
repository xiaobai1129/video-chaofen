# video-chaofen 跨实例迁移交接文档 (`jiaojie.md`)

> **文档定位**：记录当前项目的最新训练断点、V2 GPU 常驻加速引擎架构，以及切到新 Colab PRO 6000 实例后**如何一条命令从 `Epoch 48` 无缝接力跑完剩余全流程**。
> - 如果你在新实例里启动了 AI Agent，只需对它说：**“请先阅读 `/root/workspace/video-chaofen/jiaojie.md`，检查当前恢复与训练状态。”**
> - 通用同步与保活运维细节参见 [`COLAB_OPS.md`](./COLAB_OPS.md)；双实例并行隔离方案参见 [`pro6000-2.md`](./pro6000-2.md)。

---

## 一、 当前进度快照（交接基线：`Epoch 57 / 150` 已完成，最新断点：`Epoch 58 Step 25 / 80`）

- **云盘主目录**：`/content/gdrive/MyDrive/colab/video-chaofen`
- **本地工作区**：`/root/workspace/video-chaofen`
- **最新 Git 提交**：包含 V2 共享教师 + GPU/RAM 常驻训练引擎（`research_core/train_multi_client_gpu.py`）及 Stage 5–7 收官自动提交逻辑

### 1. 各阶段完成状态

| 阶段 | 内容 | 当前状态 | 产物 / 备注 |
| :--- | :--- | :--- | :--- |
| **Stage 1–2** | 全湖数据入库、去重、多码率编码与紧凑 RAFT 光流 | **100% 已完成** | 1,050 训练源（5,360 条 540p 流）+ 64 验证流（清单共 1,062 片段），已归档为云盘 `dataset/compact_shards/` 下 45 个 `.tar` 分片 |
| **Stage 3** | 教师模型 `TA-Net`（540p，120 Epochs） | **100% 已完成** | 最优权重 `checkpoints/ta_540p_best.pt`（Ep 94，`29.6254 dB`），末轮权重 `ta_540p_latest.pt`（Ep 120） |
| **Stage 4** | 4 个客户端学生模型联合蒸馏（共 150 Epochs） | **已完成 `57 / 150` 轮，步级断点 `Ep 58 Step 25/80`** | 已于 `Epoch 50` 进入 **Phase B**；4 个模型均保存于 `epoch=58, step=25, done=False`，**新实例直接从 `Ep 58 Step 26` 无损接续** |
| **Stage 5–7** | RepConv 折叠验证 + Shader FP16 打包 + ABR 仿真 | **待自动触发** | Stage 4 跑完 `Epoch 150` 后，由 `auto_full_pipeline.py` 全自动顺序执行、提交 Git 并同步云盘 |

### 2. 四个学生模型 `Epoch 57` 完成轮实测指标（`Ep 58 Step 25/80` 已同步云盘）

| 模型标识 (`tag`) | 已完成轮次 / 步级断点 | `global_step` | 当前最优 PSNR (`Ep 57`) | `E_temporal` (`Ep 57`) | `VMAF-NEG` (`Ep 50`) | 对标基线 (`FSR1` / `Lanczos3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `client_L_540p_noprior` | `57 / 150` (`Ep 58 Step 25/80`) | `4125` | **`28.7085 dB`** | `0.012538` | `65.95` | `26.820 dB` (`64.12`) / `28.601 dB` |
| `client_S_540p_noprior` | `57 / 150` (`Ep 58 Step 25/80`) | `4585` | **`28.9026 dB`** | `0.012359` | `67.19` | `26.820 dB` (`64.12`) / `28.601 dB` |
| `client_S_540p_prior` | `57 / 150` (`Ep 58 Step 25/80`) | `4585` | **`28.9067 dB`** | `0.012298` | `67.29` | `26.820 dB` (`64.12`) / `28.601 dB` |
| `client_P_540p_prior` | `57 / 150` (`Ep 58 Step 25/80`) | `8250` | **`29.3676 dB`** | `0.011915` | `69.28` | `26.820 dB` (`64.12`) / `28.601 dB` |

- **剩余时间预估**：Phase B 单轮实测 **`~171.9 秒/轮`**（含每 10 轮 `libvmaf` 评测约 `173.4 秒/轮`）。剩余 **`Epoch 58`（55/80 步）+ 92 轮（`Epoch 59 -> 150`）** 预计约需 **`4.45 小时`**，连同启动预加载与 Stage 5–7 导出及 ABR 仿真合计约 **`4.5 小时`**！
- **Phase B 运行状态**：已自 **`Epoch 50`** 起自动进入 **Phase B**（激活 `0.1 * L_edge + 0.25 * L_temporal` 遮挡感知时序光流损失）。由于 37.69 GiB 光流已常驻 GPU 显存且插值/位解包全在 GPU 执行，每轮仅比 Phase A 多 ~11 秒，整体 `data_wait` 保持在 ~1.5–1.8 秒/轮。

---

## 二、 新实例一键恢复与续训操作步骤（SOP）

> **前提确认**：确保旧 1 号实例已经停止或断开（避免两台机器同时往同一个云盘目录 `/content/gdrive/MyDrive/colab/video-chaofen` 写文件）。

### 第 1 步：在新 Colab Notebook 挂载 Google Drive

在新实例的第一个代码单元格运行：

```python
from google.colab import drive
drive.mount('/content/drive')
```

*(推荐顺手在 Colab 顶部菜单确认已开启后台执行，或保留该页面标签页不休眠。)*

### 第 2 步：（可选）如果你需要在新实例使用 DSH Web 终端 / AI Agent

- **情况 A（主实例接力，只有这一台机器用主 DSH）**：
  ```bash
  bash /content/gdrive/MyDrive/colab_workspace/init_dsh.sh
  ```
- **情况 B（如果你同时开了另一台实例，需要用隔离版 2 号 DSH 端口 `8878`）**：
  详见 `/content/gdrive/MyDrive/colab/video-chaofen/pro6000-2.md`（使用 `start_dsh_2.sh` + 本地终端 `ssh -L 8878:127.0.0.1:8878 colab-pro6000-2`）。

### 第 3 步：执行一条命令全自动恢复并从 `Epoch 48` 开跑

无论在 Colab 终端、SSH 终端还是 Notebook `!bash` 中，直接运行：

```bash
bash /content/gdrive/MyDrive/colab/video-chaofen/resume_on_new_instance.sh
```

#### 这条命令会自动完成以下全部工作（无需人工干预）：
1. **恢复代码、Git 仓库与 `Epoch 47` 检查点**：同步 `/content/gdrive/MyDrive/colab/video-chaofen` 到本地 `/root/workspace/video-chaofen`，并启动 30s 云盘增量同步守护进程与 45s 保活看门狗。
2. **解压 45 个紧凑数据集分片到本地 NVMe SSD**（首次在新实例跑约需 `5～10 分钟`）：将 `dataset/compact_shards/` 下的 `val_y_cache.tar` 和 `shard_0000.tar ~ shard_0043.tar` 解包到本地高速盘，并运行 `reconcile_restored_dataset.py` 校验完整性。
3. **打印恢复摘要并后台拉起 `scripts/auto_full_pipeline.py`**：
   - 自动检测全湖下载与入库已完成（秒级跳过）；
   - 自动检测 `TA-Net` 教师模型 `120/120` 已完成（秒级跳过）；
   - 自动调用 `scripts/launch_formal_stage4_mps.sh` 拉起 **`research_core/train_multi_client_gpu.py`**，从 **`Epoch 48 / 150`** 满速续训；
   - 等 `Epoch 150` 跑完后，自动接着跑完 **Stage 5（`fold_and_verify.py`） $\rightarrow$ Stage 6（`pack_shader_weights.py`） $\rightarrow$ Stage 7（`simulate.py`）**，并做最终全量云盘同步！

> **仅恢复不自动开跑模式（备用）**：如果你只想先把环境和数据集恢复好、自己手动敲命令调试，可以加 `--restore-only`：
> ```bash
> bash /content/gdrive/MyDrive/colab/video-chaofen/resume_on_new_instance.sh --restore-only
> # 随后随时手动启动 Stage 4：
> bash /root/workspace/video-chaofen/scripts/launch_formal_stage4_mps.sh
> ```

---

## 三、 启动后的监控与核查命令

### 1. 查看总控流水线日志（看阶段推进）
```bash
tail -f /root/workspace/video-chaofen/logs/auto_pipeline.log
```

### 2. 查看 Stage 4 共享 GPU 训练实时日志（核心监控）
```bash
tail -f /root/workspace/video-chaofen/logs/formal_client_shared_gpu_540p.log
```
> **正常启动现象说明**：刚进入 `train_multi_client_gpu.py` 的前 **约 2.5 分钟** 属于一次性内存/显存预热阶段，你会依次看到：
> 1. `[Resume] client_*`: 4 个模型均显示 `start_epoch=48 skip_steps=0`
> 2. `[MemoryPool] Preloaded ... train MP4s (~22 GiB) into Host RAM`（约 10～35 秒）
> 3. `[GPUPool] Loaded ALL 1050 compact RAFT optical-flow files (37.69 GiB) directly into GPU VRAM`（约 60～120 秒）
> 4. `[ValPool] Preloaded all 64 validation streams (4.82 GiB) into GPU VRAM`
> 5. `[SelfCheck] PASSED`: 验证 `lr_u8_max_diff=0, gt_u8_max_diff=0, gpu_raft_flow_diff=0.000000`
> 6. 随后每 20 步打印一次 `[Ep 048 Step 20/80] ... gpu=39s data_wait=1.3s`，每轮约 **160 秒** 稳定推进！

### 3. 一键体检（查看 GPU 显存、后台进程与最新 Checkpoint 轮次）
```bash
nvidia-smi
bash /root/workspace/video-chaofen/colab_sync.sh --status
python3 -c "
import torch, pathlib
for p in sorted(pathlib.Path('/root/workspace/video-chaofen/checkpoints').glob('client_*_latest.pt')):
    s = torch.load(p, map_location='cpu', weights_only=False)
    print(f'{p.name}: epoch={s[\"epoch\"]} step={s[\"step_in_epoch\"]} done={s[\"epoch_completed\"]} best_psnr={s[\"best_psnr\"]:.4f}')
"
```

---

## 四、 本次 V2 引擎升级技术摘要（供后续维护参考）

1. **核心代码文件**：
   - 新增 [`research_core/train_multi_client_gpu.py`](./research_core/train_multi_client_gpu.py)：单进程 1 师 4 生联合蒸馏 + GPU 显存常驻光流/验证集 + 主机内存常驻压缩 MP4 字节流。
   - 更新 [`research_core/compact_storage.py`](./research_core/compact_storage.py)：`decode_y_window_uint8` 原生支持内存 `bytes` 零磁盘解码，解码结果与磁盘文件逐像素 `max_diff == 0` 严格一致。
   - 更新 [`scripts/launch_formal_stage4_mps.sh`](./scripts/launch_formal_stage4_mps.sh)：默认拉起 V2 共享 GPU 引擎（保留 `--legacy-mps` 参数兼容原 4 进程模式）。
2. **断点与防断连机制**：
   - 每 **25 步** 或每 **120 秒**（以及每轮结束）同时对 4 个模型做 `.tmp + os.replace()` 本地原子保存并同步云盘；
   - 万一新实例途中意外中断，再次运行同一条 `resume_on_new_instance.sh` 即可从最近的 25 步步级检查点无损接续；
   - 若新实例分配到的 GPU 显存小于 65 GB（例如 40GB A100），脚本会自动将 `SHARED_BS` 调整为 `112`（`P_MBS=56`），并将光流池自动回退至 CPU `mmap` + GPU 端插值解包，不会发生 OOM。
