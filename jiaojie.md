# video-chaofen 跨实例迁移交接文档 (`jiaojie.md`)

> **文档定位**：记录当前项目 **Stage 1–7 全流程收官归档结果**（Stage 4 四模型 150 轮蒸馏、RepConv 重参数化折叠、Shader FP16 二进制打包与 100 条轨迹 SR-Aware ABR 仿真均已 **100% 完成并同步至云盘**），以及在新 Colab 实例恢复环境查看产物或继续消融实验的标准操作（`resume_on_new_instance.sh --restore-only` + `colab_keepalive.ipynb`）。
> - 如果你在新实例里启动了 AI Agent，只需对它说：**“请先阅读 `/root/workspace/video-chaofen/jiaojie.md`，检查当前恢复与产物状态。”**
> - 通用同步与保活运维细节参见 [`COLAB_OPS.md`](./COLAB_OPS.md)；双实例并行隔离方案参见 [`pro6000-2.md`](./pro6000-2.md)；跨项目保活方法论参见 [`agent-colab.md`](./agent-colab.md)。

---

## 一、 全流程收官快照与 150 轮最终成绩单（Stage 1–7 100% 已完成）

- **云盘主目录**：`/content/gdrive/MyDrive/colab/video-chaofen`
- **本地工作区**：`/root/workspace/video-chaofen`
- **完工时间**：`2026-11-15 19:56:35 UTC`（北京时间 `2026-11-16 03:56:35`）
- **最新产物提交**：`2abd464`（`feat(release): complete Stage 4-7 150-epoch distillation, shader export, and ABR simulation`），后续已补充四层保活与文档沉淀提交

### 1. 各阶段完成状态

| 阶段 | 内容 | 当前状态 | 产物 / 备注 |
| :--- | :--- | :--- | :--- |
| **Stage 1–2** | 全湖数据入库、去重、多码率编码与紧凑 RAFT 光流 | **100% 已完成** | 1,050 训练源（5,360 条 540p 流）+ 64 验证流（清单共 1,062 片段），已归档为云盘 `dataset/compact_shards/` 下 `val_y_cache.tar` 与 45 个 `shard_XXXX.tar` |
| **Stage 3** | 教师模型 `TA-Net`（540p，120 Epochs） | **100% 已完成** | 最优权重 `checkpoints/ta_540p_best.pt`（Ep 94，PSNR `29.6254 dB`），末轮权重 `ta_540p_latest.pt`（Ep 120） |
| **Stage 4** | 4 个客户端学生模型联合蒸馏（150 Epochs） | **100% 已完成** | V2 共享教师引擎完整收敛至 `150 / 150` 轮；4 组 `*_best.pt` 与 `*_latest.pt` 均已落盘云盘 |
| **Stage 5–7** | RepConv 折叠验证 + Shader 打包 + ABR 仿真 | **100% 已完成** | 全部零报错产成：`outputs/exported/*_best_deploy.pt`、`client_sdk/shaders/*.bin` 与 `reports/*.json` |

### 2. Stage 4 四个客户端学生模型 150 轮最终成绩单

540p → 1080p 验证集对比基线：**`FSR 1.0`** `PSNR = 26.820 dB` / `VMAF-NEG = 64.12`；**`Lanczos3`** `PSNR = 28.601 dB`；**教师 `TA-Net`** 最优 `PSNR = 29.6254 dB`。

| 模型标识 (`tag`) | 参数量 / 算力 | 最优轮次 PSNR (`*_best.pt`) | 末轮 PSNR (`Ep 150`) | 相比 `FSR1` / `Lanczos3` | `VMAF-NEG` (`Ep 150`, vs `64.12`) | $E_{\text{temporal}}$ (`Ep 150`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`client_L_540p_noprior`** | `12.19 K` / `1.568 GMACs` | **`28.7602 dB`** (`Ep 150`) | `28.7602 dB` | `+1.940 dB` / `+0.159 dB` | **`66.14`** (`+2.02`) | `0.012475` |
| **`client_S_540p_noprior`** | `40.50 K` / `5.225 GMACs` | **`28.9663 dB`** (`Ep 150`) | `28.9663 dB` | `+2.146 dB` / `+0.365 dB` | **`67.23`** (`+3.11`) | `0.012344` |
| **`client_S_540p_prior`** | `41.50 K` / `5.225 GMACs` | **`28.9828 dB`** (`Ep 149`) | `28.9827 dB` | `+2.163 dB` / `+0.382 dB` | **`67.35`** (`+3.23`) | `0.012239` |
| **`client_P_540p_prior`** | `58.10 K` / `29.412 GMACs` | **`29.4139 dB`** (`Ep 144`) | `29.4136 dB` | **`+2.594 dB` / `+0.813 dB`** | **`69.24`** (`+5.12`) | **`0.011881`** (最优 `0.011878`) |

- **核心结论**：
  - **编码先验消融成立**：同 `5.225 GMACs` 算力下，`client_S_540p_prior` 在 PSNR（`+0.0165 dB`）、VMAF-NEG（`+0.12`）与时域稳定性 $E_{\text{temporal}}$（`0.012239 < 0.012344`）三项指标上全面优于 `noprior` 基线；
  - **轻量极致逼近教师**：旗舰学生 `client_P_540p_prior`（仅 `58.10 K` 参数）最终精度逼近 10-block 教师 `TA-Net`（`29.6254 dB`）仅 `0.21 dB` 差距，全面超越 `FSR 1.0` 与 `Lanczos3`。

### 3. Stage 5–7 部署导出与 SR-Aware ABR 仿真成绩单

#### (1) Stage 5 RepConv 重参数化折叠 & Stage 6 Shader 二进制权重（源自 [`reports/export_fold_summary.json`](./reports/export_fold_summary.json) & [`reports/shader_pack_summary.json`](./reports/shader_pack_summary.json)）

| 模型标识 | 折叠最大绝对误差 (`fold_max_abs_err`) | FP16 vs FP32 精度 (`dB`) | 导出部署权重 (`outputs/exported/`) | Shader 打包体积 (`client_sdk/shaders/`) |
| :--- | :---: | :---: | :--- | :---: |
| **`client_L_540p_noprior`** | `0.0` | `62.18 dB` | `client_L_540p_noprior_best_deploy.pt` | **`24.87 KB`** (12 tensors) |
| **`client_S_540p_noprior`** | `6.56e-7` | `61.58 dB` | `client_S_540p_noprior_best_deploy.pt` | **`80.47 KB`** (14 tensors) |
| **`client_S_540p_prior`** | `8.34e-7` | `61.13 dB` | `client_S_540p_prior_best_deploy.pt` | **`82.77 KB`** (18 tensors) |
| **`client_P_540p_prior`** | `7.75e-7` | `61.58 dB` | `client_P_540p_prior_best_deploy.pt` | **`115.38 KB`** (20 tensors) |

#### (2) Stage 7 SR-Aware ABR 离散事件仿真（100 条真实带宽轨迹，源自 [`reports/abr_sim_summary.json`](./reports/abr_sim_summary.json)，`vmaf_cap = 88.0`）

| 调度策略 | 下载流量 (`MB/min`) | CDN 带宽节省 | 平均等效 `VMAF-NEG` | 卡顿率 (`Rebuffering Ratio`) |
| :--- | :---: | :---: | :---: | :---: |
| **Standard ABR** | `14.634 MB/min` | 基线 | `78.26` | `1.024%` |
| **SR-Aware ABR** | **`7.035 MB/min`** | **`-51.93%`** | **`83.35`** (**`+5.09`**) | **`0.521%`** (**降低 `49.1%`**) |

---

## 二、 新实例环境恢复与后续实验 SOP

> **前提确认**：如果要在新实例做消融对比实验或复用数据集，请确认不要在两台在线实例间共享写入同一个云盘目录（并行双实例隔离见 [`pro6000-2.md`](./pro6000-2.md)）。

### 第 1 步：在新 Colab Notebook 挂载 Google Drive

在新实例的第一个代码单元格运行：

```python
from google.colab import drive
drive.mount('/content/drive')
```

*(如果通过无头 SSH / VS Code 接入，建议顺手打开根目录 [`colab_keepalive.ipynb`](./colab_keepalive.ipynb)，选 **Existing Jupyter Server → `http://172.28.0.12:9000`** 中的 `Python 3` 内核运行，使 `kernels=1` 防 2 小时闲置回收。)*

### 第 2 步：（可选）如果你需要在新实例使用 DSH Web 终端 / AI Agent

- **情况 A（主实例接力，只有这一台机器用主 DSH）**：
  ```bash
  bash /content/gdrive/MyDrive/colab_workspace/init_dsh.sh
  ```
- **情况 B（如果你同时开了另一台实例，需要用隔离版 2 号 DSH 端口 `8878`）**：
  详见 `/content/gdrive/MyDrive/colab/video-chaofen/pro6000-2.md`（使用 `start_dsh_2.sh` + 本地终端 `ssh -L 8878:127.0.0.1:8878 colab-pro6000-2`）。

### 第 3 步：在新实例一键恢复环境与全套产物（推荐加 `--restore-only`）

当前 Stage 1–7 已全部收官落盘。在新实例中只需执行一行命令，即可通过 **4 路并发解压**（约 **`4～5 分钟`**）还原全套源码、`.git` 历史、45 个数据集分片、已收敛权重与守护进程，方便直接查看结果或展开新一轮消融/微调实验：

```bash
bash /content/gdrive/MyDrive/colab/video-chaofen/resume_on_new_instance.sh --restore-only
```

若不加 `--restore-only` 直接运行 `resume_on_new_instance.sh`，流水线 `scripts/auto_full_pipeline.py` 也会由于幂等检测自动秒跳过已完成阶段（Stage 1–4 检测到 `start_epoch=151` 立即跳过）并重新校验 Stage 5–7 收尾导出；如需手动重跑特定阶段：

```bash
cd /root/workspace/video-chaofen
bash scripts/launch_formal_stage4_mps.sh       # 复跑/新参数续训 Stage 4（已完成 150 轮会自动跳过）
python3 -u research_core/fold_and_verify.py    # 单独重跑 Stage 5 重参数化折叠与精度校验
python3 -u client_sdk/pack_shader_weights.py   # 单独重跑 Stage 6 Shader 权重打包
python3 -u abr_simulator/simulate.py           # 单独重跑 Stage 7 ABR 带宽仿真
```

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
