# video-chaofen 跨实例迁移交接文档 (`jiaojie.md`)

> **文档定位**：记录项目 **第一轮（V1）归档成果与真实 BD-rate 基线**，以及 **第二轮（V2，`idea2.md` 全量算法升级）已就绪状态**。切到满血 24h 新 Colab 实例后，只需挂载云盘并运行一条命令即可直接从 Epoch 1 开训 V2 全套模型并全自动收官（Stage 4 -> Stage 5 折叠/先验烘焙验证 -> Stage 6 Shader 打包 -> Stage 7 真实 BD-rate & ABR 仿真）。
> - 在新实例启动 AI Agent 时，请先让它阅读本文件及 [`agent-colab.md`](./agent-colab.md)、[`idea2.md`](./idea2.md)。
> - 通用保活与四层防断连规范参见 [`agent-colab.md`](./agent-colab.md) 经验 10；运维细节参见 [`COLAB_OPS.md`](./COLAB_OPS.md)。

---

## 一、 统一归口状态与第一轮（V1）归档基线

- **唯一云盘主目录**：`/content/gdrive/MyDrive/colab/video-chaofen`（原 `video-chaofen-2` 与分支 `2.0` 已完整并入 `main` 并归口删除）
- **本地工作区**：`/root/workspace/video-chaofen`
- **Round-1（V1）归档目录**：`archive/round1_150ep/{inst1_main,inst2_branch20}/`（完整保留第一轮 150 轮最优权重、日志、导出 `.pt`、`.bin` 与报告；顶层 `checkpoints/` 已清理干净，仅保留已收敛教师 `ta_540p_best.pt` 与 `ta_540p_latest.pt`，避免 V2 续训误加载 V1 权重）。

### 第一轮（V1）64 条验证集真实全指标审计（[`reports/round1_v1_badcase_and_bdrate.json`](./reports/round1_v1_badcase_and_bdrate.json)）

基准：`A1_lanczos3` (`28.368 dB` / `VMAF-NEG 57.04` / `Etemp 0.013255`)；`A1plus_fsr1` (`26.610 dB` / `VMAF-NEG 57.07` / `Etemp 0.018041`)。

| 模型 (`v1`, `ep 150` 最优) | `PSNR-Y` (vs Lanc) | `VMAF-NEG` (vs Lanc) | $E_{\text{temporal}}$ | `BD-rate (VMAF-NEG vs Lanc)` | `BD-rate (vs 1080p)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`client_L_540p_noprior`** | `28.523 dB` (`+0.155`) | `58.75` (`+1.71`) | `0.013078` | `-8.717%` | `-11.040%` |
| **`client_S_540p_noprior`** | `28.731 dB` (`+0.363`) | `59.81` (`+2.77`) | `0.012948` | `-13.917%` | `-6.517%` |
| **`client_S_540p_prior`** | `28.746 dB` (`+0.378`) | `59.85` (`+2.81`) | `0.012842` | `-13.972%` | `-8.171%` |
| **`client_P_540p_prior`** | **`29.170 dB`** (`+0.802`) | **`61.64`** (`+4.60`) | **`0.012486`** | **`-21.056%`** | **`-20.155%`** |

> 真实 ABR 仿真暴露短板：`540p+SR` 等效 VMAF-NEG 尚未跨过 `88.0` 封顶阈值（`cdn_bytes_saving_pct = 0.0%`），且 `Client-S` 存在局部边缘过冲（`halo_overshoot = 0.136`）与高 CRF / Live 弱网流退化。这正是 V2（`idea2.md`）集中解决的目标。

---

## 二、 第二轮（V2，`idea2.md`）已就绪升级清单

1. **零推理开销微架构升级**（[`research_core/client_archs/models.py`](./research_core/client_archs/models.py)）：
   - 解锁 **`client_L_540p_prior`** 等全 5 档（`L:prior, L:noprior, S:noprior, S:prior, P:prior`）；
   - 五分支串并联 **`SeqECBRepConv2d`** 全层覆盖 `head` + `body` + `tail`（折叠误差 `< 5e-6`）；
   - **Catmull-Rom `bicubic` 底座 + 逐通道 `PReLU`** + **模 8 宏块相位偏置（`phase_bias`）**；
   - **5D 无碰撞先验 + 全层 CPU 预折叠（`bake_segment_prior`）**：2 秒分片换段时于 CPU 预折进各层卷积核（验证误差 `< 6e-6`），端侧着色器 **0.00 FiLM MACs**。
2. **蒸馏、时序与防过冲损失升级**（[`research_core/losses_distill/losses.py`](./research_core/losses_distill/losses.py)）：
   - **2x2 Haar 小波高频置信蒸馏（`WaveletHFDistillLoss`）**；
   - **非对称防过冲边缘损失（`2.0x` overshoot penalty）+ Strict-FP32 3 尺度 `1 - MS-SSIM_Y`**；
   - **`T=5` 窗口多跳光流一致 + 二阶运动加速度平滑（`MultiHopTemporalLoss`）**。
3. **数据课程、大视野三阶段与半精度鲁棒性**（[`research_core/train_multi_client_gpu.py`](./research_core/train_multi_client_gpu.py)）：
   - 保留 `train_multi_client_gpu.py` 全内存 MP4 + GPU 常驻光流极速底座与 `Client-P micro_bs=96` 高频步进；
   - 两候选纹理能量竞标裁剪（70%）+ 难例重要性采样（Phase B/C `1.35x`）+ `10%` BT.709 8-bit 抖动；
   - Phase C（`Ep 132+`）切 `256` 大 Patch 微调 + 最后 `8` 轮 **STE-FP16 QAT** + 收官 **Dual-EMA Model Soup**。
4. **小规模 3-Epoch 全流程端到端试跑验收已通过**（`Phase A -> B -> C + QAT + Model Soup + libvmaf`）：
   - 全 5 档模型显存峰值 **`82.81 GB`**（`< 96 GB`），折叠误差 `0.0`，CPU 先验烘焙误差 `5.96e-8`（`< 1e-5`），FP16 对齐 PSNR **`62.82–62.89 dB`**（[`pilot_v2_fold_summary.json`](./reports/pilot_v2_fold_summary.json)）；
   - Shader 体积 `26.22–140.55 KB`（<< `500 KB` 限制，[`pilot_v2_shader_summary.json`](./reports/pilot_v2_shader_summary.json)），`sender_opt` 双人群 Pareto 搜索与 `abr_simulator` 全链路打通（[`sender_opt_pareto.json`](./reports/sender_opt_pareto.json)）。

---

## 三、 新 Colab 实例一键开训第二轮全量实验 SOP

### 第 1 步：挂载 Google Drive（并挂起保活内核）
```python
from google.colab import drive
drive.mount('/content/drive')
```
> 若全程通过无头 SSH / VS Code 接入，请立即打开 [`colab_keepalive.ipynb`](./colab_keepalive.ipynb)，右上角选 **Existing Jupyter Server → `http://172.28.0.12:9000` → Python 3** 运行并保持，避免 2h `kernels=0` 回收。

### 第 2 步：（可选）拉起 DSH Web 终端
```bash
bash /content/gdrive/MyDrive/colab_workspace/init_dsh.sh
```

### 第 3 步：一条命令恢复 70GB 数据集并全自动开跑 V2 全量 150 轮！
```bash
bash /content/gdrive/MyDrive/colab/video-chaofen/resume_on_new_instance.sh
```
说明：`resume_on_new_instance.sh` 会自动在 ~4–5 分钟内 4 并发解压 45 个数据集分片、秒跳过已完成的 Stage 1–3，然后由 `auto_full_pipeline.py` 自动拉起 [`scripts/launch_formal_stage4_mps.sh`](./scripts/launch_formal_stage4_mps.sh) 开始 **V2 5 模型 150 轮联合蒸馏**，并在完成后自动跑 **Stage 5–7（折叠验证 -> Shader 打包 -> 真实 64 流 BD-rate 与 Badcase 对比 -> ABR 仿真 -> 云盘同步）**。

*(若需先手动检查再开机，加 `--restore-only` 恢复后手动运行 `bash /root/workspace/video-chaofen/scripts/launch_formal_stage4_mps.sh`。)*

---

## 四、 监控与体检命令
```bash
# 查看 Stage 4 V2 实时训练日志
tail -f /root/workspace/video-chaofen/logs/formal_client_shared_gpu_540p.log

# 查看 GPU、云盘守护与当前进度
nvidia-smi
bash /root/workspace/video-chaofen/colab_sync.sh --status
```
