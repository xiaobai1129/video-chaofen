# video-chaofen 跨实例迁移与 V3 接力交接文档 (`jiaojie.md`)

> **文档定位**：记录项目 **V1 / V2 历史收官基线**、**V3 全栈方案当前运行进展**，以及当当前 Colab GPU 实例接近 24 小时上限被回收时，在**新实例上一条命令无损接力续训 V3 Stage 1–7** 的完整交接 SOP。  
> - 运维细节参见 [`COLAB_OPS.md`](./COLAB_OPS.md)；算法诊断参见 [`idea3.md`](./idea3.md)；论文补实验路线参见 [`paper/list.md`](./paper/list.md)。

---

## 一、 已归档里程碑与历史基线

- **唯一云盘主目录**：`/content/gdrive/MyDrive/colab/video-chaofen`
- **本地工作区**：`/root/workspace/video-chaofen`
- **Round-1（V1）**：完整归档于 `archive/round1_150ep/`，审计报告见 [`reports/round1_v1_badcase_and_bdrate.json`](./reports/round1_v1_badcase_and_bdrate.json)。
- **Round-2（V2，150 Epoch 收官）**：`main @ 8349d2e / fec661c`，检查点位于 `checkpoints/ta_540p_*.pt` 与 `checkpoints/client_*_540p_*.pt`，完整报告见 [`reports/round2_v2_badcase_and_bdrate.json`](./reports/round2_v2_badcase_and_bdrate.json)（64 条 540p 验证流上 `Client-P` 达到 `29.278 dB / VMAF-NEG 62.00 / BD-rate vs 1080p -21.38%`）。

---

## 二、 当前状态：V3 全栈正式全量流水线（`run_v3_graduation_pipeline.py --mode formal`）

V3 已把 [`idea3.md`](./idea3.md)（`#301–#320`）全部代码改造完成，并通过全套单元测试与无头 OpenGL ES 3.2 验证（`reports/pilot_v3/` 10 模型 `fold=0.0`, `bake<1e-6`, `blob 36–407 KB < 420 KB`, `GLES vs FP16 73.71–75.29 dB`），当前已进入**正式全量 7 阶段长训**：

| 阶段 | 执行模块 | 关键配置与状态 |
| :--- | :--- | :--- |
| **Stage 1** ✅ | [`scripts/data_governance/build_v3_supplement.py`](./scripts/data_governance/build_v3_supplement.py) | **已完成**：产出 `4,180` 条 train-only 增补流（[`manifests/v3_supplement_streams.jsonl`](./manifests/v3_supplement_streams.jsonl)），已原子上传云盘 `dataset/compact_shards/v3_supplement.tar`（`6,205.5 MB`）并提交 Git（`c7616ca`） |
| **Stage 2** 🔄 | [`research_core/train_upper_bound.py`](./research_core/train_upper_bound.py) | **正在运行**：`T=7` 双向光流+包长比多帧上限教师（`540p` & `720p` 各 45 Epoch，`~4.6–4.8h/分辨率`，每 `50 步/120s` 步级断点同步云盘）；`UB-540p` 第 9 轮 Val PSNR 已达 **`29.654 dB`**（已超 V2 120 轮单帧 `TA-Net`） |
| **Stage 3** ⏳ | [`research_core/train_multi_client_gpu.py`](./research_core/train_multi_client_gpu.py) | 排队自动执行：`540p (×2)` 与 `720p (×1.5)` 五档 V3 学生（`L:prior, L:noprior, S:noprior, S:prior, P:prior`）各 150 Epoch，`--compile` + 全层 QAT + `baked-FP16` Pareto Soup（约 `30–37h`，`25 步/120s` 步级同步 `checkpoints/v3/`） |
| **Stage 4–7** ⏳ | `train_chroma_head.py` → `fold_and_verify.py` → `pack_shader_weights.py` → `verify_compute_shader.py` / `sender_opt` / `hot_vod` → `eval` & `abr_simulator` | 排队自动执行：双倍率 `UV` 头、10 模型折叠打包（FP16 + INT8）、GLES 3.2 逐像素校验、双群体共享编码寻优、热片 `336B/2s` 独立赛道、双倍率 BD-rate（PCHIP+Akima / VMAF-NEG+Phone）与三桶 ABR 省流仿真，每步自动提交 `reports/v3` 至 Git 与云盘（合计约 `1h`） |

> **预计总周期**：V3 全量 7 阶段共约 **42–48 小时**，超出单台 Colab 实例 24 小时生命周期约 1 轮次，因此需通过下文第 3 节单命令在新实例上无缝接力收官。

---

## 三、 新 Colab 实例无缝接力 SOP（旧实例满 24h 后执行）

### 第 1 步：在新实例 Notebook 挂载 Google Drive
```python
from google.colab import drive
drive.mount('/content/drive')
```

### 第 2 步：运行 `keep_alive.ipynb` 挂载保活内核（`k=0 -> k=1`）
在 VS Code 打开工作区内的 [`keep_alive.ipynb`](./keep_alive.ipynb)（或先在终端执行完第 3 步恢复后再打开）：
- 右上角 **Select Kernel → Existing Jupyter Server... → `http://172.28.0.12:9000` → Python 3**（或通过官方 `Google Colab` 扩展选择当前已有 Server），运行单元格看到 `✅ [OK] Colab Jupyter ... kernels=1`。

### 第 3 步：一条命令恢复全部数据并自动从断点续跑 V3！
```bash
bash /content/gdrive/MyDrive/colab/video-chaofen/resume_on_new_instance.sh
```
说明：`resume_on_new_instance.sh` 会自动在几分钟内 4 并发解压 46 个基础分片 + `v3_supplement.tar`、校验恢复后的数据集清单、打印 `checkpoints/` 与 `checkpoints/v3/` 断点摘要、写入 `logs/v3_pipeline.enabled` 并通过 `setsid -f` 拉起 `scripts/run_v3_graduation_pipeline.py --mode formal`：
- Stage 1 检测到 `manifests/v3_supplement_streams.jsonl` 与本地文件完整后**自动秒跳过**；
- Stage 2 若已完成某分辨率（`epoch_completed=True` 且 `epoch >= 45`）**自动秒跳过**，否则从 `ub_{res}_latest.pt` 步级断点精确续跑；
- Stage 3 直接从 `checkpoints/v3/client_*_latest.pt` 的步内断点（`step_in_epoch` + 优化器/调度器/EMA/RNG 状态）继续训完 150 轮并全自动跑完 Stage 4–7。

*(若仅恢复环境不自动拉起训练，加 `--restore-only` 参数。)*

---

## 四、 实时监控与体检命令
```bash
# 查看 V3 全量总控实时日志
tail -f /root/workspace/video-chaofen/logs/v3/v3_formal_pipeline.log

# 查看 Stage 2 / Stage 3 各模型验证曲线
cat /root/workspace/video-chaofen/logs/v3/ub_540p_metrics.csv
tail -n 20 /root/workspace/video-chaofen/logs/v3/client_S_540p_prior_metrics.csv

# 查看 GPU、守护进程、V3 流水线、Git HEAD 与心跳
nvidia-smi
bash /root/workspace/video-chaofen/colab_sync.sh --status
```
