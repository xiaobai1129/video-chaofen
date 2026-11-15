# video-chaofen：Colab 跨实例同步、保活与恢复运维手册

> 本文档专用于 `video-chaofen`（CodecSR-Client）项目在 Google Colab 环境下的 **实时云盘同步、防断连保活、数据集分片备份与跨实例无缝续训** 操作说明。  
> - **项目背景、算法原理、目录结构与训练/迭代命令**：见 [`README.md`](./README.md)  
> - **跨项目可复用的通用 Colab 工程方法论**：见 [`agent-colab.md`](./agent-colab.md)

---

## 一、 本地与云盘资产映射

```text
/root/workspace/video-chaofen/          <->   /content/gdrive/MyDrive/colab/video-chaofen/
├── README.md / COLAB_OPS.md / agent-colab.md # 项目文档与 Colab 规范（实时同步）
├── colab_sync.sh                             # 一键同步 / 恢复 / 守护进程 / 保活 / 校验脚本
├── colab_keepalive.ipynb                     # VS Code / Jupyter 会话保活笔记本（将 k=0 转为 k=1）
├── resume_on_new_instance.sh                 # 新实例单命令全自动恢复与续训入口
├── requirements_lock.txt / requirements_project.txt
├── git_repo_backup.tar.gz                    # (云盘端) .git 完整提交历史，每 5 分钟刷新
├── src/
│   ├── gdrive_sync.py                        # 第 1 层：Python 原子写入 (.tmp + os.replace + os.sync)
│   └── keepalive.py                          # 45s 后台保活看门狗（FUSE/Jupyter/同步与流水线自愈、23.5h 预同步）
├── checkpoints/                              # 双频原子检查点（2 分钟步级 *_latest.pt + *_best.pt）
├── logs/                                     # 无缓冲训练日志、*_metrics.csv、keepalive_heartbeat.json
├── outputs/ & reports/                       # 导出模型、评测报告与 ABR 仿真结果
└── dataset/
    ├── y_cache/gt_compact/encoded/raft_flow/ # (纯本地 NVMe) 紧凑化训练集，绝不直接软链到云盘
    └── compact_shards/                       # (云盘端) 后台分片增量归档：val_y_cache.tar + shard_XXXX.tar + shard_index.json
```

---

## 二、 新 Colab 实例迁移与恢复（核心入口）

当旧实例接近 24 小时被回收、切到新 Colab GPU 实例后，先在 Notebook 挂载 Google Drive：

```python
from google.colab import drive
drive.mount('/content/drive')
```

### 场景 1：无损接力，继续自动跑完未完成的训练与评测阶段
直接在终端执行这一行命令：

```bash
bash /content/gdrive/MyDrive/colab/video-chaofen/resume_on_new_instance.sh
```

脚本会自动顺序完成以下步骤：
1. **挂载路径归一化**：兼容识别 `/content/drive/MyDrive` 并建立 `/content/gdrive/MyDrive` 软链接；
2. **环境工具按需补齐**：仅在缺失时通过 `apt` 安装 `p7zip-full`、`rsync`、`ffmpeg`；
3. **代码、历史与检查点恢复**：调用 `colab_sync.sh --restore` 拉取最新代码、`.git` 历史、检查点、日志并安装 `requirements_project.txt` 增量依赖（不破坏 Colab 预装 `torch/cuda`），同时拉起后台同步与保活进程；
4. **数据集分片 4 并发增量解包 + 清单对账自愈**：以最多 4 路并发解压 `dataset/compact_shards/*.tar` 并逐片写入 `.restored_shards.txt` 跳过已恢复分片（将冷启动恢复由 ~17 分钟缩减至 ~4~5 分钟），随后运行 [`scripts/data_governance/reconcile_restored_dataset.py`](./scripts/data_governance/reconcile_restored_dataset.py) 核验清单与物理文件一致性，自动剔除断连瞬间未凑够最后一个分片的残缺尾部项；
5. **启动 CUDA MPS 与总控流水线**：启动 `nvidia-cuda-mps-control -d`，打印 GPU/磁盘/各模型最新断点摘要，并通过 `setsid -f` 幂等拉起 [`scripts/auto_full_pipeline.py`](./scripts/auto_full_pipeline.py)（已完成阶段自动跳过，直接从最新 2 分钟步级检查点接续）。

### 场景 2：只恢复环境与数据，用于改算法/单跑实验
```bash
bash /content/gdrive/MyDrive/colab/video-chaofen/resume_on_new_instance.sh --restore-only
```
加上 `--restore-only` 后会完成上述第 1～5 步的恢复、守护进程与 MPS 启动，并打印断点摘要，但**不会**拉起 `auto_full_pipeline.py`，方便手动修改算法后单独启动 `Stage 4` 或快速验证实验（具体命令见 [`README.md`](./README.md)）。

---

## 三、 日常同步、状态查看与校验命令

```bash
cd /root/workspace/video-chaofen
bash colab_sync.sh --sync      # 立即执行全量同步（含 git_repo_backup.tar.gz 与权重/日志/代码）
bash colab_sync.sh --status    # 查看同步守护进程、保活进程、Git HEAD 与最新心跳状态
bash colab_sync.sh --verify    # 端到端校验原子写入、云盘同步、保活心跳与 GPU 状态
bash colab_sync.sh --daemon    # 仅确保 30s 后台云盘同步守护进程处于运行状态
bash colab_sync.sh --keepalive # 仅确保 45s 保活看门狗处于运行状态
bash colab_sync.sh --snippets  # 输出 Colab Notebook / 浏览器 Console 前端防休眠代码片段
```

---

## 四、 实时同步、数据集分级存储与防断连机制

### 1. 三层实时持久化架构
- **第 1 层（Python 内部双频原子写入，核心防损）**：训练脚本每 `25` 步 / 每 `120` 秒（以及每个 Epoch 结束）调用 [`src/gdrive_sync.py`](./src/gdrive_sync.py) 的 `atomic_torch_save` 与 `sync_epoch_to_gdrive`，采用 `.tmp + os.replace() + os.sync()` 原子写入本地与云盘，确保任意时刻断连单次损失不超过 2 分钟算力且不损坏权重文件：
  ```python
  from pathlib import Path
  from src.gdrive_sync import sync_epoch_to_gdrive

  sync_epoch_to_gdrive(Path("/root/workspace/video-chaofen"))
  ```
- **第 2 层（30 秒后台增量同步守护进程）**：由 `colab_sync.sh` 通过 `setsid -f` 启动 `/tmp/video-chaofen_gdrive_sync_daemon.sh`，每 30 秒使用 `rsync -a --update --inplace` 将代码、配置、清单、权重、日志与报告同步至云盘，每 5 分钟刷新一次 `git_repo_backup.tar.gz`（排除 `__pycache__`、`*.tmp*`、`*.pid` 与本地大数据集目录）。
- **第 3 层（紧凑数据集后台分片归档守护进程）**：[`scripts/data_governance/compact_shard_sync_daemon.py`](./scripts/data_governance/compact_shard_sync_daemon.py) 在入库期间持续将本地紧凑片段按每 25 个片段打包为不二次压缩的 `shard_XXXX.tar`（外加验证集 `val_y_cache.tar` 与 `shard_index.json`）原子写入云盘 `dataset/compact_shards/`；支持 `--flush` 参数在入库结束后清尾冲刷，并在本地剩余磁盘低于阈值时暂停打包以保护 DriveFS 写回缓存空间。

### 2. 本地 NVMe + `/dev/shm` 分级水位缓存（[`research_core/compact_storage.py`](./research_core/compact_storage.py)）
- 全量数据集以纯本地紧凑格式存储于 NVMe（`crf=10, keyint=8` 全范围短 GOP MP4 + `compact_int8_v1` 光流与 `1-bit packbits` 遮挡掩码），禁止软链到 Google Drive FUSE；
- 读取时优先利用 `/dev/shm/chaofen_y_pool` 配合 `torch.load(..., mmap=True)` 实现多 MPS 进程零拷贝共享物理内存，并强制设置剩余空间地板保护 DataLoader IPC 不爆内存（`SHM_LR_MIN_FREE_BYTES = 32 GiB`，`SHM_GT_MIN_FREE_BYTES = 72 GiB`），触及底线后自动回退读本地 NVMe Page Cache。

### 3. 防断连“后端 + 前端”双保险与终端脱离规范
- **后端看门狗（`src/keepalive.py`）**：每 45 秒向本地 Jupyter `/api/status` 发送只读心跳并解析 `kernels`/`connections` 数（当 `kernels=0 & connections=0` 时在心跳中发出 ~2h 闲置回收预警 `session_risk`）、探测 Google Drive FUSE 活跃度并原子更新 `logs/keepalive_heartbeat.json`、监控 30s 同步守护进程与 `auto_full_pipeline.py`（若启用了 `logs/auto_pipeline.enabled` 且未完工则掉线自动拉起）、在运行满 23.5 小时（`84600s`）时主动触发一次全量云盘同步、在 GPU 空闲时执行短脉冲（检测到有训练负载时自动跳过 `active_workload_skip`），并清理过期 `.tmp` 文件；
- **前端保活（关键，避免 ~2h 闲置回收）**：纯靠 SSH/后台 `setsid` 启动任务时 Jupyter `kernels=0, connections=0`，即便开启后台执行也可能在 ~2 小时被回收。SSH / VS Code 用户推荐直接打开 [`colab_keepalive.ipynb`](./colab_keepalive.ipynb) 运行（`Remote-SSH` 下选 **Existing Jupyter Server → `http://172.28.0.12:9000`**，或使用官方 `Google Colab` 扩展连接已有 Server，切勿误选 `/usr/bin/python3`），确认 `kernels >= 1`；浏览器用户同时开启 **后台执行（Background execution）** 并可运行 `bash colab_sync.sh --snippets` 获取 Cell/Console 保活脚本；同时将 `colab.research.google.com` 加入浏览器内存节省/休眠白名单；
- **进程启动规范**：所有长时训练与后台任务必须使用 `setsid -f` 脱离控制终端，并带 `python3 -u` 禁用日志缓冲：
  ```bash
  setsid -f python3 -u research_core/train_client.py --resume >> logs/run.log 2>&1 </dev/null
  ```
