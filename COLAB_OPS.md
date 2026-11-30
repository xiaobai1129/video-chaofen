# video-chaofen：Colab 跨实例同步、保活与恢复运维手册

> 本文档专用于 `video-chaofen`（CodecSR-Client）项目在 Google Colab 环境下的 **实时云盘同步、防断连保活、数据集分片恢复与实例收尾刷盘** 操作说明（结项定稿版）。  
> - **项目概览、全栈技术与最终效果**：见 [`README.md`](./README.md)  
> - **全周期演进复盘与实验归档**：见 [`项目结项总结.md`](./项目结项总结.md)  
> - **通用 Colab 工程方法论（20 条跨项目经验）**：见 [`agent-colab.md`](./agent-colab.md)

---

## 一、 本地与云盘资产映射

```text
/root/workspace/video-chaofen/              <->   /content/gdrive[/MyDrive]/colab/video-chaofen/
├── README.md / 项目结项总结.md / COLAB_OPS.md    # 项目主说明、结项总结报告与运维手册（实时同步）
├── colab_sync.sh / flush_gdrive_before_shutdown.sh # 四路挂载自适应同步 / 保活 / 关机前推清 DriveFS 队列
├── keep_alive.ipynb / colab_keepalive.ipynb      # VS Code / Jupyter 会话保活笔记本
├── resume_on_new_instance.sh                     # 新实例单命令全自动恢复与 V3 训练入口
├── requirements_lock.txt / requirements_project.txt
├── git_repo_backup.tar.gz                        # (云盘端) .git 单包原子备份（严禁直接 rsync .git/）
├── paper/                                        # 论文综述框架与实验清单
├── src/
│   ├── gdrive_sync.py                            # 第 1 层：Python 原子写入 (.tmp + os.replace + os.sync)
│   ├── keepalive.py                              # 45s 后台看门狗（FUSE/Jupyter/同步自愈、23.5h 预同步）
│   └── jupyter_ws_keepalive.py                   # 容器内无头本地 Jupyter WebSocket 保活（维持 k>=1, c>=1）
├── checkpoints/
│   ├── ta_540p_*.pt & client_*.pt & external_sota/# V2 归档权重与外部零样本 SOTA 对照权重
│   └── v3/                                       # V3.5 冻结权重（ub_{540p,720p}_*、10 档学生、chroma_*）
├── logs/
│   ├── keepalive_heartbeat.json                  # 45s 保活心跳与状态遥测
│   ├── master_pipeline.log & exp0*_*.log         # 十项补充推理总控与分项日志
│   └── v3/                                       # V3 正式训练流水线日志与各模型 metrics CSV
├── outputs/ & reports/
│   ├── reports/paper_inf/                        # ★ EXP-INF-01..10 全部 22 份 JSON 报告与 visual_crops/
│   └── reports/v3/ & outputs/v3/                 # ★ V3.5 结项报告、SHA256 指纹、导出模型与 FP16/INT8 权重包
├── manifests/                                    # 训练/验证/25 场景盲测流清单与去重审计报告
└── dataset/
    ├── y_cache/gt_compact/encoded/raft_flow/     # (纯本地 NVMe) 紧凑数据与 1400 条 test_full24 编码流
    ├── .cache_*.json                             # 内容寻址公共基线与 1080p 原生 RD 评测缓存（24 个）
    └── compact_shards/                           # (云盘端) 45 基础训练分片 + v3_supplement.tar +
                                                  # 4 个推理评测包 (v35_eval_encoded / val_y_cache / test25_eval_pack / test25_full24_encoded)
```

---

## 二、 新 Colab 实例迁移与恢复（核心入口）

当旧实例接近 24 小时被回收、切到新 Colab GPU 实例后，先挂载 Google Drive：

```python
from google.colab import drive
drive.mount('/content/drive')
```

### 场景 1：无损接力，继续自动跑完 V3 7 阶段训练与评测（推荐）
直接在终端执行这一行命令：

```bash
bash /content/gdrive/MyDrive/colab/video-chaofen/resume_on_new_instance.sh
```

脚本会自动顺序完成以下步骤：
1. **挂载路径归一化**：兼容识别 `/content/drive/MyDrive` 并建立 `/content/gdrive/MyDrive` 软链接；
2. **环境工具按需补齐**：仅在缺失时通过 `apt` 安装 `p7zip-full`、`rsync`、`ffmpeg`；
3. **代码、文档、`paper/`、Git 与检查点恢复**：调用 `colab_sync.sh --restore` 拉取最新代码、`paper/`、`.git` 历史、`checkpoints/v3/`、日志并安装 `requirements_project.txt`（不覆盖 Colab 预装 `torch/cuda`），同时拉起后台同步、保活与分片守护进程；
4. **数据集分片 4 并发增量解包 + 清单对账自愈**：以最多 4 路并发解压 `val_y_cache.tar`、`shard_0000..0044.tar` 及 `v3_supplement.tar`（`6.2 GB`，逐片写入 `.restored_shards.txt` 跳过已恢复分片），随后运行 [`scripts/data_governance/reconcile_restored_dataset.py`](./scripts/data_governance/reconcile_restored_dataset.py) 核验基础湖清单与物理文件一致性；
5. **启动 CUDA MPS 与 V3 全量流水线**：启动 `nvidia-cuda-mps-control -d`，打印 `checkpoints/` 与 `checkpoints/v3/` 最新断点摘要，写入 `logs/v3_pipeline.enabled`，并通过 `setsid -f` 幂等拉起 [`scripts/run_v3_graduation_pipeline.py`](./scripts/run_v3_graduation_pipeline.py) `--mode formal`（Stage 1/2/3 等已完成部分自动跳过，未完成模型直接从最新 2 分钟步级检查点无缝续跑）。

### 场景 2：只恢复全量训练环境与数据，不自动拉起训练流水线
```bash
bash /content/gdrive/MyDrive/colab/video-chaofen/resume_on_new_instance.sh --restore-only
```
加上 `--restore-only` 后会完成上述恢复、守护进程与 MPS 启动并清除 `v3_pipeline.enabled`，**不会**自动拉起总控流水线，方便手动调试或通过 `--from-stage N` 从指定阶段切入。

### 场景 3：仅推理/评测最小快速恢复（3 路并发，约 2–4 分钟，跳过 80GB+ 训练分片）
若只需在新实例上复现/查验 V3.5 冻结权重与 `reports/paper_inf/` 十项推理评测，无需解压 45 个训练分片，直接执行以下最小恢复脚本即可：

```bash
set -euo pipefail
mkdir -p /root/workspace/video-chaofen/logs /root/workspace/video-chaofen/dataset /root/workspace/video-chaofen/checkpoints/v3
GDRIVE=""
for _cand in /content/gdrive/MyDrive/colab/video-chaofen /content/drive/MyDrive/colab/video-chaofen /content/gdrive/colab/video-chaofen /content/drive/colab/video-chaofen; do
  [ -d "$_cand" ] && GDRIVE="$_cand" && break
done

cd /root/workspace/video-chaofen
rm -rf .git
tar -xzf "$GDRIVE/git_repo_backup.tar.gz" -C /root/workspace/video-chaofen
git checkout -f HEAD -- .
cp -uf "$GDRIVE/.gitconfig" /root/.gitconfig 2>/dev/null || true
chmod +x *.sh scripts/*.sh

(
  rsync -a --update "$GDRIVE/checkpoints/v3/" /root/workspace/video-chaofen/checkpoints/v3/
  rsync -a --update "$GDRIVE/reports/paper_inf/" /root/workspace/video-chaofen/reports/paper_inf/
) & P1=$!
(
  for f in v35_eval_encoded.tar val_y_cache.tar test25_full24_encoded.tar test25_eval_pack.tar; do
    tar -xf "$GDRIVE/dataset/compact_shards/$f" -C /root/workspace/video-chaofen
  done
  cp -f "$GDRIVE"/dataset/.cache_*.json /root/workspace/video-chaofen/dataset/
) & P2=$!
(
  pip install -q -r requirements_project.txt lpips dists-pytorch pytorch-msssim scikit-image gdown
) & P3=$!
wait "$P1" "$P2" "$P3"
```

---

## 三、 日常同步、状态查看与校验命令

```bash
cd /root/workspace/video-chaofen
bash colab_sync.sh --sync      # 立即执行全量同步（含 git_repo_backup.tar.gz、paper、checkpoints/v3、日志与代码）
bash colab_sync.sh --status    # 查看同步守护进程、保活进程、V3 Pipeline 进程、Git HEAD 与最新心跳状态
bash colab_sync.sh --verify    # 端到端校验原子写入、云盘同步、保活心跳与 GPU 状态
bash colab_sync.sh --daemon    # 仅确保 30s 后台云盘同步守护进程处于运行状态
bash colab_sync.sh --keepalive # 仅确保 45s 保活看门狗处于运行状态
bash colab_sync.sh --snippets  # 输出 Colab Notebook / 浏览器 Console 前端防休眠代码片段
```

---

## 四、 实时同步、数据集分级存储与防断连机制

### 1. 三层实时持久化 + 阶段性 Git 闭环
- **第 1 层（Python 内部双频原子写入，核心防损）**：
  - `train_multi_client_gpu.py`（每 `25` 步 / `120s` 与每轮结束）和 `train_upper_bound.py`（每 `50` 步 / `120s` 与每轮结束）均通过 `_rel_to_project()` 动态映射 `checkpoints/v3/*` 与 `logs/v3/*` 相对路径，调用 [`src/gdrive_sync.py`](./src/gdrive_sync.py) 的 `atomic_torch_save` + `sync_epoch_to_gdrive`（`.tmp + os.replace() + os.sync()`）同步至云盘，确保任意时刻断连最多损失 2 分钟算力；
- **第 2 层（30 秒后台增量同步守护进程）**：由 `colab_sync.sh` 通过 `setsid -f` 启动 `/tmp/video-chaofen_gdrive_sync_daemon.sh`，每 30 秒使用 `rsync -a --update --inplace` 将 `src / manifests / configs / scripts / research_core / client_sdk / abr_simulator / reports / paper / checkpoints / logs / outputs` 及根目录文档与 `.ipynb` 同步至云盘，每 5 分钟原子刷新一次 `git_repo_backup.tar.gz`；
- **第 3 层（紧凑数据集分片与 V3 增补集归档）**：基础数据集分 45 片 `shard_*.tar` + `val_y_cache.tar` 由 [`compact_shard_sync_daemon.py`](./scripts/data_governance/compact_shard_sync_daemon.py) 管理；V3 Stage 1 生成的 `dataset/v3_supplement` 与 `manifests/v3_supplement_streams.jsonl` 由总控脚本一次性原子打包为云盘 `dataset/compact_shards/v3_supplement.tar`（`6.2 GB`）；
- **Git 阶段自动提交**：`run_v3_graduation_pipeline.py --mode formal` 在 Stage 1（增补清单）与 Stage 4/5/6/7（`reports/v3`）完成后自动执行 `git commit` 并触发 `colab_sync.sh --sync` 刷新云盘 `.git` 与压缩备份。

### 2. 本地 NVMe + `/dev/shm` 分级水位缓存（[`research_core/compact_storage.py`](./research_core/compact_storage.py)）
- 全量数据集以纯本地紧凑格式存储于 NVMe（`crf=10, keyint=8` 全范围短 GOP MP4 + `compact_int8_v1` 光流与 `1-bit packbits` 遮挡掩码），禁止软链到 Google Drive FUSE；
- 读取时优先利用 `/dev/shm/chaofen_y_pool` 配合 `torch.load(..., mmap=True)` 共享物理内存，并受余量地板保护（`SHM_LR_MIN_FREE_BYTES = 32 GiB`，`SHM_GT_MIN_FREE_BYTES = 72 GiB`）；Stage 3 训练前若可用 RAM 紧张会自动回收 `/dev/shm` 以保障全量 MP4 驻留 Host RAM 与 RAFT 驻留 GPU VRAM。

### 3. 防断连“后端 + 前端”双保险与终端脱离规范
- **后端看门狗（`src/keepalive.py`）**：每 45 秒向本地 Jupyter `/api/status` 发送只读心跳并监控 `kernels`/`connections`（`k=0 & c=0` 时发出 `session_risk` 预警）、刷新 `logs/keepalive_heartbeat.json` 至云盘、监控 30s 同步守护进程与 **V3 流水线（当存在 `logs/v3_pipeline.enabled` 且未生成 `logs/v3_pipeline_all_done.flag` 时，若 `run_v3_graduation_pipeline.py` 意外退出则自动以 `--mode formal` 拉起续训）**、在运行满 23.5 小时（`84600s`）时主动触发一次全量云盘同步、在 GPU 空闲时执行短命子进程 CUDA 脉冲，并清理过期 `.tmp` 文件；
- **前端保活（关键，避免 ~2h 闲置回收）**：纯靠 SSH/后台 `setsid` 启动任务时 Jupyter `kernels=0, connections=0`，即便开启后台执行也可能在 ~2 小时被回收。请直接打开 [`keep_alive.ipynb`](./keep_alive.ipynb)（或 [`colab_keepalive.ipynb`](./colab_keepalive.ipynb)），在 VS Code 中选 **Existing Jupyter Server → `http://172.28.0.12:9000` → Python 3**（或使用官方 `Google Colab` 扩展连接**当前已有 Server**，切勿误选 `/usr/bin/python3`）运行，确认 `colab_sync.sh --status` 显示 `jupyter=k=1,c=1`；浏览器用户同时开启 **后台执行** 并将 `colab.research.google.com` 加入标签页休眠白名单；
- **进程启动规范**：所有长时训练与后台任务必须使用 `setsid -f` 脱离控制终端，并带 `python3 -u` 禁用日志缓冲：
  ```bash
  setsid -f bash -c "cd /root/workspace/video-chaofen && PYTHONPATH=/root/workspace/video-chaofen PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 -u scripts/run_v3_graduation_pipeline.py --mode formal >> logs/v3/v3_formal_pipeline.log 2>&1" </dev/null >/dev/null 2>&1
  ```

---

## 五、 实例释放/关机前最终核查与云盘刷盘

在销毁或重置 Colab 实例前，按以下三步确保全部资产 100% 落入 Google 云端：
1. **Git 状态核查**：运行 `git status -uall` 确认无未提交源码或报告修改；
2. **同步与一致性自检**：运行 `bash colab_sync.sh --sync && bash colab_sync.sh --verify` 刷新 `git_repo_backup.tar.gz` 与云盘目录；
3. **推清 DriveFS 本地上传队列（绝对最后一步）**：执行 `bash flush_gdrive_before_shutdown.sh --yes`（内部校验 DriveFS SQLite `operations=0` 并调用 `drive --push_changes_and_quit` 推完队列后安全卸载云盘）。
