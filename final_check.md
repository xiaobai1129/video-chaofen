# Final Check 清单（实例结束 / 交付前最终核查）

用于记录项目在实例结束、切换或阶段收尾前需要逐项核对的关键检查项。后续有新增检查项可直接按相同格式追加。

---

## 1. 检查 Git 是否全部提交并推送

### 检查命令
```bash
cd /root/workspace/video-chaofen
git status -uall
git branch -a -vv
git log --branches --not --remotes --oneline
```

### 核查要点
- **工作区干净**：`git status -uall` 确认无未提交修改、无遗漏的未跟踪文件（`.gitignore` 忽略的 `dataset/`、`checkpoints/`、`logs/`、`outputs/`、`tools/vmaf` 等除外）。
- **主分支与远端一致**：`main` 与 `origin/main` 指向同一最新提交（且确认已 push）。
- **其他分支核对**：确认本地实验分支（如 `2.0`、`exp/inst2-v2` 等）是否有需要保留、合并或推送的提交。

### 最近一次核查记录（2026-11-17）
- `main` 工作区干净（`nothing to commit, working tree clean`），`HEAD` 与本地 `origin/main` 均在 `8349d2e`（`实例终结前同步`）。
- `2.0` 与 `origin/2.0` 一致（`807c5e4`）。
- 本地分支 `exp/inst2-v2` 另有 1 个未推送提交 `7449280`（仅用于 2 号实例路径绑定，无需合入 `main`）。

---

## 2. 检查工作区与数据是否全部同步到 Google 云盘

### 检查命令
```bash
cd /root/workspace/video-chaofen
bash colab_sync.sh --status
bash colab_sync.sh --verify

# 可选：手动触发一次即时同步
bash colab_sync.sh --sync

# 校验同步目录与云盘无遗漏/大小差异
rsync -rcn --out-format="%n" \
  --exclude='__pycache__' --exclude='*.pyc' --exclude='*.tmp*' --exclude='*.pid' \
  /root/workspace/video-chaofen/src/ /content/gdrive/MyDrive/colab/video-chaofen/src/
```

### 核查要点
- **云盘挂载与守护进程正常**：`/content/gdrive/MyDrive/colab/video-chaofen` 可正常读写，`colab_sync.sh --verify` 原子自检通过。
- **代码、文档、配置与产出同步**：`src`、`manifests`、`configs`、`scripts`、`research_core`、`client_sdk`、`abr_simulator`、`reports`、`tools`、`checkpoints`、`logs`、`outputs` 及根目录文档/脚本已同步到云盘，无缺失或大小不一致。
- **Git 仓库云盘备份最新**：云盘 `.git/` 及 `git_repo_backup.tar.gz` 中的 `main` 引用与本地最新提交一致。
- **数据集分片完整**：云盘 `dataset/compact_shards/shard_index.json`（含 `shard_*.tar` 与 `val_y_cache.tar`）覆盖全部本地 clip。

### 最近一次核查记录（2026-11-17）
- `colab_sync.sh --status` / `--verify` 通过，30s 同步守护进程、保活进程与分片同步进程均正常运行。
- 逐文件核对代码、配置、报告、`checkpoints`、`logs`、`outputs` 及根目录文件：**缺失 0 个、大小差异 0 个**。
- 云盘 `.git/` 与 `git_repo_backup.tar.gz` 均已更新至 `8349d2e`。
- `dataset/compact_shards/shard_index.json` 已同步全部 `1060` 个 clip（45 个分片 + `val_y_cache.tar`），与本地 `dataset/raft_flow`（1060 个）完全一致。

---

## 3. 待补充检查项

- [ ] （后续想到什么继续补充在此处）
