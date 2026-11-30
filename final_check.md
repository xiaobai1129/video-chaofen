# Final Check 清单（实例结束 / 交付前最终核查）

用于记录项目在实例结束、切换或阶段收尾前需要逐项核对的关键检查项。后续有新增检查项可直接按相同格式追加。

---

## 1. 检查 Git 是否全部提交并推送 / 云盘备份

### 检查命令
```bash
cd /root/workspace/video-chaofen
git status -uall
git branch -a -vv
git log -n 10 --oneline --decorate
git log --branches --not --remotes --oneline
```

### 核查要点
- **工作区干净**：`git status -uall` 确认无未提交修改、无遗漏的未跟踪文件（`.gitignore` 忽略的 `dataset/`、`checkpoints/`、`logs/`、`outputs/`、`tools/vmaf` 等除外）。
- **V3 清单与报告已提交**：确认 `manifests/v3_supplement_streams.jsonl` 与 `reports/v3/` 下各阶段报告已全部 commit。
- **远端 / 云盘历史一致**：若已配置远端凭据则推送 `origin/main`；同时确认云盘 `.git/` 与 `git_repo_backup.tar.gz` 与本地 `HEAD` 一致。

---

## 2. 检查工作区、权重与数据是否全部同步到 Google 云盘

### 检查命令
```bash
cd /root/workspace/video-chaofen
bash colab_sync.sh --status
bash colab_sync.sh --verify

# 可选：手动触发一次即时同步
bash colab_sync.sh --sync

# 校验核心代码、V3 权重与报告目录无遗漏/大小差异
for d in src manifests configs research_core scripts client_sdk abr_simulator reports paper checkpoints/v3 logs/v3; do
  if [ -d "/root/workspace/video-chaofen/$d" ]; then
    echo "=== $d ==="
    rsync -rcn --out-format="%n" \
      --exclude='__pycache__' --exclude='*.pyc' --exclude='*.tmp*' --exclude='*.pid' \
      "/root/workspace/video-chaofen/$d/" "/content/gdrive/MyDrive/colab/video-chaofen/$d/"
  fi
done
```

### 核查要点
- **云盘挂载与守护进程正常**：`/content/gdrive/MyDrive/colab/video-chaofen` 可正常读写，`colab_sync.sh --verify` 原子自检通过。
- **代码、论文目录、配置与产出同步**：`src`、`manifests`、`configs`、`scripts`、`research_core`、`client_sdk`、`abr_simulator`、`reports`（含 `reports/v3/`）、`paper`、`tools`、`checkpoints`（含 `checkpoints/v3/`）、`logs`（含 `logs/v3/`）、`outputs`（含 `outputs/v3/`）及根目录文档/`keep_alive.ipynb`/`colab_keepalive.ipynb` 已同步到云盘，无缺失或大小不一致。
- **Git 仓库云盘备份最新**：云盘 `.git/` 及 `git_repo_backup.tar.gz` 中的 `main` 引用与本地最新提交一致。
- **基础数据集与 V3 增补集分片完整**：
  - 云盘 `dataset/compact_shards/shard_index.json`（45 个分片 + `val_y_cache.tar`）完整；
  - 云盘 `dataset/compact_shards/v3_supplement.tar`（`~6.2 GB`，含 `dataset/v3_supplement/` 与 `manifests/v3_supplement_streams.jsonl`）存在且非空。

---

## 3. 历史核查记录

### 2026-11-17（V2 150 Epoch 收官核查）
- `main` 工作区干净，`HEAD` 与 `origin/main` 均在 `8349d2e`（`实例终结前同步`）；后续合入 V3 代码与试点报告至 `fec661c`。
- `colab_sync.sh --status` / `--verify` 通过；代码、配置、报告、`checkpoints`、`logs`、`outputs` 缺失 `0` 个、大小差异 `0` 个；`dataset/compact_shards/shard_index.json` 覆盖全部 `1060` 个基础 clip（45 个分片 + `val_y_cache.tar`）。

### 2026-11-17（V3 全量启动与 Stage 1 归档核查）
- 新实例通过 `resume_on_new_instance.sh --restore-only` 恢复全量 46 个基础分片（`total_manifest=1062, valid_clips=1062, pruned_cids=0`），完成 `torch.compile` D4/clamp 同步修复、V3 Layer-1 相对路径同步、`train_upper_bound.py` 步级断点续训与 `keep_alive.ipynb` 部署，提交 `eb3e32e`。
- Stage 1 生成 `4,180` 条 V3 增补训练流，归档云盘 `dataset/compact_shards/v3_supplement.tar`（`6205.5 MB`），提交 `c7616ca` 并同步云盘；Stage 2 `UB-540p` 顺利开跑，`keep_alive.ipynb` 确认 `jupyter=k=1,c=1`。

### 2026-11-21（V3.5 结项核查）
- **流水线**：V3 正式 Stage 1–7 于 `2026-11-21 06:13:54 UTC` 全部完成（`logs/v3_pipeline_all_done.flag`），`colab_sync.sh --status` 显示 `Pipeline: IDLE`、`pipe=completed`；`logs/v3_pipeline.enabled` 已移除，keepalive 不会再自动拉起流水线。
- **权重**：`checkpoints/v3/` 含 `ub_{540p,720p}`、10 个 `client_*`、2 个 `chroma_S_*` 的 `best`（及 `latest`）权重；14 个 best 权重的 SHA256 已于 `07:09:27Z` 冻结到 `reports/v3/frozen_checkpoints_sha256.json`（`8cb353a`）。
- **报告**：`reports/v3/` 共 17 个报告（Val/Test BD-rate、fold、pack、GLES verify、chroma、sender、sidecar、ladder、ABR、SHA256）均已提交。
- **Git**：`main @ 77bc9b1` 与 `origin/main` 一致；结项文档更新（README / jiaojie / final_check 等）另行提交。本地分支 `exp/inst2-v2 @ 7449280` 是第二实例的实验分支，**没有推送到远端**，按需决定是否保留。
- **云盘**：同步守护进程、keepalive、分片同步守护进程均在运行，云盘根目录 `/content/drive/MyDrive/colab/video-chaofen`。

### 2026-11-30（10/10 论文补充推理实验全收官核查）
- **流水线与产物**：`EXP-INF-01` ～ `EXP-INF-10` 全部 10 项补充推理实验均已通过完备性校验（`reports/paper_inf/` 下 22 份 JSON 报告全部 `PASS` / `complete=True` / 含完整 9 方法，另有 `visual_crops/` 下 57 张高清局部对比与 `x-t` 时空切片 PNG）；`logs/master_pipeline.log` 已于 `2026-11-28 19:59:24 UTC` 正常输出 `[ALL DONE]`。
- **数据与缓存**：云盘 `dataset/compact_shards/` 下 4 个推理评测分片（`v35_eval_encoded.tar`、`val_y_cache.tar`、`test25_eval_pack.tar`、`test25_full24_encoded.tar`）与 24 个 `dataset/.cache_*.json` 齐全。
- **文档与运维脚本**：`README.md`、`agent-colab.md`（新增经验 17–20）、`COLAB_OPS.md`、`补实验清单_仅推理.md` 及 `colab_sync.sh` / `scripts/run_master_pipeline.sh` 四路云盘挂载探测已同步更新。

---

## 4. 待补充检查项

- [x] V3 Stage 2–7 全部跑完收官后，补录 `checkpoints/v3/`、`reports/v3/` 与 `git log` 最终核查记录（见 2026-11-21 结项核查）。
- [ ] 结项文档提交后执行 `bash colab_sync.sh --sync` 和 `--verify`，确认云盘 `.git/` 与 `git_repo_backup.tar.gz` 更新到最新 HEAD。
- [ ] 确认不再需要实例后，再停止同步 / 保活守护进程并释放 Colab 实例。
- [ ] **关机前最后一步**（SSH 终端即可，不需要 Notebook）：`bash flush_gdrive_before_shutdown.sh`。脚本依次执行最后同步、停守护进程、实时显示上传进度，最后调用 `drive --push_changes_and_quit` 推完剩余改动并卸载云盘，等价于 `drive.flush_and_unmount()`。
