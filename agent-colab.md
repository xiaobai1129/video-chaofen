# Colab 长时训练、实时同步与跨实例迁移指南（Agent & 开发者通用规范）

> 本文档基于 `UniPercep_DP`（[`reproduce_all.sh`](./reproduce_all.sh)、[`src/train_pipeline.py`](./src/train_pipeline.py)、[`src_a100/train_and_ablation.py`](./src_a100/train_and_ablation.py)、[`src_a100/build_full_dataset.py`](./src_a100/build_full_dataset.py)、[`src_a100/evaluate_and_visualize.py`](./src_a100/evaluate_and_visualize.py)、[`.gitignore`](./.gitignore)）与 `video-chaofen`（大规模流式数据集入库 + 24h 多阶段无人值守 CUDA MPS 蒸馏训练 + 同云盘多实例并行隔离 + 本机多终端共享 SSH 与 DSH 转发复用）的工程实践提炼，提供可跨项目直接复用的 Colab 长时训练、存储分级调度、同步备份、跨实例无损接力迁移、**本机多终端共享单条 SSH 主连接**与**多实例同时在线并行运行**通用规范（适用于 A100 / H100 / RTX PRO 6000 等实例）。

---

## 一、 核心设计原则：本地高速盘计算 + 云盘异步持久化

1. **计算与高并发 I/O 必须在本地磁盘**：
   - 本地工作区放在 `/root/workspace/<project_name>`（或 `/content/<project_name>`）。
   - **严禁直接在 Google Drive FUSE 挂载目录下读写上万张零散图片、频繁保存大模型权重或直接跑 DataLoader**：Drive FUSE 的元操作与随机读极慢，极易卡死训练甚至导致文件截断损坏。
2. **Google Drive 只作为持久化冷备份与跨实例中转站**：
   - 云盘目录统一约定为 `/content/gdrive/MyDrive/colab/<project_name>`（在 DSH / 容器直挂等不含 `MyDrive` 层级的环境中则为 `/content/gdrive/colab/<project_name>`）。
   - **路径四路兼容探测**：Colab 官方 Notebook `drive.mount('/content/drive')` 挂载在 `/content/drive/MyDrive`，常见脚本写 `/content/gdrive/MyDrive`，而部分容器/rclone/DSH 环境直接将云盘根挂载在 `/content/gdrive`（无 `MyDrive` 子目录）。所有脚本严禁硬编码单一路径，初始化时统一做自适应探测（详见**经验 17**）：
     ```bash
     resolve_gdrive_base() {
         if [ -d "/content/gdrive/MyDrive" ]; then echo "/content/gdrive/MyDrive"
         elif [ -d "/content/drive/MyDrive" ]; then
             mkdir -p /content/gdrive && ln -sfn /content/drive/MyDrive /content/gdrive/MyDrive 2>/dev/null || true
             echo "/content/drive/MyDrive"
         elif [ -d "/content/gdrive/colab" ]; then echo "/content/gdrive"
         elif [ -d "/content/drive/colab" ]; then echo "/content/drive"
         else return 1; fi
     }
     ```
3. **只放必要资产在本地磁盘，防止系统盘写满崩溃**：
   - 云盘上的 `.tar.gz` 压缩包直接原地流式解压到本地，**不要**先把几 GB 的压缩包复制一份到本地再解压。

---

## 二、 如何防止 Colab 断开与任务被杀

Colab 断开通常来自四个原因：**浏览器前端空闲超时**、**TTY/SSH 断开导致子进程收到 `SIGHUP`**、**系统内存/磁盘 OOM**、**最长运行时间或资源回收**。需从“防断开”与“断开后无损续跑”两手准备。

### 1. 前端与会话层面防空闲断开
- **开启 Colab 后台执行（Background execution）**：使用 Pro / Pro+ / PRO 6000 等付费 GPU 时，在 Colab 菜单开启后台执行，关闭浏览器标签页后运行时仍可继续跑。
- **浏览器防休眠**：把 `colab.research.google.com` 加入浏览器“内存节省程序 / 标签页休眠”白名单；若未开启后台执行，可在浏览器开发者工具 Console 中定时保活，避免长时间无交互被判定为闲置回收。
- **通过 DSH Remote-SSH 操作时注意**：
  - `@zhangfengshun/dsh-remote-ssh` 的 `timeoutMs` 只是本地等待超时，到点不会杀远端进程；但**点击停止按钮**或直接关闭非守护前台进程会向远端进程组发送 `SIGHUP`。
  - **所有长时训练与后台守护进程都必须脱离终端（`setsid -f` 或 `nohup`）**。
- **警惕纯无头 SSH / CLI 接入导致的“2 小时 `kernels=0` 闲置回收”与训后空载断连**：
  - Colab 容器内部隔离了两条独立网络通道：**SSH 数据通道**（`8080 /datalab/web/app.js -> 2222 sshd`）与 **Jupyter 控制面通道**（`6000 kernel_manager_proxy -> 9000 jupyter-server`），而 **Colab 回收调度器仅追踪后者**、对 `2222` 端口的 SSH 流量完全无感。多数无头 SSH 隧道工具在容器内挂载完云盘、拉起 `sshd` 后初始 Kernel Cell 即退出，使 Jupyter Server 长期处于 `kernels=0, connections=0` 状态；即便 GPU 100% 满载，仍可能在 ~90–120 分钟（`7,200s`）被判定闲置或被同账号次实例配额抢占；而训练全部结束后若 GPU 长时间 `0%` 无任何 CUDA API 活动，也可能触发“未使用加速器”回收。
  - **推荐采用“四层协同保活机制”**：① 通过后台无头 Python WebSocket 客户端（[`src/jupyter_ws_keepalive.py`](./src/jupyter_ws_keepalive.py)，随 `colab_sync.sh --keepalive` 自动拉起，零人工干预）或保留初始化内核 / 挂载 [`colab_keepalive.ipynb`](./colab_keepalive.ipynb)，让本地 Jupyter Server（`9000`）稳定保持 `k=1, c=1` 与持续 `last_activity`（完全无需开启浏览器）；② `src/keepalive.py` 在训练期 `active_workload_skip` 零干扰，在训后空载期每 45s 启动**短命子进程**执行微秒级 CUDA 脉冲（退出即释放，平时保持 `0 MiB` 业务显存占用，仅留驱动基础开销）；③ DriveFS 原子心跳刷盘 + 30s `rsync` + SSH `ServerAliveInterval 30` 心跳流；④ `auto_pipeline.enabled` / `pipeline_all_done.flag` 三态看门狗防完工后误拉起（`--restore` 阶段排除 `*.enabled` 防恢复期抢跑），并在 23.5h 主动触发一次预同步。实测已在双实例上先后稳定支撑跨夜连续运行 **`19.4h+`**（2 号机纯 SSH 无浏览器，含训完后 **`7.3h+`** 零任务待命、`0 MiB` 业务显存占用而 GPU 不掉线）及 **`12.6h+`**（1 号机挂 `colab_keepalive.ipynb`，含训完后 **`7.0h+`** 空载待命）。详见**第六章经验 10**。
- **本机多终端与 `colab-dsh` 共用同一实例 SSH 连接时（防 Colab CLI `HTTP 429` 代理争用）**：
  - Colab CLI 代理对同一实例的底层 SSH 通道存在排他限制，若直接另开连接或使用 `ssh -N -L` 单独建转发会报错 `Already-active SSH session (HTTP 429)`。需在本机 `~/.ssh/config` 启用 OpenSSH `ControlMaster`（`ControlPersist 8h`），所有终端与 `colab-dsh -s <host> web`（改用 `ssh -O forward`）统一使用同一个主机名共享单条主连接；注意 `ControlPersist` 仅保持本机主连接空闲复用，不能替代云端保活。详见**第六章经验 11** 与**第七章模式 A**。

### 2. 进程保活与无缓冲日志规范
参考 `reproduce_all.sh`：
- **使用 `setsid -f`（或 `nohup ... &`）脱离控制终端**：
  ```bash
  setsid -f python3 -u src/train.py > logs/train.log 2>&1 </dev/null
  ```
- **Python 必须加 `-u`（禁用 stdout/stderr 缓冲）并用 `tee -a` 落盘**：
  ```bash
  python3 -u src/train.py 2>&1 | tee -a logs/train.log
  ```
  避免实例突然断开时，最后几轮训练日志还在缓冲区没写入文件。

### 3. 防 OOM 与防磁盘打满
- 往内存缓存数据集（RAM Cache）前先评估系统 RAM 上限，避免触发 Linux OOM Killer 直接杀掉训练进程。
- 定期清理临时 `.tmp` 文件或无用中间权重，确保本地磁盘保留充足余量（至少留出 2 倍单次 Checkpoint 体积）。

### 4. 自动断点续训（Auto-Resume，最后一道防线）
即使做足保活，Colab 仍有运行时长上限。训练代码从第一天起就应具备**“任意时刻中断、新实例无损接续”**的能力，推荐采用**双频原子断点续训规范**：
1. **双频触发保存（步内定时/定步 + Epoch 结束）**：
   - 仅在 Epoch 结束存盘远远不够：当单 Epoch 耗时较长时，必须同时配置 **“每 $N$ 步或每 $T$ 秒（例如 `save_every_steps=50` 或 `save_every_sec=120`）”** 触发一次步内 Checkpoint 保存，并立即原子同步到 Google Drive，将单次断连的最大算力损失控制在 2 分钟以内。
   - 每个 Epoch 结束固定写入 `latest.pt`（覆盖写）与 `best.pt`（更优时更新）。
2. **本地与云盘双端原子写入**：
   - 本地写入先落盘到 `latest.pt.tmp.<pid>` 再 `os.replace()` 替换，随后通过 `atomic_copy()` + `os.sync()` 刷入云盘，确保本地与云盘任何时刻都不会留下半截损坏权重。
3. **全状态保存与步内无缝续跑**：
   - `latest.pt` 必须完整保存：`epoch`、`step_in_epoch`、`epoch_completed`（区分 Epoch 结束 vs 步内中断）、`global_step`、`model.state_dict()`、`ema.state_dict()`（如有）、`optimizer.state_dict()`、`scheduler.state_dict()`、`scaler.state_dict()`（如有）、`best_score` 及 `rng_state`（Python / NumPy / PyTorch CPU & CUDA 随机数状态）。
   - 启动参数带 `--resume` 时：若 `epoch_completed == True`，从 `epoch + 1` 第 0 步继续；若 `epoch_completed == False`，恢复同 `epoch` 与全量优化器/RNG 状态并跳过已完成的 `step_in_epoch` 批次，直接从断点处无缝续训。

---

## 三、 如何实时把数据同步到 Google Drive

结合本仓库代码，推荐采用 **“原子覆盖同步 + 30 秒后台守护进程 + 大文件打包归档”** 三层同步架构。

### 第 1 层：Python 内部“原子写入 + 强刷盘”（最核心）
**切忌直接 `shutil.copy2(src, gdrive_dst)` 覆盖云盘上的权重或指标文件！** 如果拷贝到一半 Colab 断电/断连，云盘上会留下损坏的半截文件（本仓库部分后期脚本直接调用 `shutil.copy2`，建议新项目统一回归 `train_pipeline.py` 与 `train_and_ablation.py` 的原子拷贝写法）：

```python
import os
import shutil
from pathlib import Path

def atomic_copy(src: Path, dst: Path):
    """先写入 .tmp 临时文件再 os.replace 原子替换，防止断连写坏云盘目标文件"""
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp_dst)
    os.replace(tmp_dst, dst)

def sync_epoch_to_gdrive(gdrive_root: Path, files_to_sync: list[tuple[Path, str]]):
    """每个 Epoch 结束调用：原子同步权重、CSV 指标与日志文件，并强制 os.sync() 刷盘"""
    if not gdrive_root.exists():
        return
    for src_path, rel_dst in files_to_sync:
        atomic_copy(src_path, gdrive_root / rel_dst)
    os.sync()  # 强制将 Linux 页缓存刷入 Google Drive FUSE 层
```

**每个 Epoch 至少同步**：
- `checkpoints/latest.pt`（与 `best.pt`）
- `logs/training_metrics.csv` 与 `logs/run.log`
- 实时生成的评估报告/图表（如 `outputs/metrics.json`、`outputs/report.md`）

### 第 2 层：后台 30 秒增量同步守护进程（Daemon）
防止开发者/Agent 在写代码或临时跑脚本时忘记手动同步，在工作区初始化时启动一个后台 Daemon（提取自 `reproduce_all.sh` 的 `start_sync_daemon`）：

- 使用 `pgrep -f` 防止重复启动多个 Daemon。
- 使用 `setsid -f ... </dev/null >/dev/null 2>&1` 脱离当前终端。
- 每 30 秒用 `rsync -a --update --inplace`（或 `cp -ruf`）将 `src/`、`logs/`、`outputs/`、`checkpoints/` 及根目录文档增量同步到云盘并 `sync`。
- **注意避坑**：Daemon 里**绝对不要**同步零散数据集目录（如上万张图片的 `dataset/processed/`），否则 Drive FUSE 会长期阻塞。

### 第 3 层：零散数据集单文件打包归档 & Git 历史同步
1. **数据集归档（提取自 `build_full_dataset.py`）**：
   - *适用范围说明*：单包 `processed.tar.gz` 方案适用于**静态且总容量较小（`< 20 GB`）**的数据集；若是**边下载/预处理边训练的流式增长数据集或大规模数据集（`> 20 GB`）**，请直接采用**第六章经验 2（定长分片增量归档 + 恢复对账自愈）**，避免打包阻塞 I/O 并防止击穿 Google Drive 每日 750 GB 上传配额。
   - 预处理生成的成千上万个图像/标签文件，先用多核 `pigz` 压成单个 `.tar.gz.tmp`，再 `mv` 原子落盘到云盘：
     ```bash
     tar -cf - -C "${LOCAL_ROOT}/dataset" processed | pigz -1 > "${GDRIVE_ROOT}/dataset/processed.tar.gz.tmp"
     mv -f "${GDRIVE_ROOT}/dataset/processed.tar.gz.tmp" "${GDRIVE_ROOT}/dataset/processed.tar.gz"
     sync
     ```
2. **Git 仓库备份（提取自 `reproduce_all.sh`）**：
   - `.gitignore` 严格忽略 `dataset/`、`checkpoints/`、`*.pt`、`*.tar.gz`、`logs/`、`*.png` 等大文件（只用 Git 管代码与文档）。
   - 除了 `git push` 到远程仓库，同步脚本可同时把 `.git` 原子打包为 `git_repo_backup.tar.gz` 存到云盘，确保在无外网权限或未 push 时新实例也能完整恢复提交历史。
3. **版本锁死**：
   - 环境配好后在旧实例执行 `pip freeze > requirements_lock.txt` 并同步到云盘，避免新实例装包版本漂移。

---

## 四、 新建项目：同步到云盘与迁移到新实例的标准模板

> 适用于本次新申请的实例（不迁移 `UniPercep_DP`，专用于**新项目**开发、实时同步云盘、并在后续迁移到下一个新实例）。

### 1. 推荐目录规范（本地与云盘镜像一致）
```text
<PROJECT_NAME>/                 # 本地 /root/workspace/<PROJECT_NAME> <-> 云盘 /content/gdrive/MyDrive/colab/<PROJECT_NAME>
├── README.md                   # 项目说明与启动命令
├── agent-colab.md              # 本规范文件（供后续新实例上的 Agent 直接读取遵守）
├── colab_sync.sh               # 一键恢复 + 同步 + Daemon 脚本（见下方模板）
├── colab_keepalive.ipynb       # VS Code / Jupyter 会话保活笔记本（将 k=0 转为 k=1）
├── resume_on_new_instance.sh   # 新实例单命令冷启动全自动恢复脚本（见第六章经验 8）
├── .gitignore                  # 屏蔽数据集、权重、日志、临时文件
├── requirements_lock.txt       # pip freeze 锁定的依赖版本
├── git_repo_backup.tar.gz      # (云盘端) .git 完整历史备份
├── src/                        # 源代码
│   ├── gdrive_sync.py          # 第 1 层原子同步库 (.tmp + os.replace + os.sync)
│   ├── keepalive.py            # 45s 四层保活与三态看门狗（含空载子进程 GPU 短脉冲与 23.5h 预同步）
│   └── jupyter_ws_keepalive.py # 无头本地 Jupyter WebSocket 自动保活客户端（自动维持 k=1, c=1）
├── dataset/                    # 预处理后的数据集（云盘端额外存 processed.tar.gz）
├── checkpoints/                # 模型权重（latest.pt / best.pt）
├── logs/                       # 训练日志与 metrics.csv
└── outputs/                    # 评测结果与可视化图表
```

### 2. 通用 `colab_sync.sh` 模板（新建项目直接复制修改顶部变量即可）
```bash
#!/usr/bin/env bash
set -e

PROJECT_NAME="YOUR_NEW_PROJECT"
LOCAL_ROOT="/root/workspace/${PROJECT_NAME}"
MODE="${1:---restore}"

# 1. 自动识别并兼容 Google Drive 挂载路径（含无 MyDrive 层级的容器直挂场景）
if [ -d "/content/gdrive/MyDrive" ]; then
    GDRIVE_BASE="/content/gdrive/MyDrive"
elif [ -d "/content/drive/MyDrive" ]; then
    mkdir -p /content/gdrive
    ln -sfn /content/drive/MyDrive /content/gdrive/MyDrive 2>/dev/null || true
    GDRIVE_BASE="/content/drive/MyDrive"
elif [ -d "/content/gdrive/colab" ]; then
    GDRIVE_BASE="/content/gdrive"
elif [ -d "/content/drive/colab" ]; then
    GDRIVE_BASE="/content/drive"
else
    echo "[ERROR] Google Drive 未挂载，请先在 Colab 执行 drive.mount('/content/drive')!"
    exit 1
fi
GDRIVE_ROOT="${GDRIVE_BASE}/colab/${PROJECT_NAME}"
DAEMON_TAG="${PROJECT_NAME}_gdrive_sync_daemon"

sync_to_gdrive() {
    echo "[Sync] ${LOCAL_ROOT} -> ${GDRIVE_ROOT} ..."
    mkdir -p "${GDRIVE_ROOT}"/{src,dataset,checkpoints,logs,outputs}

    # 代码与根目录文档（不覆盖大文件）
    for dir in src; do
        [ -d "${LOCAL_ROOT}/${dir}" ] && rsync -a --update --exclude='__pycache__' "${LOCAL_ROOT}/${dir}/" "${GDRIVE_ROOT}/${dir}/" 2>/dev/null || true
    done
    for f in README.md agent-colab.md colab_sync.sh colab_keepalive.ipynb resume_on_new_instance.sh .gitignore requirements_lock.txt; do
        [ -f "${LOCAL_ROOT}/${f}" ] && cp -uf "${LOCAL_ROOT}/${f}" "${GDRIVE_ROOT}/${f}"
    done

    # Git 历史原子备份
    if [ -d "${LOCAL_ROOT}/.git" ]; then
        tar -czf "${GDRIVE_ROOT}/git_repo_backup.tar.gz.tmp" -C "${LOCAL_ROOT}" .git 2>/dev/null && \
            mv -f "${GDRIVE_ROOT}/git_repo_backup.tar.gz.tmp" "${GDRIVE_ROOT}/git_repo_backup.tar.gz"
    fi

    # 权重、日志、输出增量同步（不删云盘旧文件，使用 --inplace / --update）
    for subdir in checkpoints logs outputs; do
        if [ -d "${LOCAL_ROOT}/${subdir}" ]; then
            rsync -a --update --exclude='*.tmp' "${LOCAL_ROOT}/${subdir}/" "${GDRIVE_ROOT}/${subdir}/" 2>/dev/null || \
                cp -ruf "${LOCAL_ROOT}/${subdir}/"* "${GDRIVE_ROOT}/${subdir}/" 2>/dev/null || true
        fi
    done

    sync
    echo "[Sync] Done."
}

start_daemon() {
    if pgrep -f "${DAEMON_TAG}" >/dev/null 2>&1; then
        echo "[Daemon] 后台同步守护进程已在运行中。"
        return 0
    fi
    cat > "/tmp/${DAEMON_TAG}.sh" <<EOS
#!/usr/bin/env bash
while true; do
    sleep 30
    [ -d "${GDRIVE_ROOT}" ] || continue
    for subdir in src logs outputs checkpoints; do
        if [ -d "${LOCAL_ROOT}/\${subdir}" ]; then
            rsync -a --update --exclude='__pycache__' --exclude='*.tmp' "${LOCAL_ROOT}/\${subdir}/" "${GDRIVE_ROOT}/\${subdir}/" 2>/dev/null || true
        fi
    done
    for f in README.md agent-colab.md colab_sync.sh colab_keepalive.ipynb resume_on_new_instance.sh .gitignore requirements_lock.txt; do
        [ -f "${LOCAL_ROOT}/\${f}" ] && cp -uf "${LOCAL_ROOT}/\${f}" "${GDRIVE_ROOT}/\${f}" 2>/dev/null || true
    done
    sync
done
EOS
    chmod +x "/tmp/${DAEMON_TAG}.sh"
    setsid -f "/tmp/${DAEMON_TAG}.sh" </dev/null >/dev/null 2>&1 || true
    echo "[Daemon] 已启动 30s 后台云盘同步守护进程 (${DAEMON_TAG})。"
}

restore_from_gdrive() {
    echo "[Restore] ${GDRIVE_ROOT} -> ${LOCAL_ROOT} ..."
    mkdir -p "${LOCAL_ROOT}"/{src,dataset,checkpoints,logs,outputs}
    mkdir -p "${GDRIVE_ROOT}"/{src,dataset,checkpoints,logs,outputs}

    # 1. 恢复源码与文档
    rsync -a --update "${GDRIVE_ROOT}/src/" "${LOCAL_ROOT}/src/" 2>/dev/null || true
    for f in README.md agent-colab.md colab_sync.sh colab_keepalive.ipynb resume_on_new_instance.sh .gitignore requirements_lock.txt; do
        [ -f "${GDRIVE_ROOT}/${f}" ] && cp -uf "${GDRIVE_ROOT}/${f}" "${LOCAL_ROOT}/${f}"
    done
    chmod +x "${LOCAL_ROOT}/colab_sync.sh" "${LOCAL_ROOT}/resume_on_new_instance.sh" 2>/dev/null || true

    # 2. 恢复 .git 提交历史
    if [ -f "${GDRIVE_ROOT}/git_repo_backup.tar.gz" ] && [ ! -d "${LOCAL_ROOT}/.git" ]; then
        tar -xzf "${GDRIVE_ROOT}/git_repo_backup.tar.gz" -C "${LOCAL_ROOT}"
    fi

    # 3. 恢复预处理数据集压缩包（如存在）
    if [ -f "${GDRIVE_ROOT}/dataset/processed.tar.gz" ] && [ ! -d "${LOCAL_ROOT}/dataset/processed" ]; then
        echo "  -> 解压 dataset/processed.tar.gz ..."
        if command -v pigz >/dev/null 2>&1; then
            pigz -dc "${GDRIVE_ROOT}/dataset/processed.tar.gz" | tar -x -C "${LOCAL_ROOT}/dataset"
        else
            tar -xzf "${GDRIVE_ROOT}/dataset/processed.tar.gz" -C "${LOCAL_ROOT}/dataset"
        fi
    fi

    # 4. 恢复权重、日志与输出（恢复 logs/ 时排除 *.enabled 标志，防止看门狗在分片解压/对账完成前抢跑）
    for subdir in checkpoints logs outputs; do
        if [ -d "${GDRIVE_ROOT}/${subdir}" ]; then
            if [ "${subdir}" = "logs" ]; then
                rsync -a --update --exclude='*.enabled' "${GDRIVE_ROOT}/${subdir}/" "${LOCAL_ROOT}/${subdir}/" 2>/dev/null || true
            else
                rsync -a --update "${GDRIVE_ROOT}/${subdir}/" "${LOCAL_ROOT}/${subdir}/" 2>/dev/null || true
            fi
        fi
    done

    # 5. 安装依赖（如有锁定文件则按需安装）
    if [ -f "${LOCAL_ROOT}/requirements_lock.txt" ]; then
        echo "[Env] 检测到 requirements_lock.txt，可按需运行: pip install -r ${LOCAL_ROOT}/requirements_lock.txt"
    fi

    # 6. 启动 30s 实时同步守护进程
    start_daemon
    echo "[OK] 工作区已在 ${LOCAL_ROOT} 恢复就绪！"
}

case "${MODE}" in
    --restore) restore_from_gdrive ;;
    --sync)    sync_to_gdrive ;;
    --daemon)  start_daemon ;;
    *)
        echo "用法: bash colab_sync.sh [--restore | --sync | --daemon]"
        exit 1
        ;;
esac
```

---

## 五、 启动一个全新 Colab 实例时的迁移 SOP

### 阶段 A：旧实例释放/迁移前（确保云盘资产 100% 完整）
1. **停止写入或等当前 Epoch 落盘完成**。
2. 若本地生成了新的零散数据集，先用 `pigz` 打包成单文件 `.tar.gz` 原子写入云盘 `dataset/`。
3. 导出当前环境依赖版本：`pip freeze > requirements_lock.txt`。
4. 执行一次全量同步并等待落盘：
   ```bash
   bash /root/workspace/<PROJECT_NAME>/colab_sync.sh --sync
   ```
5. 在 Google Drive 目录确认 `checkpoints/latest.pt`、`logs/`、`src/`、`git_repo_backup.tar.gz` 的修改时间与文件大小均已更新。

### 阶段 B：全新实例（如 PRO 6000）拉起并恢复内容

> **单命令极速恢复提示**：若项目已按**第六章经验 8** 配置并同步了 `resume_on_new_instance.sh`，挂载 Google Drive 后直接执行以下命令即可跳过下方手动分步，全自动完成依赖安装、工作区恢复、增量分片解压、清单对账、守护进程/MPS 启动与断点续训：
> ```bash
> bash /content/gdrive/MyDrive/colab/<PROJECT_NAME>/resume_on_new_instance.sh
> ```

1. **在 Colab Notebook 挂载 Google Drive**：
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
2. **（可选）若新项目尚未创建目录，先在云盘新建项目目录并放入 `colab_sync.sh`；若云盘已有项目内容，直接一行命令拉取到本地**：
   ```bash
   bash /content/gdrive/MyDrive/colab/<PROJECT_NAME>/colab_sync.sh --restore
   ```
3. **补齐 Python 依赖**（优先安装项目核心依赖，避免 Colab 预装的 `torch`/`cuda` 被覆盖破坏）：
   - 先用 `python3 -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"` 确认 GPU 与 PyTorch 正常；
   - 缺失的第三方包单独 `pip install`，或维护一份**剔除了基础 CUDA/Colab 系统包**的 `requirements.txt`。
4. **验证续训 / 启动任务**：
   ```bash
   cd /root/workspace/<PROJECT_NAME>
   setsid -f python3 -u src/train.py --resume > logs/run.log 2>&1 </dev/null
   ```

---

## 六、 大规模与 24h 无人值守实战进阶规范（20 条跨项目复用经验）

> 以下 20 条规范提炼自 24 小时不间断多卡/MPS 并发训练、上百 GB 流式数据集治理、多实例跨天推理收官、同云盘多机并行与本机多终端 SSH 复用的生产实践，专门解决前五章基础框架在大规模场景下的 **盘空间打爆、静默死锁、云盘限流、跨代卡显存漂移与测速污染、冷启动碎片化、无头 SSH 2h 闲置回收、长推理强断回滚、跨实例日志覆写、关机前 DriveFS 未落盘、云盘直挂路径失配、多进程外部评测宿主机 OOM、Python 3.13 包路径漂移、重型基线超时炸批、双实例并存互踩与 Colab CLI 单通道代理 `HTTP 429` 争用** 问题，可直接作为所有新项目的默认基线。

### 经验 1：警惕 DriveFS 本地写回缓存隐形占盘与 750GB/天配额陷阱（拒绝软链溢出 + 中间张量域内紧凑化）

- **痛点根因**：Colab 挂载的 `/content/gdrive` 本质上是本地 `/root/.config/Google/DriveFS` 目录的 FUSE 写回缓存，**它直接共用并吞噬本地 `/` 系统盘空间**；同时 Google Drive 存在 **750 GB/天上传上限** 与极低的零散小文件元数据吞吐。一旦向云盘写入数百 GB 中间张量，或把本地缓存目录 `ln -s` 软链到云盘，本地 `/` 会在几分钟内被 DriveFS 待上传队列写爆（`ENOSPC`）。
- **跨项目准则**：
  1. **严禁软链高频缓存目录到 `/content/gdrive`**，也绝不把未压缩的高频读取特征直接塞入云盘目录。
  2. **训练期中间数据必须做“域内紧凑化”后纯本地 NVMe 落盘**：根据数据模态特性选择几乎无损但压缩率极高的表示，将原本 500GB+ 的裸 `.pt` 缓存压至 60~70GB：
     - **图像/视频帧**：转为短 GOP 高保真流（例如 `H.264/H.265` 设 `CRF=10, keyint=8`，保持 full/pc 色彩范围避免 TV-range 截断损失），体积缩小 `10x–30x` 且随机 seek 极快。
     - **连续浮点中间特征**：采用动态 `int8 + per-tensor/channel float16 scale` 对称量化，精度损失可忽略而体积直降 `4x`（对比 `fp32`）或 `2x`（对比 `fp16`）。
     - **二值掩码/稀疏标志**：用 `np.packbits` 按位打包，体积缩小 `8x`。

### 经验 2：流式/大规模数据集的“定长分片增量归档 + 恢复对账自愈（Reconcile）”

- **痛点根因**：传统全量打一个 `processed.tar.gz`（见第三章第 3 层）在“边下载/预处理边训练”或百 GB 级数据场景下存在三大致命缺陷：等待数小时无法边产边备、断连瞬间全功尽弃、每次追加都全量重传极易耗尽每日 750GB 配额。
- **跨项目准则**：
  1. **增量分片守护进程（`shard_sync_daemon`）**：
     - 后台定期扫描已完成列表，每攒够固定数量或定长体积（如 `~1.5 GB` / 每 25 个样本）就打包一个 `shard_XXXX.tar`；**若载荷本身已是紧凑编码（如视频/量化压缩包），务必使用不二次压缩的 `tar -cf` 节省数倍 CPU 时间**。
     - 通过 `.tmp` + `os.replace` 原子落盘到云盘并维护 `shard_index.json`。
     - **磁盘水位刹车门限**：打包上传前必须检查本地 `/` 剩余空间（例如 `free_gb >= 35 GB`），若余量不足则主动暂停分片写入，防止与 DriveFS 写回缓存互相挤爆系统盘。
  2. **恢复端幂等解包 + 强制对账自愈（`reconcile`）**：
     - 新实例恢复时按 `.restored_shards.txt` 记录逐片幂等解压，跳过已恢复分片；解压前可按 `.tar` 内的公共前缀直接落入对应子目录。
     - 解压后**必须执行一次 `reconcile` 对账脚本**：逐条核验清单（`manifest`）中的每个样本及其依赖文件是否在本地全部存在，自动原子裁剪断连瞬间“清单已登记但还没凑够最后一个分片上传的尾部残缺记录”，让后续入库脚本只补齐缺失项，彻底消灭 `FileNotFoundError`。
- **可复用代码片段（清单对账自愈模板）**：
  ```python
  import json, os
  from pathlib import Path

  def reconcile_manifest(manifest_path: Path, required_keys: tuple[str, ...]) -> list[dict]:
      """比对清单与物理文件，剔除断连前未上传到分片的尾部缺失项并原子回写"""
      if not manifest_path.exists():
          return []
      records = json.loads(manifest_path.read_text(encoding="utf-8"))
      kept = []
      for rec in records:
          if all(rec.get(k) and Path(rec[k]).is_file() for k in required_keys):
              kept.append(rec)
      if len(kept) != len(records):
          tmp = manifest_path.with_suffix(".json.tmp")
          tmp.write_text(json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")
          os.replace(tmp, manifest_path)
          print(f"[Reconcile] pruned {len(records) - len(kept)} missing entries; valid={len(kept)}")
      return kept
  ```

### 经验 3：三层存储分级水位调度（NVMe + `/dev/shm` 硬地板 + `mmap=True` 跨进程零拷贝）

- **痛点根因**：Colab 高配实例（如 PRO 6000 / A100）通常配有 80~90 GB `/dev/shm` 与 160+ GB 内存。但 PyTorch 多进程 `DataLoader` 跨进程传 Tensor 的 IPC 队列同样依赖 `/dev/shm`——一旦缓存把它塞满，整个训练会立即 `Bus error` 崩盘；此外，多进程（尤其是 CUDA MPS 同卡多任务并发）如果各自独立 `torch.load` 进私有 RSS，会复制 $N$ 份物理内存直接触发宿主机 RAM OOM。
- **跨项目准则（三层分级调度）**：
  1. **`/dev/shm` 硬剩余地板保护**：任何写入 `/dev/shm` 的缓存机制都必须配置不可逾越的剩余空间底线（推荐保留 **`>= 32 GiB` free** 给 DataLoader IPC 与共享锁）；触发底线时自动停止写入 `/dev/shm`，无感回退读写本地 NVMe（利用 Linux Page Cache）。
  2. **按解码收益比（`ms/MB`）准入排序**：优先把“体积小但 CPU 解码极慢”的高收益热数据放进 `/dev/shm`，顺序读取快的大体积原始文件留在 NVMe。
  3. **跨进程 `mmap=True` 零拷贝共享**：读取本地预存 `.pt` 张量缓存时统一传入 `mmap=True`，让 $N$ 个并发 Worker 与 MPS 训练进程共享同一份内核物理内存页，内存开销从 $O(N)$ 降为 $O(1)$。
- **可复用代码片段（`/dev/shm` 水位探测 + `mmap=True` 读取）**：
  ```python
  import shutil, torch
  from pathlib import Path

  SHM_MIN_FREE_BYTES = 32 * (1024 ** 3)  # 硬性保留 32 GiB 给 DataLoader IPC

  def shm_has_headroom(shm_dir: Path = Path("/dev/shm"), min_free: int = SHM_MIN_FREE_BYTES) -> bool:
      return shm_dir.exists() and shutil.disk_usage(shm_dir).free > min_free

  def load_tensor_zerocopy(path: Path):
      """多进程/MPS 并发场景下零拷贝共享物理内存页"""
      return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
  ```

### 经验 4：C/C++ 多媒体与多线程扩展库在 PyTorch DataLoader 中的 `fork` 死锁防御

- **痛点根因**：若主进程在构建 `DataLoader` 之前调用过带内部线程池的 C/C++ 扩展库（如 PyAV / FFmpeg `libswscale`、OpenCV、HuggingFace `tokenizers`、音频重采样库），Linux 默认的 `fork` 模式会将处于锁定状态的全局锁或残缺线程池直接复制给 Worker 子进程，极易永久卡死在 `futex_wait_queue`——**控制台没有任何报错，但 GPU 利用率跌至 0% 白白耗尽数小时实例寿命**。
- **跨项目准则**：
  1. 凡 DataLoader 内涉及视频/图像/音频解码或复杂 C 扩展，**强制显式启用 `spawn`** 并配合 `persistent_workers` 摊销进程创建开销。
  2. 传入**模块级顶层函数**作为 `worker_init_fn`，在每个子进程内收敛单线程库的线程数（防止 8 个 Worker × 16 线程引发 CPU 调度风暴）。
  3. 训练主脚本必须用 `if __name__ == "__main__":` 规范包裹入口逻辑，否则 `spawn` 会递归重跑顶层代码。
- **可复用代码片段**：
  ```python
  import os
  import torch
  from torch.utils.data import DataLoader

  def _dataloader_worker_init(worker_id: int) -> None:
      torch.set_num_threads(1)
      os.environ.setdefault("OMP_NUM_THREADS", "1")
      os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
      try:
          import cv2
          cv2.setNumThreads(0)
      except ImportError:
          pass

  def build_safe_loader(dataset, batch_size: int, num_workers: int, shuffle: bool = True) -> DataLoader:
      use_workers = num_workers > 0
      return DataLoader(
          dataset,
          batch_size=batch_size,
          shuffle=shuffle,
          num_workers=num_workers,
          pin_memory=True,
          multiprocessing_context=("spawn" if use_workers else None),
          persistent_workers=use_workers,
          worker_init_fn=(_dataloader_worker_init if use_workers else None),
      )
  ```

### 经验 5：跨实例异构 GPU 弹性适配（VRAM 自适应 Batch + 推理微批削峰 + cuDNN 32-bit 索引防护）

- **痛点根因**：Colab 24h 被回收后重启新实例时，抽到的显卡型号和显存规格经常变化（例如本次为 96 GB RTX PRO 6000，下次可能是 80 GB A100 或 40 GB A100 / 24 GB L4）。脚本里写死超大 `batch_size` 会导致在新实例恢复时直接 OOM 挂死；此外在高分辨率 4D 相关体/3D 算子（如 RAFT 光流或大特征图卷积）上使用过大 Batch 会触发 cuDNN `int32` 张量元素计数溢出（`> 2^31 - 1` 报错 `CUDNN_STATUS_NOT_SUPPORTED`）。
- **跨项目准则**：
  1. **启动期按总显存动态分档设 Batch**：通过 `nvidia-smi` 检测可用显存后映射单任务（或 MPS 并发单路）`batch_size`，并常驻 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 降低碎片。
  2. **无梯度重推理分支内置微批削峰（Micro-batching）**：在教师蒸馏前向、离线特征提取等 `torch.no_grad()` 分支内部按 `chunk_size=32/64` 切分推理并拼接结果——**数学与梯度完全等价**，但可将显存峰值直接削平一半以上（尤其利于多任务 CUDA MPS 并行）。
  3. **4D/大分辨率算子限幅**：对光流/体素相关性等大特征图算子设置独立子批上限（例如 `<= 16`），防止撞上 cuDNN 32-bit 索引天花板。
- **可复用代码片段（Bash 显存分档 + Python 微批削峰）**：
  ```bash
  export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
  VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')
  if   [ "${VRAM_MB}" -ge 90000 ]; then BS=256   # ~96 GB (RTX PRO 6000 等)
  elif [ "${VRAM_MB}" -ge 70000 ]; then BS=192   # ~80 GB (A100-80G / H100)
  elif [ "${VRAM_MB}" -ge 35000 ]; then BS=96    # ~40 GB (A100-40G / L40S)
  else                                  BS=48    # 16~24 GB (L4 / V100 / T4)
  fi
  ```
  ```python
  import torch

  @torch.no_grad()
  def forward_microbatch(model, x: torch.Tensor, chunk_size: int = 64) -> torch.Tensor:
      """无梯度推理微批切片：数学严格等价，显著压低多进程 MPS 峰值显存与 32-bit 索引风险"""
      if x.size(0) <= chunk_size:
          return model(x)
      return torch.cat([model(x[i : i + chunk_size]) for i in range(0, x.size(0), chunk_size)], dim=0)
  ```

### 经验 6：24h 全自动多阶段总控编排器（Orchestrator）的“I/O 软降级 + 防抖监控 + 全阶段幂等跳过”

- **痛点根因**：无人值守的多阶段串行/并行流水线（数据入库 → Stage 1 → Stage 2 → 评测导出）若在阶段衔接时因为云盘 FUSE 瞬时抖动返回非零退出码而直接 `check=True` 崩掉，就会平白浪费后续十几个小时宝贵的 GPU 租期；监控并行子任务时若只凭单次 `pgrep` 结果判断“全部结束”，则可能把某个子进程崩溃重启 `sleep` 间隙误判为完成而提前进入下一阶段。
- **跨项目准则**：
  1. **外部云盘 I/O 软降级不阻断计算主链路**：阶段间的 `colab_sync.sh --sync` 一律用 `run_sync_safe()`（`try/except` 仅打警告），后台 30s 守护进程会自动补传，绝不允许云盘波动掐断 GPU 训练。
  2. **子任务完成判定双保险（`.done/.failed` 标记 + 双次防抖）**：启动后台并发作业时套一层重试壳（`max_tries=5`，成功写 `.done`，耗尽写 `.failed`），监控循环要求**连续两次间隔检查（如隔 15s）进程均为 0** 且校验 `.done` 标记后才推进下一阶段。
  3. **所有阶段脚本天然幂等**：每个阶段启动时先检查恢复的 `latest.pt` 或完成标记——若 `start_epoch > total_epochs` 或目标产物已存在，直接打印提示并以 `exit 0` 秒退。这样新实例从头跑同一个总控脚本即可秒跳过已完成阶段，精准停在断点阶段继续推进。
- **可复用代码片段（编排器安全同步 + 阶段自跳过守卫）**：
  ```python
  import subprocess, sys, time

  def run_sync_safe(cmd: list[str]) -> None:
      """阶段间云盘同步允许软降级警告，绝不中断后续 GPU 计算"""
      try:
          subprocess.run(cmd, check=True, timeout=180)
      except Exception as exc:
          print(f"[WARN] Non-fatal sync error ({exc}); background daemon will retry.", flush=True)

  def wait_workers_debounced(match_pattern: str, poll_sec: int = 30) -> None:
      """双次防抖等待后台并发作业退出，避开重试 sleep 空窗误判"""
      zero_streak = 0
      while True:
          rc = subprocess.run(["pgrep", "-f", match_pattern], stdout=subprocess.DEVNULL).returncode
          zero_streak = (zero_streak + 1) if rc != 0 else 0
          if zero_streak >= 2:
              return
          time.sleep(poll_sec)

  # 在各阶段 train.py 入口处加入幂等守卫：
  # if start_epoch > args.epochs:
  #     print(f"[Skip] Already reached {start_epoch - 1}/{args.epochs} epochs.", flush=True)
  #     sys.exit(0)
  ```

### 经验 7：云盘大归档包的“按需定长流式读取”与外部数据源准入校验（Sanity Gate）

- **痛点根因**：公开数据集常以数 GB 至数十 GB 的 `.zip` 存放在云盘，整包解压到本地既耗尽时间又占用双倍磁盘空间；此外部分外链下载失败时不会报错，而是把几 KB 的 404 HTML 网页或限流提示存成同名 `.zip`/`.mp4` 混入数据湖，导致训练后期才随机崩溃。
- **跨项目准则**：
  1. **云盘大归档按需流式读取（零整包落地）**：利用 `zipfile.ZipFile(zip_path).open(member)` 直接从云盘文件句柄流式读取目标成员的前 $K$ 个字节或固定帧数并在线转码落地，本地全程不留中间解压副本。
  2. **外部下载源强制准入闸门（Sanity Gate）**：所有从网络拉取的文件在入库并写入 `manifest` 前，必须通过“最小体积阈值 + 容器头/解码可读性校验”，拦截假压缩包与损坏片段。
- **可复用代码片段**：
  ```python
  import shutil, zipfile
  from pathlib import Path

  def sanity_check_downloaded_file(path: Path, min_bytes: int = 64 * 1024) -> bool:
      if not path.is_file() or path.stat().st_size < min_bytes:
          return False
      head = path.read_bytes()[:64].lstrip().lower()
      if head.startswith(b"<!doctype html") or head.startswith(b"<html"):
          return False
      return True

  def stream_zip_member_to_local(zip_path: Path, member: str, dst_path: Path, max_mb: int | None = None) -> None:
      """不整包解压，直接从云盘 Zip 流式读取所需成员字节并原子落盘"""
      dst_path.parent.mkdir(parents=True, exist_ok=True)
      tmp = dst_path.with_suffix(dst_path.suffix + ".tmp")
      limit = (max_mb * 1024 * 1024) if max_mb else -1
      with zipfile.ZipFile(zip_path, "r") as zf, zf.open(member, "r") as src, open(tmp, "wb") as out:
          if limit > 0:
              remaining = limit
              while remaining > 0:
                  buf = src.read(min(4 * 1024 * 1024, remaining))
                  if not buf:
                      break
                  out.write(buf)
                  remaining -= len(buf)
          else:
              shutil.copyfileobj(src, out, length=4 * 1024 * 1024)
      tmp.replace(dst_path)
  ```

### 经验 8：云盘自包含的“单命令冷启动恢复脚本”（`resume_on_new_instance.sh` 通用模板）

- **痛点根因**：新 Colab 实例挂载完云盘时 `/root/workspace` 是空的，若恢复动作散落在文档中要人工依次输入 5~6 条命令，极易遗漏关键基础设施（如漏装 `ffmpeg`/`rsync`、漏开 `keepalive`、忘记开启 CUDA MPS、或恢复数据集后未做对账清理）。
- **跨项目准则**：每个项目标配一份由 `colab_sync.sh` 自动同步到云盘根目录的 `resume_on_new_instance.sh`（支持可选 `--restore-only` 仅还原不立即开跑）。在新实例挂载完 Google Drive 后，**只需复制粘贴执行这一行命令**，即可端到端全自动复原并接续训练：
  ```bash
  bash /content/gdrive/MyDrive/colab/<PROJECT_NAME>/resume_on_new_instance.sh
  ```
- **通用模板（可直接复制到新项目根目录，按需微调顶部变量与脚本名）**：
  ```bash
  #!/usr/bin/env bash
  # ==============================================================================
  # <PROJECT_NAME>: Turnkey Cross-Instance One-Command Recovery Script
  # Usage (on fresh Colab after drive.mount('/content/drive')):
  #   bash /content/gdrive/MyDrive/colab/<PROJECT_NAME>/resume_on_new_instance.sh
  #   bash /content/gdrive/MyDrive/colab/<PROJECT_NAME>/resume_on_new_instance.sh --restore-only
  # ==============================================================================
  set -euo pipefail

  PROJECT_NAME="YOUR_NEW_PROJECT"
  LOCAL_ROOT="/root/workspace/${PROJECT_NAME}"
  PIPELINE_SCRIPT="scripts/auto_full_pipeline.py"   # 总控幂等流水线入口
  RECONCILE_SCRIPT=""                               # 可选: 如 scripts/reconcile_manifest.py
  ENABLE_MPS=1                                      # 多模型同卡并发时设 1；单任务可设 0
  RESTORE_ONLY=0
  [ "${1:-}" = "--restore-only" ] && RESTORE_ONLY=1

  # 1. 识别并规范化 Google Drive 挂载路径
  if [ -d "/content/gdrive/MyDrive" ]; then
      GDRIVE_BASE="/content/gdrive/MyDrive"
  elif [ -d "/content/drive/MyDrive" ]; then
      mkdir -p /content/gdrive
      ln -sfn /content/drive/MyDrive /content/gdrive/MyDrive
      GDRIVE_BASE="/content/gdrive/MyDrive"
  else
      echo "[ERROR] Google Drive 未挂载，请先执行 drive.mount('/content/drive')!"
      exit 1
  fi
  GDRIVE_ROOT="${GDRIVE_BASE}/colab/${PROJECT_NAME}"
  [ -d "${GDRIVE_ROOT}" ] || { echo "[ERROR] 云盘目录不存在: ${GDRIVE_ROOT}"; exit 1; }

  # 2. 按需补齐基础系统工具（缺失才装，节省冷启动时间）
  missing_pkgs=()
  command -v rsync  >/dev/null 2>&1 || missing_pkgs+=("rsync")
  command -v pigz   >/dev/null 2>&1 || missing_pkgs+=("pigz")
  command -v ffmpeg >/dev/null 2>&1 || missing_pkgs+=("ffmpeg")
  command -v 7z     >/dev/null 2>&1 || missing_pkgs+=("p7zip-full")
  if [ "${#missing_pkgs[@]}" -gt 0 ]; then
      apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${missing_pkgs[@]}"
  fi

  # 3. 拉取同步脚本并还原源码、Git 历史、分片数据、权重与后台守护进程
  mkdir -p "${LOCAL_ROOT}"
  for f in colab_sync.sh resume_on_new_instance.sh; do
      [ -f "${GDRIVE_ROOT}/${f}" ] && [ ! -f "${LOCAL_ROOT}/${f}" ] && cp -f "${GDRIVE_ROOT}/${f}" "${LOCAL_ROOT}/${f}"
      [ -f "${LOCAL_ROOT}/${f}" ] && chmod +x "${LOCAL_ROOT}/${f}"
  done
  bash "${LOCAL_ROOT}/colab_sync.sh" --restore

  # 4. 增量解压云盘分片（如存在 dataset/compact_shards/*.tar）并执行清单对账自愈
  SHARD_DIR="${GDRIVE_ROOT}/dataset/compact_shards"
  MARKER_FILE="${LOCAL_ROOT}/dataset/.restored_shards.txt"
  if [ -d "${SHARD_DIR}" ]; then
      mkdir -p "${LOCAL_ROOT}/dataset"
      touch "${MARKER_FILE}"
      for shard in "${SHARD_DIR}"/*.tar; do
          [ -f "${shard}" ] || continue
          bname="$(basename "${shard}")"
          if ! grep -qxF "${bname}" "${MARKER_FILE}"; then
              echo "[Shard] 解压 ${bname} -> ${LOCAL_ROOT}/dataset ..."
              tar -xf "${shard}" -C "${LOCAL_ROOT}/dataset"
              echo "${bname}" >> "${MARKER_FILE}"
          fi
      done
  fi
  if [ -n "${RECONCILE_SCRIPT}" ] && [ -f "${LOCAL_ROOT}/${RECONCILE_SCRIPT}" ]; then
      PYTHONPATH="${LOCAL_ROOT}" python3 -u "${LOCAL_ROOT}/${RECONCILE_SCRIPT}"
  fi

  # 5. 开启 CUDA MPS 并清理残留临时文件
  if [ "${ENABLE_MPS}" -eq 1 ] && command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
      pgrep -f "nvidia-cuda-mps-control" >/dev/null 2>&1 || { nvidia-cuda-mps-control -d; sleep 1; }
  fi
  find /dev/shm -maxdepth 3 -name '*.tmp*' -delete 2>/dev/null || true

  # 6. 打印硬件与断点自检摘要
  python3 - "${LOCAL_ROOT}" <<'PY'
  import shutil, sys
  from pathlib import Path
  import torch
  root = Path(sys.argv[1])
  gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
  vram = (torch.cuda.get_device_properties(0).total_memory / 1024**3) if torch.cuda.is_available() else 0.0
  free = shutil.disk_usage(root).free / 1024**3
  print(f"[Summary] GPU={gpu} ({vram:.1f} GB) | Disk Free={free:.1f} GB")
  for p in sorted((root / "checkpoints").glob("*_latest.pt")):
      try:
          st = torch.load(p, map_location="cpu", weights_only=False)
          print(f"  -> {p.name}: epoch={st.get('epoch')} step={st.get('step_in_epoch', 0)} done={st.get('epoch_completed', True)}")
      except Exception as e:
          print(f"  -> {p.name}: unreadable ({e})")
  PY

  [ "${RESTORE_ONLY}" -eq 1 ] && { echo "[Done] --restore-only 完成。"; exit 0; }

  # 7. 幂等拉起脱离终端的总控训练流水线
  if pgrep -f "${PIPELINE_SCRIPT}" >/dev/null 2>&1; then
      echo "[Skip] ${PIPELINE_SCRIPT} 已在运行。"
  else
      mkdir -p "${LOCAL_ROOT}/logs"
      cd "${LOCAL_ROOT}"
      setsid -f env PYTHONPATH="${LOCAL_ROOT}" python3 -u "${PIPELINE_SCRIPT}" \
          >> "${LOCAL_ROOT}/logs/auto_pipeline.log" 2>&1 </dev/null
      echo "[Launched] ${PIPELINE_SCRIPT} -> logs/auto_pipeline.log"
  fi
  ```

### 经验 9：同账号/同云盘双（多）实例**同时在线**时的“四维物理隔离”方法论（严禁套用串行迁移脚本）

- **痛点根因**：第五章与经验 8 的标准迁移 SOP 隐含了一个关键前提——**“旧实例已停机释放，云盘目录同一时刻只有一台活跃写入者（Serial Migration）”**。但在算法快速迭代期，经常需要在**不打断 1 号实例基线训练**的同时，开启 **2 号实例并行跑改进方案**（两台机器同时挂载同一个 Google Drive）。此时若直接照搬串行恢复脚本（如直接跑 `resume_on_new_instance.sh` 或共享云盘软链的 `init_dsh.sh`），会引发灾难性的**双写覆盖与锁损坏**：
  1. 2 号机的 30s 同步守护进程与 `latest.pt` 写入会直接覆盖撞毁 1 号机正在训练的检查点、CSV 指标与 `.git` 备份；
  2. 两台机器同时在 Google Drive FUSE 上打开同一个 SQLite（`-wal/-shm`）或 JSON 状态文件会导致数据库瞬间损坏死锁；
  3. 本机端口转发若复用同一本地端口（如 `8877`），会导致端口占用报错，甚至让操作者在浏览器里误连回 1 号机下达破坏性指令。
- **跨项目通用准则（“读共享、写分流、路径不变、端口错位”四维隔离法则）**：
  1. **控制面与端口错位隔离（Control & Port Isolation）**：
     - Colab 连接新实例时若弹出 `Too many sessions`，**严禁点击 `Terminate other sessions`**（直接点取消即可保住 1 号机；或改用 GCP Colab Enterprise 独立 Runtime 配额）。
     - **区分 SSH 正向与反向转发**：`LocalForward (-L)` 绑定在**你本机**，多实例并存时必须按实例递增错开（如 1 号机 `-L 8877:127.0.0.1:8877`，2 号机 `-L 8878:127.0.0.1:8878`）；而 `RemoteForward (-R)`（如本机代理端口共享 `-R 7897:127.0.0.1:7897`）绑定在**远端各自独立的容器回环网卡**上，所有实例保持相同端口也天然互不冲突。
  2. **本地路径保持不变 + 云盘写出口解耦重定向（Decouple `LOCAL_ROOT` from `GDRIVE_ROOT`）**：
     - **核心架构技巧**：不同 Colab 实例是完全独立的 Linux 容器，本地 NVMe 天然隔离。因此从实例（2 号机）的**本地工作区路径应保持与主实例完全一致**（仍为 `/root/workspace/<PROJECT_NAME>`）——这样代码内的 `PROJECT_ROOT` 常量、`manifests/*.jsonl` 中记录的绝对文件路径、分片解压目标路径全部 **100% 免改兼容**！
     - **唯一需要分流的是云盘写入目标**：在同步模块与脚本中引入 `GDRIVE_PROJECT_NAME` 环境变量（默认等于 `PROJECT_NAME`，2 号并行实例设为 `<PROJECT_NAME>-v2`），使第 1 层 Python 原子保存、第 2 层 30s `rsync` 守护进程（含 `SYNC_DAEMON_TAG`）与 `keepalive.py` 心跳全部指向独立云盘目录 `/content/gdrive/MyDrive/colab/<PROJECT_NAME>-v2/`。
  3. **大体量资产“单源只读解包 + 从实例关停分片上传”（Read-Shared / Write-Once Shards）**：
     - 几十上百 GB 的数据集分片（`colab/<PROJECT_NAME>/dataset/compact_shards/*.tar`）与前置阶段已收敛冻结的底座/教师权重（如 `ta_best.pt`），由 2 号机在冷启动时从 1 号机云盘目录**一次性只读流式解包**到本地 NVMe（走云盘下载流量，**不消耗每日 750 GB 上传配额**，也无需重复下载与预处理）。
     - **严禁在 2 号机拉取 1 号机正在动态更新的学生模型 `*_latest.pt`**（除非明确做分支热启动），并**强制在 2 号机停用 `shard_sync_daemon`**，防止双机争写 `shard_index.json`。
  4. **Git 分支隔离与“1 号机防呆熔断守卫”（Branch & Anti-Footgun Guard）**：
     - 2 号机还原 `.git` 后立即执行 `git checkout -B exp/inst2-<feature>`，使 `colab/<PROJECT_NAME>-v2/git_repo_backup.tar.gz` 独立保存实验分支演进历史，实验结束后再与主实例 `main` 分支做干净的 A/B 对比合并。
     - **所有 2 号机专用的初始化脚本顶部必须内置熔断守卫**：先用 `pgrep -f` 检测是否存在 1 号机标志性训练进程，一旦命中立即 `exit 1`，彻底杜绝人工切错终端窗口误伤 1 号机。
- **可复用代码模板（新建项目在 `gdrive_sync.py` 与 `colab_sync.sh` 中原生预埋双实例解耦能力）**：
  ```python
  # src/gdrive_sync.py：原生解耦本地目录名与云盘目录名（单实例零配置，多实例仅需 export GDRIVE_PROJECT_NAME=xxx-v2）
  import os
  from pathlib import Path

  LOCAL_PROJECT_NAME = "YOUR_PROJECT"
  DEFAULT_LOCAL_ROOT = Path(f"/root/workspace/{LOCAL_PROJECT_NAME}")
  # 并行开第 2 台实例时，只需设置 GDRIVE_PROJECT_NAME="YOUR_PROJECT-v2"，本地路径无需改动
  DEFAULT_GDRIVE_PROJECT = os.environ.get("GDRIVE_PROJECT_NAME", LOCAL_PROJECT_NAME)

  def resolve_gdrive_root(project_name: str | None = None) -> Path | None:
      target = project_name or os.environ.get("GDRIVE_PROJECT_NAME", LOCAL_PROJECT_NAME)
      base = Path("/content/gdrive/MyDrive")
      return (base / "colab" / target) if base.is_dir() else None
  ```
  ```bash
  # colab_sync.sh 顶部变量标准写法（天然支持并行第 N 实例）
  LOCAL_PROJECT_NAME="YOUR_PROJECT"
  GDRIVE_PROJECT_NAME="${GDRIVE_PROJECT_NAME:-${LOCAL_PROJECT_NAME}}"   # 2号机传入 YOUR_PROJECT-v2
  READONLY_SHARD_SOURCE="${READONLY_SHARD_SOURCE:-${LOCAL_PROJECT_NAME}}" # 数据分片始终只读主目录

  LOCAL_ROOT="/root/workspace/${LOCAL_PROJECT_NAME}"                    # 本地路径恒定不变！
  GDRIVE_ROOT="${GDRIVE_BASE}/colab/${GDRIVE_PROJECT_NAME}"             # 云盘写目录按实例隔离！
  SHARD_DIR="${GDRIVE_BASE}/colab/${READONLY_SHARD_SOURCE}/dataset/compact_shards"
  SYNC_DAEMON_TAG="${GDRIVE_PROJECT_NAME}_gdrive_sync_daemon"
  ```

### 经验 10：无头 SSH / VS Code 下的“四层协同保活架构”（防 2h `kernels=0` 回收 + 训后空载 7h+ 防降级脉冲 + 状态机看门狗）

#### 1. 实测对照复盘（容器双通道机制 + 三种实测态真值表）

- **底层根因（容器双通道隔离机制）**：Colab 容器内部并行运行两条完全独立的网络通道——**SSH 数据通道**（`8080 /datalab/web/app.js -> 2222 sshd`）与 **Jupyter 控制面通道**（`6000 kernel_manager_proxy -> 9000 jupyter-server`）。Colab 后端调度器**完全忽略 `2222` 端口 SSH 流量，只认 `6000 -> 9000` 通道上的 Kernel 与客户端会话状态**；而在任务收官释放显存后，后台则依赖“非侵入式 CUDA 活动”来避免 GPU 被判定闲置回收。

| 观测维度 | 对照态 A（初始 Kernel 退出的无头 SSH） | 对照态 B（无浏览器纯 SSH，但保留初始 Kernel 与 `6000` 长连接，2 号机实测） | 终极稳态 C（挂载 `colab_keepalive.ipynb` `busy` + 后台执行 + 四层看门狗，1 号机实测） |
| :--- | :--- | :--- | :--- |
| **Jupyter `/api/status`** | `kernels=0, connections=0`（初始化进程退出成 `<defunct>`） | `kernels=1, connections=1`（初始化挂载 Kernel 未退出，状态为 `idle`，`6000` 端口持续 `ESTAB`） | **`kernels=1, connections=1`（`colab_keepalive.ipynb` `busy` 运行态，`60s` 周期刷 IOPub）** |
| **训练期 GPU/保活行为** | GPU 100% 满载仍不保底前端租约 | `keepalive.py` 自动置 `active_workload_skip`，**0 显存干扰** | `keepalive.py` 自动置 `active_workload_skip`，**0 显存干扰** |
| **训后空载行为** | 未撑到训完即被回收 | `19:39 UTC` 完工释放显存后，每 45s **短命子进程 CUDA 短脉冲**接管（退出即归零，`nvidia-smi` 业务显存 **`0 MiB`**） | `19:56 UTC` 完工释放显存后，每 45s **短命子进程 CUDA 短脉冲**接管（常驻显存仅 **`66 MiB`** 驱动开销） |
| **实际存活与断连边界** | **精确 `7,200s`（2.00 小时）被强收** | **连续运行 `69,746s+`（`19.4 小时+`），含训完后 `7.3 小时+` 空载待命未退卡**；*边界：一旦本机电脑休眠断网使 `c` 掉为 `0`，`idle` 态仍可能在断连后 90–120 分钟超时* | **连续运行 `45,275s+`（`12.6 小时+`），含训完后 `7.0 小时+` 空载待命**；*且即便本机彻底合盖断网（`c -> 0`）仍可稳跑至 24 小时硬上限* |

#### 2. 四层协同保活架构原理（训练期零干扰 -> 训后空载期无缝接管）

1. **第 1 层：原生内核与 Jupyter 通道保活层（防 2h `kernels=0` 闲置回收，无需开浏览器）**：
   - 如上表对照态 B 所示，只要新建实例挂载云盘时的原生 `colab_kernel_launcher` 未退出且 `6000` 控制面连接维持 `ESTAB`（`k=1, c=1`），即便全程纯 SSH、浏览器从未打开且 Kernel 为 `idle`，也可稳定存活 **`19.4h+`**；而若本地电脑可能关机断网（或 SSH 初始化工具退出了初始 Kernel 导致 `k=0`），提供**两种可互备的自动/手动维活方案**（均只使用本地标准 Jupyter Server `9000` 端口接口）：
     - **方案 1A（推荐·全自动无头）：后台 Python WebSocket 保活客户端（[`src/jupyter_ws_keepalive.py`](./src/jupyter_ws_keepalive.py)）**：
       - **机制**：作为标准本地 Jupyter 客户端（依赖 `websocket-client`），先探测本机 Jupyter Server（`172.28.0.12:9000` / `127.0.0.1:9000` / `127.0.0.1:8888`），通过标准 REST API（`GET /api/kernels` 或 `POST /api/sessions`）复用已有内核或自动创建一个 `python3` 会话，随后建立长连 WebSocket `ws://<host>/api/kernels/<id>/channels`；每 30 秒先通过 `GET /api/kernels/<id>` 探测内核状态，发一次 `ws.ping("keepalive")`，且**仅在内核 `execution_state == "idle"` 时**发送一条无输出、不写历史的静默执行消息（Jupyter Messaging v5.3 `execute_request`: `code="1 + 1", silent=True, store_history=False`）并收完回包，使 `/api/status` 持续保持 `kernels >= 1, connections >= 1` 与最新 `last_activity`。
       - **工程优点**：随 `colab_sync.sh --restore` / `--keepalive` 通过 `setsid -f` 自动后台拉起（PID 文件锁防多开、断连自动重连、内核消失自动重建，CPU ~0%、VRAM `0 MB`），即使冷启动后完全不打开浏览器或 VS Code Notebook，也能自动把 `k=0, c=0` 转为 `k=1, c=1`。
       - **进程与连接隔离（与 `dsh` / VS Code 零冲突）**：该脚本仅向本机 `9000` 端口发起**出站客户端连接**，不监听任何端口，不触碰 `sshd`、`dsh`（`127.0.0.1:8877`）或 VS Code Remote Server 的 Socket；且仅在内核 `idle` 时发静默请求，不会中断已有运行中单元。多终端/`dsh`/VS Code 无法同时连接属于 Colab CLI SSH 代理通道争用（`HTTP 429`，见**经验 11**），与本脚本无关。
       - **合规与客观边界**：严格仅调用容器本地标准 Jupyter Server API（`9000` 端口），**绝不触碰、伪造或绕过 `6000` 控制面协议**；本脚本只解决本地 Jupyter 会话层的 `k=0, c=0` 闲置状态，**不能替代** Colab 官方“后台执行”开关，也无法突破 Colab 约 24 小时单实例硬上限——真正的零损失底线仍是双频原子断点续训 + 30s 云盘同步 + `resume_on_new_instance.sh`。
     - **方案 1B（手动交互备选）：在项目根目录标配 [`colab_keepalive.ipynb`](./colab_keepalive.ipynb)**（并纳入 `colab_sync.sh` 同步），供用户通过 VS Code `Remote-SSH` 连上实例挂载原生 Colab 内核，无需切回浏览器：
       - **VS Code `Remote-SSH` 正确选核步骤（最关键）**：点击右上角 **Select Kernel → Existing Jupyter Server...** → 输入容器内网关 **`http://172.28.0.12:9000`** → 在弹窗 **“从 `172.28.0.12` 中选择内核”** 下选中 **`★ Python 3 (ipykernel) /usr/bin/python3`**（注意：此列表中的 `/usr/bin/python3` 是由 `172.28.0.12:9000` 的 `jupyter-server` 托管的官方内核，会在后台拉起 `/usr/bin/python3 -m colab_kernel_launcher` 进程使 `kernels=1`；**切勿**在外层顶部菜单直接选普通本地 `Python Environments`）。
       - **VS Code 官方 `Google Colab` 扩展**：点击 **Select Kernel → Colab** → 选择**当前已分配的已有 Server**（勿点新建 Server 以免开出多余实例）。
       - **轻量化输出防爆内存**：保活循环每 60s 输出一行心跳，并每 20 轮调用 `clear_output(wait=True)`，既持续刷新 Jupyter `last_activity`，又防止 24 小时输出积累拖垮 VS Code 前端。
     - **建隧道期治本（可选）**：若自研或可控的 Colab SSH 隧道工具允许保留初始化 Cell 阻塞循环不退出，可使机器一开机即保持 `kernels=1`。
     - **观测与自愈闭环**：`src/keepalive.py` 每 45s 仅对 `http://172.28.0.12:9000/api/status` 做**只读 `GET`** 观测 `k`/`c` 与 `last_activity`，同时记录 `ws_keepalive_pid`；若 `k=0 & c=0` 则在心跳 JSON 中标记 `session_risk` 预警。
2. **第 2 层：自适应“零显存驻留”GPU 短脉冲层（防训后空载 GPU 闲置回收，关键核心）**：
   - 若所有 GPU 任务结束后显卡长期保持 `0%` 利用率且毫无 CUDA API 调用，Colab 容易判定为“未实际使用 GPU 加速器”而回收或降级。
   - 后台 `src/keepalive.py` 每 45s 通过 `nvidia-smi` 检测：
     - **训练运行中（`util_pct > 0` 或 `mem_used_mb >= 256`）**：跳过脉冲并记录 `gpu_pulse="active_workload_skip"`，**主守护进程自身永远不 `import torch` 或初始化 CUDA 上下文，0 MB 显存占用**；
     - **训练已结束 / 空载期（`util_pct == 0` 且 `mem_used_mb < 256`）**：立即通过 `subprocess` 拉起一个**独立短命 Python 子进程**执行一次 `256×256` CUDA 矩阵乘法 + `torch.cuda.synchronize()` 并退出（`pulse=ok(...)`）。子进程退出瞬间 CUDA 上下文与显存完全释放回驱动（实测空载期显存恒定仅 `66 MiB` 驱动基础值），因此**随时可以直接拉起新训练而绝对不会撞 OOM**。
3. **第 3 层：DriveFS FUSE 原子心跳与 SSH 保活流（防挂载休眠与隧道断流）**：
   - `keepalive.py` 每 90s 向 Google Drive 原子写入 `logs/keepalive_heartbeat.json`（`.tmp + os.replace + os.sync()`）并刷新 FUSE 挂载活跃度，配合第 2 层 30s `rsync` 守护进程自愈拉起，以及本机 `~/.ssh/config` 配置 `ServerAliveInterval 30`、`ServerAliveCountMax 6`（或终端低频轻量流输出）。
4. **第 4 层：三态流水线状态机、23.5h 预同步与留机成本治理（防完工误拉起）**：
   - 通过 `logs/auto_pipeline.enabled`（或 `logs/v3_pipeline.enabled`）与 `logs/pipeline_all_done.flag` 驱动看门狗在 **`disabled` / `running` / `completed`** 三态间安全切换：
     - **冷启动防抢跑铁律**：`colab_sync.sh --restore` 恢复 `logs/` 目录时**必须加 `--exclude='*.enabled'`**，避免云盘同步回来的旧 `.enabled` 标志在分片解压、清单对账（`reconcile`）完成之前（或在 `--restore-only` 模式下）触发 `keepalive.py` 提前误拉起训练流水线；应由 `resume_on_new_instance.sh` 在全部恢复与对账校验通过后的最后一步再显式 `touch logs/<pipeline>.enabled`。
     - 非 `--restore-only` 启动流水线时清理 `done` 并写入 `<pipeline>.enabled`；训练中途若编排器意外退出，看门狗 45s 内 `setsid -f` 自动拉起接续；
     - 所有 Stage 正常完成后在最终云盘同步前写入 `pipeline_all_done.flag` 并删除 `<pipeline>.enabled`，看门狗切入 `completed(None)`——**停止重拉训练，同时继续保留第 1~3 层保活让开发者次日直接检查结果或热复用环境**。
   - **23.5h 预同步保险**：当 `uptime_sec >= 84600s` 时，利用**纯本地容器生命周期标记 `/tmp/<project>_pre_24h_synced.flag`**（绝不放在会被跨实例同步的 `logs/` 下，避免污染新实例），触发一次全量 `colab_sync.sh --sync`，赶在 Colab 24h 硬断连前落盘所有产物与 `.git`。
   - **同账号多实例错峰选卡与成本治理双模式**：
     - 同一账号并发第 2 台实例时，若显存允许优先错开最稀缺的同卡池（例如 1 号机占 `RTX PRO 6000 96GB`，2 号机可选 `A100/H100 80GB` 或独立账号），避开同池配额硬抢占；
     - **模式切换建议**：① **迭代调参期（默认保留）**：训完后保留“空载脉冲留机”，次日早晨无需重解 70GB 数据集即可直接做下一轮实验；② **纯交付省卡期（可选自动释放）**：确认无人值守跑完即下线时，可在 `Final GDrive sync` 成功校验之后，再按需在 Jupyter 内核触发 `google.colab.runtime.unassign()` 主动释放计费实例。
   - **附：`pgrep` 防误匹配铁律**：所有看门狗/启动脚本严禁 `pgrep -f "${name}.log"`（会误匹配 `tail -f` / `wc -l` 等读日志命令导致跳过启动并误判 Stage 完成）；统一使用 `^python3 .*script\.py`、环境变量标签 `[C]HAOFEN_JOB_TAG=${name}` 或首字符括号转义 `[r]esearch_core/...`。

#### 3. 可复用三模板（直接复制到新项目）

- **模板 A：`colab_keepalive.ipynb` 核心自检 + 清屏保活单元**：
  ```python
  import glob, json, time, urllib.request
  from datetime import datetime, timezone
  from pathlib import Path

  try:
      from IPython.display import clear_output
  except ImportError:
      clear_output = lambda wait=False: None

  def read_jupyter_status():
      for host in ("172.28.0.12:9000", "127.0.0.1:9000", "127.0.0.1:8888"):
          try:
              with urllib.request.urlopen(f"http://{host}/api/status", timeout=2) as r:
                  if r.status == 200:
                      d = json.loads(r.read().decode("utf-8"))
                      return d.get("kernels"), d.get("connections"), host
          except Exception:
              pass
      return None, None, None

  time.sleep(1)
  k, c, host = read_jupyter_status()
  assert k and k >= 1, f"检测到 kernels={k}！请选 Existing Jupyter Server (http://172.28.0.12:9000) 而非本地 /usr/bin/python3"
  print(f"[OK] Colab Jupyter ({host}) kernels={k}, connections={c}")

  step = 0
  while True:
      if step > 0 and step % 20 == 0:
          clear_output(wait=True)
      k, c, _ = read_jupyter_status()
      print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}] alive | k={k}, c={c}", flush=True)
      step += 1
      time.sleep(60)
  ```

- **模板 B：`src/keepalive.py` 自适应短命子进程 GPU 脉冲 + 只读探测 + 三态看门狗核心片段**：
  ```python
  import json, os, subprocess, sys, urllib.request
  from pathlib import Path

  def run_ephemeral_gpu_pulse() -> str:
      """仅在 GPU 空载时于短命子进程中跑一次极轻 CUDA 计算，退出即释放全部显存（0 MB 驻留）"""
      code = (
          "import torch; assert torch.cuda.is_available(); "
          "x = torch.randn(256, 256, device='cuda'); "
          "y = (x @ x).sum().item(); torch.cuda.synchronize(); print(f'{y:.2f}')"
      )
      out = subprocess.check_output([sys.executable, "-c", code], stderr=subprocess.DEVNULL, text=True, timeout=20).strip()
      return f"ok({out})"

  def maybe_pulse_gpu(util_pct: int, mem_used_mb: int) -> str:
      if util_pct == 0 and mem_used_mb < 256:
          return run_ephemeral_gpu_pulse()
      return "active_workload_skip"

  def query_local_jupyter() -> tuple[int | None, int | None]:
      for host in ("172.28.0.12:9000", "127.0.0.1:9000", "127.0.0.1:8888"):
          try:
              with urllib.request.urlopen(f"http://{host}/api/status", timeout=2) as r:
                  if r.status == 200:
                      d = json.loads(r.read().decode("utf-8"))
                      return d.get("kernels"), d.get("connections")
          except Exception:
              pass
      return None, None

  def pipeline_state(local_root: Path) -> str:
      """三态看门狗：running / completed / disabled / restart_needed"""
      rc = subprocess.run(["pgrep", "-f", "^python3 .*scripts/auto_full_pipeline\\.py"], stdout=subprocess.DEVNULL).returncode
      if rc == 0:
          return "running"
      logs_dir = local_root / "logs"
      if (logs_dir / "pipeline_all_done.flag").exists():
          return "completed"
      if not (logs_dir / "auto_pipeline.enabled").exists():
          return "disabled"
      return "restart_needed"
  ```

- **模板 C：`src/jupyter_ws_keepalive.py` 无头本地 Jupyter WebSocket 自动保活客户端 + `colab_sync.sh` 联动片段**：
  ```python
  """无头本地 Jupyter WebSocket 保活客户端（依赖: pip install websocket-client）"""
  import json, os, signal, time, urllib.error, urllib.request, uuid
  from pathlib import Path
  import websocket

  CANDIDATE_HOSTS = ("172.28.0.12:9000", "127.0.0.1:9000", "127.0.0.1:8888")

  def _http_json(url: str, method: str = "GET", payload: dict | None = None, timeout: float = 5.0):
      data = json.dumps(payload).encode("utf-8") if payload is not None else None
      headers = {"Content-Type": "application/json"} if payload is not None else {}
      req = urllib.request.Request(url, data=data, headers=headers, method=method)
      with urllib.request.urlopen(req, timeout=timeout) as resp:
          raw = resp.read().decode("utf-8")
          return json.loads(raw) if raw else None

  def find_jupyter_host() -> str | None:
      for host in CANDIDATE_HOSTS:
          try:
              if isinstance(_http_json(f"http://{host}/api/status", timeout=2.0), dict):
                  return host
          except Exception:
              continue
      return None

  def get_or_create_kernel(host: str) -> str:
      kernels = _http_json(f"http://{host}/api/kernels", timeout=4.0) or []
      if kernels:
          return kernels[0]["id"]
      sess = _http_json(
          f"http://{host}/api/sessions",
          method="POST",
          payload={
              "path": "colab_daemon_keepalive.ipynb",
              "name": "colab_daemon_keepalive.ipynb",
              "type": "notebook",
              "kernel": {"name": "python3"},
          },
          timeout=8.0,
      )
      return sess["kernel"]["id"]

  def send_silent_execute(ws: websocket.WebSocket) -> str:
      msg_id = uuid.uuid4().hex
      ws.send(json.dumps({
          "header": {"msg_id": msg_id, "username": "keepalive", "session": uuid.uuid4().hex, "msg_type": "execute_request", "version": "5.3"},
          "parent_header": {}, "metadata": {}, "channel": "shell",
          "content": {"code": "1 + 1", "silent": True, "store_history": False, "user_expressions": {}, "allow_stdin": False, "stop_on_error": False},
      }))
      return msg_id

  def drain_ws(ws: websocket.WebSocket, wait_idle_msg_id: str | None = None, max_wait: float = 3.0) -> None:
      deadline, prev_to = time.monotonic() + max_wait, ws.gettimeout()
      ws.settimeout(0.3)
      try:
          while time.monotonic() < deadline:
              try:
                  raw = ws.recv()
              except websocket.WebSocketTimeoutException:
                  if wait_idle_msg_id is None:
                      break
                  continue
              if not raw:
                  break
              if wait_idle_msg_id is not None:
                  try:
                      msg = json.loads(raw)
                      if (
                          msg.get("parent_header", {}).get("msg_id") == wait_idle_msg_id
                          and msg.get("msg_type") == "status"
                          and msg.get("content", {}).get("execution_state") == "idle"
                      ):
                          break
                  except Exception:
                      pass
      finally:
          ws.settimeout(prev_to)

  def run_ws_keepalive(interval: int = 30, pid_file: Path = Path("logs/jupyter_ws_keepalive.pid")) -> None:
      pid_file.parent.mkdir(parents=True, exist_ok=True)
      pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
      running = True

      def _stop(_sig, _frame):
          nonlocal running
          running = False

      signal.signal(signal.SIGTERM, _stop)
      signal.signal(signal.SIGINT, _stop)
      try:
          while running:
              ws = None
              try:
                  host = find_jupyter_host()
                  if not host:
                      time.sleep(10); continue
                  kid = get_or_create_kernel(host)
                  ws = websocket.create_connection(f"ws://{host}/api/kernels/{kid}/channels", timeout=10)
                  while running:
                      try:
                          info = _http_json(f"http://{host}/api/kernels/{kid}", timeout=4.0)
                      except urllib.error.HTTPError as exc:
                          if exc.code == 404:
                              break
                          raise
                      ws.ping("keepalive")
                      if isinstance(info, dict) and info.get("execution_state") == "idle":
                          drain_ws(ws, wait_idle_msg_id=send_silent_execute(ws), max_wait=3.0)
                      else:
                          drain_ws(ws, wait_idle_msg_id=None, max_wait=0.5)
                      for _ in range(max(5, interval)):
                          if not running:
                              break
                          time.sleep(1)
              except Exception:
                  time.sleep(5)
              finally:
                  if ws is not None:
                      try: ws.close()
                      except Exception: pass
      finally:
          if pid_file.exists() and pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
              pid_file.unlink(missing_ok=True)
  ```
  ```bash
  # 在 colab_sync.sh 的 start_keepalive_daemon() 中联动自启（依赖 websocket-client）：
  WS_KEEPALIVE_PATTERN="^python3 .*src/jupyter_ws_keepalive\.py"
  if [ -f "${LOCAL_ROOT}/src/jupyter_ws_keepalive.py" ] && ! pgrep -f "${WS_KEEPALIVE_PATTERN}" >/dev/null 2>&1; then
      setsid -f bash -c "cd '${LOCAL_ROOT}' && python3 -u '${LOCAL_ROOT}/src/jupyter_ws_keepalive.py' >> '${LOCAL_ROOT}/logs/jupyter_ws_keepalive.log' 2>&1" </dev/null >/dev/null 2>&1 || true
  fi
  ```

### 经验 11：本机多终端共享单条 Colab SSH 主连接（ControlMaster 多路复用 + 防 `HTTP 429` 代理争用 + 控制套接字丢失排障）

- **痛点根因与多路复用原理**：
  - 使用 Colab CLI 代理（`colab ssh --proxy-mode`）连接实例时，当已存在一条活跃连接，若在第二个终端再次直连、交替使用不同主机别名，或由启动脚本另行调用 `ssh -N -L` 建立端口转发，Colab CLI 代理可能拒绝第二条底层连接并返回 `Already-active SSH session (HTTP 429)`。
  - **核心解法（OpenSSH `ControlMaster`）**：仅由一条 SSH 主连接通过 Colab 代理进入实例，本机其余终端与端口转发（如 DSH 网页转发）均通过本机控制套接字（`ControlPath`）在主连接内开辟独立会话：
    ```text
    终端 1 ─┐
    终端 2 ─┼─ 本机 SSH 控制套接字 (ControlPath) ─ 一条 SSH 主连接 ─ Colab 实例
    DSH 转发┘
    ```
  - 各终端拥有独立的 shell、当前工作目录与命令执行状态，仅共用底层连接。
  - **作用范围与边界**：此机制仅作用于**同一台本机（如同一台 Mac）、同一操作系统用户**，其他电脑不会自动加入共享；`ControlPersist 8h` 是最后一个客户端退出后的**本机空闲保持时间**，不保证 Colab 实例或网络持续可用——本机休眠、网络断开或 Colab 回收实例仍会使连接失效，切到新实例后仍需重新挂载 Google Drive 与恢复 DSH 环境。

- **跨项目配置与操作准则**：
  1. **本机 `~/.ssh/config` 标准配置与“单一主机名铁律”（避坑核心）**：
     - 在对应的 Colab 主机配置块（如 `Host colab-g4 colab-pro6000`）中配置主连接复用与 8 小时空闲保持：
       ```sshconfig
           ControlMaster auto
           ControlPath ~/.ssh/colab-%C
           ControlPersist 8h
       ```
       - `ControlMaster auto`：存在可用主连接时自动复用，不存在时建立主连接；
       - `ControlPath ~/.ssh/colab-%C`：主连接在本机提供的共享套接字入口，`%C` 根据连接参数生成标识；
       - `ControlPersist 8h`（`28800` 秒）：最后一个客户端会话退出后，主连接在后台空闲保持 8 小时。
     - **两大避坑红线**：
       - **不要在多别名配置块中强加 `HostName <别名>` 试图让两个别名共用控制入口**（例如曾尝试在 `Host colab-g4 colab-pro6000` 下添加 `HostName colab-pro6000`，实战中已撤回并保留原多主机头结构）；
       - **多个终端与转发脚本连接同一实例时，必须统一使用同一个主机名**（如统一使用 `colab-pro6000`）。严禁交替混用不同别名，也严禁直接再运行 `colab ssh --proxy-mode` 建立第二条连接——这些入口可能绕过当前共享套接字，再次争用 Colab 代理通道。
  2. **日常多终端连接与动态端口转发（`-O forward / cancel`）**：
     - **多终端复用**：在每个需要连接的终端执行完全相同的命令：
       ```bash
       ssh colab-pro6000
       ```
       第一个终端建立主连接，后续终端自动复用；普通终端执行 `exit` 只退出自身会话，主连接继续服务其他会话并在全部退出后按 `ControlPersist` 空闲保持。
     - **动态增删端口转发（严禁另起 `ssh -N -L` 新建底层连接）**：所有转发脚本或手动端口映射统一改为通过 `-O forward` 向已建立的主连接追加（`colab-dsh` 脚本改造详见**第七章模式 A**）：
       ```bash
       # 手动将网页端口挂载到已建立的主连接上
       ssh -O forward -L 8877:127.0.0.1:8877 colab-pro6000

       # 仅取消这一项本地转发（不会停止云端 DSH 服务，也不会关闭其他 SSH 会话）
       ssh -O cancel -L 8877:127.0.0.1:8877 colab-pro6000
       ```
  3. **共享生效四步自检清单**：
     ```bash
     # 1) 检查最终生效配置：应包含 controlmaster auto 和 controlpersist 28800（8 小时）
     ssh -G colab-pro6000 2>/dev/null \
       | rg '^(hostname|controlmaster|controlpath|controlpersist)'

     # 2) 检查本机主连接套接字：正常返回 Master running (pid=...)（仅说明本机共享入口可用）
     ssh -O check colab-pro6000

     # 3) 验证远端实际可执行且多路复用成功：在两个终端同时运行，确认均返回同一个容器主机名
     ssh colab-pro6000 hostname
     ```
     若同步修改了本地封装脚本（如 `colab-dsh`），需执行 `bash -n <脚本路径>` 做语法检查，并在添加转发后验证带登录 Cookie 跟随跳转返回 HTTP `200`。
  4. **典型故障处理：“旧主连接存活但磁盘控制套接字丢失”与主连接关闭规范**：
     - **故障表征**：旧 SSH 主连接进程仍存活并占着底层代理（旧终端仍在连接中），但磁盘上的控制套接字已丢失，新终端执行 `ssh -O check colab-pro6000` 报错 `No such file or directory`，无法复用也无法通过 `ssh -O exit` 关闭。
     - **无损恢复四步法（无需重启 Colab 实例）**：
       1. 先运行 `ssh -O check colab-pro6000`，再检查是否还有旧终端或代理进程占着连接；**切勿直接删除一个仍在正常工作的控制套接字**，否则其他终端会立刻失去复用入口。
       2. 保存现有工作并在旧终端交互式会话中执行 `exit`。
       3. 确认交互式客户端退出后，精准识别并终止仍残留、已失去共享入口的旧主连接进程（**不应一刀切批量杀掉本机所有 `ssh` 进程**；亦不建议安装 `launchctl` 开机自启或无限重连任务，以免后台反复抢占代理通道）。
       4. 重建主连接（期间若遇代理短暂占用或握手失败，清理本次重连尝试残留后重试），用两个并发 `ssh colab-pro6000 hostname` 验证共享恢复，再执行 `-O forward` 挂载 DSH 转发。
     - **主动关闭整个主连接**：
       ```bash
       ssh -O exit colab-pro6000
       ```
       **注意：这会同时断开依赖它的所有终端和端口转发！** 务必先保存工作并退出相关会话后再执行（若控制套接字已丢失则此命令无效，需按上方步骤定位具体残留进程处理）。
     - **本机配置与脚本备份回退规范**：修改 `~/.ssh/config` 或本地启动脚本前先留存带日期后缀的备份（如 `~/.ssh/config.bak-colab-sharing-YYYYMMDD`、`~/.local/bin/colab-dsh.bak-sharing-YYYYMMDD`）；如需回退，先比较当前文件与备份的差异，避免覆盖期间新增的其他主机配置或脚本修改。

### 经验 12：长耗时推理/评估的「Chunk 级断点续跑 + `complete` 完备哨兵 + 内容寻址缓存」

- **痛点根因**：大规模论文补实验与多模型推理评测（如百级视频流 × 多分辨率 × VMAF/LPIPS）单模型耗时往往长达 **2–4 小时**。若脚本仅在“单个模型全部样本跑完”后才原子落盘，一旦撞上 Colab 24h 强断，可能白白损失 2–3 小时算力；同时，流式写盘的 JSON 在跑完第 1 个子项后即已非空，若总控脚本仍用 `[ -s report.json ]` 判完备，会误判未完成的实验为“已完成”而直接跳过；此外，多个实验反复重算相同的公共基线（Bicubic / FSR1 / VMAF）也会浪费数十小时。
- **跨项目准则（三层防回滚与加速设计）**：
  1. **样本/Chunk 级流式断点续跑（将单次强断损失压到 `< 10 分钟`）**：
     - 凡单次循环耗时超过 **20–30 分钟** 的推理/评测任务，必须在循环内部按 **每 20–50 条样本（或每 15 分钟）** 追加/原子落盘中间记录（如 `*.partial.jsonl` 或按 `sample_id`/`stream_id` 索引的缓存字典）。
     - 重启时优先加载已完成 `sample_id` 集合并跳过，仅补跑剩余样本，全部完成后再汇总写入最终报告并清理临时分片。
  2. **流式部分落盘 + 顶层 `"complete": true` 语义完备哨兵**：
     - 流式结果 JSON 在全部子模型/子任务跑完前始终保持 `"complete": false`；每完成 1 个子模型立即通过 `.tmp` + `os.replace()` 原子写盘，全部完成后才将 `"complete"` 置为 `true`。
     - 总控编排器严禁用 `[ -s report.json ]` 判断阶段是否完成，必须统一校验完备哨兵：
       ```bash
       is_json_complete() {
           local f="$1"
           [ -s "$f" ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get('complete') is True else 1)" "$f" 2>/dev/null
       }
       ```
  3. **内容寻址的公共基线/评测缓存层（Content-Addressed Eval Cache）**：
     - 将跨实验复用的昂贵基线评测记录按 **方法 + split + 分辨率 + 样本数 + 配置/清单 12 位 Hash** 命名缓存（如 `dataset/.cache_eval_<method>_<split>_<res>_<N>_<hash>.json`），并随云盘同步。
     - 后续实验与新实例启动时精确校验指纹秒级命中，避免重复评测公共基线。

### 经验 13：纯 SSH 终端安全推清 DriveFS 上传队列与云端落盘可验证校验（`flush_gdrive_before_shutdown.sh`）

- **痛点根因**：在 Colab 中文件写入 `/content/drive/MyDrive/...` 只是写入本地 DriveFS FUSE 缓存，`sync` 命令也只保证落盘到本地系统盘，**并不保证已上传至 Google 云端**。若直接关闭或重置实例，仍在上传队列中的大权重、`.tar` 分片与 `git_repo_backup.tar.gz` 会静默丢失；而纯 SSH 模式下通常没有打开 Notebook 去运行 `google.colab.drive.flush_and_unmount()`。
- **跨项目准则（关机前可验证的“四步刷盘”标准）**：
  1. **读取 DriveFS 本地 SQLite 元数据实时核验云端一致性**（严禁直接锁定原库，先拷贝只读快照到临时目录）：
     - 查 `operations` 表确认剩余待上传操作数；
     - 查 `items` 表核对关键文件的 `id` 是否已从 `local-*` 变为正式云端 ID，且 `file_size == local_size`：
       ```python
       # 复制 /root/.config/Google/DriveFS/<uid>/metadata_sqlite_db* 到 /tmp 后只读查询
       ops = conn.execute("SELECT count(*) FROM operations").fetchone()[0]
       row = conn.execute(
           "SELECT id, file_size FROM items WHERE local_title=? AND is_tombstone=0 AND trashed=0 "
           "ORDER BY modified_date DESC LIMIT 1", (os.path.basename(f),)
       ).fetchone()
       synced = (row is not None) and (not row[0].startswith("local-")) and (row[1] == local_size)
       ```
  2. **停守护进程后，在 SSH 中直接调用官方二进制推清队列并卸载**：
     - 先执行 `colab_sync.sh --sync` 并停止所有同步/保活/分片守护进程（防止继续产生新写入），再调用与 Notebook `flush_and_unmount()` 等价的底层命令：
       ```bash
       /opt/google/drive/drive --push_changes_and_quit --single_process --timeout_sec=3600
       ```
  3. **⚠️ 关键警示**：`--push_changes_and_quit` 会卸载 `/content/drive` 与 `/content/gdrive`，导致依赖云盘软链的 `~/.dsh/*`、Antigravity 等配置立即失效——**必须将其作为销毁实例前的绝对最后一步**。

### 经验 14：跨实例日志防覆写、看门狗目标解耦与里程碑 Git 闭环

- **痛点根因**：
  1. **日志静默覆写**：新实例一启动 `colab_sync.sh --daemon` 和主控脚本，新生成的短日志（`master_pipeline.log`、`keepalive.log`）因 mtime 更新，会立刻被 `cp -uf` 同步到云盘，**直接抹掉上一轮实例的完整断电现场与耗时记录**；
  2. **看门狗目标漂移（`pipe=disabled`）**：项目从训练期（`auto_full_pipeline.py`）切入推理收官期（`run_master_pipeline.sh`）后，若 `keepalive.py` 仍写死监控旧脚本名，看门狗会自动退化为 `pipe=disabled(None)`，主任务意外崩溃后不会拉起也不会告警；
  3. **产物与 Git 历史脱节**：长流水线跑完多个阶段若只同步文件不做版本提交，出问题难以回溯各里程碑状态。
- **跨项目准则**：
  1. **跨实例日志防覆写**：
     - 新实例冷启动并拉起守护进程前，自动将云盘已有同名日志归档至 `logs/archive/<YYYYMMDD_HHMMSS>_*.log`；
     - 或主控脚本统一写入带实例时间戳的日志（如 `logs/master_pipeline_<run_id>.log`）并以软链 `logs/master_pipeline.latest.log` 指向当前日志，严禁用无时间戳同名文件通过 `cp -uf` 覆盖云盘历史日志。
  2. **看门狗与当前主控编排器解耦绑定**：
     - `keepalive.py` 通过命令行参数（如 `--watch-pattern`、`--restart-cmd`）或状态文件动态绑定当前活跃的主控脚本，并在 `keepalive_heartbeat.json` 中同步写入当前阶段进度摘要，杜绝阶段切换后看门狗失效。
  3. **里程碑级 `sync_step()` Git 闭环**：
     - 总控流水线每完成一个大阶段，自动执行：`git add` 产物 → 自动 `git commit -m "..."` → `rsync` 报告/缓存/日志到云盘 → 原子刷新 `git_repo_backup.tar.gz` → `sync`，确保每个里程碑都同时拥有云盘资产与可审计的 Git 提交记录。

### 经验 15：按阶段裁剪的「最小冷启动清单 + 3 路并发恢复 + 滚动交接与 Pre-24h 快照」

- **痛点根因**：进入项目中后期（如推理收官期），全量 `colab_sync.sh --restore` 会把不再需要的历史大权重、旧分片全部从 DriveFS 慢速拉一遍；若同时在脚本中残留 `rsync -a --delete .git/ "$GDRIVE/.git/"`，对 DriveFS 上数千个小对象做同步不仅极慢还极易损坏；此外，串行 `rsync` + 串行 `tar` + 串行 `pip install` 会把冷启动拖到 10–15 分钟，且漏拷贝 `.gitconfig` 会导致新实例自动 `git commit` 静默失败。
- **跨项目准则**：
  1. **彻底禁用 `rsync .git/`，统一单包快照 + 身份配置恢复**：
     - 同步与恢复 Git 历史**只用** `git_repo_backup.tar.gz`（原子 `.tmp` + `mv` 打包）配合 `git checkout -f HEAD -- .`；同时恢复仓库与 `/root/.gitconfig`，保证自动提交身份完整。
  2. **按阶段维护最小恢复清单 + 3 路并发冷启动（压至 2–4 分钟）**：
     - 只拉取当前剩余阶段必需的目录/分片（剔除已完结实验的大权重，大权重目录同样建议单 `.tar` 归档以避开 DriveFS 小文件遍历瓶颈）；
     - 将 **① 权重同步/解压、② 数据集分片解压、③ `pip install` 依赖安装** 拆为 3 路后台并发执行（`& ... wait`），充分利用 I/O、CPU 与网络带宽。
  3. **滚动交接文档 + Pre-24h 自动交接快照**：
     - 跨实例接力时维护滚动交接文档（如 `MMDD交接.md`），固定包含：**已完成产物表、剩余任务实测耗时估算、阶段裁剪后的最小拷贝清单、一键恢复与续跑命令**；
     - 在 `keepalive.py` 触发 23.5h `pre24h` 刷盘时，同步输出结构化的 `logs/auto_handoff_status.json`（含已完成项、当前运行模型与样本进度、预计剩余时间），让下一次换机接力实现“零翻日志、一分钟拉起”。

### 经验 16：跨实例异构 GPU 接力的「硬件指纹绑定与测速防污染规范」

- **痛点根因**：Colab 多日接力常因配额或机型波动发生跨卡迁移（如 L4 ↔ A100 ↔ RTX PRO 6000）。精度/指标类评测（PSNR/VMAF/LPIPS）跨卡等价，但**延迟、FPS、显存与能效微基准**高度依赖具体硬件；若不同实例的测速结果混拼进同一份 JSON 或论文表格，会导致实验数据失真。
- **跨项目准则**：
  - 所有耗时/吞吐类基准产物（如 `EXP_INF_08_runtime_microbench.json`）必须强制写入真实硬件指纹（`gpu_name`、`cuda_version`、`torch_version`、`cpu_count`）；
  - 跨卡接力时，**严禁将新卡测速结果直接覆盖或混拼进旧卡基准表**；如需在新卡补充性能对比，应按 `gpu_name` 分键独立存储或全量重跑整张测速表。

### 经验 17：云盘挂载路径的「四路自适应探测」（防无 `MyDrive` 直挂容器同步静默失效）

- **痛点根因**：Colab Notebook 原生 `drive.mount('/content/drive')` 会带一层 `/MyDrive` 子目录（`/content/drive/MyDrive/colab/<proj>`），但在部分 DSH 容器、Antigravity 工作区或 rclone/FUSE 直挂环境中，云盘根目录直接挂载在 `/content/gdrive/colab/<proj>`（**中间没有 `MyDrive` 层级**，且 `/content/gdrive` 本身为只读或受管挂载点，无法在其下 `ln -sfn` 创建软链）。若主控脚本（如 `run_master_pipeline.sh`）硬编码 `GDRIVE=/content/drive/MyDrive/...` 并用 `if [ -d "$GDRIVE" ]; then rsync ... fi` 判存，会导致**全程静默跳过云盘同步**，实例销毁后数小时实验成果瞬间归零；而 `colab_sync.sh` 若只判 `MyDrive` 则会直接报错退出。
- **跨项目准则**：
  - **禁止在任何业务或编排脚本中硬编码 `MyDrive` 路径**；统一通过四路候选顺序自动探测云盘项目根目录，且探测不到时若处于生产流水线应**显式告警**而非静默跳过：
    ```bash
    resolve_gdrive_project() {
        local proj="$1"
        for cand in \
            "/content/gdrive/MyDrive/colab/${proj}" \
            "/content/drive/MyDrive/colab/${proj}" \
            "/content/gdrive/colab/${proj}" \
            "/content/drive/colab/${proj}"; do
            if [ -d "$cand" ]; then
                echo "$cand"
                return 0
            fi
        done
        return 1
    }
    ```

### 经验 18：高吞吐离线评测的「全 GPU 指标留驻 + `/dev/shm` 外部工具管道 + 有界懒加载缓存 + 恢复后强断言门禁」

- **痛点根因**：
  1. **PCIe 往返与磁盘临时文件瓶颈**：在数百条视频/图像序列上算客观指标时，若逐帧拷回 CPU NumPy 算 PSNR/梯度，再把裸帧写到本地磁盘调外部 C/CLI 二进制（如 `vmaf` / `ffmpeg`），每条流会凭空多出 `~8 秒` 的 CPU-PCIe 与磁盘 I/O 开销；
  2. **多模型评测缓存打爆 52GB 宿主机内存**：Colab L4 标准机型仅有约 `52 GB` Host RAM，若把百级测试源序列无上限缓存在内存中，跑第 3–4 个模型时即触发宿主机 OOM 被内核强杀；同时 `vmaf` 每个子进程落盘临时裸流约占 `0.71 GB`，并发数盲目拉满会写爆 `/dev/shm`；
  3. **增量覆盖包漏解压导致“静默退化为旧小子集”与旧缓存倒灌**：恢复多包分片时，若漏解压增量编码包（如 `test25_full24_encoded.tar`），评测脚本按存在性过滤会静默退化到旧的 76 条子集而不报错；若先拷最新 `.cache_*.json` 后解压旧 `.tar`，包内打包时的旧缓存反而会覆盖云盘上的最新缓存。
- **跨项目准则**：
  1. **像素/时域指标全留 GPU + 外部 CLI 走 `/dev/shm` 内存盘并严格限流**：
     - 将 PSNR、边缘过冲、光流翘曲（`tOF`/`tLP`）全部改为 PyTorch GPU 张量批处理（实测单流提速 `> 3×`）；
     - 必须调外部 CLI 工具（如 `libvmaf`）时，临时裸文件统一写入 `/dev/shm` 并在 `finally` 块立即 `unlink`；并发度按 **CPU 核数与 `/dev/shm` 容量双重封顶**：例如每个 worker 内部开 `--threads 2` 且占 `~0.7 GB` 内存盘时，设 `workers = min(nproc - 2, int(shm_free_gb * 0.6 / 0.75), 16)`。
  2. **使用容量封顶的 LRU 懒加载缓存（`_BoundedLazyCache`）**：
     - 跨多模型复用已解码参考序列时，封装带条目数或字节上限的 `OrderedDict` LRU 缓存（而非普通 `dict`），将常驻 Host RAM 严格控制在安全水位内。
  3. **“先全量解包、最后覆盖 `.cache`、启动前硬断言样本数与权重 SHA-256”铁律**：
     - 冷启动脚本必须**先解压全部 `.tar` 数据分片，最后一步再 `cp -f "$GDRIVE"/dataset/.cache_*.json`** 覆盖本地缓存；
     - 在启动耗时主控流水线前，加入两道**硬断言（Assertion Gate）**：① 校验展开后的关键样本文件精确数量（如 `assert mp4_count == 1400`），严防静默退化到残缺子集；② 校验核心冻结权重的 SHA-256 与入库指纹表 100% 一致。

### 经验 19：Colab 新版 Debian / Python 3.12–3.13 环境的「`sys.prefix` 权重路径漂移自愈」与「无头 EGL / OpenGL ES 着色器实机级校验」

- **痛点根因**：
  1. **Python 3.13 系统路径分叉**：Colab 升级至新版 Debian + Python 3.12/3.13 后，`sys.prefix` 指向 `/usr`，而 `pip install` 默认将第三方包及其附带的模型权重安装到 `/usr/local/lib/python3.13/dist-packages/<pkg>/`。部分学术开源包（典型如 `DISTS-pytorch`）在源码中硬编码 `os.path.join(sys.prefix, 'weights.pt')`（即去读不存在的 `/usr/weights.pt`），导致长流水线跑到最后一步感知指标时直接抛出 `FileNotFoundError` 崩溃；
  2. **无 X11 桌面环境下的端侧图形着色器验证盲区**：Colab 容器没有物理显示器与 X11 Server，常规 OpenGL 窗口上下文初始化直接失败，容易误以为无法在云端验证移动端 Compute Shader。
- **跨项目准则**：
  1. **第三方学术包内置权重的启动前路径自愈（Auto-Link Guard）**：
     - 引入依赖包内置权重的第三方指标库时，在入口初始化函数中通过 `Path(pkg.__file__).resolve().parent` 动态定位真实安装目录，若检测到 `sys.prefix` 预期路径缺失则自动软链或拷贝补齐，并在冷启动时做 1 次 `1×3×64×64` 冒烟前向校验：
       ```python
       import sys, shutil, pathlib, DISTS_pytorch
       expected = pathlib.Path(sys.prefix) / "weights.pt"
       actual = pathlib.Path(DISTS_pytorch.__file__).resolve().parent / "weights.pt"
       if not expected.exists() and actual.exists():
           try:
               expected.symlink_to(actual)
           except OSError:
               shutil.copyfile(actual, expected)
       ```
  2. **利用 Headless EGL + OpenGL ES 3.2 在云端闭环着色器数值校验**：
     - 在 Colab 容器中通过 `EGL_PLATFORM=surfaceless`（配合 `libegl1` / `libgles2` / `PyOpenGL`，硬件驱动或 Mesa `llvmpipe` 软件光栅）直接创建无窗口 OpenGL ES 3.2 上下文，绑定 `SSBO` 编译并运行真实 `.comp` Compute Shader，与 PyTorch `baked-FP16` 输出做逐像素 PSNR / 最大绝对误差比对，并将 `GL_RENDERER` 字符串诚实记入报告（明确区分软件光栅数值验证与真机硬件测速）。

### 经验 20：重型外部基线的「单流预基准与 24h 时间盒剪枝（Time-Box Pruning）」及「小文件外部仓库直拉 + 纯 CPU 任务前置」

- **痛点根因**：
  1. **重型 SOTA 基线引发 >24h 算力黑洞**：论文对比常引入外部开源大模型（如多帧光流超分 `BasicVSR++`）。若不测单帧速度直接塞进 900 条流的评测循环，单模型在中端卡（L4）上耗时高达 **~39 小时**，远超 Colab 24h 硬上限，拖垮整条收官流水线；
  2. **DriveFS 同步数千个外部小文件卡死**：将包含数千个几 KB 文本文件（如公开网络带宽轨迹库 `Real-world-bandwidth-traces`）的外部仓库放进云盘再用 `rsync` 恢复，会在 DriveFS FUSE 元数据遍历上卡死十余分钟；
  3. **秒级纯 CPU 修正任务被多小时 GPU 队列阻塞**：把耗时仅 10–20 秒的纯 CPU 统计检验或仿真修正排在数小时 GPU 推理之后，一旦中途调参或中断会白等半天。
- **跨项目准则**：
  1. **全量开跑前必做单流 `batch=1` 预基准与 24h 时间盒剪枝**：
     - 先在 1 条标准样本上实测所有待测外部模型的单帧耗时，推算 `总样本数 × 帧数 × 单帧耗时`；凡单卡预计耗时超过 **12 小时** 的超重型外部基线，主控脚本必须提供显式开关（如 `--skip-heavy-baseline`）默认跳过或仅在验证集/高算力卡（A100/PRO 6000）独占运行。
  2. **海量小文件外部资产“云盘单包化”或“公网浅克隆直拉”**：
     - 严禁通过 DriveFS 逐文件 `rsync` 含上千个小文件的外部代码/轨迹库；要么在云盘端存为单个 `.zip/.tar.gz` 解压，要么在冷启动脚本中直接从 GitHub 执行 `git clone --depth 1`（`< 5 秒` 拉齐到本地 NVMe）。
  3. **CPU 与 GPU 任务物理拆解、纯 CPU 快任务前置落袋**：
     - 将零 GPU 依赖的统计显著性检验（Bootstrap / Wilcoxon）、系统仿真（如 ABR 轨迹回放）拆为独立纯 CPU 脚本，在拉起长时 GPU 流水线**之前**优先跑完并提交 Git，实现“快产出先落袋、慢算力挂后台”。

---

## 七、 附：DSH（DeepSeek Harness）接入 Colab 实例、共享 SSH 转发与多实例并行隔离规范

在实际工程中，DSH 接入 Colab 共有**两种架构模式**；本机单实例多终端接入时需复用同一条 SSH 主连接，而当**两台及以上 Colab 实例同时在线且挂载同一个 Google Drive** 时，则必须严格遵守下方的多实例隔离规范。

### 模式 A（容器内 Web 服务端模式）：通过云盘 SquashFS 镜像在 Colab 内拉起 `dsh web`

当使用云盘 `/content/gdrive/MyDrive/colab_workspace/` 下的只读运行时镜像 `dsh_runtime.sqsh` 在 Colab 容器内直接运行 `dsh web` 时，需同时掌握**本机单实例共享 SSH 转发**与**多实例并行隔离**两套规范：

#### 1. 单实例日常使用：本机 `colab-dsh` 复用 SSH 主连接动态转发（防 `HTTP 429`）
- **痛点与脚本改造**：若本机启动脚本（如 `~/.local/bin/colab-dsh`）使用 `ssh -N -L ...` 为网页单独建立转发，会与已打开的终端争抢 Colab CLI 代理通道并触发 `Already-active SSH session (HTTP 429)`。应配合**第六章经验 11** 的 `ControlMaster` 配置，在脚本前置连接步骤确保主连接已建立后，改为通过 `-O forward` 显式向现有主连接追加本地转发：
  ```bash
  ssh -O forward -L "${PORT}:127.0.0.1:${PORT}" "$SSH_HOST" \
    || { echo "[colab-dsh] 共享 SSH 转发失败" >&2; exit 1; }
  ```
- **统一主机名与 `-s` 参数显式传入**：若 `colab-dsh` 脚本默认主机（例如 `colab-t4`）并非当前目标实例，启动网页时**必须通过 `-s` 显式传入与各 SSH 终端完全一致的主机名**（例如 `colab-pro6000`），确保命中同一个本机控制套接字：
  ```bash
  # 在各终端统一连接主连接 / 复用会话
  ssh colab-pro6000

  # 复用同一条主连接添加转发并打开云端 DSH 网页（默认本机 127.0.0.1:8877）
  colab-dsh -s colab-pro6000 web
  ```
- **令牌安全与转发解绑**：浏览器须通过脚本生成的带登录令牌（Token）地址进入，**切勿公开该地址中的令牌**；若只需关闭本机端口映射，执行 `ssh -O cancel -L 8877:127.0.0.1:8877 colab-pro6000` 即可，不会停止云端 DSH 服务，也不会断开其他 SSH 终端。

#### 2. 为什么双实例同时在线时【严禁】直接共用原版 `init_dsh.sh`？
- 原版 `init_dsh.sh` 为了单机换卡方便，将 `/root/.dsh/agy-accounts`、`storages`、`agy-link`、`task-board` 直接 `ln -sfn` **软链到了 Google Drive FUSE**（`colab_workspace/dsh_home/config/`），并启动后台 `dsh-sync --daemon` 向同一个 `sessions-backup` 推送会话。
- 一旦 **1 号机和 2 号机同时在线运行 `dsh web` 与 `agy`（Antigravity CLI）**：
  1. **SQLite WAL 跨机锁死损坏**：两台容器的 `agy` 进程会通过 FUSE 同时读写同一个 `conversation_summaries.db`（及其 `-wal` / `-shm` 共享内存索引）与 `presence/`，立刻触发 `SQLITE_BUSY` 死锁或数据库文件损坏；
  2. **配置与状态竞态覆盖**：双端同时覆写 `storages/workspace.json` 与 `agy-accounts/pool.json`；
  3. **云盘小文件风暴**：若尝试把整个 `agy-accounts` 傻瓜式 `cp -r` 到本地，`brain/` 与 `conversations/` 下累积的数万个历史对话小文件会让 Drive FUSE 卡死数分钟。

#### 3. 多实例并存时的标准解法：Local-Clone 纯本地轻量克隆 + 独立端口 + 独立会话备份
在第 $N$ 台（$N \ge 2$）并行实例上启动容器内 `dsh web` 时，遵循以下 4 条铁律（完整可一键粘贴脚本见项目 [`pro6000-2.md`](./pro6000-2.md) Step 2）：
1. **运行时镜像只读本地化**：将 `dsh_runtime.sqsh` 复制到本容器 `/opt/dsh_runtime.sqsh` 并以只读模式（`loop,ro` 或 `squashfuse`）挂载至 `/opt/dsh_runtime`。
2. **`/root/.dsh` 100% 纯本地目录（零云盘软链）+ 精准剔除大目录克隆凭据**：
   - 先清理 `/root/.dsh` 顶层可能残留的软链（`find /root/.dsh -maxdepth 1 -type l -exec rm -f {} +`），确保不误改云盘文件；
   - 用 `rsync -a` 从云盘 `dsh_home/config/` **单向只读拷贝** OAuth 凭据与基础配置到本地 NVMe `/root/.dsh/`，同时**显式排除动态锁、SQLite 库与海量历史目录**（耗时从数分钟降至 `< 2 秒`，且 `agy` 启动时会在本地 1 毫秒内自动初始化全新的空 SQLite 库）：
     ```bash
     rsync -a \
       --exclude='agy-accounts/*/.gemini/antigravity-cli/brain' \
       --exclude='agy-accounts/*/.gemini/antigravity-cli/conversations' \
       --exclude='agy-accounts/*/.gemini/antigravity-cli/log' \
       --exclude='agy-accounts/*/.gemini/antigravity-cli/cache' \
       --exclude='agy-accounts/*/.gemini/antigravity-cli/crashes' \
       --exclude='agy-accounts/*/.gemini/antigravity-cli/presence' \
       --exclude='agy-accounts/*/.gemini/antigravity-cli/*.db*' \
       --exclude='agy-accounts/*/.gemini/antigravity-cli/jetbox_summaries_proto.pb' \
       --exclude='agy-accounts/*/.gemini/antigravity-cli/cli.log' \
       --exclude='agy-link/context-transfer' \
       --exclude='storages/session_projcache' \
       --exclude='*.lock' \
       "${CONFIG_SRC}/" "/root/.dsh/"
     ```
3. **会话备份目录按实例编号分桶**：第 $N$ 号实例的后台会话备份脚本仅推往 `colab_workspace/dsh_home_inst${N}/sessions-backup/`，绝不触碰 1 号机的 `dsh_home/sessions-backup/`。
4. **Web 监听与本机端口错位绑定**：
   - 1 号实例监听并转发 `8877`（`http://127.0.0.1:8877`）；
   - 2 号实例使用 `setsid -f dsh web --no-open --host 127.0.0.1 --port 8878` 监听并转发 **`8878`**（`http://127.0.0.1:8878`），多标签页并行操作互不串台；若账号池（`agy-accounts`）中配有多枚账号，还可在 2 号机 UI 中切换至另一账号实现速率配额完全分流。

---

### 模式 B（本机桌面客户端模式）：通过本机 Mac 的 DSH Remote-SSH 同时接入多台 Colab 实例

若直接运行本机桌面端 DeepSeek Harness 客户端（已安装 `@zhangfengshun/dsh-remote-ssh` 与 `@linxin666/dsh-ssh` 插件）远程操作远端 Colab 容器：
1. **Colab 端开启 SSH 服务与隧道**：
   - 确保远端容器 `sshd` 运行并写入本机公钥至 `~/.ssh/authorized_keys`，通过隧道或 VS Code Colab 暴露 SSH 端口。
2. **本机 Mac 的 DSH 中为每个并行实例创建独立连接**：
   - 打开 **DSH 设置 → 远程连接**，分别添加 `colab-inst-1` 与 `colab-inst-2`（填入各自独立的 `host / port / user / keyPath`，或写入 `~/.ssh/config` 后一键导入）并点击「测试连接」。
   - **重要**：`@zhangfengshun/dsh-remote-ssh` 的集成「终端」页签**仅支持 SSH 密钥认证**（`keyPath` 不能为空；若留空走密码认证会自动回退为本地 shell）。
3. **打开对应实例的远程工作区**：
   - **添加工作区 → 选择远程目录** → 选中对应实例连接（如 `colab-inst-2`），指向 `/root/workspace/<PROJECT_NAME>`。
   - 进入该工作区后，DSH 内置「文件」页签、「终端」页签与模型的 `remote_ssh_*` 工具即可直接在目标实例上独立工作。
