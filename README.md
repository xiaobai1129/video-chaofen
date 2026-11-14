# video-chaofen (CodecSR-Client) 工作区基础架构

本仓库遵循 [`agent-colab.md`](./agent-colab.md) 的规范搭建，提供：
1. **本地高速计算 + Google Drive 实时三层持久化**
2. **跨 Colab 实例一键无损复现**
3. **防断连与服务器实时刺激保活体系**

---

## 目录结构

```text
/root/workspace/video-chaofen/   <->   /content/gdrive/MyDrive/colab/video-chaofen/
├── README.md                    # 本说明文档
├── agent-colab.md               # Colab 长时训练与迁移规范
├── colab_sync.sh                # 一键恢复 / 同步 / 守护进程 / 保活 / 数据打包脚本
├── .gitignore                   # 忽略数据集、权重、日志、大媒体文件
├── requirements_lock.txt        # 当前环境 pip freeze 完整锁定快照
├── requirements_project.txt     # 新实例需额外 pip install 的项目增量依赖（不覆盖 torch/cuda）
├── src/
│   ├── gdrive_sync.py           # 第 1 层：Python 原子写入 + os.replace + os.sync 刷盘工具
│   └── keepalive.py             # 服务器实时保活、GPU 空闲脉冲、DriveFS 激活与同步看门狗
├── dataset/                     # 本地高速盘数据集（云盘端存单文件 .tar.gz 归档）
├── checkpoints/                 # 模型权重（latest.pt / best.pt）
├── logs/                        # 训练日志、metrics.csv、keepalive_heartbeat.json
└── outputs/                     # 评测结果与图表
```

---

## 常用操作命令

### 1. 在全新 Colab 实例中一键复现
先在 Colab Notebook 中挂载 Google Drive（`drive.mount('/content/drive')`），随后执行：
```bash
bash /content/gdrive/MyDrive/colab/video-chaofen/colab_sync.sh --restore
```
该命令会自动完成：
- 兼容创建 `/content/gdrive/MyDrive` 软链接；
- 恢复源码、文档、`.git` 历史、数据集清单与 `.tar.gz` 归档、权重、日志与输出；
- 检查 GPU / PyTorch，并按 `requirements_project.txt` 安装增量依赖；
- 启动 **30s 实时云盘同步守护进程** 与 **45s 服务器保活看门狗**。

### 2. 手动全量同步 / 状态查看 / 校验
```bash
cd /root/workspace/video-chaofen
bash colab_sync.sh --sync      # 立即执行全量同步（含 git_repo_backup.tar.gz）
bash colab_sync.sh --status    # 查看守护进程、Git HEAD、最新心跳状态
bash colab_sync.sh --verify    # 端到端校验原子写入、云盘同步、保活心跳与 GPU 状态
```

### 3. 在训练脚本中使用第 1 层原子同步
```python
from pathlib import Path
from src.gdrive_sync import sync_epoch_to_gdrive

# 每个 Epoch 结束调用，使用 .tmp + os.replace() + os.sync() 防止断连写坏权重
sync_epoch_to_gdrive(Path("/root/workspace/video-chaofen"))
```

### 4. 防断连“后端 + 前端”双保险
- **后端（已自动开启）**：`src/keepalive.py` 通过 `setsid -f` 脱离控制终端运行，每 45 秒：
  - 探测并保持 Google Drive FUSE 活跃，原子同步 `logs/keepalive_heartbeat.json`；
  - 监控 30s 同步守护进程，若异常退出则自动拉起；
  - 在 GPU 空闲时执行短生命周期 CUDA 脉冲（不常驻占用显存），并在有训练任务时自动跳过；
  - 发送只读本地 Jupyter `/api/status` 心跳，清理过期 `.tmp` 文件。
- **前端（建议配合使用）**：
  - 推荐在 Colab 菜单开启 **后台执行（Background execution）**，并将 `colab.research.google.com` 加入浏览器休眠白名单；
  - 如需 Notebook Cell 或浏览器 Console 保活代码，执行 `bash colab_sync.sh --snippets` 获取。
- **所有长时训练任务必须使用 `setsid -f` 与 `python3 -u`**：
  ```bash
  setsid -f python3 -u src/train.py 2>&1 | tee -a logs/run.log </dev/null &
  ```
