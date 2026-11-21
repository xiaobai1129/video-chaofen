# video-chaofen 结项交接文档 (`jiaojie.md`)

> **文档定位**：记录项目**最终状态**、产物位置，以及如需在新 Colab 实例上**复现 / 续做实验**时的 SOP。
> 最终结果与结论见 [`README.md`](./README.md)；运维细节见 [`COLAB_OPS.md`](./COLAB_OPS.md)；论文后续实验见 [`paper/list.md`](./paper/list.md)。

---

## 一、 最终状态（2026-11-21 结项）

- **代码基准**：`main @ 77bc9b1`（`feat(v3-test): complete UVG 6-clip multi-CRF blind test BD-rate eval`）。
- **V3 正式 7 阶段流水线**：`2026-11-21 06:13:54 UTC` 全部完成（`logs/v3_pipeline_all_done.flag`），自动提交 `5cfdd90`。
- **权重冻结**：`reports/v3/frozen_checkpoints_sha256.json`（`2026-11-21T07:09:27Z`，提交 `8cb353a`），涵盖 2 个上限教师、10 个学生、2 个色度头。
- **冻结 Test 盲测**：UVG 6 段多 CRF 网格，540p / 720p 各 12/12 曲线对有效（`reports/v3/eval_test_{540p,720p}_bdrate.json`，提交 `77bc9b1`）。

| 阶段 | 结果 |
| :--- | :--- |
| Stage 1 | ✅ 4,180 条 V3 增补流，云盘 `dataset/compact_shards/v3_supplement.tar`（6,205.5 MB） |
| Stage 2 | ✅ `UB-540p` / `UB-720p` 各 45 epoch，最佳 Val PSNR `29.870 / 30.985 dB` |
| Stage 3 | ✅ 540p / 720p 各 5 个学生，120 epoch（A 1–36 / B 37–98 / C 99–120，QAT 109–120） |
| Stage 4 | ✅ 双倍率色度头（负结果：未超过 bicubic） |
| Stage 5 | ✅ 10 模型 fold=0、bake ≤ 1.1e-6，FP16 36–407 KB、INT8 26–220 KB |
| Stage 6 | ✅ GLES 3.2 对齐 73.7–75.2 dB；x264/x265 共享配方通过双群体门控；热片 Sidecar（负结果） |
| Stage 7 | ✅ Val 评测 + 实测 PCHIP 阶梯 + ABR 仿真（主策略省流 18.77%）；7d Test 盲测 ✅ |

**核心数字（`Client-P`，baked-FP16）**：Val BD-rate vs Lanczos `−24.50%`（540p）/ `−18.17%`（720p）；UVG 盲测 `−10.40%` / `−7.31%`。

---

## 二、 产物位置

| 产物 | 本地路径 | 云盘 / Git |
| :--- | :--- | :--- |
| 最终权重 | `checkpoints/v3/*_best.pt` | 云盘 `checkpoints/v3/` |
| 部署模型 / 着色器包 | `outputs/v3/exported/`、`outputs/v3/shaders/` | 云盘 `outputs/v3/` |
| 报告 | `reports/v3/` | Git + 云盘 |
| 日志 | `logs/v3/` | 云盘 `logs/v3/` |
| 数据集分片 | `dataset/` | 云盘 `dataset/compact_shards/`（45 分片 + `val_y_cache.tar` + `v3_supplement.tar`） |
| V3.5 评测新增编码流 | `dataset/encoded/test_bdrate/`（UVG 多 CRF 网格）、`dataset/encoded/{val,test}/*_crf{18,42}*`（端点流） | 云盘 `dataset/compact_shards/v35_eval_encoded.tar`（936 个文件，1.35 GB，2026-11-21 结项时上传）；清单 `manifests/uvg_test_bdrate_streams.jsonl` 在 Git 中。恢复：`tar -xf v35_eval_encoded.tar -C /root/workspace/video-chaofen` |
| Git 仓库备份 | `.git/` | 云盘 `.git/` 与 `git_repo_backup.tar.gz` |

- **唯一云盘主目录**：`/content/gdrive/MyDrive/colab/video-chaofen`（FUSE 挂载点冲突时回退到 `/content/drive/MyDrive/colab/video-chaofen`）。
- **历史基线**：V1 报告 `reports/round1_v1_badcase_and_bdrate.json`（权重归档 `archive/round1_150ep/` 仅在云盘）；V2 报告 `reports/round2_v2_badcase_and_bdrate.json`，权重 `checkpoints/ta_540p_*.pt`、`checkpoints/client_*_540p_*.pt`。

---

## 三、 新实例复现 / 续做 SOP

### 第 1 步：挂载 Google Drive
```python
from google.colab import drive
drive.mount('/content/drive')
```

### 第 2 步：运行 `keep_alive.ipynb` 挂保活内核（`k=0 -> k=1`）
VS Code 打开 [`keep_alive.ipynb`](./keep_alive.ipynb) → **Select Kernel → Existing Jupyter Server… → `http://172.28.0.12:9000` → Python 3**，运行后看到 `✅ [OK] Colab Jupyter ... kernels=1`。

### 第 3 步：恢复环境与数据
```bash
# 推荐：只恢复，不自动拉起流水线（项目已结项，各阶段都会被幂等跳过）
bash /content/gdrive/MyDrive/colab/video-chaofen/resume_on_new_instance.sh --restore-only
```
不加 `--restore-only` 时，脚本会写入 `logs/v3_pipeline.enabled` 并拉起 `run_v3_graduation_pipeline.py --mode formal`；因为权重和报告都已存在，各 Stage 会依次检测并跳过。

### 第 4 步：验证权重并复现评测
见 [`README.md` §6.3](./README.md#63-只复现最终评测使用已冻结权重)：先核对 SHA256，再运行 Val / Test 评测。

> [!WARNING]
> 如果要训练新版本，请换新的 `checkpoints/` / `reports/` 子目录（例如 `v4/`），**不要覆盖 `checkpoints/v3/` 和 `reports/v3/`**，否则 SHA256 冻结记录会失效。

---

## 四、 体检命令
```bash
cd /root/workspace/video-chaofen
git log -n 5 --oneline
bash colab_sync.sh --status
bash colab_sync.sh --verify
tail -n 20 logs/v3/v3_formal_pipeline.log
nvidia-smi
```
