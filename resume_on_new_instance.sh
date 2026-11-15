#!/usr/bin/env bash
# ==============================================================================
# video-chaofen: Turnkey Cross-Instance Recovery & Auto-Resume Script
#
# Usage on a fresh Colab instance (after drive.mount('/content/drive')):
#   bash /content/gdrive/MyDrive/colab/video-chaofen/resume_on_new_instance.sh
#
# Optional flags:
#   --restore-only   Restore workspace, dataset shards, checkpoints, and daemons
#                    without launching auto_full_pipeline.py
# ==============================================================================
set -euo pipefail

if pgrep -f "scripts/auto_full_pipeline.py" >/dev/null 2>&1 || pgrep -f "formal_client_.*540p" >/dev/null 2>&1; then
    echo "[ABORT] 检测到当前机器正在运行 1 号实例正式训练流水线！请切换到 2 号新实例执行！" >&2
    exit 1
fi

PROJECT_NAME="${GDRIVE_PROJECT_NAME:-video-chaofen-2}"
LOCAL_ROOT="/root/workspace/video-chaofen"
RESTORE_ONLY=1
if [ "${1:-}" = "--run-pipeline" ]; then
    RESTORE_ONLY=0
fi

# 1. Resolve Google Drive mount point and normalize /content/gdrive/MyDrive
if [ -d "/content/gdrive/MyDrive" ]; then
    GDRIVE_BASE="/content/gdrive/MyDrive"
elif [ -d "/content/drive/MyDrive" ]; then
    mkdir -p /content/gdrive
    ln -sfn /content/drive/MyDrive /content/gdrive/MyDrive
    GDRIVE_BASE="/content/gdrive/MyDrive"
else
    echo "[ERROR] Google Drive 未挂载，请先在 Colab 执行 drive.mount('/content/drive')!"
    exit 1
fi
GDRIVE_ROOT="${GDRIVE_BASE}/colab/${PROJECT_NAME}"
if [ ! -d "${GDRIVE_ROOT}" ]; then
    echo "[ERROR] 云盘项目目录不存在: ${GDRIVE_ROOT}"
    exit 1
fi

echo "======================================================================"
echo " ${PROJECT_NAME}: Cross-Instance One-Command Recovery"
echo " GDrive Source  : ${GDRIVE_ROOT}"
echo " Local Target   : ${LOCAL_ROOT}"
echo "======================================================================"

# 2. Install system tools ONLY if missing
missing_pkgs=()
command -v 7z >/dev/null 2>&1 || missing_pkgs+=("p7zip-full")
command -v rsync >/dev/null 2>&1 || missing_pkgs+=("rsync")
command -v ffmpeg >/dev/null 2>&1 || missing_pkgs+=("ffmpeg")
if [ "${#missing_pkgs[@]}" -gt 0 ]; then
    echo "[Setup] 安装缺失系统工具: ${missing_pkgs[*]} ..."
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${missing_pkgs[@]}"
else
    echo "[Setup] 系统工具就绪 (7z / rsync / ffmpeg)。"
fi

# 3. Bootstrap colab_sync.sh from GDrive if missing and run --restore
mkdir -p "${LOCAL_ROOT}"
if [ -f "${GDRIVE_ROOT}/colab_sync.sh" ]; then
    cp -f "${GDRIVE_ROOT}/colab_sync.sh" "${LOCAL_ROOT}/colab_sync.sh"
fi
chmod +x "${LOCAL_ROOT}/colab_sync.sh"
if [ -f "${GDRIVE_ROOT}/resume_on_new_instance.sh" ]; then
    cp -f "${GDRIVE_ROOT}/resume_on_new_instance.sh" "${LOCAL_ROOT}/resume_on_new_instance.sh"
    chmod +x "${LOCAL_ROOT}/resume_on_new_instance.sh"
fi

bash "${LOCAL_ROOT}/colab_sync.sh" --restore

# 4. Reconcile restored manifests against local files (clean incomplete tail clips if any)
echo "[Reconcile] 校验并修复本地数据集与清单一致性..."
PYTHONPATH="${LOCAL_ROOT}" python3 -u "${LOCAL_ROOT}/scripts/data_governance/reconcile_restored_dataset.py"

# 5. Optional CUDA MPS daemon (disabled by default on 2.0 single-process multi-student) and clean stale temporary directories
if [ "${ENABLE_MPS:-0}" = "1" ] && command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
    if ! pgrep -f "nvidia-cuda-mps-control" >/dev/null 2>&1; then
        nvidia-cuda-mps-control -d
        sleep 1
    fi
fi
rm -rf /tmp/lake_ingest_* 2>/dev/null || true
find /dev/shm/chaofen_y_pool -name '*.tmp*' -delete 2>/dev/null || true

# 6. Print concise recovery status summary
PYTHONPATH="${LOCAL_ROOT}" python3 - "${LOCAL_ROOT}" <<'PY'
import json, shutil, sys
from pathlib import Path
import torch

root = Path(sys.argv[1])
manifest_p = root / "manifests" / "dataset_manifest.json"
clips = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else []
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
free_gb = shutil.disk_usage(root).free / (1024**3)

print("----------------------------------------------------------------------")
print(f"[Summary] GPU={gpu_name} ({vram_gb:.1f} GB) | Disk Free={free_gb:.1f} GB | Clips={len(clips)}")
for ckpt_path in sorted((root / "checkpoints").glob("*_latest.pt")):
    try:
        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        print(
            f"  -> {ckpt_path.name}: epoch={st.get('epoch')} step={st.get('step_in_epoch', 0)} "
            f"done={st.get('epoch_completed', True)} best_psnr={st.get('best_psnr', -1):.3f}"
        )
    except Exception as exc:
        print(f"  -> {ckpt_path.name}: unreadable ({exc})")
print("----------------------------------------------------------------------")
PY

if [ "${RESTORE_ONLY}" -eq 1 ]; then
    echo "[Done] 仅恢复模式 (--restore-only) 已就绪，未启动训练流水线。"
    exit 0
fi

# 7. Launch autonomous full pipeline (resumes ingestion / Stage 3 / Stage 4 / Stage 5-7)
if pgrep -f "scripts/auto_full_pipeline.py" >/dev/null 2>&1; then
    echo "[Skip] auto_full_pipeline.py 已在运行 (PID: $(pgrep -f 'scripts/auto_full_pipeline.py' | tr '\n' ' '))."
else
    mkdir -p "${LOCAL_ROOT}/logs"
    setsid -f bash -c "cd '${LOCAL_ROOT}' && PYTHONPATH='${LOCAL_ROOT}' python3 -u scripts/auto_full_pipeline.py >> logs/auto_pipeline.log 2>&1" </dev/null >/dev/null 2>&1
    sleep 3
    if pgrep -f "scripts/auto_full_pipeline.py" >/dev/null 2>&1; then
        echo "[Launched] auto_full_pipeline.py 已后台启动 (PID: $(pgrep -f 'scripts/auto_full_pipeline.py' | tr '\n' ' '))."
    else
        echo "[ERROR] auto_full_pipeline.py 启动失败，请检查 ${LOCAL_ROOT}/logs/auto_pipeline.log"
        exit 1
    fi
fi

echo "Monitor command:"
echo "  tail -f ${LOCAL_ROOT}/logs/auto_pipeline.log"
