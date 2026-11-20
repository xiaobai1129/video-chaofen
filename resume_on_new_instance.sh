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

PROJECT_NAME="video-chaofen"
LOCAL_ROOT="/root/workspace/${PROJECT_NAME}"
RESTORE_ONLY=0
if [ "${1:-}" = "--restore-only" ]; then
    RESTORE_ONLY=1
fi

# 1. Resolve Google Drive mount point and normalize /content/gdrive/MyDrive
if [ -d "/content/gdrive/MyDrive" ]; then
    GDRIVE_BASE="/content/gdrive/MyDrive"
elif [ -d "/content/drive/MyDrive" ]; then
    if ! mountpoint -q /content/gdrive 2>/dev/null; then
        mkdir -p /content/gdrive
        if ln -sfn /content/drive/MyDrive /content/gdrive/MyDrive 2>/dev/null && [ -d "/content/gdrive/MyDrive" ]; then
            GDRIVE_BASE="/content/gdrive/MyDrive"
        else
            GDRIVE_BASE="/content/drive/MyDrive"
        fi
    else
        GDRIVE_BASE="/content/drive/MyDrive"
    fi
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
if [ ! -f "${LOCAL_ROOT}/colab_sync.sh" ] && [ -f "${GDRIVE_ROOT}/colab_sync.sh" ]; then
    cp -f "${GDRIVE_ROOT}/colab_sync.sh" "${LOCAL_ROOT}/colab_sync.sh"
fi
chmod +x "${LOCAL_ROOT}/colab_sync.sh"
if [ -f "${GDRIVE_ROOT}/resume_on_new_instance.sh" ] && [ ! -f "${LOCAL_ROOT}/resume_on_new_instance.sh" ]; then
    cp -f "${GDRIVE_ROOT}/resume_on_new_instance.sh" "${LOCAL_ROOT}/resume_on_new_instance.sh"
    chmod +x "${LOCAL_ROOT}/resume_on_new_instance.sh"
fi

bash "${LOCAL_ROOT}/colab_sync.sh" --restore

# 4. Reconcile restored manifests against local files (clean incomplete tail clips if any)
echo "[Reconcile] 校验并修复本地数据集与清单一致性..."
PYTHONPATH="${LOCAL_ROOT}" python3 -u "${LOCAL_ROOT}/scripts/data_governance/reconcile_restored_dataset.py"

# 5. Ensure CUDA MPS daemon and clean stale temporary directories
if command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
    if ! pgrep -f "[n]vidia-cuda-mps-control" >/dev/null 2>&1; then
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
ckpt_candidates = sorted((root / "checkpoints").glob("*_latest.pt")) + sorted((root / "checkpoints" / "v3").glob("*_latest.pt"))
for ckpt_path in ckpt_candidates:
    rel_name = ckpt_path.relative_to(root / "checkpoints")
    try:
        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        print(
            f"  -> {rel_name}: epoch={st.get('epoch')} step={st.get('step_in_epoch', 0)} "
            f"done={st.get('epoch_completed', True)} best_psnr={st.get('best_psnr', -1):.3f}"
        )
    except Exception as exc:
        print(f"  -> {rel_name}: unreadable ({exc})")
print("----------------------------------------------------------------------")
PY

if [ "${RESTORE_ONLY}" -eq 1 ]; then
    rm -f "${LOCAL_ROOT}/logs/auto_pipeline.enabled" "${LOCAL_ROOT}/logs/v3_pipeline.enabled"
    echo "[Done] 仅恢复模式 (--restore-only) 已就绪，未启动训练流水线。"
    exit 0
fi

# 7. Launch autonomous V3 full-scale pipeline (resumes all stages cleanly)
mkdir -p "${LOCAL_ROOT}/logs/v3"
rm -f "${LOCAL_ROOT}/logs/pipeline_all_done.flag" "${LOCAL_ROOT}/logs/v3_pipeline_all_done.flag" "${LOCAL_ROOT}/logs/auto_pipeline.enabled"
touch "${LOCAL_ROOT}/logs/v3_pipeline.enabled"
if pgrep -f "[p]ython3.*scripts/run_v3_graduation_pipeline.py" >/dev/null 2>&1; then
    echo "[Skip] run_v3_graduation_pipeline.py 已在运行 (PID: $(pgrep -f '[p]ython3.*scripts/run_v3_graduation_pipeline.py' | tr '\n' ' '))."
else
    setsid -f bash -c "cd '${LOCAL_ROOT}' && PYTHONPATH='${LOCAL_ROOT}' PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' python3 -u scripts/run_v3_graduation_pipeline.py --mode formal >> logs/v3/v3_formal_pipeline.log 2>&1" </dev/null >/dev/null 2>&1
    sleep 3
    if pgrep -f "[p]ython3.*scripts/run_v3_graduation_pipeline.py" >/dev/null 2>&1; then
        echo "[Launched] V3 全量流水线 (run_v3_graduation_pipeline.py --mode formal) 已后台启动 (PID: $(pgrep -f '[p]ython3.*scripts/run_v3_graduation_pipeline.py' | tr '\n' ' '))."
    else
        echo "[ERROR] run_v3_graduation_pipeline.py 启动失败，请检查 ${LOCAL_ROOT}/logs/v3/v3_formal_pipeline.log"
        exit 1
    fi
fi

echo "Monitor command:"
echo "  tail -f ${LOCAL_ROOT}/logs/v3/v3_formal_pipeline.log"
