#!/usr/bin/env bash
# ==============================================================================
# Launch Stage 3 + Stage 4 CUDA MPS Multi-Process Matrix Training (~80-90GB VRAM)
# All processes run detached via setsid -f with unbuffered Python (-u) and --resume.
# ==============================================================================
set -euo pipefail

ROOT="/root/workspace/video-chaofen"
cd "${ROOT}"
export PYTHONPATH="${ROOT}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Ensure CUDA MPS daemon is active
if ! pgrep -f "nvidia-cuda-mps-control" >/dev/null 2>&1; then
    nvidia-cuda-mps-control -d
    sleep 1
fi

mkdir -p "${ROOT}/logs" "${ROOT}/checkpoints"

launch_job() {
    local name="$1"
    shift
    local log_file="${ROOT}/logs/${name}.log"
    if pgrep -f "${name}.log" >/dev/null 2>&1; then
        echo "[Skip] ${name} already running."
        return 0
    fi
    setsid -f bash -c "cd '${ROOT}' && PYTHONPATH='${ROOT}' PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' python3 -u $* >> '${log_file}' 2>&1" </dev/null >/dev/null 2>&1
    echo "[Launched] ${name} -> ${log_file}"
}

# 1. Stage 3: TA-Net (540p -> 1080p, large batch/patch ~39GB VRAM)
launch_job "mps_ta_540p" \
    research_core/train_ta.py --res 540p --epochs 30 --batch-size 32 --lr-patch 224 \
    --samples-per-epoch 2560 --save-every-steps 30 --save-every-sec 120 --resume

# 2. Stage 4: Client-S (540p -> 1080p x2, with segment QP + codec_id prior ~10.5GB VRAM)
launch_job "mps_client_S_540p_prior" \
    research_core/train_client.py --tier S --res 540p --epochs 40 --batch-size 224 --lr-patch 192 \
    --samples-per-epoch 3840 --vmaf-every 5 --save-every-steps 10 --save-every-sec 120 --resume

# 3. Stage 4 Ablation: Client-S (540p -> 1080p x2, blind / no prior ~10.5GB VRAM)
launch_job "mps_client_S_540p_noprior" \
    research_core/train_client.py --tier S --res 540p --no-prior --epochs 40 --batch-size 224 --lr-patch 192 \
    --samples-per-epoch 3840 --vmaf-every 5 --save-every-steps 10 --save-every-sec 120 --resume

# 4. Stage 4: Client-L (540p -> 1080p x2, Scheme B 1.57 GMACs ~10.4GB VRAM)
launch_job "mps_client_L_540p" \
    research_core/train_client.py --tier L --res 540p --no-prior --epochs 40 --batch-size 256 --lr-patch 192 \
    --samples-per-epoch 3840 --vmaf-every 5 --save-every-steps 10 --save-every-sec 120 --resume

# 5. Stage 4: Client-P (540p -> 1080p x2, 29.4 GMACs desktop/tablet ~12.4GB VRAM)
launch_job "mps_client_P_540p" \
    research_core/train_client.py --tier P --res 540p --epochs 40 --batch-size 128 --lr-patch 192 \
    --samples-per-epoch 3840 --vmaf-every 5 --save-every-steps 10 --save-every-sec 120 --resume

echo "[MPS Matrix] All 5 training jobs launched! Monitor with: nvidia-smi"
