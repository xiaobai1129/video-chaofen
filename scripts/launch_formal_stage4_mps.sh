#!/usr/bin/env bash
# ==============================================================================
# Formal Full-Scale Stage 4 CUDA MPS Distillation Matrix
# Runs Client-S (prior/noprior), Client-L, and Client-P concurrently,
# distilling from the converged Stage 3 Teacher (checkpoints/ta_540p_best.pt).
# ==============================================================================
set -euo pipefail

ROOT="/root/workspace/video-chaofen"
cd "${ROOT}"
export PYTHONPATH="${ROOT}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

if ! pgrep -f "nvidia-cuda-mps-control" >/dev/null 2>&1; then
    nvidia-cuda-mps-control -d
    sleep 1
fi

mkdir -p "${ROOT}/logs" "${ROOT}/checkpoints"

TA_CKPT="${ROOT}/checkpoints/ta_540p_best.pt"
TA_ARG=""
if [ -f "${TA_CKPT}" ]; then
    TA_ARG="--ta-ckpt ${TA_CKPT}"
    echo "[Formal Stage 4] Distilling from Teacher: ${TA_CKPT}"
else
    echo "[WARN] ${TA_CKPT} not found, running without --ta-ckpt."
fi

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

# Formal convergence schedule: 150 epochs x 17,920 samples/epoch (CosineAnnealingLR)
launch_job "formal_client_S_540p_prior" \
    research_core/train_client.py --tier S --res 540p --epochs 150 --batch-size 224 --lr-patch 192 \
    --samples-per-epoch 17920 --vmaf-every 10 --save-every-steps 25 --save-every-sec 120 ${TA_ARG} --resume

launch_job "formal_client_S_540p_noprior" \
    research_core/train_client.py --tier S --res 540p --no-prior --epochs 150 --batch-size 224 --lr-patch 192 \
    --samples-per-epoch 17920 --vmaf-every 10 --save-every-steps 25 --save-every-sec 120 ${TA_ARG} --resume

launch_job "formal_client_L_540p" \
    research_core/train_client.py --tier L --res 540p --no-prior --epochs 150 --batch-size 256 --lr-patch 192 \
    --samples-per-epoch 17920 --vmaf-every 10 --save-every-steps 25 --save-every-sec 120 ${TA_ARG} --resume

launch_job "formal_client_P_540p" \
    research_core/train_client.py --tier P --res 540p --epochs 150 --batch-size 128 --lr-patch 192 \
    --samples-per-epoch 17920 --vmaf-every 10 --save-every-steps 25 --save-every-sec 120 ${TA_ARG} --resume

echo "[Formal Stage 4] All 4 distillation jobs launched!"
