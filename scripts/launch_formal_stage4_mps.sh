#!/usr/bin/env bash
# ==============================================================================
# Formal Full-Scale Stage 4 Distillation Launcher (V2 Unified GPU-Resident Engine)
#
# Default mode:
#   Launches `research_core/train_multi_client_gpu.py` (single shared TA-Net teacher
#   + GPU-VRAM resident RAFT & val set + Host-RAM MP4 bitstream pool), training all
#   4 client tiers (Client-S prior/noprior, Client-L, Client-P) simultaneously.
#
# Legacy fallback:
#   Pass `--legacy-mps` to run the original 4-process CUDA MPS matrix.
# ==============================================================================
set -euo pipefail

ROOT="/root/workspace/video-chaofen"
cd "${ROOT}"
export PYTHONPATH="${ROOT}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

mkdir -p "${ROOT}/logs" "${ROOT}/checkpoints"

TA_CKPT="${ROOT}/checkpoints/ta_540p_best.pt"
if [ ! -f "${TA_CKPT}" ] && [ -f "${ROOT}/checkpoints/ta_540p_latest.pt" ]; then
    TA_CKPT="${ROOT}/checkpoints/ta_540p_latest.pt"
fi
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
    local done_flag="${ROOT}/logs/${name}.done"
    local fail_flag="${ROOT}/logs/${name}.failed"
    if pgrep -f "[C]HAOFEN_JOB_TAG=${name}" >/dev/null 2>&1; then
        echo "[Skip] ${name} already running."
        return 0
    fi
    rm -f "${done_flag}" "${fail_flag}"
    local cmd_str="$*"
    setsid -f bash -c "
        export CHAOFEN_JOB_TAG='${name}'
        cd '${ROOT}'
        export PYTHONPATH='${ROOT}'
        export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'
        max_tries=5
        for attempt in \$(seq 1 \${max_tries}); do
            echo \"[\$(date -u '+%Y-%m-%d %H:%M:%S UTC')] [Launch] ${name} attempt \${attempt}/\${max_tries}\" >> '${log_file}'
            if python3 -u ${cmd_str} >> '${log_file}' 2>&1; then
                touch '${done_flag}'
                exit 0
            fi
            rc=\$?
            echo \"[\$(date -u '+%Y-%m-%d %H:%M:%S UTC')] [WARN] ${name} exited with rc=\${rc}\" >> '${log_file}'
            if [ \"\${attempt}\" -lt \"\${max_tries}\" ]; then
                sleep 15
            fi
        done
        touch '${fail_flag}'
        exit 1
    " </dev/null >/dev/null 2>&1
    echo "[Launched] ${name} -> ${log_file}"
}

VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || echo 80000)

if [ "${1:-}" = "--legacy-mps" ]; then
    if ! pgrep -f "[n]vidia-cuda-mps-control" >/dev/null 2>&1; then
        nvidia-cuda-mps-control -d
        sleep 1
    fi
    if [ "${VRAM_MIB:-80000}" -lt 65000 ] 2>/dev/null; then
        BS_S=112; BS_L=128; BS_P=64
    else
        BS_S=224; BS_L=256; BS_P=128
    fi
    echo "[Formal Stage 4 Legacy MPS] GPU VRAM=${VRAM_MIB:-unknown} MiB -> S=${BS_S}, L=${BS_L}, P=${BS_P}"
    launch_job "formal_client_S_540p_prior" \
        research_core/train_client.py --tier S --res 540p --epochs 150 --batch-size "${BS_S}" --lr-patch 192 \
        --samples-per-epoch 17920 --num-workers 6 --vmaf-every 10 --save-every-steps 25 --save-every-sec 120 ${TA_ARG} --resume
    launch_job "formal_client_S_540p_noprior" \
        research_core/train_client.py --tier S --res 540p --no-prior --epochs 150 --batch-size "${BS_S}" --lr-patch 192 \
        --samples-per-epoch 17920 --num-workers 6 --vmaf-every 10 --save-every-steps 25 --save-every-sec 120 ${TA_ARG} --resume
    launch_job "formal_client_L_540p" \
        research_core/train_client.py --tier L --res 540p --no-prior --epochs 150 --batch-size "${BS_L}" --lr-patch 192 \
        --samples-per-epoch 17920 --num-workers 6 --vmaf-every 10 --save-every-steps 25 --save-every-sec 120 ${TA_ARG} --resume
    launch_job "formal_client_P_540p" \
        research_core/train_client.py --tier P --res 540p --epochs 150 --batch-size "${BS_P}" --lr-patch 192 \
        --samples-per-epoch 17920 --num-workers 6 --vmaf-every 10 --save-every-steps 25 --save-every-sec 120 ${TA_ARG} --resume
    sleep 3
    echo "[Formal Stage 4 Legacy MPS] All 4 jobs launched!"
    exit 0
fi

# Unified Shared-Teacher + GPU-VRAM Resident Engine
if pgrep -f "[r]esearch_core/train_multi_client_gpu.py" >/dev/null 2>&1; then
    echo "[Skip] train_multi_client_gpu.py is already running."
    exit 0
fi

if [ "${VRAM_MIB:-80000}" -lt 65000 ] 2>/dev/null; then
    SHARED_BS=96
    P_MBS=48
else
    SHARED_BS=192
    P_MBS=96
fi

rm -f "${ROOT}/logs"/formal_client_*.failed 2>/dev/null || true
echo "[Formal Stage 4 V2 Unified GPU] GPU VRAM=${VRAM_MIB:-unknown} MiB -> shared_bs=${SHARED_BS}, p_micro_bs=${P_MBS}"

launch_job "formal_client_shared_gpu_540p" \
    research_core/train_multi_client_gpu.py --res 540p \
    --students L:prior,L:noprior,S:noprior,S:prior,P:prior \
    --epochs 150 --clip-len 5 --batch-size "${SHARED_BS}" --p-micro-batch "${P_MBS}" \
    --lr-patch 192 --phase-c-patch 256 --samples-per-epoch 17856 --decode-threads 28 \
    --vmaf-every 10 --save-every-steps 25 --save-every-sec 120 ${TA_ARG} --resume

sleep 3
echo "[Formal Stage 4 V2 Unified GPU] Shared-teacher 5-student job launched!"
