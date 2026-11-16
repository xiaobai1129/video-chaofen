#!/usr/bin/env bash
# ==============================================================================
# Formal Full-Scale Stage 4 Shared-Teacher Multi-Student Distillation (v2.0)
# Runs Client-S (prior/noprior), Client-L (noprior), and Client-P (prior) in a
# single process with shared DataLoader & shared TA-Net teacher forward pass.
# Upon completion, automatically runs Stage 5-7 export & ABR simulation and
# syncs all artifacts to Google Drive (video-chaofen-2).
# ==============================================================================
set -euo pipefail

# Anti-footgun guard: never launch on Instance #1 running V1 MPS pipeline
if pgrep -f "scripts/auto_full_pipeline.py" >/dev/null 2>&1 || pgrep -f "formal_client_.*540p" >/dev/null 2>&1; then
    echo "[ABORT] 检测到当前机器正在运行 1 号实例 V1 训练任务！严禁在此终端启动 2.0 训练！" >&2
    exit 1
fi

ROOT="/root/workspace/video-chaofen"
cd "${ROOT}"
export PYTHONPATH="${ROOT}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

mkdir -p "${ROOT}/logs" "${ROOT}/checkpoints"

# Ensure video-chaofen-2 sync daemon and keepalive watchdog are running
bash "${ROOT}/colab_sync.sh" --daemon
bash "${ROOT}/colab_sync.sh" --keepalive

TA_CKPT="${ROOT}/checkpoints/ta_540p_best.pt"
if [ ! -f "${TA_CKPT}" ] && [ -f "${ROOT}/checkpoints/ta_540p_latest.pt" ]; then
    TA_CKPT="${ROOT}/checkpoints/ta_540p_latest.pt"
fi
if [ ! -f "${TA_CKPT}" ]; then
    echo "[ERROR] Teacher checkpoint not found: ${TA_CKPT}" >&2
    exit 1
fi

VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || echo 80000)
if [ "${VRAM_MIB:-80000}" -ge 80000 ] 2>/dev/null; then
    BS=224
    P_SUB=0
    TEACHER_CHUNK=336
    WORKERS=28
    VAL_BS=8
    VRAM_GT_GB="18.0"
    RAFT_FLAG="--vram-raft-cache"
elif [ "${VRAM_MIB:-80000}" -ge 65000 ] 2>/dev/null; then
    BS=224
    P_SUB=112
    TEACHER_CHUNK=168
    WORKERS=20
    VAL_BS=4
    VRAM_GT_GB="8.0"
    RAFT_FLAG="--vram-raft-cache"
else
    BS=112
    P_SUB=56
    TEACHER_CHUNK=112
    WORKERS=12
    VAL_BS=2
    VRAM_GT_GB="0.0"
    RAFT_FLAG="--no-vram-raft-cache"
fi

JOB_NAME="formal_multi_client_540p"
LOG_FILE="${ROOT}/logs/${JOB_NAME}.log"
DONE_FLAG="${ROOT}/logs/${JOB_NAME}.done"
FAIL_FLAG="${ROOT}/logs/${JOB_NAME}.failed"

if pgrep -f "research_core/train_multi_client.py" >/dev/null 2>&1; then
    echo "[Skip] train_multi_client.py is already running (PID: $(pgrep -f 'research_core/train_multi_client.py' | tr '\n' ' '))."
    exit 0
fi

rm -f "${DONE_FLAG}" "${FAIL_FLAG}"

echo "[Formal Stage 4 v2.0] GPU VRAM=${VRAM_MIB:-unknown} MiB -> BS=${BS}, P_SUB=${P_SUB}, T_CHUNK=${TEACHER_CHUNK}, WORKERS=${WORKERS}, VAL_BS=${VAL_BS}, GT_VRAM=${VRAM_GT_GB}G, ${RAFT_FLAG}"
echo "[Formal Stage 4 v2.0] Teacher=${TA_CKPT}"

setsid -f bash -c "
    cd '${ROOT}'
    export PYTHONPATH='${ROOT}'
    export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'
    max_tries=5
    for attempt in \$(seq 1 \${max_tries}); do
        echo \"[\$(date -u '+%Y-%m-%d %H:%M:%S UTC')] [Launch] ${JOB_NAME} attempt \${attempt}/\${max_tries}\" >> '${LOG_FILE}'
        if python3 -u research_core/train_multi_client.py \
            --students 'S:prior,S:noprior,L:noprior,P:prior' \
            --res 540p --epochs 150 --batch-size '${BS}' --p-sub-batch '${P_SUB}' \
            --teacher-chunk '${TEACHER_CHUNK}' --lr-patch 192 --samples-per-epoch 17920 \
            --num-workers '${WORKERS}' --val-batch-size '${VAL_BS}' \
            --vram-gt-gb '${VRAM_GT_GB}' ${RAFT_FLAG} --compile --vmaf-every 10 \
            --save-every-steps 25 --save-every-sec 120 --log-every-steps 10 \
            --ta-ckpt '${TA_CKPT}' --resume >> '${LOG_FILE}' 2>&1; then
            echo \"[\$(date -u '+%Y-%m-%d %H:%M:%S UTC')] [Stage4-Done] Running Stage 5-7 export & ABR simulation...\" >> '${LOG_FILE}'
            python3 -u research_core/fold_and_verify.py >> '${LOG_FILE}' 2>&1 || true
            python3 -u client_sdk/pack_shader_weights.py >> '${LOG_FILE}' 2>&1 || true
            python3 -u abr_simulator/simulate.py >> '${LOG_FILE}' 2>&1 || true
            bash colab_sync.sh --sync >> '${LOG_FILE}' 2>&1 || true
            touch '${DONE_FLAG}'
            exit 0
        fi
        rc=\$?
        echo \"[\$(date -u '+%Y-%m-%d %H:%M:%S UTC')] [WARN] ${JOB_NAME} exited with rc=\${rc}\" >> '${LOG_FILE}'
        if [ \"\${attempt}\" -lt \"\${max_tries}\" ]; then
            sleep 15
        fi
    done
    touch '${FAIL_FLAG}'
    exit 1
" </dev/null >/dev/null 2>&1

sleep 3
echo "[Launched] ${JOB_NAME} -> ${LOG_FILE}"
pgrep -af "research_core/train_multi_client.py" || true
