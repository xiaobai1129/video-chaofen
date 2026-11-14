#!/usr/bin/env bash
set -euo pipefail

ROOT="/root/workspace/video-chaofen"
cd "${ROOT}"
export PYTHONPATH="${ROOT}"

echo "=== [1/4] Stage 2: Evaluate A0 / A1 / A1+ Baselines on Val ==="
python3 -u scripts/eval_protocol/eval_baselines.py --max-frames 30 2>&1 | tee logs/eval_baselines.log

echo "=== [2/4] Stage 3: Train TA-Net (540p -> 1080p, BF16, frequent atomic checkpointing) ==="
python3 -u research_core/train_ta.py \
    --res 540p \
    --epochs 15 \
    --batch-size 16 \
    --lr-patch 192 \
    --samples-per-epoch 1200 \
    --save-every-steps 40 \
    --save-every-sec 120 \
    --resume 2>&1 | tee -a logs/train_ta_540p.log

echo "=== [3/4] Stage 4: Train Client-S (540p -> 1080p x2, EMA + TA Distill + frequent checkpointing) ==="
python3 -u research_core/train_client.py \
    --tier S \
    --res 540p \
    --epochs 30 \
    --batch-size 64 \
    --lr-patch 128 \
    --samples-per-epoch 2560 \
    --ta-ckpt checkpoints/ta_540p_best.pt \
    --vmaf-every 5 \
    --save-every-steps 40 \
    --save-every-sec 120 \
    --resume 2>&1 | tee -a logs/train_client_S_540p.log

echo "=== [4/4] Stage 4/6: Fold RepConv3x3 & Verify FP16 Alignment ==="
python3 -u research_core/export/fold_and_verify.py --ckpt checkpoints/client_S_540p_prior_best.pt
bash colab_sync.sh --sync
echo "=== [DONE] Pipeline complete! ==="
