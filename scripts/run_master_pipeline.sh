#!/usr/bin/env bash
set -euo pipefail

cd /root/workspace/video-chaofen
mkdir -p logs reports/paper_inf
GDRIVE=""
for _cand in \
    /content/gdrive/MyDrive/colab/video-chaofen \
    /content/drive/MyDrive/colab/video-chaofen \
    /content/gdrive/colab/video-chaofen \
    /content/drive/colab/video-chaofen; do
    if [ -d "$_cand" ]; then
        GDRIVE="$_cand"
        break
    fi
done

sync_step() {
    local msg="$1"
    echo "=== [Sync] $msg at $(date -u) ==="
    git add reports/paper_inf/ 2>/dev/null || true
    if ! git diff --cached --quiet; then
        git commit -m "$msg" || true
    fi
    if [ -d "$GDRIVE" ]; then
        mkdir -p "$GDRIVE/reports/paper_inf" "$GDRIVE/dataset" "$GDRIVE/logs"
        rsync -a --update reports/paper_inf/ "$GDRIVE/reports/paper_inf/" || true
        cp -uf dataset/.cache_*.json "$GDRIVE/dataset/" 2>/dev/null || true
        cp -uf logs/*.log "$GDRIVE/logs/" 2>/dev/null || true
        tar -czf "$GDRIVE/git_repo_backup.tar.gz.tmp" -C /root/workspace/video-chaofen .git 2>/dev/null && \
            mv -f "$GDRIVE/git_repo_backup.tar.gz.tmp" "$GDRIVE/git_repo_backup.tar.gz" || true
        rsync -a --delete .git/ "$GDRIVE/.git/" 2>/dev/null || true
    fi
    sync || true
}

# Step A: EXP-INF-01 (540p cache hit + 720p 450-stream eval + 3-bucket ladder + Wilcoxon/10k Bootstrap)
if [ ! -s reports/paper_inf/EXP_INF_01_stats_summary.json ] || [ ! -s reports/paper_inf/EXP_INF_01_test_720p_full24.json ]; then
    echo "=== [Step A] Running EXP-INF-01 at $(date -u) ==="
    PYTHONPATH="$PWD" python3 -u scripts/exp_inf_01_eval_test24.py \
        --vmaf-workers 8 --max-frames 120 --n-boot 10000 \
        2>&1 | tee logs/exp01_stepA.log
    sync_step "paper(EXP-INF-01): complete 720p blind test25, 3-bucket ladder, Wilcoxon & 10k bootstrap"
fi

# Step B: EXP-INF-02 (test branch: Exact Lanczos3 & FFmpeg CAS=0.5)
if [ ! -s reports/paper_inf/EXP_INF_02_spatial_baselines_test_720p.json ]; then
    echo "=== [Step B] Running EXP-INF-02 (test) at $(date -u) ==="
    PYTHONPATH="$PWD" python3 -u scripts/run_supplementary_inference_suite.py \
        --project-root /root/workspace/video-chaofen \
        --out-dir /root/workspace/video-chaofen/reports/paper_inf \
        --task exp02 --splits test --vmaf-workers 8 \
        2>&1 | tee logs/exp02_test.log
    sync_step "paper(EXP-INF-02): add test spatial baselines (Exact Lanczos3 & FFmpeg CAS=0.5)"
fi

# Step C1: EXP-INF-09 (OOD codecs + sender recipes)
if [ ! -s reports/paper_inf/EXP_INF_09_ood_and_sender_test.json ]; then
    echo "=== [Step C1] Running EXP-INF-09 at $(date -u) ==="
    PYTHONPATH="$PWD" python3 -u scripts/exp_inf_09_ood_and_sender_test.py --max-frames 120 \
        2>&1 | tee logs/exp09_ood.log
    sync_step "paper(EXP-INF-09): add OOD codec (SVT-AV1/VP9/NVENC/UGC) & sender recipe blind test"
fi

# Step C2: EXP-INF-10 (ABR multitrace + visual crops & x-t slices)
if [ ! -s reports/paper_inf/EXP_INF_10_abr_multitrace.json ]; then
    echo "=== [Step C2] Running EXP-INF-10 at $(date -u) ==="
    PYTHONPATH="$PWD" python3 -u scripts/exp_inf_10_abr_and_visuals.py \
        2>&1 | tee logs/exp10_abr_visuals.log
    sync_step "paper(EXP-INF-10): add multitrace ABR simulation & visual crops / x-t slices"
fi

is_json_complete() {
    local f="$1"
    [ -s "$f" ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get('complete') is True else 1)" "$f" 2>/dev/null
}

# Step D1: EXP-INF-04 (Surgical ablation val + test, streaming save + auto-resume)
if ! is_json_complete reports/paper_inf/EXP_INF_04_surgical_ablation_test.json; then
    echo "=== [Step D1] Running EXP-INF-04 at $(date -u) ==="
    PYTHONPATH="$PWD" python3 -u scripts/run_supplementary_inference_suite.py \
        --project-root /root/workspace/video-chaofen \
        --out-dir /root/workspace/video-chaofen/reports/paper_inf \
        --task exp04 --splits val,test --vmaf-workers 8 \
        2>&1 | tee -a logs/exp04_ablation.log
    sync_step "paper(EXP-INF-04): add surgical component ablation (val + test)"
fi

# Step D2: EXP-INF-05 (Prior LOO & perturbation val + test, streaming save + auto-resume)
if ! is_json_complete reports/paper_inf/EXP_INF_05_prior_perturbation_test.json; then
    echo "=== [Step D2] Running EXP-INF-05 at $(date -u) ==="
    PYTHONPATH="$PWD" python3 -u scripts/run_supplementary_inference_suite.py \
        --project-root /root/workspace/video-chaofen \
        --out-dir /root/workspace/video-chaofen/reports/paper_inf \
        --task exp05 --splits val,test --vmaf-workers 8 \
        2>&1 | tee -a logs/exp05_prior.log
    sync_step "paper(EXP-INF-05): add 7D prior LOO & perturbation sweep (val + test)"
fi

# Step E: EXP-INF-06 (Cross-gen V1->V2->V3.5 & 6-stage precision chain, streaming save + auto-resume)
if ! is_json_complete reports/paper_inf/EXP_INF_06_generations_and_precision.json; then
    echo "=== [Step E] Running EXP-INF-06 at $(date -u) ==="
    PYTHONPATH="$PWD" python3 -u scripts/exp_inf_06_generations_and_precision.py \
        --splits val,test --vmaf-workers 8 \
        2>&1 | tee -a logs/exp06_gen_prec.log
    sync_step "paper(EXP-INF-06): add cross-generation evolution & 6-stage precision chain"
fi

# Step F: EXP-INF-03 (External zero-shot SOTA & ceilings, streaming save + auto-resume)
if ! is_json_complete reports/paper_inf/EXP_INF_03_zeroshot_and_ceilings_test.json; then
    echo "=== [Step F] Running EXP-INF-03 (--skip-basicvsrpp) at $(date -u) ==="
    PYTHONPATH="$PWD" python3 -u scripts/exp_inf_03_zeroshot_and_ceilings.py \
        --splits val,test --vmaf-workers 8 --skip-basicvsrpp \
        2>&1 | tee -a logs/exp03_sota.log
    sync_step "paper(EXP-INF-03): add external zero-shot SOTA (SPAN/RLFN/RealESRGAN) & ceilings (val + test)"
fi

# Step D3: EXP-INF-07 (val + test perceptual & temporal metrics, streaming save + auto-resume)
is_exp07_complete() {
    local f="$1"
    [ -s "$f" ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if isinstance(d, dict) and len(d) >= 9 else 1)" "$f" 2>/dev/null
}

if ! is_exp07_complete reports/paper_inf/EXP_INF_07_perceptual_metrics_val_720p.json; then
    echo "=== [Step D3a] Running EXP-INF-07 (val) at $(date -u) ==="
    PYTHONPATH="$PWD" python3 -u scripts/run_supplementary_inference_suite.py \
        --project-root /root/workspace/video-chaofen \
        --out-dir /root/workspace/video-chaofen/reports/paper_inf \
        --task exp07 --splits val \
        2>&1 | tee -a logs/exp07_val.log
    sync_step "paper(EXP-INF-07): add val perceptual & temporal metrics (540p+720p)"
fi

if ! is_exp07_complete reports/paper_inf/EXP_INF_07_perceptual_metrics_test_720p.json; then
    echo "=== [Step D3b] Running EXP-INF-07 (test) at $(date -u) ==="
    PYTHONPATH="$PWD" python3 -u scripts/run_supplementary_inference_suite.py \
        --project-root /root/workspace/video-chaofen \
        --out-dir /root/workspace/video-chaofen/reports/paper_inf \
        --task exp07 --splits test \
        2>&1 | tee -a logs/exp07_test.log
    sync_step "paper(EXP-INF-07): add test perceptual & temporal metrics (540p+720p)"
fi

echo "=== [ALL DONE] Master pipeline finished cleanly at $(date -u) ==="
