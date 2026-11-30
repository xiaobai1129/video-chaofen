#!/usr/bin/env bash
# ==============================================================================
# video-chaofen: Real-Time GDrive Sync, Keepalive & Cross-Instance Reproduction
# Based on agent-colab.md (3-layer persistence + anti-disconnect architecture)
#
# Usage:
#   bash colab_sync.sh [--restore | --sync | --daemon | --keepalive |
#                       --pack-dataset [subdir] | --status | --verify |
#                       --stop-daemons | --snippets]
# ==============================================================================
set -euo pipefail

PROJECT_NAME="video-chaofen"
LOCAL_ROOT="/root/workspace/${PROJECT_NAME}"
MODE="${1:---restore}"
ARG2="${2:-}"

# 1. Auto-detect & normalize Google Drive mount point (including direct mounts without MyDrive)
resolve_gdrive_base() {
    if [ -d "/content/gdrive/MyDrive" ]; then
        echo "/content/gdrive/MyDrive"
    elif [ -d "/content/drive/MyDrive" ]; then
        if ! mountpoint -q /content/gdrive 2>/dev/null; then
            mkdir -p /content/gdrive
            if ln -sfn /content/drive/MyDrive /content/gdrive/MyDrive 2>/dev/null && [ -d "/content/gdrive/MyDrive" ]; then
                echo "/content/gdrive/MyDrive"
                return 0
            fi
        fi
        echo "/content/drive/MyDrive"
    elif [ -d "/content/gdrive/colab" ]; then
        echo "/content/gdrive"
    elif [ -d "/content/drive/colab" ]; then
        echo "/content/drive"
    else
        return 1
    fi
}

if ! GDRIVE_BASE="$(resolve_gdrive_base)"; then
    echo "[ERROR] Google Drive 未挂载，请先在 Colab 执行 drive.mount('/content/drive')!"
    exit 1
fi

GDRIVE_ROOT="${GDRIVE_BASE}/colab/${PROJECT_NAME}"
SYNC_DAEMON_TAG="${PROJECT_NAME}_gdrive_sync_daemon"
KEEPALIVE_PATTERN="^python3 .*src/keepalive\.py.*--project ${PROJECT_NAME}"
WS_KEEPALIVE_PATTERN="^python3 .*src/jupyter_ws_keepalive\.py"
SHARD_SYNC_PATTERN="^python3 .*compact_shard_sync_daemon\.py"

sync_root_files() {
    local src_dir="$1"
    local dst_dir="$2"
    shopt -s nullglob
    for f in "${src_dir}"/*.md "${src_dir}"/*.ipynb "${src_dir}"/.gitignore "${src_dir}"/colab_sync.sh \
             "${src_dir}"/resume_on_new_instance.sh "${src_dir}"/start_dsh_2.sh \
             "${src_dir}"/requirements_lock.txt "${src_dir}"/requirements_project.txt; do
        [ -f "$f" ] && cp -uf "$f" "${dst_dir}/$(basename "$f")" 2>/dev/null || true
    done
    shopt -u nullglob
}

sync_dataset_manifests() {
    local src_dir="$1/dataset"
    local dst_dir="$2/dataset"
    [ -d "$src_dir" ] || return 0
    mkdir -p "$dst_dir"
    shopt -s nullglob
    for f in "${src_dir}"/*.jsonl "${src_dir}"/*.json "${src_dir}"/*.csv \
             "${src_dir}"/*.txt "${src_dir}"/*.yaml "${src_dir}"/*.yml; do
        [ -f "$f" ] && cp -uf "$f" "${dst_dir}/$(basename "$f")" 2>/dev/null || true
    done
    shopt -u nullglob
}

backup_git_repo() {
    if [ -d "${LOCAL_ROOT}/.git" ]; then
        (tar -czf "${GDRIVE_ROOT}/git_repo_backup.tar.gz.tmp" -C "${LOCAL_ROOT}" .git 2>/dev/null && \
            mv -f "${GDRIVE_ROOT}/git_repo_backup.tar.gz.tmp" "${GDRIVE_ROOT}/git_repo_backup.tar.gz") || true
        rsync -a --delete "${LOCAL_ROOT}/.git/" "${GDRIVE_ROOT}/.git/" 2>/dev/null || true
    fi
}

sync_to_gdrive() {
    echo "[Sync] ${LOCAL_ROOT} -> ${GDRIVE_ROOT} ..."
    mkdir -p "${LOCAL_ROOT}"/{src,dataset,checkpoints,logs,outputs}
    mkdir -p "${GDRIVE_ROOT}"/{src,dataset,checkpoints,logs,outputs}

    # Source code, configs, manifests, scripts, tools, paper & root docs
    for code_dir in src manifests configs scripts research_core client_sdk abr_simulator reports tools paper; do
        if [ -d "${LOCAL_ROOT}/${code_dir}" ]; then
            mkdir -p "${GDRIVE_ROOT}/${code_dir}"
            rsync -a --update --exclude='__pycache__' --exclude='*.pyc' --exclude='*.tmp*' \
                "${LOCAL_ROOT}/${code_dir}/" "${GDRIVE_ROOT}/${code_dir}/" 2>/dev/null || \
                cp -ruf "${LOCAL_ROOT}/${code_dir}/"* "${GDRIVE_ROOT}/${code_dir}/" 2>/dev/null || true
        fi
    done
    sync_root_files "${LOCAL_ROOT}" "${GDRIVE_ROOT}"
    sync_dataset_manifests "${LOCAL_ROOT}" "${GDRIVE_ROOT}"

    if [ -f "${HOME}/.gitconfig" ]; then
        cp -uf "${HOME}/.gitconfig" "${GDRIVE_ROOT}/.gitconfig" 2>/dev/null || true
    fi

    # Atomic Git repo backup
    backup_git_repo

    # Incremental sync for checkpoints, logs, outputs (never sync loose dataset files)
    for subdir in checkpoints logs outputs; do
        if [ -d "${LOCAL_ROOT}/${subdir}" ]; then
            rsync -a --update --inplace --exclude='*.tmp*' --exclude='*.pid' \
                "${LOCAL_ROOT}/${subdir}/" "${GDRIVE_ROOT}/${subdir}/" 2>/dev/null || \
                cp -ruf "${LOCAL_ROOT}/${subdir}/"* "${GDRIVE_ROOT}/${subdir}/" 2>/dev/null || true
        fi
    done

    sync || true
    echo "[Sync] Done."
}

start_sync_daemon() {
    if pgrep -f "${SYNC_DAEMON_TAG}" >/dev/null 2>&1; then
        echo "[Daemon] 30s 云盘同步守护进程已在运行 (PID: $(pgrep -f "${SYNC_DAEMON_TAG}" | tr '\n' ' '))."
        return 0
    fi

    cat > "/tmp/${SYNC_DAEMON_TAG}.sh" <<EOS
#!/usr/bin/env bash
LOCAL_ROOT="${LOCAL_ROOT}"
GDRIVE_ROOT="${GDRIVE_ROOT}"
CYCLE=0
while true; do
    sleep 30
    [ -d "\${GDRIVE_ROOT}" ] || continue
    mkdir -p "\${GDRIVE_ROOT}"/{src,dataset,checkpoints,logs,outputs} 2>/dev/null || true

    for subdir in src manifests configs scripts research_core client_sdk abr_simulator reports paper checkpoints logs outputs; do
        if [ -d "\${LOCAL_ROOT}/\${subdir}" ]; then
            mkdir -p "\${GDRIVE_ROOT}/\${subdir}" 2>/dev/null || true
            rsync -a --update --inplace --exclude='__pycache__' --exclude='*.pyc' --exclude='*.tmp*' --exclude='*.pid' \
                "\${LOCAL_ROOT}/\${subdir}/" "\${GDRIVE_ROOT}/\${subdir}/" 2>/dev/null || true
        fi
    done

    shopt -s nullglob
    for f in "\${LOCAL_ROOT}"/*.md "\${LOCAL_ROOT}"/*.ipynb "\${LOCAL_ROOT}"/.gitignore "\${LOCAL_ROOT}"/colab_sync.sh \
             "\${LOCAL_ROOT}"/resume_on_new_instance.sh "\${LOCAL_ROOT}"/start_dsh_2.sh \
             "\${LOCAL_ROOT}"/requirements_lock.txt "\${LOCAL_ROOT}"/requirements_project.txt; do
        [ -f "\$f" ] && cp -uf "\$f" "\${GDRIVE_ROOT}/\$(basename "\$f")" 2>/dev/null || true
    done
    for f in "\${LOCAL_ROOT}/dataset"/*.jsonl "\${LOCAL_ROOT}/dataset"/*.json \
             "\${LOCAL_ROOT}/dataset"/*.csv "\${LOCAL_ROOT}/dataset"/*.txt; do
        [ -f "\$f" ] && cp -uf "\$f" "\${GDRIVE_ROOT}/dataset/\$(basename "\$f")" 2>/dev/null || true
    done
    shopt -u nullglob

    # Refresh git_repo_backup.tar.gz every ~5 minutes (10 cycles)
    if [ \$((CYCLE % 10)) -eq 0 ] && [ -d "\${LOCAL_ROOT}/.git" ]; then
        tar -czf "\${GDRIVE_ROOT}/git_repo_backup.tar.gz.tmp" -C "\${LOCAL_ROOT}" .git 2>/dev/null && \
            mv -f "\${GDRIVE_ROOT}/git_repo_backup.tar.gz.tmp" "\${GDRIVE_ROOT}/git_repo_backup.tar.gz" 2>/dev/null || true
    fi

    CYCLE=\$((CYCLE + 1))
    sync
done
EOS
    chmod +x "/tmp/${SYNC_DAEMON_TAG}.sh"
    setsid -f "/tmp/${SYNC_DAEMON_TAG}.sh" </dev/null >/dev/null 2>&1 || true
    sleep 0.3
    echo "[Daemon] 已启动 30s 后台云盘同步守护进程 (${SYNC_DAEMON_TAG}, PID: $(pgrep -f "${SYNC_DAEMON_TAG}" | tr '\n' ' '))."
}

start_keepalive_daemon() {
    if pgrep -f "${KEEPALIVE_PATTERN}" >/dev/null 2>&1; then
        echo "[Keepalive] 服务器保活守护进程已在运行 (PID: $(pgrep -f "${KEEPALIVE_PATTERN}" | tr '\n' ' '))."
    elif [ ! -f "${LOCAL_ROOT}/src/keepalive.py" ]; then
        echo "[WARN] 未找到 ${LOCAL_ROOT}/src/keepalive.py，跳过启动保活守护进程。"
        return 1
    else
        mkdir -p "${LOCAL_ROOT}/logs"
        setsid -f python3 -u "${LOCAL_ROOT}/src/keepalive.py" \
            --project "${PROJECT_NAME}" \
            --local-root "${LOCAL_ROOT}" \
            --interval 45 </dev/null >/dev/null 2>&1 || true
        sleep 0.5
        echo "[Keepalive] 已启动服务器保活 & 看门狗守护进程 (PID: $(pgrep -f "${KEEPALIVE_PATTERN}" | tr '\n' ' '))."
    fi

    if [ -f "${LOCAL_ROOT}/src/jupyter_ws_keepalive.py" ]; then
        if pgrep -f "${WS_KEEPALIVE_PATTERN}" >/dev/null 2>&1; then
            echo "[WS-Keepalive] WebSocket 保活客户端已在运行 (PID: $(pgrep -f "${WS_KEEPALIVE_PATTERN}" | tr '\n' ' '))."
        else
            mkdir -p "${LOCAL_ROOT}/logs"
            setsid -f bash -c "cd '${LOCAL_ROOT}' && python3 -u '${LOCAL_ROOT}/src/jupyter_ws_keepalive.py' >> '${LOCAL_ROOT}/logs/jupyter_ws_keepalive.log' 2>&1" </dev/null >/dev/null 2>&1 || true
            sleep 0.5
            echo "[WS-Keepalive] 已启动 WebSocket 保活客户端 (PID: $(pgrep -f "${WS_KEEPALIVE_PATTERN}" | tr '\n' ' '))."
        fi
    fi
}

start_shard_sync_daemon() {
    if pgrep -f "${SHARD_SYNC_PATTERN}" >/dev/null 2>&1; then
        echo "[ShardSync] 紧凑数据集分片同步守护进程已在运行 (PID: $(pgrep -f "${SHARD_SYNC_PATTERN}" | tr '\n' ' '))."
        return 0
    fi
    if [ ! -f "${LOCAL_ROOT}/scripts/data_governance/compact_shard_sync_daemon.py" ]; then
        echo "[WARN] 未找到 compact_shard_sync_daemon.py，跳过启动分片同步。"
        return 0
    fi
    mkdir -p "${LOCAL_ROOT}/logs"
    setsid -f bash -c "cd '${LOCAL_ROOT}' && PYTHONPATH='${LOCAL_ROOT}' python3 -u '${LOCAL_ROOT}/scripts/data_governance/compact_shard_sync_daemon.py'" </dev/null >/dev/null 2>&1 || true
    sleep 0.5
    echo "[ShardSync] 已启动紧凑数据集分片同步守护进程 (PID: $(pgrep -f "${SHARD_SYNC_PATTERN}" | tr '\n' ' '))."
}

stop_daemons() {
    echo "[Stop] 正在停止后台同步与保活守护进程..."
    pkill -f "${SYNC_DAEMON_TAG}" 2>/dev/null || true
    pkill -f "${KEEPALIVE_PATTERN}" 2>/dev/null || true
    pkill -f "${WS_KEEPALIVE_PATTERN}" 2>/dev/null || true
    pkill -f "${SHARD_SYNC_PATTERN}" 2>/dev/null || true
    rm -f "${LOCAL_ROOT}/logs/keepalive.pid" "${LOCAL_ROOT}/logs/jupyter_ws_keepalive.pid" "${LOCAL_ROOT}/logs/compact_shard_sync.pid"
    echo "[Stop] 完成。"
}

pack_dataset() {
    local subdir="${1:-processed}"
    local target_dir="${LOCAL_ROOT}/dataset/${subdir}"
    if [ ! -d "${target_dir}" ]; then
        echo "[ERROR] 本地数据集目录不存在: ${target_dir}"
        exit 1
    fi
    mkdir -p "${GDRIVE_ROOT}/dataset"
    local archive="${GDRIVE_ROOT}/dataset/${subdir}.tar.gz"
    echo "[Pack] 正在打包 ${target_dir} -> ${archive} ..."
    if command -v pigz >/dev/null 2>&1; then
        tar -cf - -C "${LOCAL_ROOT}/dataset" "${subdir}" | pigz -1 > "${archive}.tmp"
    else
        tar -czf "${archive}.tmp" -C "${LOCAL_ROOT}/dataset" "${subdir}"
    fi
    mv -f "${archive}.tmp" "${archive}"
    sync
    echo "[Pack] 数据集已原子归档到云盘: ${archive}"
}

offload_raw_to_gdrive() {
    local src_raw="${LOCAL_ROOT}/dataset/raw_y4m"
    local dst_raw="${GDRIVE_ROOT}/dataset/raw_y4m"
    if [ ! -d "${src_raw}" ]; then
        echo "[Offload] 本地无 raw_y4m 目录，无需迁移。"
        return 0
    fi
    mkdir -p "${dst_raw}"
    echo "[Offload] 正在将 raw_y4m 同步至云盘 (${dst_raw}) 并释放本地空间..."
    rsync -a --update "${src_raw}/" "${dst_raw}/"
    sync
    rm -rf "${src_raw}"
    mkdir -p "${src_raw}"
    echo "[Offload] 已完成，本地已释放空间。需要时可运行: bash colab_sync.sh --fetch-raw [filename]"
}

fetch_raw_from_gdrive() {
    local target="${1:-}"
    local src_raw="${GDRIVE_ROOT}/dataset/raw_y4m"
    local dst_raw="${LOCAL_ROOT}/dataset/raw_y4m"
    mkdir -p "${dst_raw}"
    if [ -n "${target}" ]; then
        echo "[Fetch] 从云盘按需拉取 ${target} ..."
        cp -uf "${src_raw}/${target}" "${dst_raw}/${target}"
    else
        echo "[Fetch] 从云盘拉取全部 raw_y4m ..."
        rsync -a --update "${src_raw}/" "${dst_raw}/"
    fi
}

restore_from_gdrive() {
    echo "======================================================================"
    echo " ${PROJECT_NAME}: Cross-Instance Restore & Keepalive Setup"
    echo " Local Workspace : ${LOCAL_ROOT}"
    echo " Google Drive    : ${GDRIVE_ROOT}"
    echo "======================================================================"

    mkdir -p "${LOCAL_ROOT}"/{src,dataset,checkpoints,logs,outputs}
    mkdir -p "${GDRIVE_ROOT}"/{src,dataset,checkpoints,logs,outputs}

    # 1. Restore source code, configs, manifests, scripts, tools, paper & root docs
    echo "[1/6] 恢复源码、配置、清单与文档..."
    for code_dir in src manifests configs scripts research_core client_sdk abr_simulator reports tools paper; do
        if [ -d "${GDRIVE_ROOT}/${code_dir}" ]; then
            mkdir -p "${LOCAL_ROOT}/${code_dir}"
            rsync -a --update --exclude='__pycache__' "${GDRIVE_ROOT}/${code_dir}/" "${LOCAL_ROOT}/${code_dir}/" 2>/dev/null || \
                cp -ruf "${GDRIVE_ROOT}/${code_dir}/"* "${LOCAL_ROOT}/${code_dir}/" 2>/dev/null || true
        fi
    done
    chmod +x "${LOCAL_ROOT}/tools/vmaf" 2>/dev/null || true
    sync_root_files "${GDRIVE_ROOT}" "${LOCAL_ROOT}"
    chmod +x "${LOCAL_ROOT}"/*.sh "${LOCAL_ROOT}"/scripts/*.sh 2>/dev/null || true

    # 2. Restore Git config & repository history
    echo "[2/6] 恢复 Git 配置与提交历史..."
    if [ -f "${GDRIVE_ROOT}/.gitconfig" ] && [ ! -f "${HOME}/.gitconfig" ]; then
        cp -uf "${GDRIVE_ROOT}/.gitconfig" "${HOME}/.gitconfig"
    fi
    if [ -f "${GDRIVE_ROOT}/git_repo_backup.tar.gz" ] && [ ! -d "${LOCAL_ROOT}/.git" ]; then
        tar -xzf "${GDRIVE_ROOT}/git_repo_backup.tar.gz" -C "${LOCAL_ROOT}"
    fi

    # 3. Restore dataset manifests, compact shards & archived datasets
    echo "[3/6] 恢复数据集清单与紧凑分片归档..."
    sync_dataset_manifests "${GDRIVE_ROOT}" "${LOCAL_ROOT}"
    local shard_dir="${GDRIVE_ROOT}/dataset/compact_shards"
    local shard_track="${LOCAL_ROOT}/dataset/.restored_shards.txt"
    local restored_compact=0
    touch "${shard_track}"
    if [ -d "${shard_dir}" ]; then
        if [ -f "${shard_dir}/shard_index.json" ]; then
            cp -uf "${shard_dir}/shard_index.json" "${LOCAL_ROOT}/dataset/.compact_shard_index.json" 2>/dev/null || true
        fi
        if compgen -G "${shard_dir}/val_y_cache.tar" >/dev/null || compgen -G "${shard_dir}/shard_*.tar" >/dev/null; then
            restored_compact=1
            python3 - "${shard_dir}" "${LOCAL_ROOT}" "${shard_track}" <<'PY'
import concurrent.futures
import subprocess
import sys
import threading
from pathlib import Path

shard_dir = Path(sys.argv[1])
local_root = Path(sys.argv[2])
shard_track = Path(sys.argv[3])

archives = []
val_tar = shard_dir / "val_y_cache.tar"
if val_tar.is_file():
    archives.append(val_tar)
archives.extend(sorted(p for p in shard_dir.glob("shard_*.tar") if p.is_file()))
v3_supp_tar = shard_dir / "v3_supplement.tar"
if v3_supp_tar.is_file():
    archives.append(v3_supp_tar)

existing = set()
if shard_track.is_file():
    existing = {line.strip() for line in shard_track.read_text(encoding="utf-8").splitlines() if line.strip()}

pending = []
for tar_p in archives:
    fsize = tar_p.stat().st_size
    sig = f"{tar_p.name}:{fsize}"
    if sig not in existing:
        pending.append((tar_p, fsize, sig))

if not pending:
    print(f"  -> 所有 {len(archives)} 个紧凑分片均已解压，跳过。")
else:
    workers = min(4, len(pending))
    print(f"  -> 并行解压 {len(pending)}/{len(archives)} 个紧凑分片 (workers={workers}) -> {local_root} ...")
    lock = threading.Lock()

    def _extract(item):
        tar_p, fsize, sig = item
        subprocess.run(["tar", "-xf", str(tar_p), "-C", str(local_root)], check=True)
        with lock:
            with open(shard_track, "a", encoding="utf-8") as f:
                f.write(sig + "\n")
                f.flush()
            print(f"  -> [OK] {tar_p.name} ({fsize} bytes)", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_extract, item) for item in pending]
        for fut in concurrent.futures.as_completed(futures):
            fut.result()
PY
        fi
    fi
    if [ "${restored_compact}" -eq 0 ]; then
        shopt -s nullglob
        for archive in "${GDRIVE_ROOT}/dataset"/*.tar.gz; do
            base_name="$(basename "${archive}" .tar.gz)"
            if [ ! -d "${LOCAL_ROOT}/dataset/${base_name}" ]; then
                echo "  -> 解压 ${archive} -> ${LOCAL_ROOT}/dataset/${base_name} ..."
                if command -v pigz >/dev/null 2>&1; then
                    pigz -dc "${archive}" | tar -x -C "${LOCAL_ROOT}/dataset"
                else
                    tar -xzf "${archive}" -C "${LOCAL_ROOT}/dataset"
                fi
            fi
        done
        shopt -u nullglob
    fi

    # 4. Restore checkpoints, logs, outputs (exclude *.enabled flags so keepalive never auto-launches before reconcile)
    echo "[4/6] 恢复模型权重、日志与输出..."
    for subdir in checkpoints logs outputs; do
        if [ -d "${GDRIVE_ROOT}/${subdir}" ]; then
            rsync -a --update --exclude='*.tmp*' --exclude='*.pid' --exclude='*.enabled' \
                "${GDRIVE_ROOT}/${subdir}/" "${LOCAL_ROOT}/${subdir}/" 2>/dev/null || true
        fi
    done

    # 5. Check GPU & Python environment (do not overwrite Colab CUDA PyTorch)
    echo "[5/6] 检查 GPU 与基础依赖..."
    python3 -c "import torch; print(f'  -> PyTorch {torch.__version__} | CUDA={torch.cuda.is_available()} | GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"none\"}')" || true
    if [ -f "${LOCAL_ROOT}/requirements_project.txt" ] && [ -s "${LOCAL_ROOT}/requirements_project.txt" ]; then
        echo "  -> 安装项目额外依赖 (requirements_project.txt)..."
        pip install -q -r "${LOCAL_ROOT}/requirements_project.txt"
    fi

    # 6. Start daemons
    echo "[6/6] 启动实时云盘同步、数据集分片同步 & 服务器保活守护进程..."
    start_sync_daemon
    start_keepalive_daemon
    start_shard_sync_daemon

    echo "----------------------------------------------------------------------"
    echo "[OK] 工作区已在 ${LOCAL_ROOT} 恢复就绪！"
    print_status
}

print_status() {
    echo "=== Workspace Status (${PROJECT_NAME}) ==="
    echo "Local Root  : ${LOCAL_ROOT}"
    echo "GDrive Root : ${GDRIVE_ROOT}"
    echo "Sync Daemon : $(pgrep -af "${SYNC_DAEMON_TAG}" 2>/dev/null || echo 'NOT RUNNING')"
    echo "Keepalive   : $(pgrep -af "${KEEPALIVE_PATTERN}" 2>/dev/null || echo 'NOT RUNNING')"
    echo "Shard Sync  : $(pgrep -af "${SHARD_SYNC_PATTERN}" 2>/dev/null || echo 'NOT RUNNING')"
    local pipeline_procs
    if pipeline_procs="$(pgrep -af "[p]ython3.*(run_v3_graduation_pipeline|auto_full_pipeline|train_multi_client_gpu|train_upper_bound|train_chroma_head|build_v3_supplement|train_ta|train_client)" 2>/dev/null)"; then
        echo "Pipeline    : $(echo "${pipeline_procs}" | tr '\n' '; ' | sed 's/; $//')"
    else
        echo "Pipeline    : IDLE"
    fi
    if [ -d "${LOCAL_ROOT}/.git" ]; then
        echo "Git HEAD    : $(git -C "${LOCAL_ROOT}" log -1 --oneline 2>/dev/null || echo 'no commits')"
    fi
    if [ -f "${LOCAL_ROOT}/logs/keepalive_heartbeat.json" ]; then
        python3 - "${LOCAL_ROOT}/logs/keepalive_heartbeat.json" <<'PY'
import json
import sys
from pathlib import Path

hb_path = Path(sys.argv[1])
try:
    hb = json.loads(hb_path.read_text(encoding="utf-8"))
except Exception as exc:
    print(f"Heartbeat   : unreadable ({exc})")
    sys.exit(0)

gpu = hb.get("gpu") or {}
jd = hb.get("jupyter_detail") or {}
print(
    "Heartbeat   : "
    f"ts={hb.get('timestamp_utc')} | uptime={hb.get('uptime_sec')}s | "
    f"gpu={gpu.get('util_pct', '?')}%/{gpu.get('mem_used_mb', '?')}MB | "
    f"pipe={hb.get('pipeline_state', '?')}({hb.get('pipeline_pid')}) | "
    f"jupyter=k={jd.get('kernels', '?')},c={jd.get('connections', '?')} | "
    f"pre24h={hb.get('pre_24h_sync', '?')} | "
    f"disk_free={hb.get('disk_avail_gb', '?')}GB"
)
risk = hb.get("session_risk")
if risk and risk != "ok":
    print(f"SessionRisk : {risk}")
PY
    fi
}

verify_setup() {
    echo "=== Verifying Infrastructure (${PROJECT_NAME}) ==="
    sync_to_gdrive
    start_sync_daemon
    start_keepalive_daemon
    python3 "${LOCAL_ROOT}/src/gdrive_sync.py" --project "${PROJECT_NAME}" --local-root "${LOCAL_ROOT}" --test
    python3 "${LOCAL_ROOT}/src/keepalive.py" --project "${PROJECT_NAME}" --local-root "${LOCAL_ROOT}" --once
    print_status
    echo "[OK] 所有基础设施校验通过！"
}

case "${MODE}" in
    --restore)      restore_from_gdrive ;;
    --sync)         sync_to_gdrive ;;
    --daemon)       start_sync_daemon ;;
    --keepalive)    start_keepalive_daemon ;;
    --pack-dataset) pack_dataset "${ARG2}" ;;
    --offload-raw)  offload_raw_to_gdrive ;;
    --fetch-raw)    fetch_raw_from_gdrive "${ARG2}" ;;
    --status)       print_status ;;
    --verify)       verify_setup ;;
    --stop-daemons) stop_daemons ;;
    --snippets)     python3 "${LOCAL_ROOT}/src/keepalive.py" --print-snippets ;;
    *)
        echo "用法: bash colab_sync.sh [--restore | --sync | --daemon | --keepalive | --pack-dataset [subdir] | --offload-raw | --fetch-raw [file] | --status | --verify | --stop-daemons | --snippets]"
        exit 1
        ;;
esac
