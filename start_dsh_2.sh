#!/usr/bin/env bash
# ==============================================================================
# start_dsh_2.sh — 第 2 台并行 Colab 实例专属隔离版 DSH 一键启动脚本
#
# 用法 (在第 2 台实例挂载 Google Drive 后直接执行这一行):
#   bash /content/drive/MyDrive/colab/video-chaofen-2/start_dsh_2.sh
#
# 特性:
#   1. 防呆熔断: 检测到 1 号机正式训练进程时立即拒绝执行，绝不误伤 1 号机
#   2. 零锁冲突: /root/.dsh 纯本地克隆凭据 (无云盘软链，剔除 SQLite 锁与 brain 海量小文件)
#   3. 端口错位: 默认监听 127.0.0.1:8878 (与 1 号机 8877 完全隔离)
#   4. 独立备份: 会话单向增量备份至 colab_workspace/dsh_home_inst2/sessions-backup
# ==============================================================================
set -euo pipefail

# 0. 防呆熔断：严禁在正在跑 V1 流水线的 1 号实例上执行
if pgrep -f "scripts/auto_full_pipeline.py" >/dev/null 2>&1 || pgrep -f "formal_client_.*540p" >/dev/null 2>&1; then
    echo "[ABORT] 检测到当前机器正在运行 1 号实例正式训练流水线！请切换到 2 号新实例终端执行！" >&2
    exit 1
fi

DSH_PORT="${DSH_PORT:-8878}"

# 1. 兼容识别 /content/drive 与 /content/gdrive 挂载路径
if [ -d "/content/gdrive/MyDrive/colab_workspace/dsh_home" ]; then
    WORKSPACE_DIR="/content/gdrive/MyDrive/colab_workspace"
elif [ -d "/content/drive/MyDrive/colab_workspace/dsh_home" ]; then
    mkdir -p /content/gdrive
    ln -sfn /content/drive/MyDrive /content/gdrive/MyDrive
    WORKSPACE_DIR="/content/gdrive/MyDrive/colab_workspace"
elif [ -d "/content/gdrive/colab_workspace/dsh_home" ]; then
    WORKSPACE_DIR="/content/gdrive/colab_workspace"
else
    echo "[ERROR] 未找到 colab_workspace/dsh_home，请先在 2 号实例 Notebook 执行:" >&2
    echo "        from google.colab import drive; drive.mount('/content/drive')" >&2
    exit 1
fi

if ! command -v rsync >/dev/null 2>&1; then
    echo "[Setup] 正在安装 rsync ..."
    apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq rsync
fi

mkdir -p /opt/dsh_tools

# 2. 写入 2 号机本地持久化的隔离初始化器 (/opt/dsh_tools/init_dsh_inst2.sh)
cat > /opt/dsh_tools/init_dsh_inst2.sh <<'INNER'
#!/usr/bin/env bash
set -euo pipefail

if [ -d "/content/gdrive/MyDrive/colab_workspace/dsh_home" ]; then
    WORKSPACE_DIR="/content/gdrive/MyDrive/colab_workspace"
elif [ -d "/content/drive/MyDrive/colab_workspace/dsh_home" ]; then
    mkdir -p /content/gdrive
    ln -sfn /content/drive/MyDrive /content/gdrive/MyDrive
    WORKSPACE_DIR="/content/gdrive/MyDrive/colab_workspace"
elif [ -d "/content/gdrive/colab_workspace/dsh_home" ]; then
    WORKSPACE_DIR="/content/gdrive/colab_workspace"
else
    echo "[init_dsh_inst2] ERROR: Google Drive 未挂载" >&2
    exit 1
fi

DSH_GDRIVE="$WORKSPACE_DIR/dsh_home"
CONFIG_SRC="$DSH_GDRIVE/config"
SQSH_IMG="$DSH_GDRIVE/dsh_runtime.sqsh"
TOOLS="$DSH_GDRIVE/bin/.tools"
RUNTIME_MNT="/opt/dsh_runtime"
LOCAL_TOOLS="/opt/dsh_tools"
DSH_HOME_LOCAL="/root/.dsh"

# 2.1 只读拷贝并挂载 SquashFS 运行时镜像到本地 NVMe
if [ ! -x "$LOCAL_TOOLS/squashfuse" ]; then
    mkdir -p "$LOCAL_TOOLS/lib"
    cp -f "$TOOLS/squashfuse" "$TOOLS/unsquashfs" "$LOCAL_TOOLS/" 2>/dev/null || true
    cp -af "$TOOLS/lib/." "$LOCAL_TOOLS/lib/" 2>/dev/null || true
    chmod 0755 "$LOCAL_TOOLS" "$LOCAL_TOOLS/squashfuse" "$LOCAL_TOOLS/unsquashfs" 2>/dev/null || true
fi
TOOL_LIBS="$LOCAL_TOOLS/lib:$TOOLS/lib"

SQSH_CACHE="/opt/dsh_runtime.sqsh"
if [ ! -f "$SQSH_CACHE" ]; then
    echo "[init_dsh_inst2] 正在从云盘只读复制 236MB 运行时镜像到本地 NVMe (约 15~30s，仅首次)..." >&2
    cp -f "$SQSH_IMG" "$SQSH_CACHE"
fi

if [ ! -x "$RUNTIME_MNT/runtime/bin/node" ]; then
    mkdir -p "$RUNTIME_MNT"
    if mount -t squashfs -o loop,ro "$SQSH_CACHE" "$RUNTIME_MNT" 2>/dev/null; then
        :
    elif LD_LIBRARY_PATH="$TOOL_LIBS" "$LOCAL_TOOLS/squashfuse" "$SQSH_CACHE" "$RUNTIME_MNT" 2>/dev/null; then
        :
    elif command -v squashfuse >/dev/null 2>&1 && squashfuse "$SQSH_CACHE" "$RUNTIME_MNT" 2>/dev/null; then
        :
    else
        LD_LIBRARY_PATH="$TOOL_LIBS" "$LOCAL_TOOLS/unsquashfs" -f -d "$RUNTIME_MNT" "$SQSH_CACHE" >/dev/null
    fi
fi

# 2.2 构建纯本地 /root/.dsh（解除任何可能残留的云盘软链，杜绝 SQLite WAL 跨机锁死）
if [ -d "$DSH_HOME_LOCAL" ]; then
    find "$DSH_HOME_LOCAL" -maxdepth 1 -type l -exec rm -f {} +
fi

mkdir -p "$DSH_HOME_LOCAL"/{sessions,dsh-agents,dsh-session-archive,cache,attachments,remote-workspaces,dsh-runtimes,local-dev,storages,agy-accounts,agy-link,task-board}

if [ ! -f "$DSH_HOME_LOCAL/.inst2_cloned" ] && [ -d "$CONFIG_SRC" ]; then
    echo "[init_dsh_inst2] 正在只读克隆轻量凭据与配置到本地 NVMe (剔除历史大目录与 SQLite 锁)..." >&2
    rsync -a \
        --exclude='agy-accounts/*/.gemini/antigravity-cli/brain' \
        --exclude='agy-accounts/*/.gemini/antigravity-cli/conversations' \
        --exclude='agy-accounts/*/.gemini/antigravity-cli/log' \
        --exclude='agy-accounts/*/.gemini/antigravity-cli/cache' \
        --exclude='agy-accounts/*/.gemini/antigravity-cli/crashes' \
        --exclude='agy-accounts/*/.gemini/antigravity-cli/presence' \
        --exclude='agy-accounts/*/.gemini/antigravity-cli/*.db*' \
        --exclude='agy-accounts/*/.gemini/antigravity-cli/jetbox_summaries_proto.pb' \
        --exclude='agy-accounts/*/.gemini/antigravity-cli/cli.log' \
        --exclude='agy-link/context-transfer' \
        --exclude='storages/session_projcache' \
        --exclude='*.lock' \
        "$CONFIG_SRC/" "$DSH_HOME_LOCAL/"
    touch "$DSH_HOME_LOCAL/.inst2_cloned"
fi

mkdir -p /root/.config
ln -sfn "$DSH_HOME_LOCAL" /root/.config/dsh

if [ -d "$CONFIG_SRC/.gemini_root" ] && [ ! -d "/root/.gemini/antigravity-cli" ]; then
    mkdir -p /root/.gemini/antigravity-cli
    cp -af "$CONFIG_SRC/.gemini_root/." /root/.gemini/ 2>/dev/null || true
fi

for p in desktop web headless; do
    [ -d "$DSH_HOME_LOCAL/profiles/$p" ] && ln -sfn "$RUNTIME_MNT/profiles/shared/node_modules" "$DSH_HOME_LOCAL/profiles/$p/node_modules"
done

# 2.3 安装指向隔离版初始化器的 dsh 可执行文件
cat > "$LOCAL_TOOLS/dsh" <<'WRAP'
#!/usr/bin/env bash
set -e
if [ ! -x /opt/dsh_runtime/runtime/bin/node ]; then
    [ -x /opt/dsh_tools/init_dsh_inst2.sh ] && /opt/dsh_tools/init_dsh_inst2.sh >/dev/null
fi
export DSH_HOME="${DSH_HOME:-/root/.dsh}"
export PATH="/opt/dsh_runtime/runtime/bin:/usr/local/bin:$PATH"
exec /opt/dsh_runtime/runtime/bin/node /opt/dsh_runtime/runtime/lib/node_modules/@deepseek-ai/dsh/lib/bin.js "$@"
WRAP
chmod 0755 "$LOCAL_TOOLS/dsh"
ln -sfn "$LOCAL_TOOLS/dsh" /usr/local/bin/dsh
ln -sfn "$RUNTIME_MNT/runtime/bin/node" /usr/local/bin/dsh-node
ln -sfn "$RUNTIME_MNT/runtime/bin/pnpm" /usr/local/bin/pnpm
ln -sfn "$RUNTIME_MNT/runtime/bin/npx" /usr/local/bin/dsh-npx 2>/dev/null || true

# 2.4 隔离会话同步：单向备份到 colab_workspace/dsh_home_inst2/sessions-backup
pkill -f '/opt/dsh_tools/dsh-sync --daemon' 2>/dev/null || true
cat > "$LOCAL_TOOLS/dsh-sync-inst2" <<'SYNC_EOS'
#!/usr/bin/env bash
set -u
WS=""
for d in /content/gdrive/MyDrive/colab_workspace /content/drive/MyDrive/colab_workspace /content/gdrive/colab_workspace; do
    [ -d "$d/dsh_home" ] && { WS="$d"; break; }
done
[ -n "$WS" ] || exit 0
BAK="$WS/dsh_home_inst2/sessions-backup"
LIVE="/root/.dsh/sessions"
mkdir -p "$BAK" "$LIVE"
case "${1:-push}" in
    pull)     rsync -a --ignore-existing --exclude '*.lock' "$BAK/" "$LIVE/" ;;
    --daemon) while :; do sleep 120; "$0" push >/dev/null 2>&1; done ;;
    *)        rsync -a --update --inplace --exclude '*.lock' "$LIVE/" "$BAK/" ;;
esac
SYNC_EOS
chmod 0755 "$LOCAL_TOOLS/dsh-sync-inst2"
"$LOCAL_TOOLS/dsh-sync-inst2" pull >/dev/null 2>&1 || true
if ! pgrep -f 'dsh-sync-inst2 --daemon' >/dev/null 2>&1; then
    setsid -f "$LOCAL_TOOLS/dsh-sync-inst2" --daemon </dev/null >/dev/null 2>&1 || true
fi

# 2.5 登录环境变量绑定至隔离版 init_dsh_inst2.sh
cat > /etc/profile.d/dsh_env.sh <<'ENV_EOS'
export DSH_HOME="${DSH_HOME:-/root/.dsh}"
export PATH="/usr/local/bin:/opt/dsh_runtime/runtime/bin:$PATH"
if [ ! -x /opt/dsh_runtime/runtime/bin/node ] && [ -x /opt/dsh_tools/init_dsh_inst2.sh ]; then
    /opt/dsh_tools/init_dsh_inst2.sh >/dev/null 2>&1 || true
fi
ENV_EOS
chmod 0644 /etc/profile.d/dsh_env.sh
touch /root/.bashrc
if ! grep -q "profile.d/dsh_env.sh" /root/.bashrc 2>/dev/null; then
    printf '\n[ -f /etc/profile.d/dsh_env.sh ] && . /etc/profile.d/dsh_env.sh\n' >> /root/.bashrc
fi
INNER

chmod 0755 /opt/dsh_tools/init_dsh_inst2.sh
/opt/dsh_tools/init_dsh_inst2.sh

# 3. 在 8878 端口后台启动 dsh web 服务并打印带鉴权 token 的完整 URL
LOG_FILE="/tmp/dsh_web_${DSH_PORT}.log"
if pgrep -f "dsh/lib/bin.js web.*--port ${DSH_PORT}" >/dev/null 2>&1; then
    echo "[Skip] dsh web 已在端口 ${DSH_PORT} 运行。"
else
    setsid -f /usr/local/bin/dsh web --no-open --host 127.0.0.1 --port "${DSH_PORT}" \
        > "${LOG_FILE}" 2>&1 </dev/null
    for _ in 1 2 3 4 5 6 7 8; do
        grep -q "^dsh web: " "${LOG_FILE}" 2>/dev/null && break
        sleep 1
    done
fi

AUTH_URL="$(sed -n 's/^dsh web: //p' "${LOG_FILE}" 2>/dev/null | tail -n1 || true)"
[ -n "${AUTH_URL}" ] || AUTH_URL="http://127.0.0.1:${DSH_PORT} (请执行 grep '^dsh web:' ${LOG_FILE} 查看完整链接)"

echo "======================================================================"
echo "[OK] 2 号实例隔离版 DSH 启动成功！"
echo "  -> DSH 版本      : $(/usr/local/bin/dsh --version 2>/dev/null || echo 'ready')"
echo "  -> 带鉴权登录链接: ${AUTH_URL}"
echo "  -> 云盘软链检查  : /root/.dsh 顶层软链数 = $(find /root/.dsh -maxdepth 1 -type l | wc -l) (期望为 0)"
echo "  -> 会话备份目录  : ${WORKSPACE_DIR}/dsh_home_inst2/sessions-backup"
echo "======================================================================"
