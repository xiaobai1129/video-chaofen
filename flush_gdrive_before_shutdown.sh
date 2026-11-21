#!/usr/bin/env bash
# =============================================================================
# flush_gdrive_before_shutdown.sh —— 关实例前把 Google Drive 剩余改动全部推上云端
#
# 等价于 Notebook 里的 google.colab.drive.flush_and_unmount()：后者内部就是调用
#   /opt/google/drive/drive --push_changes_and_quit --single_process --timeout_sec=N
# 所以在 SSH 终端里直接运行本脚本即可，不需要打开 Notebook。
#
# 步骤：
#   1) 最后同步一次工作区 → 云盘（刷新 git_repo_backup.tar.gz）
#   2) 停掉同步 / 保活 / 分片同步守护进程（不再产生新的云盘写入）
#   3) 实时显示上传队列，等关键文件全部一致（可按 Enter 跳过等待）
#   4) 调用 drive --push_changes_and_quit：推送全部剩余改动并卸载云盘
#
# ⚠️ 第 4 步会卸载 /content/drive 和 /content/gdrive。DSH / Antigravity 的配置
#    (~/.dsh/* 软链接) 也在云盘上，卸载后它们会失效 —— 请把它作为关机前最后一步。
#
# 用法：bash flush_gdrive_before_shutdown.sh [--yes] [--timeout-sec 3600]
# =============================================================================
set -u
PROJECT=/root/workspace/video-chaofen
GDRIVE=/content/drive/MyDrive/colab/video-chaofen
DRIVE_BIN=/opt/google/drive/drive
TIMEOUT_SEC=3600
ASSUME_YES=0
while [ $# -gt 0 ]; do
  case "$1" in
    --yes|-y) ASSUME_YES=1 ;;
    --timeout-sec) TIMEOUT_SEC="$2"; shift ;;
    *) echo "未知参数: $1"; exit 2 ;;
  esac
  shift
done

DFS_DIR=$(ls -d /root/.config/Google/DriveFS/*/ 2>/dev/null | grep -E '/[0-9]+/$' | head -1)
KEY_FILES="README.md jiaojie.md final_check.md V35_RUNBOOK.md flush_gdrive_before_shutdown.sh paper/paper_survey_outline.md paper/list.md git_repo_backup.tar.gz dataset/compact_shards/v35_eval_encoded.tar"

# 打印上传状态；返回码 0 = 关键文件全部与云端一致
show_status() {
  local T rc
  T=$(mktemp -d)
  cp "$DFS_DIR"/metadata_sqlite_db* "$T"/ 2>/dev/null
  python3 - "$T/metadata_sqlite_db" "$PROJECT" "$GDRIVE" $KEY_FILES <<'EOF'
import sqlite3, sys, os
db, P, G, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
try:
    c = sqlite3.connect(db); c.text_factory = lambda b: b.decode('utf-8', 'replace')
    ops = c.execute('select count(*) from operations').fetchone()[0]
except Exception as e:
    print(f"(暂时读不到 DriveFS 元数据: {e})"); sys.exit(1)
print(f"上传队列 operations: {ops}")
print(f"{'文件':<45}{'本地':>13}{'云端':>13}  状态")
done = 0
for f in files:
    src = os.path.join(G if f.startswith('dataset/') or f.endswith('.tar.gz') else P, f)
    try: local = os.path.getsize(src)
    except OSError: local = -1
    r = c.execute("select id,file_size from items where local_title=? and is_tombstone=0 and trashed=0 "
                  "order by modified_date desc limit 1", (os.path.basename(f),)).fetchone()
    cloud = r[1] if r and not r[0].startswith('local-') else None
    ok = cloud == local; done += ok
    print(f"{f:<45}{local:>13}{(cloud if cloud is not None else '-'):>13}  {'✅' if ok else '⏳'}")
print(f"关键文件 {done}/{len(files)} 已与云端一致")
sys.exit(0 if done == len(files) else 1)
EOF
  rc=$?
  rm -rf "$T"
  return $rc
}

if ! mount | grep -q 'type fuse.drive'; then
  echo "云盘没有挂载，无需处理。"; exit 0
fi

echo "==== [1/4] 最后同步一次工作区 → 云盘 ===="
bash "$PROJECT/colab_sync.sh" --sync || echo "（同步出错，继续后续步骤）"

echo
echo "==== [2/4] 停止同步 / 保活 / 分片同步守护进程 ===="
rm -f "$PROJECT/logs/v3_pipeline.enabled"
bash "$PROJECT/colab_sync.sh" --stop-daemons
sleep 2
left=$(pgrep -af "gdrive_sync_daemon|src/keepalive.py|jupyter_ws_keepalive|compact_shard_sync_daemon" || true)
[ -n "$left" ] && { echo "仍有进程残留，强制结束："; echo "$left"; pkill -f "gdrive_sync_daemon|src/keepalive.py|jupyter_ws_keepalive|compact_shard_sync_daemon"; }
echo "守护进程已停止。"

echo
echo "==== [3/4] 等待关键文件上传（每 5 秒刷新，按 Enter 跳过等待直接进入第 4 步）===="
while true; do
  echo "---- $(date -u '+%H:%M:%S UTC') ----"
  if show_status; then echo "✅ 关键文件已全部上传。"; break; fi
  if read -r -t 5 _; then echo "跳过等待。"; break; fi
done

echo
echo "==== [4/4] 推送全部剩余改动并卸载云盘（drive --push_changes_and_quit）===="
echo "⚠️  卸载后 /content/drive 不可用，DSH / Antigravity 等放在云盘上的配置也会失效。"
if [ "$ASSUME_YES" -ne 1 ]; then
  read -r -p "确认现在执行？输入 yes 继续: " ans
  [ "$ans" = "yes" ] || { echo "已取消。云盘仍保持挂载（守护进程已停止，如需恢复：bash colab_sync.sh --daemon && bash colab_sync.sh --keepalive）。"; exit 1; }
fi

"$DRIVE_BIN" --push_changes_and_quit --single_process --timeout_sec="$TIMEOUT_SEC" >/tmp/drive_flush.out 2>/tmp/drive_flush.err &
FLUSH_PID=$!
start=$(date +%s)
while kill -0 "$FLUSH_PID" 2>/dev/null; do
  T=$(mktemp -d); cp "$DFS_DIR"/metadata_sqlite_db* "$T"/ 2>/dev/null
  ops=$(python3 -c "import sqlite3;print(sqlite3.connect('$T/metadata_sqlite_db').execute('select count(*) from operations').fetchone()[0])" 2>/dev/null || echo "?")
  rm -rf "$T"
  printf '\r推送中… 已用 %4ds | 剩余上传队列 operations: %-6s' "$(( $(date +%s) - start ))" "$ops"
  sleep 5
done
wait "$FLUSH_PID"; rc=$?
echo
if [ "$rc" -eq 0 ]; then
  echo "✅ drive --push_changes_and_quit 完成（返回码 0），所有改动已推送到 Google Drive。"
else
  echo "❌ 推送进程返回码 $rc，详情见 /tmp/drive_flush.err："; tail -20 /tmp/drive_flush.err
fi
if mount | grep -q 'type fuse.drive'; then
  echo "提示：仍检测到 fuse.drive 挂载点（$(mount | grep 'type fuse.drive' | awk '{print $3}' | xargs)），其守护进程已退出，可直接关机。"
else
  echo "云盘已卸载。"
fi
[ "$rc" -eq 0 ] && echo "现在可以安全关闭实例了。"
exit "$rc"
