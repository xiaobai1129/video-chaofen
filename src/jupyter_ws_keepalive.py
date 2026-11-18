"""Local Jupyter WebSocket keepalive client for headless Colab sessions.

Maintains an active local WebSocket connection to Colab's Jupyter Server
(`ws://172.28.0.12:9000/api/kernels/<id>/channels`) so `kernels >= 1` and
`connections >= 1` persist even after VS Code or the local machine disconnects.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import websocket

CANDIDATE_HOSTS = ("172.28.0.12:9000", "127.0.0.1:9000", "127.0.0.1:8888")


def _http_json(url: str, method: str = "GET", payload: dict | None = None, timeout: float = 5.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else None


def find_jupyter_host() -> str | None:
    for host in CANDIDATE_HOSTS:
        try:
            data = _http_json(f"http://{host}/api/status", timeout=2.0)
            if isinstance(data, dict):
                return host
        except Exception:
            continue
    return None


def get_or_create_kernel(host: str) -> tuple[str, str]:
    """Return (kernel_id, mode) reusing an existing kernel or creating a session."""
    kernels = _http_json(f"http://{host}/api/kernels", timeout=4.0) or []
    if kernels:
        return kernels[0]["id"], "reused"

    try:
        sess = _http_json(
            f"http://{host}/api/sessions",
            method="POST",
            payload={
                "path": "colab_daemon_keepalive.ipynb",
                "name": "colab_daemon_keepalive.ipynb",
                "type": "notebook",
                "kernel": {"name": "python3"},
            },
            timeout=8.0,
        )
        if isinstance(sess, dict) and isinstance(sess.get("kernel"), dict):
            return sess["kernel"]["id"], "created_session"
    except Exception:
        pass

    created = _http_json(
        f"http://{host}/api/kernels",
        method="POST",
        payload={"name": "python3"},
        timeout=8.0,
    )
    return created["id"], "created_kernel"


def get_kernel_state(host: str, kernel_id: str) -> str | None:
    """Return kernel execution_state ('idle'/'busy') or None if kernel is gone."""
    try:
        info = _http_json(f"http://{host}/api/kernels/{kernel_id}", timeout=4.0)
        if isinstance(info, dict):
            return info.get("execution_state")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    return None


def drain_ws(ws: websocket.WebSocket, wait_idle_msg_id: str | None = None, max_wait: float = 3.0) -> None:
    """Drain pending WebSocket frames without blocking indefinitely."""
    deadline = time.monotonic() + max_wait
    prev_timeout = ws.gettimeout()
    ws.settimeout(0.3)
    try:
        while time.monotonic() < deadline:
            try:
                raw = ws.recv()
            except websocket.WebSocketTimeoutException:
                if wait_idle_msg_id is None:
                    break
                continue
            if not raw:
                break
            if wait_idle_msg_id is not None:
                try:
                    msg = json.loads(raw)
                    if (
                        msg.get("parent_header", {}).get("msg_id") == wait_idle_msg_id
                        and msg.get("msg_type") == "status"
                        and msg.get("content", {}).get("execution_state") == "idle"
                    ):
                        break
                except Exception:
                    pass
    finally:
        ws.settimeout(prev_timeout)


def send_silent_execute(ws: websocket.WebSocket) -> str:
    msg_id = uuid.uuid4().hex
    payload = {
        "header": {
            "msg_id": msg_id,
            "username": "keepalive",
            "session": uuid.uuid4().hex,
            "msg_type": "execute_request",
            "version": "5.3",
        },
        "parent_header": {},
        "metadata": {},
        "content": {
            "code": "1 + 1",
            "silent": True,
            "store_history": False,
            "user_expressions": {},
            "allow_stdin": False,
            "stop_on_error": False,
        },
        "channel": "shell",
    }
    ws.send(json.dumps(payload))
    return msg_id


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Jupyter WebSocket keepalive daemon")
    parser.add_argument("--interval", type=int, default=30, help="Heartbeat interval in seconds")
    parser.add_argument("--pid-file", type=Path, default=Path("/root/workspace/video-chaofen/logs/jupyter_ws_keepalive.pid"))
    args = parser.parse_args()

    args.pid_file.parent.mkdir(parents=True, exist_ok=True)
    if args.pid_file.exists():
        try:
            old_pid = int(args.pid_file.read_text(encoding="utf-8").strip())
            if old_pid != os.getpid():
                os.kill(old_pid, 0)
                _log(f"Already running (PID={old_pid}), exiting.")
                return
        except (ValueError, ProcessLookupError, PermissionError):
            pass

    args.pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
    running = True

    def _stop(signum, frame):  # noqa: ARG001
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    try:
        while running:
            ws = None
            try:
                host = find_jupyter_host()
                if not host:
                    _log("Jupyter server unavailable, retrying in 10s...")
                    time.sleep(10)
                    continue

                kernel_id, mode = get_or_create_kernel(host)
                ws_url = f"ws://{host}/api/kernels/{kernel_id}/channels"
                ws = websocket.create_connection(ws_url, timeout=10)
                _log(f"Connected ({mode}) host={host} kernel={kernel_id}")

                while running:
                    state = get_kernel_state(host, kernel_id)
                    if state is None:
                        _log(f"Kernel {kernel_id} disappeared, reconnecting/recreating...")
                        break

                    ws.ping("keepalive")
                    if state == "idle":
                        msg_id = send_silent_execute(ws)
                        drain_ws(ws, wait_idle_msg_id=msg_id, max_wait=3.0)
                    else:
                        drain_ws(ws, wait_idle_msg_id=None, max_wait=0.5)

                    for _ in range(max(5, args.interval)):
                        if not running:
                            break
                        time.sleep(1)
            except Exception as exc:
                _log(f"Connection cycle error: {exc}; reconnecting in 5s...")
                time.sleep(5)
            finally:
                if ws is not None:
                    try:
                        ws.close()
                    except Exception:
                        pass
    finally:
        if args.pid_file.exists():
            try:
                if args.pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
                    args.pid_file.unlink()
            except OSError:
                pass
        _log("Stopped cleanly.")


if __name__ == "__main__":
    main()
