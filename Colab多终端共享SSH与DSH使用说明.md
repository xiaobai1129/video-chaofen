# Colab 多终端共享 SSH 与 DSH 使用说明

整理日期：2026-11-16

> **补充提示（云端保活协同）**：本机 `ControlMaster` 仅负责 Mac 多终端与 `colab-dsh` 共用同一 SSH 隧道；Colab 容器侧防止 ~2h `kernels=0` 闲置回收仍需在连接实例后运行 [`keep_alive.ipynb`](./keep_alive.ipynb)（选择 `http://172.28.0.12:9000`），详见 [`COLAB_OPS.md`](./COLAB_OPS.md)。

## 1. 目标与原理

目标是在这台 Mac 的多个终端中，同时连接同一个 `colab-pro6000` 实例，并让 DSH 网页转发复用这条连接。

此次 Colab CLI 代理在存在另一条连接时返回过 `Already-active SSH session (HTTP 429)`。解决方法是使用 OpenSSH 的 ControlMaster：只有一个主连接通过 Colab 代理进入实例，其余终端通过本机控制套接字，在主连接内创建独立会话。

```text
终端 1 ─┐
终端 2 ─┼─ 本机 SSH 控制套接字 ─ 一条 SSH 主连接 ─ Colab 实例
DSH 转发┘
```

各终端有独立的 shell、当前目录和命令执行状态，共用底层连接。此配置作用于同一台 Mac、同一 macOS 用户；其他电脑不会自动加入共享。

## 2. 实际修改

### SSH 配置

文件：`/Users/baiqin/.ssh/config`

原来的 `Host colab-g4 colab-pro6000` 配置块已经包含 ControlMaster 和 ControlPath。本次最终保留这些设置，将该配置块的空闲保持时间从 `30m` 改为 `8h`：

```sshconfig
    ControlMaster auto
    ControlPath ~/.ssh/colab-%C
    ControlPersist 8h
```

- `ControlMaster auto`：有可用主连接时复用，没有时建立主连接。
- `ControlPath`：主连接在本机提供的共享入口；`%C` 根据连接参数生成标识。
- `ControlPersist 8h`：最后一个客户端会话退出后，主连接可在后台空闲保持 8 小时。

这些配置已经保存到磁盘，以后打开终端仍然有效。8 小时是空闲保持时间，不保证 Colab 实例或网络持续可用。

过程中曾添加 `HostName colab-pro6000`，试图让两个别名共用控制入口；根据用户纠正，该行已经撤回。最终做法是：**多个终端统一使用 `colab-pro6000` 这个名字连接同一个实例。** 原配置块列出两个名字的结构保留原样。

不要交替使用不同别名，也不要直接再运行 `colab ssh --proxy-mode` 来建立第二条连接；这些入口可能绕过当前共享套接字，再次争用 Colab 代理通道。

### DSH 启动脚本

文件：`/Users/baiqin/.local/bin/colab-dsh`

将原来使用 `ssh -N -L ...` 建立转发的语句，改为显式向现有主连接添加转发：

```bash
ssh -O forward -L "${PORT}:127.0.0.1:${PORT}" "$SSH_HOST" \
  || { echo "[colab-dsh] 共享 SSH 转发失败" >&2; exit 1; }
```

`-O forward` 通过控制套接字请求主连接添加转发，不再为网页另建一条底层 SSH 连接。脚本原有的前置连接步骤负责尝试建立主连接。

脚本默认主机仍是 `colab-t4`，所以连接本次实例时必须明确传入 `-s colab-pro6000`。

## 3. 日常使用

在每个需要连接的终端里执行相同命令：

```bash
ssh colab-pro6000
```

第一个终端建立主连接，之后的终端自动复用。普通终端执行 `exit` 只退出自己的会话；主连接仍可服务其他会话，并在最后一个会话退出后按配置空闲保持。

打开云端 DSH 网页：

```bash
colab-dsh -s colab-pro6000 web
```

默认使用本机 `127.0.0.1:8877`。浏览器应通过脚本生成的带登录令牌地址进入。不要公开该地址中的令牌。

若需要手动将网页端口加到已经建立的主连接上：

```bash
ssh -O forward -L 8877:127.0.0.1:8877 colab-pro6000
```

仅取消这一项转发：

```bash
ssh -O cancel -L 8877:127.0.0.1:8877 colab-pro6000
```

取消转发不会停止云端 DSH 服务，也不会主动关闭其他 SSH 会话。

## 4. 检查共享是否生效

检查最终配置：

```bash
ssh -G colab-pro6000 2>/dev/null \
  | rg '^(hostname|controlmaster|controlpath|controlpersist)'
```

应包含 `controlmaster auto` 和 `controlpersist 28800`（8 小时）。

检查主连接：

```bash
ssh -O check colab-pro6000
```

正常会返回 `Master running (pid=...)`。这说明本机共享入口可用；验证远端实际可执行命令，还需运行：

```bash
ssh colab-pro6000 hostname
```

可以在两个终端同时运行此命令，确认都能返回同一个主机名。

本次实际验证结果：

- 两个并发 SSH 命令都成功完成，均返回远端主机名 `afe4e84997ad`。
- 主连接检查成功，两个会话复用了同一个控制入口。
- DSH 的本机端口转发成功添加到主连接。
- DSH 已发起浏览器打开；保留登录 cookie 跟随跳转后，HTTP 验证返回 `200`。
- 修改后的 `colab-dsh` 通过 `bash -n` 语法检查。

这些是本次连接的验证结果，不代表未来的 Colab 实例永不掉线。

## 5. 本次故障与处理

起初旧 SSH 主连接进程仍存活，但磁盘上的控制套接字已经丢失。表现为原终端仍占着连接，新终端执行 `ssh -O check` 却报告 `No such file or directory`。套接字为什么消失，本次未确定。

处理经过：

1. 请用户保存现有工作并在旧终端执行 `exit`。
2. 确认交互式客户端退出后，终止仍残留、已失去共享入口的旧主连接进程。
3. 重建主连接。期间遇到过代理占用和握手失败，清理本次重连尝试后，后续重建成功。
4. 用两个并发远程命令验证共享，再添加 DSH 转发。

没有重启 Colab 实例。临时尝试过的 launchctl 任务已移除，最终没有安装开机自启或无限重连服务。

如果以后出现同样问题：先运行 `ssh -O check colab-pro6000`，再检查是否还有旧终端或代理占着连接。不要直接删除一个仍在工作的控制套接字，否则其他终端会失去复用入口。

需要关闭整个主连接时，可执行：

```bash
ssh -O exit colab-pro6000
```

**这会断开依赖它的所有终端和转发。** 应先保存工作并退出相关会话，再执行。若控制套接字已经丢失，此命令无法生效，需要识别具体的残留进程后处理，不应批量杀掉所有 SSH 进程。

重连后若是新的 Colab 实例，仍可能需要重新挂载 Drive、恢复 DSH 环境。Mac 休眠、网络断开、Colab 回收实例也可能让连接失效；ControlMaster 不负责保证云端长期运行。

## 6. 备份与回退

修改前备份：

- SSH：`/Users/baiqin/.ssh/config.bak-colab-sharing-20261116`
- DSH 脚本：`/Users/baiqin/.local/bin/colab-dsh.bak-sharing-20261116`

如需回退，先比较当前文件与备份，避免覆盖之后新增的其他主机配置或脚本修改。此次 SSH 的最终改动只有该配置块的 `ControlPersist 30m` 改为 `8h`；撤回的 `HostName` 行不在最终配置中。
