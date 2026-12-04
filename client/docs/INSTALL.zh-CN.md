<h1 align="center">客户端安装指南</h1>
<p align="center">从安装依赖到运行游戏，按顺序完成以下五步。</p>
<p align="center"><a href="INSTALL.md">English</a> · <strong>简体中文</strong></p>
<p align="center"><a href="../../README.zh-CN.md#quick-start">快速开始</a> · <a href="../README.zh-CN.md">客户端首页</a> · <a href="CONFIGURATION.zh-CN.md">配置附录</a> · <a href="../../server/docs/INSTALL.zh-CN.md">服务端安装</a></p>

<table align="center" width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <tr>
    <td width="20%" align="center" valign="top"><p align="center"><sub>01</sub><br><a href="#step-1"><strong>安装依赖</strong></a><br><sub>Python</sub></p></td>
    <td width="20%" align="center" valign="top"><p align="center"><sub>02</sub><br><a href="#step-2"><strong>连接服务</strong></a><br><sub>HTTP</sub></p></td>
    <td width="20%" align="center" valign="top"><p align="center"><sub>03</sub><br><a href="#step-3"><strong>配置游戏</strong></a><br><sub>配置</sub></p></td>
    <td width="20%" align="center" valign="top"><p align="center"><sub>04</sub><br><a href="#step-4"><strong>开始运行</strong></a><br><sub>游戏</sub></p></td>
    <td width="20%" align="center" valign="top"><p align="center"><sub>05</sub><br><a href="#step-5"><strong>停止记录</strong></a><br><sub>JSONL</sub></p></td>
  </tr>
</table>

> 以下命令在 Windows 的 `client/` 目录执行。需要 Windows 和 Python 3.10+；默认在同一台电脑的 WSL2 中按[服务端指南](../../server/docs/INSTALL.zh-CN.md)启动 Server，游戏和 Client 在 Windows 中运行。Linux 桌面请参阅 [Linux（实验性）](#linux)。

<a id="step-1"></a>

## 1. 安装依赖

在 Windows PowerShell 中运行安装脚本，自动准备 Python 环境和客户端依赖：

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

> **完成标志**
>
> 帮助信息列出 `--game` 等选项，最后显示 `Client installation complete`。

<details>
<summary>备注：安装方式与截图</summary>

脚本使用 [uv](https://docs.astral.sh/uv/getting-started/installation/) 自动准备 Python 3.13，在 `client/.venv` 创建 Windows 环境；已有有效的 Windows Python 3.10+ 环境时会复用。每个安装命令失败都会立即停止。也可自行准备 Python 后手动安装：

```powershell
python --version
python -m pip install -e .
lumine2-client --help
```

安装后提供 `lumine2-client` 命令。包结构或命令行入口发生变化后，重新执行 `python -m pip install -e .`。

截图仅使用 Windows Graphics Capture（WGC），不提供截图后端切换参数。先手动打开游戏，再运行评测。

源码与可编辑安装从 `client/` 读取默认配置和提示词，切换工作目录不会改变它们的位置。单独安装 wheel 时，提示词随包提供，配置从当前目录的 `config.json` 读取，也可用 `--config` 指定。

</details>

<a id="step-2"></a>

## 2. 连接服务

默认连接同一台电脑中已启动的服务：

```powershell
$env:MODEL_BASE_URL="http://localhost:8000"
Invoke-RestMethod "$env:MODEL_BASE_URL/health"
```

> **完成标志**
>
> 返回服务状态，包含 `reasoning`、`action_window_frames` 等字段。

分机部署时再替换服务地址；环境变量、`.env` 与连接排查见[配置附录 A](CONFIGURATION.zh-CN.md#connection)。

<details>
<summary>备注：服务端运行模式与空闲超时</summary>

先在本机 WSL2 中完成[服务端安装](../../server/docs/INSTALL.zh-CN.md)，设置 `MODEL_PATH`，并进入 `server/` 目录（`start.sh` 默认监听 8000 端口）。两种模式的启动命令：

```bash
# Reasoning 模式（服务端默认：--action-window-frames 120 --force-thinking-steps 120）
bash start.sh --reasoning --reasoning-history-rounds 15 --idle-reset-secs 3600

# Instant 模式
bash start.sh --no-reasoning --action-window-frames 135 --idle-reset-secs 3600
```

服务端默认 `--idle-reset-secs 10`：超过 10 秒没有请求就会清空历史，评测时中途切走窗口等情况容易触发，建议设为 3600。

</details>

<a id="step-3"></a>

## 3. 配置游戏

打开 [config.json](../config.json)，确认当前任务。使用 `process_name` 自动聚焦时，填写游戏实际的 exe 名；不需要自动聚焦时可省略该项。

游戏名对应 `prompts/games/` 下不含 `.txt` 的文件名；也可在启动时省略 `--game`，交互选择。

> **完成标志**
>
> 已选定游戏，任务指令与进程名符合当前游戏。

完整字段、优先级与按键交接规则见[配置附录 B](CONFIGURATION.zh-CN.md#games)。

<a id="step-4"></a>

## 4. 开始运行

以《赛博朋克 2077》为例，先手动打开游戏并进入可操作的场景，再执行：

```powershell
$env:MODEL_API_URL="http://127.0.0.1:8000/v1/chat/completions"
.\.venv\Scripts\python.exe run.py `
  --process-name "Cyberpunk2077.exe" `
  --game "cyberpunk_2077_cn" `
  --instruction "推进游戏主线剧情" `
  --start-delay 5 `
  --max-steps 0 `
  --execution-data-path "execution_data/cyberpunk2077_run1.jsonl"
```

API 地址的端口应与第 2 步一致；`--start-delay 5` 表示等待 5 秒后开始控制，`--max-steps 0` 表示持续运行直到手动停止。`--execution-data-path` 指定本次日志文件；每次测试建议更换文件名，使用同名文件会追加记录。

倒计时内切到游戏窗口；配置了进程名时，客户端会尝试自动聚焦。使用自己已激活的 Python 环境时，`python run.py` 和 `python -m lumine2_client` 也可启动，参数相同。

> **完成标志**
>
> 终端显示实际任务和服务配置，游戏开始执行动作并产生逐步日志。

启动参数见[配置附录 C](CONFIGURATION.zh-CN.md#command-line)。

<details>
<summary>备注：窗口焦点、重试与退出</summary>

1. 启动时打印本次实际使用的任务指令、交接按键、提示词文件和日志路径，可据此确认配置是否生效。
2. 连接模型服务并检查服务配置，不符合要求时直接报错。
3. 倒计时 `--start-delay` 秒：有进程名时，倒计时结束后自动聚焦游戏窗口（自动聚焦失败会提示你在 10 秒内手动切回）；没有进程名时，需要在倒计时内手动切到游戏，程序把当时的前台窗口当作游戏窗口。
4. 开始实时评测。游戏中途失去焦点时会松开所有按键并暂停输入，10 秒内切回游戏即继续，超时则退出。遇到瞬时网络/服务错误（含超时、5xx 及服务端推理槽位繁忙的 409）或解析错误时会自动退避重试，连续 5 次无效动作后自动调用 `/reset` 清空服务端上下文并恢复。
5. 按 Ctrl+F12 或 Ctrl+C 停止。停止或异常退出时会释放模型控制的按键。尚未完成的 HTTP 请求由后台线程等待返回或超时，再关闭连接；停止操作不会等待该请求完成。

</details>

<a id="step-5"></a>

## 5. 停止与日志

按 **Ctrl+F12** 或 **Ctrl+C** 停止。客户端会释放模型控制的按键。

运行日志默认保存在 `execution_data/`，对应的服务配置保存在 `.server.jsonl` 文件中。

> **完成标志**
>
> 控制已停止，`execution_data/` 中可查看本次 JSONL 日志和对应的 `.server.jsonl` 服务配置记录。

<details>
<summary>备注：日志格式与时间字段</summary>

每一步写一条记录到 JSONL 日志（默认在 `execution_data/`），服务配置保存在日志旁的 `.server.jsonl` 文件中。可读时间字段使用运行机器的本地时区并带 UTC 偏移（如 `2026-11-29T15:36:38.443+08:00`），`log_timezone` 记录该偏移；`*_at_unix` 字段是与时区无关的 Unix 时间戳。

</details>

<a id="control-panel"></a>

## 控制面板（可选）

不想手动输入参数时，可以在控制面板中设置它们，并在面板里启动和停止客户端。在 `client/` 目录执行：

```powershell
.\.venv\Scripts\python.exe gui.py   # Windows
```

```bash
./.venv/bin/python gui.py            # Linux
```

在 Linux 上，`bash client/start-lumine2-gui.sh` 可以在任意目录完成同样的操作，例如用于桌面启动器。

如果安装了 Edge、Chrome 或 Chromium，面板会在独立窗口中打开，否则在默认浏览器中打开。它运行的是与 `run.py` 相同的客户端，因此本指南的其他内容同样适用。请先打开游戏。

| 面板中的项目 | 作用 |
|---|---|
| 游戏与任务指令 | `prompts/games/` 中的提示词，默认使用 `config.json` 里的任务指令和进程名 |
| 游戏窗口 | 从已打开窗口的列表中选择（面板会替你聚焦该窗口），或像 `--process-name` 那样按可执行文件名查找，或使用倒计时结束时位于最前面的窗口。在 Windows 上，列表不包含隐藏窗口、被系统遮蔽（cloaked）的窗口和工具窗口 |
| 模型服务 | 地址与连接检查；需要时可填写模型名、请求超时、token 上限和 API key。本机上的服务（`127.0.0.1`、`localhost`）会直接连接，不经过系统代理 |
| 运行选项 | 倒计时、步数上限、显示器、运行日志的文件名，以及可复制的等效命令行 |
| 启动、停止与输出 | 停止时客户端会先松开所有按键和鼠标按钮再退出；面板显示客户端的输出、最新一条消息、已用时间和步数 |

- **语言与主题：** English、简体中文、日本語、한국어、Deutsch、Français 和 Español，按浏览器语言自动选择，也可在面板中切换；提供浅色、深色主题，或跟随系统。界面文字保存在 `lumine2_client/webui_strings.json` 中。
- **关闭：** 在运行 `gui.py` 的终端按 Ctrl+C，或使用面板上的关闭按钮。正在运行的客户端会先被停止；面板进程被杀掉时，客户端也会自行停止。
- **客户端没有停止时：** 10 秒后面板会强制结束它。在 Linux 上此时不会有按键保持按下；在 Windows 上可能有一个键保持按下，按一下该键即可恢复。
- **访问控制：** 页面只在 `127.0.0.1` 上提供，地址中带有每次启动都会更换的访问令牌。请打开终端中打印的地址；`--no-browser` 只打印地址，`--browser-tab` 使用默认浏览器，`--port` 指定端口（默认 8765）。打开浏览器时地址会出现在它的命令行中；如果这台电脑同时有其他用户登录，请使用 `--no-browser` 并自行粘贴地址。
- **设置：** 面板会把你的选择保存在浏览器中，API key 除外。它不会修改 `config.json`。

控制面板是新功能。目前已在 Linux 上用模拟的游戏和模型服务测试过；尚未在 Windows 上或配合真实游戏运行过。

<a id="linux"></a>

## Linux（实验性）

客户端也可以在 CachyOS、Bazzite 等 Linux 桌面上运行，支持通过 Proton/Wine 启动的游戏和原生游戏。上面的第 2–5 步保持不变，安装方式和下面几点有所不同。Linux 后端是新加入的功能，欢迎反馈它在你的系统上哪些可用、哪些不可用。

**运行环境：** 常规桌面会话（KDE Plasma、GNOME 等，Wayland 或 X11）· GStreamer · 对 `/dev/uinput` 的写权限 · Python 3.10+。不支持 Steam 游戏模式（gamescope 会话），请使用桌面模式。

### 安装

```bash
cd client
bash install.sh
```

安装脚本与 `install.ps1` 一样准备 `client/.venv`，随后检查画面捕获和输入权限，并列出缺少的部分。它不会修改系统软件包或权限。

> **完成标志**
>
> 显示 `Client installation complete`，且没有桌面环境警告。

<details>
<summary>备注：GStreamer 软件包与输入权限</summary>

画面捕获通过 `gst-launch-1.0` 运行，需要 base 和 good 插件；Wayland 会话还需要 PipeWire 插件（`pipewiresrc`）以及支持屏幕共享的 `xdg-desktop-portal` 后端，KDE Plasma 和 GNOME 已自带。

| 发行版 | 提示缺失时安装 |
|---|---|
| CachyOS / Arch | `sudo pacman -S --needed gstreamer gst-plugins-base gst-plugins-good gst-plugin-pipewire` |
| Bazzite / Fedora Atomic | `rpm-ostree install gstreamer1-plugins-base gstreamer1-plugins-good pipewire-gstreamer`，然后重启 |
| Fedora | `sudo dnf install gstreamer1 gstreamer1-plugins-base gstreamer1-plugins-good pipewire-gstreamer` |
| Debian / Ubuntu | `sudo apt install gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-pipewire` |

键鼠输入通过 `/dev/uinput` 创建的虚拟设备 `Lumine2 virtual input` 发送。装有 Steam udev 规则的系统通常已经允许当前登录用户访问；否则请添加一条规则：

```bash
echo 'KERNEL=="uinput", SUBSYSTEM=="misc", TAG+="uaccess", OPTIONS+="static_node=uinput"' | sudo tee /etc/udev/rules.d/60-lumine2-uinput.rules
sudo modprobe uinput && sudo udevadm control --reload-rules && sudo udevadm trigger /dev/uinput
```

这会允许当前登录用户的所有程序创建输入设备，因此更应遵循[宿主机安全提示](../../README.zh-CN.md#安全与合规使用)。

</details>

### 多 GPU

客户端不使用 CUDA，但服务器需要。机器上有多个 NVIDIA GPU 时，在 `client/` 中运行：

```bash
./.venv/bin/python -m lumine2_client.gpu --shell
```

它会列出本地 GPU，标记服务器支持的 RTX 5090 / H100，并输出推荐显卡的 `CUDA_VISIBLE_DEVICES`。`--check-server` 用于比较正在运行的服务器 GPU，`--json` 用于脚本。RTX 3080（SM86，10 GB）不受服务器支持。

### 兼容性说明

- **KDE Plasma：** 直接使用 KWin 捕获，不弹出 portal 对话框；已在 Plasma 6 上测试。若 KWin 不可用或不兼容，请设置 `CAPTURE_BACKEND=portal`。该接口不会请求确认，请仅在可信桌面上使用。
- **GNOME（Ubuntu 22.04/24.04）：** 使用 portal；需要 `gstreamer1.0-pipewire` 和 `xdg-desktop-portal-gnome`。焦点只能通过 XWayland 跟踪，原生 Wayland 游戏无法跟踪。Mutter 可能忽略 `XWarpPointer`；若出现指针限制警告，请设置 `POINTER_CONFINE=0` 或关闭屏幕边缘热角。
- **Fedora / Bazzite：** 安装 `pipewire-gstreamer`（不可变系统使用 `rpm-ostree`）。Flatpak Steam 的游戏在独立进程命名空间中，请使用手动焦点而不是 `process_name`。
- **X11：** 使用 `ximagesrc` 捕获；`--monitor-index` 选择显示器。
- **NixOS：** 默认不支持；`ctypes` 需要 X11/GStreamer 库在加载器路径中，请自行使用 wrapper。
- **Steam Gaming Mode / gamescope：** 不支持；请使用桌面模式和 X11/XWayland 游戏窗口。
- **FPS / 指针锁定：** 如果游戏需要指针离开所选窗口，请设置 `POINTER_CONFINE=0`。

### 运行

打开游戏并进入可操作的场景，然后在 `client/` 目录执行：

```bash
export MODEL_API_URL="http://127.0.0.1:8000/v1/chat/completions"
./.venv/bin/python run.py \
  --process-name "Cyberpunk2077.exe" \
  --game "cyberpunk_2077_cn" \
  --instruction "推进游戏主线剧情" \
  --start-delay 5 \
  --max-steps 0 \
  --execution-data-path "execution_data/cyberpunk2077_run1.jsonl"
```

对于 Proton/Wine 游戏，`--process-name` 与 Windows 上相同，仍是 Windows 可执行文件名；原生游戏则填写其二进制文件名。

[控制面板](#control-panel)在 Linux 上同样可用。它的窗口列表只显示 X11 和 XWayland 窗口；在其中选择窗口不依赖进程查找，而 Flatpak 版 Steam 的游戏正是在进程查找这一步失败。

### 与 Windows 的差异

| 项目 | Linux 上的行为 |
|---|---|
| 画面捕获 | **KDE Plasma：** 通过 `org.kde.KWin.ScreenShot2` 捕获所选游戏窗口所在的显示器，不弹出屏幕共享对话框，`--monitor-index` 不起作用。设置 `CAPTURE_BACKEND=portal` 可强制使用 portal。该截图接口不需要确认，请仅在可信桌面上使用。**其他 Wayland 桌面：** 倒计时开始前，桌面会询问要共享哪块显示器，请选择显示游戏的那一块。该选择会记录在 `~/.local/state/lumine2-client/` 中，`--monitor-index` 不起作用。之后要更换显示器，请先删除 `~/.local/state/lumine2-client/screencast-restore-token`。捕获会包含该显示器上的所有窗口，因此请把控制面板放在其他显示器上或将其最小化。**X11：** 直接捕获 X 服务器的画面，`--monitor-index` 用于选择显示器，主显示器排在第一位。 |
| 窗口焦点 | 可以跟踪 X11 和 XWayland 窗口的焦点，Proton/Wine 游戏默认属于此类。原生 Wayland 窗口（包括嵌套的 gamescope）无法跟踪：此时客户端会拒绝启动，因为输入会持续发送给当前位于最前面的任意窗口。设置 `LUMINE_ALLOW_UNTRACKED_FOCUS=1` 可在有人值守的情况下继续运行。 |
| 指针 | Linux 会把虚拟指针限制在所选游戏窗口内，避免窗口化/最大化时触发 KDE 屏幕边缘热角（工作区概览）或点击到另一个显示器。设置 `POINTER_CONFINE=0` 可禁用。 |
| 停止 | 在客户端终端按 **Ctrl+C** 始终有效。**Ctrl+F12** 在 X11/XWayland 窗口（例如游戏）拥有焦点时有效；如果你的用户有权读取键盘设备（`input` 用户组），它在所有窗口中都有效。启动时会打印当前属于哪种情况。 |
| 推荐设置 | 与 Windows 相同，使用 1080p 和 100% 显示缩放。这里不是关闭“增强指针精度”，而是把指针加速配置设为**平坦（flat）**并保持默认速度。客户端运行期间，虚拟鼠标会以 `Lumine2 virtual input` 的名称出现在桌面的鼠标设置中。 |

<details>
<summary>备注：进程名、停止热键与已知限制</summary>

- **进程名：** 内核会把进程名截断为 15 个字符，因此 `ps` 显示的是 `Cyberpunk2077.e`；`config.json` 中请保留完整的可执行文件名。没有发布 `_NET_WM_PID` 的窗口会改用 `WM_CLASS` 或完全一致的标题来匹配。如果仍然找不到游戏窗口（例如 Flatpak 版 Steam，其游戏运行在独立的进程命名空间中），请在[控制面板](#control-panel)中选择该窗口，或用 `--window-id` 传入窗口 id，也可以用 `--manual-focus` 启动并在倒计时内手动切到游戏。
- **让 Ctrl+F12 在所有窗口生效：** 执行 `sudo usermod -aG input "$USER"`，然后重新登录。在 Bazzite 等 Fedora Atomic 系统上，请先执行 `grep -E '^input:' /usr/lib/group | sudo tee -a /etc/group`。该用户组的成员可以读取所有键盘输入，请自行判断是否适合你的机器。
- **显示缩放：** 缩放不是 100% 时，捕获到的显示器画面会先缩放到其逻辑尺寸，再照常缩放到 1280×720。如果桌面没有报告显示器尺寸，画面会按原比例放入 1920×1080 的帧中并补上黑边，不会被拉伸。
- **屏幕共享（portal）：** 通过桌面的指示器停止共享会结束画面捕获，客户端将以捕获错误退出。KDE Plasma 的 KWin 直接后端没有共享指示器，也没有确认对话框。

</details>

## 遇到问题时

| 步骤 | 问题 | 建议处理 |
|:---:|---|---|
| [01](#step-1) | 安装中断 | 查看最后一条错误，修复后重新运行 `install.ps1`；手动安装方式见本步骤备注 |
| [02](#step-2) | 连接失败 | 确认 Server 已启动、地址和端口一致；见[连接排查](CONFIGURATION.zh-CN.md#connection) |
| [04](#step-4) | 游戏未获得焦点 | 核对 `process_name`，或在倒计时内手动切到游戏窗口 |
| [05](#step-5) | 找不到运行日志 | 查看启动时打印的日志路径；日志与服务配置记录默认在 `execution_data/` |
| [Linux](#linux) | 画面捕获或输入无法启动 | 重新运行 `install.sh` 并解决其中的桌面环境警告；错误信息会指出缺少的 GStreamer 组件或 `/dev/uinput` 权限 |
