<h1 align="center">Lumine2 Server</h1>
<p align="center">Lumine 2 实时推理引擎 · SASH 上下文管理</p>
<p align="center"><a href="README.md">English</a> · <strong>简体中文</strong></p>
<p align="center"><a href="../README.zh-CN.md">项目总览</a> · <a href="#quick-start">快速开始</a> · <a href="docs/INSTALL.zh-CN.md">安装指南</a> · <a href="docs/CONFIGURATION.zh-CN.md">配置附录</a> · <a href="../client/README.zh-CN.md">客户端</a></p>

为基于 Qwen3.5-9B 的 Lumine 2 提供实时推理与 OpenAI 兼容接口。通过 **SASH（Sliding-And-Sawtooth Hybrid）推理**维护情节历史与近期历史，支持长时间连续游戏。

<a id="deployment"></a>

在同一台 Windows 电脑上，服务端可在 PowerShell 中原生运行，也可在 WSL2 的 Ubuntu 中运行。选择下列对应命令。游戏和客户端都在 Windows 中运行，并通过 `http://localhost:8000` 连接本机服务。独立 Linux 主机使用相同的 Bash 脚本。

<table align="center" width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <tr>
    <td width="33%" align="center" valign="top"><p align="center"><sub>01</sub><br><a href="#step-1"><strong>安装服务端</strong></a><br><sub>环境与模型</sub></p></td>
    <td width="34%" align="center" valign="top"><p align="center"><sub>02</sub><br><a href="#step-2"><strong>启动服务</strong></a><br><sub>加载与预热</sub></p></td>
    <td width="33%" align="center" valign="top"><p align="center"><sub>03</sub><br><a href="#step-3"><strong>检查服务</strong></a><br><sub>健康接口</sub></p></td>
  </tr>
</table>

<a id="quick-start"></a>

## 1. 快速开始

<a id="step-1"></a>

### 1.1 安装服务端

**Windows 原生** · 先按[环境要求](docs/INSTALL.zh-CN.md#windows-native)准备 NVIDIA 驱动和 `uv`，在项目根目录打开 PowerShell。

```powershell
powershell -ExecutionPolicy Bypass -File .\server\install.ps1
```

**WSL2 / Linux** · 按[环境准备步骤](docs/INSTALL.zh-CN.md#step-1)配置驱动和 Ubuntu，在 Ubuntu 中进入项目的 `server/` 目录。传入模型目录的 Linux 路径，或省略 `--model-path` 在安装时填写。

```bash
bash install.sh --model-path ../models/Lumine2
```

<a id="step-2"></a>

### 1.2 启动服务

**Windows 原生** · 指定已下载的完整模型目录，并保持终端运行。

```powershell
powershell -ExecutionPolicy Bypass -File .\server\start.ps1 -ModelPath .\models\Lumine2
```

**WSL2 / Linux** · 在 `server/` 目录运行启动脚本，它会读取安装时保存的模型路径。

```bash
bash start.sh --idle-reset-secs 3600
```

<details>
<summary>Linux 启动参数示例：采样、Reasoning 与 Instant 模式</summary>

采样、模式与窗口均可通过启动参数设置。以下使用默认值，无需调整的参数可以省略；修改后重启服务。命令行参数优先于同名环境变量。

- 思考采样（温度 / top-p）：`--reasoning-temperature 1.0`、`--reasoning-top-p 0.95`。
- 动作采样（温度 / top-p）：`--action-temperature 1.0`、`--action-top-p 0.99`。

以上为默认取值，可以尝试自行调节温度与 top-p，在具体游戏中获得更好的效果。

**Reasoning（默认）**：允许先思考再行动。`--force-thinking-steps 120` 表示连续 119 轮未思考时，在第 120 轮强制思考；设为 `-1` 关闭周期性强制思考，模型仍可自行思考。

```bash
bash start.sh --reasoning \
  --reasoning-temperature 1.0 --reasoning-top-p 0.95 \
  --action-temperature 1.0 --action-top-p 0.99 \
  --action-window-frames 120 --reasoning-history-rounds 15 \
  --force-thinking-steps 120 --idle-reset-secs 3600
```

**Instant**：`--no-reasoning` 只生成动作；`--action-window-frames 135` 保留最近 135 帧（含当前帧）。

```bash
bash start.sh --no-reasoning \
  --action-temperature 1.0 --action-top-p 0.99 \
  --action-window-frames 135 --idle-reset-secs 3600
```

动作窗口限制历史帧数；测试总轮数用 **Client 的 `--max-steps`** 控制，与模式无关。更多说明见[配置附录](docs/CONFIGURATION.zh-CN.md#startup-examples)。

</details>

<a id="step-3"></a>

### 1.3 检查服务

在第二个 PowerShell 窗口执行：

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

也可以在 WSL2 或 Linux 的另一个终端执行。

```bash
curl --fail http://localhost:8000/health
```

**完成标志：** 返回 `"status": "ok"` 和 `"engine": "sash"`。接下来按[项目首页](../README.zh-CN.md#play)在 Windows 中用 Python 运行客户端，连接此服务。

以后从 **1.2** 开始启动服务，再运行客户端。按 **Ctrl+C** 停止服务。环境准备、目录与存储设置和手动安装见[安装指南](docs/INSTALL.zh-CN.md)。

<a id="architecture"></a>

## 2. 核心结构

SASH 将上下文分成两个时间尺度：**情节历史**保存跨越数分钟的观察—推理—动作片段，**近期历史**保存连续的观察—动作对。近期历史随新推理锯齿式重置，情节历史按滑动窗口保留。

<table align="center" width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="docs/figures/history_sliding_a_v9.pdf"><img src="docs/figures/history_sliding_a_v9.png" width="100%" alt="SASH 上下文窗口：上层为情节历史，下层为近期历史；新的推理片段保留到上层，并触发下层的锯齿式重置。"></a>
      <p align="center"><strong>（a）SASH&nbsp;上下文窗口</strong><br><sub>情节历史&nbsp;+&nbsp;近期历史</sub></p>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="docs/figures/history_sliding_b_v9.pdf"><img src="docs/figures/history_sliding_b_v9.png" width="100%" alt="历史更新时序：累积近期历史，将新的推理片段保留到情节历史，并在超出保留上限时移除最早片段。"></a>
      <p align="center"><strong>（b）历史更新时序</strong><br><sub>累积&nbsp;→&nbsp;推理&nbsp;→&nbsp;整理</sub></p>
    </td>
  </tr>
</table>

<p align="center"><sub>O = 观察 · R = 推理 · A = 动作 · E = 推理片段。点击图片可查看原始 PDF。</sub></p>

默认保留最多 **15 个推理片段**与 **120 帧近期历史**（5 Hz 下为 24 秒）。完整更新规则、纯动作模式与内核实现见[架构与实现](docs/ARCHITECTURE.zh-CN.md)。

<a id="using-the-server"></a>
<a id="command-line-flags-python--m-sashserver"></a>

## 3. 按需查阅

| 需要做什么 | 文档 |
|---|---|
| 安装、准备模型、启动与检查 | [安装指南](docs/INSTALL.zh-CN.md) |
| 选择存储位置、查看显存要求 | [目录与存储](docs/INSTALL.zh-CN.md#storage) · [环境与显存](docs/INSTALL.zh-CN.md#step-1) |
| 理解 SASH、注意力内核与双卡实现 | [架构与实现](docs/ARCHITECTURE.zh-CN.md) |
| 调整推理模式、上下文与启动参数 | [配置附录](docs/CONFIGURATION.zh-CN.md) · [命令行参数](docs/CONFIGURATION.zh-CN.md#command-line) |
| 接入自己的客户端 | [API 请求、动作解析与会话规则](docs/API.zh-CN.md) |
| 验证 GPU 内核、预热与回归测试 | [开发检查](docs/INSTALL.zh-CN.md#step-5) |

游戏交互使用 [Lumine2 Client](../client/README.zh-CN.md)。自行接入时，向 `POST /v1/chat/completions` 发送系统提示词和当前帧；服务端维护历史与 KV 缓存。

## 4. 代码导航

<details>
<summary>展开目录与模块职责</summary>

```text
server/
├── install.sh           环境与依赖安装
├── start.sh             模型加载与服务启动
├── sash/
│   ├── server.py        HTTP 接口与会话管理
│   ├── engine.py        推理引擎与模型执行
│   ├── config.py        配置与默认值
│   ├── check_install.py 依赖、内核与预热检查
│   ├── assets/          提示词与 MTP 草稿词表
│   ├── protocol/        动作协议与情节历史
│   ├── kernels/         GPU 计算内核与双卡并行
│   └── diagnostics/     推理诊断
├── tests/               单元、GPU 与服务测试
└── docs/                安装、配置、架构与 API
```

完整模块职责与执行流程见[代码导航](docs/ARCHITECTURE.zh-CN.md#source-map)和[执行栈](docs/ARCHITECTURE.zh-CN.md#execution)。

</details>

## 5. 致谢

感谢 [FlashInfer](https://github.com/flashinfer-ai/flashinfer) 与 [NVIDIA CUTLASS / CuTeDSL](https://github.com/NVIDIA/cutlass) 提供本项目采用的 SM120 FP8 TMA FMHA 实现。引入位置与版权署名收录在 [LICENSE](LICENSE) 末尾。

## 6. 许可证

本项目的代码与文档采用 [Apache License 2.0](../LICENSE)。
