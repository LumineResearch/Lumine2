# Docker 部署

使用一张或两张 NVIDIA 显卡运行 Lumine2 推理服务。此方案面向 Linux `x86_64`，以及启用 WSL2 后端的 Windows Docker Desktop。若需要游戏客户端，它在容器外的 Windows 上运行。客户端安装见[项目快速开始](../../README.zh-CN.md#quick-start)。

## 准备环境

安装较新的 NVIDIA 驱动、Compose v2.24.4 或更新版本及具备 NVIDIA GPU 容器支持的 Docker、Python 3.10 或更新版本，以及 Git。Windows 上需启用 Docker Desktop 的 WSL2 后端。部署命令只使用 Python 标准库，并调用 Docker Compose。显卡至少需要 16 GB 显存，推荐 24 GB 或以上。同机运行游戏时，游戏和模型共享显存。

在仓库根目录先检查本机环境，再启动服务。

```text
python server/docker/deploy.py doctor
```

`doctor --json` 输出紧凑的 JSON。首次 `up` 之前会检查 Docker 和 Compose；容器内的显卡检查在 `up` 时执行。部署完成后，`doctor` 还会报告容器可见的显卡、已安装版本和服务健康状态。只有一张兼容显卡时，`up` 会自动选择它。多卡时，使用一个 `--gpu UUID` 指定单卡，或重复该参数指定两张卡。运行 `nvidia-smi -L` 可查看 UUID。

## 启动和检查

在仓库根目录运行以下命令之一。第一种使用已有的完整模型目录，其中应包含 `config.json`。第二种将官方 [LumineResearch/Lumine2](https://huggingface.co/LumineResearch/Lumine2) 权重下载到持久化 Docker 存储卷。需要固定模型版本时添加 `--model-revision SHA_OR_TAG`，也可用 `--model-repo REPO` 选择其他仓库。

```text
python server/docker/deploy.py up --model-dir PATH
python server/docker/deploy.py up
```

如需在计算能力相同的兼容双卡之间进行张量并行，重复指定两个 UUID，例如 `python server/docker/deploy.py up --gpu GPU-... --gpu GPU-...`。选择显卡组合前，请查看[上游 TP2 拓扑要求](../docs/CONFIGURATION.zh-CN.md#parallel)；`--tp2-transport auto|p2p|shm` 与 `--tp2-allow-any-pair` 可设置高级传输参数。此 Docker 方案已在本机完成单卡测试；双卡配置通过了单元测试，尚无本机实测数据。

如需修改本机 API 端口，添加 `--port 8000` 并填入所需端口。服务仅绑定主机的回环地址。`up` 会先检查所选显卡并运行 GPU 内核测试，再加载模型。镜像构建、权重加载及 GPU 内核初始化可能需要一些时间。使用 `python server/docker/deploy.py logs` 查看启动输出，按 Ctrl+C 结束日志跟随。

服务显示健康后，在主机上运行以下检查。命令会打印服务模式，并确认 SASH 接口已经就绪。

```text
python -c "import json,urllib.request; h=json.load(urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=10)); print(h['status'],h['engine'],h['reasoning']); assert h['status']=='ok' and h['engine']=='sash'"
```

若使用了其他端口，替换命令中的 `8000`。真实画面请求可按 [API 指南](../docs/API.zh-CN.md#using-the-server)准备 JPEG 和训练提示词。接口地址为 `http://127.0.0.1:8000/v1/chat/completions`。Windows 游戏客户端可通过 `MODEL_API_URL` 连接到此地址。

每次运行 `up` 时，部署工具会检查上游是否有新代码，并报告结果，不会因此更换正在运行的版本。信息检查时网络不可用不会阻止本地启动。离线时可使用 `--no-check-updates`。下载的权重及运行缓存使用持久化 Docker 存储；`--model-dir` 以只读方式挂载已有模型目录。正常停止后再次启动可以复用这些文件。

## 更新与停止

```text
python server/docker/deploy.py update --check
python server/docker/deploy.py update --check --json
python server/docker/deploy.py update --apply
python server/docker/deploy.py stop
```

`update --check` 报告当前版本和可用的上游版本。`update --apply` 显式构建并启动候选版本。当服务正在处理请求或仍保留会话缓存时，更新会暂缓。候选版本启动后，工具会检查健康状态、发送合成画面请求，并重置测试会话；检查失败时恢复之前运行的镜像。建议在两次游戏会话之间更新。`stop` 停止服务，保留模型与缓存存储卷。

如需保留相互独立的部署，在子命令前添加 `--project NAME`，例如 `python server/docker/deploy.py --project test doctor`。每个项目使用独立的状态与 Docker 存储卷。

## 排查问题

| 现象 | 检查方法 |
|---|---|
| `doctor` 看不到显卡 | 检查主机上的 `nvidia-smi`、NVIDIA 容器支持，以及 Windows Docker Desktop 的 WSL2 后端。 |
| 检测到多张兼容显卡 | 运行 `nvidia-smi -L`，在 `up` 中指定一个 `--gpu UUID`，或用两个 `--gpu` 指定兼容的双卡组合。 |
| 模型加载失败 | 确认 `--model-dir` 指向包含 `config.json` 的模型目录，或用 `logs` 查看权重下载错误。 |
| 无法访问 `/health` | 查看 `logs`，确认权重加载已完成，并核对 `up` 指定的主机端口。 |
| CUDA 显存不足 | 关闭占用显存的其他程序，查看 `nvidia-smi`；同机游戏也会占用显存。 |
| 更新暂缓 | 等待当前会话结束，停止服务或重置会话后重试 `update --apply`。 |

请求参数、动作输出与会话重置方法见 [API 指南](../docs/API.zh-CN.md)。[服务端安装指南](../docs/INSTALL.zh-CN.md)介绍容器以外的部署方式。
