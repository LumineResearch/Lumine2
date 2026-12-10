# Docker deployment

Run the Lumine2 inference server on one or two NVIDIA GPUs. This path targets Linux `x86_64` and Windows with Docker Desktop using the WSL2 backend. The Windows game client, when used, runs outside the container. See the [main setup](../../README.md#quick-start) for the client.

## Prepare

Install a current NVIDIA driver, Docker with Compose v2.24.4 or newer and NVIDIA GPU container support, Python 3.10 or newer, and Git. On Windows, enable Docker Desktop's WSL2 backend. The deployment command uses Python's standard library and invokes Docker Compose. A supported GPU with at least 16 GB VRAM is required; 24 GB or more is recommended. The game and model share GPU memory when they run on the same computer.

From the repository root, inspect the local prerequisites before starting the service.

```text
python server/docker/deploy.py doctor
```

`doctor --json` prints compact JSON. Before the first `up`, Docker and Compose are checked; the in-container GPU check runs during `up`. Once deployed, `doctor` also reports the visible GPUs, installed revision, and service health. With one compatible GPU, `up` selects it. With multiple GPUs, pass `--gpu UUID` for one device or repeat the flag for two. Find UUIDs with `nvidia-smi -L`.

## Start and check

Run one of these commands from the repository root. The first uses an existing complete checkpoint with `config.json`. The second downloads the official [LumineResearch/Lumine2](https://huggingface.co/LumineResearch/Lumine2) checkpoint to a persistent Docker volume. Supply `--model-revision SHA_OR_TAG` when you need a specific model revision. You can also select another repository with `--model-repo REPO`.

```text
python server/docker/deploy.py up --model-dir PATH
python server/docker/deploy.py up
```

For tensor parallelism across a supported GPU pair with matching compute capability, repeat `--gpu` with two UUIDs, for example `python server/docker/deploy.py up --gpu GPU-... --gpu GPU-...`. Check the [upstream TP2 topology requirements](../docs/CONFIGURATION.md#parallel) before selecting a pair; `--tp2-transport auto|p2p|shm` and `--tp2-allow-any-pair` expose its advanced transport settings. This Docker path has been exercised locally with one GPU; two-GPU configuration has unit-test coverage but has not been measured here.

For a different local API port, add `--port 8000` with the desired port number. The server is published on the host's loopback address. During `up`, the tool checks the selected GPU and runs a GPU kernel smoke check before loading the model. Startup can take time while the image builds, weights load, and GPU kernels initialize. Follow the output with `python server/docker/deploy.py logs` and press Ctrl+C to stop following the logs.

Once the service reports healthy, run this smoke check from the host. It prints the server mode and checks that the expected SASH API is ready.

```text
python -c "import json,urllib.request; h=json.load(urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=10)); print(h['status'],h['engine'],h['reasoning']); assert h['status']=='ok' and h['engine']=='sash'"
```

Change `8000` if you selected another host port. For a real frame request, use the [API guide](../docs/API.md#using-the-server) with a JPEG and the training prompt. The API endpoint is `http://127.0.0.1:8000/v1/chat/completions`. On Windows, point the game client to that address with `MODEL_API_URL`.

`up` checks whether newer upstream code is available and reports it without changing the running deployment. A network failure during this informational check does not prevent a local start. Use `--no-check-updates` when working offline. Downloaded weights and runtime caches use persistent Docker storage; `--model-dir` mounts an existing checkpoint read-only. A normal stop and later start reuse these files.

## Updates and shutdown

```text
python server/docker/deploy.py update --check
python server/docker/deploy.py update --check --json
python server/docker/deploy.py update --apply
python server/docker/deploy.py stop
```

`update --check` reports the current and available upstream revisions. `update --apply` explicitly builds and starts the candidate version. It defers while the server is busy or has cached turns. After a candidate starts, it checks health, sends a synthetic image request, and resets the test session. Failed checks restore the previous running image. Run updates between sessions. `stop` stops the server and retains the checkpoint and cache volumes.

To keep independent deployments, add `--project NAME` before the command, for example `python server/docker/deploy.py --project test doctor`. The project name keeps its own state and Docker volume.

## Troubleshooting

| Symptom | Check |
|---|---|
| `doctor` cannot see a GPU | Check `nvidia-smi` on the host, NVIDIA container support, and Docker Desktop's WSL2 backend on Windows. |
| Multiple compatible GPUs are found | Run `nvidia-smi -L`, then specify one `--gpu UUID` or a supported pair with two `--gpu` flags. |
| The model fails to load | Check that `--model-dir` points to the checkpoint directory containing `config.json`, or inspect `logs` for the model download error. |
| `/health` is unreachable | Read `logs`, confirm the service has finished loading, and check the host port passed to `up`. |
| CUDA runs out of memory | Free GPU memory used by other applications and inspect `nvidia-smi`; a shared game consumes part of the same budget. |
| An update is deferred | Let the current session finish, then stop or reset its state before retrying `update --apply`. |

For server request fields, action output, and session reset behavior, see the [API guide](../docs/API.md). The [server installation guide](../docs/INSTALL.md) covers a non-container setup.
