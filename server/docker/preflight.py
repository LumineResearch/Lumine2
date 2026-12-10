"""Host-side checks before starting the Lumine2 Docker service."""

from __future__ import annotations

import csv
import json
import subprocess
from collections import deque
from pathlib import Path


class DeployError(RuntimeError):
    """A deployment prerequisite is missing or invalid."""


def _run(command: list[str], timeout: int = 30) -> str:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as error:
        raise DeployError(f"Command not found: {command[0]}") from error
    except subprocess.TimeoutExpired as error:
        raise DeployError(f"Timed out waiting for {' '.join(command[:2])}") from error
    except OSError as error:
        raise DeployError(f"Could not run {command[0]}: {error}") from error

    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise DeployError(f"{' '.join(command[:2])} failed: {detail or f'exit {result.returncode}'}")
    return result.stdout.strip()


def check_docker() -> dict[str, str]:
    """Confirm that a Linux x86-64 Docker engine and Compose are available."""
    info = _run(["docker", "info", "--format", "{{.OSType}}|{{.Architecture}}|{{.DockerRootDir}}"])
    fields = info.split("|", 2)
    if len(fields) != 3:
        raise DeployError(f"Unexpected Docker engine info: {info!r}")
    os_type, architecture, root_dir = fields
    if os_type.lower() != "linux" or architecture.lower() not in {"amd64", "x86_64"}:
        raise DeployError(f"Lumine2 needs a Linux amd64 Docker engine; found {os_type}/{architecture}")

    docker_version = _run(["docker", "version", "--format", "{{.Server.Version}}"])
    compose_version = _run(["docker", "compose", "version", "--short"])
    if not docker_version or not compose_version:
        raise DeployError("Could not read Docker Engine or Compose version")
    return {
        "docker_version": docker_version,
        "compose_version": compose_version,
        "platform": "linux/amd64",
        "docker_root": root_dir,
    }


def inspect_gpus(image: str) -> list[dict]:
    """Read GPUs visible through Docker, using an image already present locally."""
    if not image:
        raise DeployError("A built Docker image is required to inspect container GPUs")
    output = _run(
        [
            "docker", "run", "--rm", "--pull=never", "--gpus", "all",
            "--entrypoint", "nvidia-smi", image,
            "--query-gpu=uuid,name,compute_cap,driver_version,memory.free",
            "--format=csv,noheader,nounits",
        ],
        timeout=90,
    )
    if not output:
        raise DeployError("No NVIDIA GPU is visible inside Docker")

    gpus = []
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if len(row) != 5:
            raise DeployError(f"Unexpected nvidia-smi GPU row: {row!r}")
        uuid, name, capability, driver, free_memory = (value.strip() for value in row)
        try:
            free_mib = int(free_memory)
        except ValueError as error:
            raise DeployError(f"Invalid free GPU memory reported for {uuid}: {free_memory}") from error
        if not uuid.startswith("GPU-") or not name or not capability or not driver:
            raise DeployError(f"Incomplete GPU details from nvidia-smi: {row!r}")
        gpus.append(
            {
                "uuid": uuid,
                "name": name,
                "compute_capability": capability,
                "driver_version": driver,
                "free_mib": free_mib,
            }
        )
    return gpus


def select_gpus(gpus: list[dict], requested: list[str]) -> list[dict]:
    """Select up to two container-visible GPUs by UUID in the requested order."""
    if not gpus:
        raise DeployError("No NVIDIA GPU is visible inside Docker")
    if len(requested) > 2:
        raise DeployError("Lumine2 supports selecting one or two GPUs")
    if not requested:
        if len(gpus) == 1:
            return [gpus[0]]
        visible = ", ".join(f"{gpu['uuid']} ({gpu['name']})" for gpu in gpus)
        raise DeployError(f"Multiple GPUs are visible; choose one by UUID: {visible}")

    visible_by_uuid = {gpu["uuid"].casefold(): gpu for gpu in gpus}
    selected = []
    seen = set()
    for uuid in requested:
        key = uuid.casefold()
        if key in seen:
            raise DeployError(f"GPU {uuid} was selected more than once")
        seen.add(key)
        gpu = visible_by_uuid.get(key)
        if gpu is None:
            visible = ", ".join(item["uuid"] for item in gpus)
            raise DeployError(f"GPU {uuid} was not found; visible UUIDs: {visible}")
        selected.append(gpu)
    if len(selected) == 2 and selected[0]["compute_capability"] != selected[1]["compute_capability"]:
        raise DeployError("TP_SIZE=2 requires GPUs with matching compute capability")
    return selected


def check_model_dir(path: Path) -> None:
    """Check that the local checkpoint has the files the SASH loader needs."""
    path = Path(path).resolve()
    if not path.is_dir():
        raise DeployError(f"Model directory does not exist: {path}")

    for entry in path.iterdir():
        if entry.is_symlink():
            _check_model_link(path, entry)

    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        file = path / name
        if not _nonempty_file(file):
            raise DeployError(f"Model file is missing or empty: {file}")

    try:
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise DeployError(f"Invalid model config.json in {path}: {error}") from error
    if not isinstance(config, dict):
        raise DeployError(f"Model config.json must contain a JSON object: {path}")

    index_path = path / "model.safetensors.index.json"
    if index_path.exists():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise DeployError(f"Invalid safetensors index in {path}: {error}") from error
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise DeployError(f"Safetensors index has no weight_map: {index_path}")
        if any(not isinstance(name, str) for name in weight_map.values()):
            raise DeployError(f"Safetensors index contains an invalid shard name: {index_path}")
        shard_names = set(weight_map.values())
        for name in shard_names:
            if (
                name in {"", ".", ".."}
                or "/" in name
                or "\\" in name
                or ":" in name
                or Path(name).name != name
                or not name.endswith(".safetensors")
            ):
                raise DeployError(f"Unsafe shard path in safetensors index: {name!r}")
            shard = path / name
            if not _nonempty_file(shard):
                raise DeployError(f"Model shard is missing or empty: {shard}")
    elif not any(_nonempty_file(file) for file in path.glob("*.safetensors")):
        raise DeployError(f"No safetensors checkpoint found in {path}")


def _check_model_link(root: Path, link: Path) -> None:
    """Follow a checkpoint link without leaving the mounted directory."""
    current = root
    pending = deque([link.name])
    followed = 0
    while pending:
        part = pending.popleft()
        if part == "..":
            if current == root:
                break
            current = current.parent
            continue
        entry = current / part
        if not entry.is_symlink():
            current = entry
            continue

        try:
            target = entry.readlink()
        except OSError as error:
            raise DeployError(f"Cannot read model link {entry}: {error}") from error
        followed += 1
        # Absolute paths use the host root. Linux follows at most 40 links.
        if target.anchor or followed > 40:
            break
        pending.extendleft(reversed(target.parts))
    else:
        if link.exists():
            return

    raise DeployError(
        f"Model link cannot be resolved inside the checkpoint mount: {link}. "
        "Use a self-contained checkpoint directory or download the model with --model-repo."
    )


def _nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError as error:
        raise DeployError(f"Cannot read model file {path}: {error}") from error
