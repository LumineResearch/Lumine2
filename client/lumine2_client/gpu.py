"""NVIDIA GPU detection and server-device recommendation for the client.

The client itself does not use CUDA, but multi-GPU systems need the server on
the right card. This helper lists the local NVIDIA GPUs, marks the ones the
Lumine 2 server supports (RTX 5090 / H100, at least 16 GB), and prints the
CUDA_VISIBLE_DEVICES value to use for the server.

Run it with the client's own Python:

    ./.venv/bin/python -m lumine2_client.gpu --shell
    ./.venv/bin/python -m lumine2_client.gpu --check-server http://127.0.0.1:8000
"""

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import shutil
import subprocess
import sys
from urllib import error as urlerror
from urllib import request

MIN_VRAM_MIB = 16000
QUERY = "index,uuid,name,memory.total,display_active"
QUERY_WITHOUT_DISPLAY = "index,uuid,name,memory.total"


class GpuError(RuntimeError):
    """nvidia-smi is missing or returned unusable output."""


@dataclass(frozen=True)
class Gpu:
    index: int
    uuid: str
    name: str
    memory_mib: int
    display_active: bool
    supported: bool


def _parse_lines(text, *, has_display):
    gpus = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        fields = [field.strip() for field in next(csv.reader([line]))]
        if len(fields) < (5 if has_display else 4):
            continue
        index, uuid, name, memory = fields[:4]
        try:
            memory_mib = int(float(memory))
            index = int(index)
        except ValueError:
            continue
        display_active = (
            has_display and fields[4].casefold() in {"enabled", "yes", "true"}
        )
        normalised = name.casefold()
        supported = (
            ("rtx 5090" in normalised or "h100" in normalised)
            and memory_mib >= MIN_VRAM_MIB
        )
        gpus.append(Gpu(index, uuid, name, memory_mib, display_active, supported))
    return gpus


def detect_gpus():
    """Return the local NVIDIA GPUs, or raise GpuError."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        raise GpuError("nvidia-smi was not found; install the NVIDIA driver")

    def query(fields):
        return subprocess.run(
            [executable, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=False)

    result = query(QUERY)
    if result.returncode == 0:
        return _parse_lines(result.stdout, has_display=True)
    # Older drivers do not know display_active; retry the minimal query.
    result = query(QUERY_WITHOUT_DISPLAY)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise GpuError(f"nvidia-smi failed: {detail or 'unknown error'}")
    return _parse_lines(result.stdout, has_display=False)


def recommend(gpus):
    """The supported GPU the server should use, preferring a non-display card."""
    candidates = [gpu for gpu in gpus if gpu.supported]
    if not candidates:
        return None
    return sorted(candidates, key=lambda gpu: (gpu.display_active, -gpu.memory_mib, gpu.index))[0]


def _server_health(url):
    endpoint = url.rstrip("/") + "/health"
    try:
        with request.urlopen(endpoint, timeout=5) as response:
            return json.load(response)
    except (urlerror.URLError, OSError, ValueError) as exc:
        raise GpuError(f"cannot read {endpoint}: {exc}") from exc


def check_server(url, gpus, recommended):
    """Compare the running server's reported GPU with the local devices."""
    health = _server_health(url)
    server_name = str(health.get("gpu") or "").strip()
    architecture = str(health.get("arch_name") or "").strip()
    if server_name:
        match = next((gpu for gpu in gpus
                      if gpu.name.casefold() == server_name.casefold()), None)
        if match is None:
            print(f"The server reports {server_name!r}, which is not a local NVIDIA GPU.")
            return 1
        print(f"Server GPU: {match.name} ({match.uuid}), "
              f"{'supported' if match.supported else 'NOT supported'}.")
        if not match.supported:
            print("The server is running on an unsupported GPU for this engine.")
            return 1
        if recommended is not None and match.uuid != recommended.uuid:
            print(f"Warning: the recommended server GPU is {recommended.name} "
                  f"({recommended.uuid}), but the server uses {match.uuid}.")
            return 1
        return 0
    if architecture:
        supported_arch = architecture in {"sm120", "sm90"}
        print(f"Server architecture: {architecture} "
              f"({'supported' if supported_arch else 'NOT supported'}).")
        print("The server /health does not expose its GPU name or UUID; "
              "the architecture is the only available check.")
        if not supported_arch or recommended is None:
            return 1
        print(f"Local recommended GPU: {recommended.name} ({recommended.uuid}).")
        return 0
    print("The server reported neither a GPU name nor an architecture in /health.")
    return 1


def _print_table(gpus, recommended):
    print(f"{'IDX':>3}  {'GPU':<34} {'VRAM MiB':>9}  {'DISPLAY':<7}  "
          f"{'SUPPORTED':<9}  RECOMMENDED")
    for gpu in gpus:
        print(f"{gpu.index:>3}  {gpu.name:<34} {gpu.memory_mib:>9}  "
              f"{'active' if gpu.display_active else '-':<7}  "
              f"{'yes' if gpu.supported else 'no':<9}  "
              f"{'yes' if recommended and gpu.uuid == recommended.uuid else ''}")
    if recommended is None:
        print("\nNo supported GPU found. The server supports RTX 5090 (SM120) "
              "and H100 (SM90) with at least 16 GB VRAM.")
    else:
        print(f"\nRecommended server GPU: {recommended.name} ({recommended.uuid})")
        print(f"  export CUDA_VISIBLE_DEVICES='{recommended.uuid}'")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="List NVIDIA GPUs and choose the Lumine 2 server device.")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="machine-readable output")
    output.add_argument("--shell", action="store_true",
                        help="print the CUDA_VISIBLE_DEVICES export for the server")
    parser.add_argument("--check-server", nargs="?", const="http://127.0.0.1:8000",
                        metavar="URL",
                        help="compare the running server's GPU with the local devices")
    parser.add_argument("--require-supported", action="store_true",
                        help="exit non-zero when no supported GPU is present")
    args = parser.parse_args(argv)

    try:
        gpus = detect_gpus()
    except GpuError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not gpus:
        print("No NVIDIA GPUs found.", file=sys.stderr)
        return 1
    recommended = recommend(gpus)

    if args.json:
        print(json.dumps({
            "gpus": [asdict(gpu) for gpu in gpus],
            "recommended": asdict(recommended) if recommended else None,
        }, indent=2))
    elif args.shell:
        if recommended is None:
            print("error: no supported GPU found", file=sys.stderr)
            return 1
        print(f"export CUDA_VISIBLE_DEVICES='{recommended.uuid}'")
    else:
        _print_table(gpus, recommended)

    status = 0
    if args.check_server:
        status = check_server(args.check_server, gpus, recommended)
    if args.require_supported and recommended is None:
        status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
