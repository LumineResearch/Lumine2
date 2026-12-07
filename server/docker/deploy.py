"""Start, inspect and update a Lumine2 Docker deployment."""

from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import ProxyHandler, Request, build_opener, urlopen
import zlib

from preflight import DeployError, check_docker, check_model_dir, inspect_gpus, select_gpus

UPSTREAM = "https://github.com/LumineResearch/Lumine2.git"
ROOT = Path(__file__).resolve().parents[2]
DOCKER_DIR = Path("server/docker")
SOURCE_LABEL = "org.opencontainers.image.revision"
DEFAULT_MODEL = "LumineResearch/Lumine2"
COMMIT = re.compile(r"[0-9a-f]{40}")
LOCAL_HTTP = build_opener(ProxyHandler({}))


def run(*args: str, env=None, capture=False, timeout=None) -> str:
    try:
        result = subprocess.run(
            args, env=env, capture_output=capture, text=True, timeout=timeout, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise DeployError(f"{args[0]}: {exc}") from exc
    if result.returncode:
        detail = (result.stderr or result.stdout or "").strip() if capture else ""
        command = " ".join(args[:2])
        raise DeployError(f"{command} exited with {result.returncode}" + (f": {detail}" if detail else ""))
    return (result.stdout or "").strip()


def upstream_head() -> tuple[str, str]:
    output = run("git", "ls-remote", "--symref", UPSTREAM, "HEAD", capture=True, timeout=15)
    lines = [line.split("\t") for line in output.splitlines() if line.endswith("\tHEAD")]
    branch = next((value.removeprefix("ref: refs/heads/") for value, _ in lines
                   if value.startswith("ref: refs/heads/")), "")
    revision = next((value for value, _ in lines if COMMIT.fullmatch(value)), "")
    if not branch or not revision:
        raise DeployError("Could not identify the upstream default branch and commit")
    return branch, revision


def local_head() -> str:
    status = run("git", "-C", str(ROOT), "status", "--porcelain", "--", "server", capture=True, timeout=15)
    if status:
        raise DeployError("Commit local changes before building so the image revision identifies its source")
    return run("git", "-C", str(ROOT), "rev-parse", "HEAD", capture=True, timeout=15)


def model_ref(repo: str, revision: str) -> str:
    if not re.fullmatch(r"[\w][\w.-]*/[\w][\w.-]*", repo, re.ASCII):
        raise DeployError("Model repository must be a Hugging Face owner/repository")
    if COMMIT.fullmatch(revision):
        return revision
    url = f"https://huggingface.co/api/models/{repo}/revision/{quote(revision, safe='')}"
    try:
        with urlopen(url, timeout=15) as response:
            sha = json.load(response).get("sha")
    except (OSError, ValueError) as exc:
        raise DeployError(f"Could not resolve {repo}@{revision}; pass a model commit or --model-dir: {exc}") from exc
    if not isinstance(sha, str) or not COMMIT.fullmatch(sha):
        raise DeployError(f"Unexpected model revision for {repo}@{revision}")
    return sha


@dataclass(frozen=True)
class Deployment:
    revision: str
    image: str
    gpus: list[str]
    port: int
    model_dir: str
    model_repo: str
    model_revision: str
    tp2_transport: str = "auto"
    tp2_allow_any_pair: bool = False

    def environment(self) -> dict[str, str]:
        return {
            **os.environ,
            "LUMINE_IMAGE": self.image,
            "LUMINE_GPU": self.gpus[0],
            "LUMINE_GPU_2": self.gpus[1] if len(self.gpus) == 2 else "",
            "LUMINE_TP2_TRANSPORT": self.tp2_transport,
            "LUMINE_TP2_ALLOW_ANY_PAIR": "1" if self.tp2_allow_any_pair else "0",
            "LUMINE_PORT": str(self.port),
            "LUMINE_MODEL_DIR": self.model_dir,
            "LUMINE_MODEL_REPO": self.model_repo,
            "LUMINE_MODEL_REVISION": self.model_revision,
        }


class Project:
    def __init__(self, name: str, directory: Path):
        self.name = name
        self.directory = directory
        self.state = directory / "deployment.json"

    @contextmanager
    def lock(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / "lock").open("a+b") as lock_file:
            try:
                if os.name == "nt":
                    import msvcrt

                    lock_file.seek(0)
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise DeployError("A deployment operation already holds the project lock") from exc
            yield

    def current(self) -> Deployment | None:
        if not self.state.exists():
            return None
        try:
            return Deployment(**json.loads(self.state.read_text(encoding="utf-8")))
        except (OSError, TypeError, ValueError) as exc:
            raise DeployError(f"Cannot read deployment state: {self.state}") from exc

    def save(self, deployment: Deployment) -> None:
        pending = self.state.with_suffix(".tmp")
        pending.write_text(json.dumps(asdict(deployment), indent=2) + "\n", encoding="utf-8")
        pending.replace(self.state)

    def image(self, revision: str) -> str:
        return f"{self.name}-sash:{revision[:12]}"

    def prepare(self, source: Path, revision: str) -> str:
        docker_dir = source / DOCKER_DIR
        required = ("Dockerfile", "compose.yaml", "compose.local.yaml", "compose.tp2.yaml")
        if any(not (docker_dir / file).is_file() for file in required):
            raise DeployError("This commit does not contain the Docker deployment files")
        image = self.image(revision)
        try:
            label = run("docker", "image", "inspect", "--format",
                        '{{index .Config.Labels "org.opencontainers.image.revision"}}',
                        image, capture=True, timeout=15)
        except DeployError:
            label = None
        if label != revision:
            print(f"Building {image}", file=sys.stderr)
            run("docker", "build", "--label", f"{SOURCE_LABEL}={revision}", "-t", image,
                "-f", str(docker_dir / "Dockerfile"), str(source / "server"))
        bundle = self.directory / revision
        bundle.mkdir(parents=True, exist_ok=True)
        for file in required[1:]:
            shutil.copyfile(docker_dir / file, bundle / file)
        return image

    def compose(self, deployment: Deployment, *args: str, capture=False) -> str:
        bundle = self.directory / deployment.revision
        files = ["-f", str(bundle / "compose.yaml")]
        if len(deployment.gpus) == 2:
            files += ["-f", str(bundle / "compose.tp2.yaml")]
        if deployment.model_dir:
            files += ["-f", str(bundle / "compose.local.yaml")]
        return run("docker", "compose", "-p", self.name, *files, *args,
                   env=deployment.environment(), capture=capture)

    def containers(self, *, running=False) -> str:
        filters = (
            "--filter", f"label=com.docker.compose.project={self.name}",
            "--filter", "label=com.docker.compose.service=server",
        )
        mode = () if running else ("-a",)
        return run("docker", "ps", *mode, "-q", *filters, capture=True, timeout=15)


def local_request(port: int, path: str, body=None, *, timeout=5) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = Request(
        f"http://127.0.0.1:{port}{path}", data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with LOCAL_HTTP.open(request, timeout=timeout) as response:
            value = json.load(response)
    except (URLError, OSError, ValueError) as exc:
        raise DeployError(f"{path} on port {port}: {exc}") from exc
    if not isinstance(value, dict):
        raise DeployError(f"{path} returned an unexpected response")
    return value


def health(port: int) -> dict:
    result = local_request(port, "/health")
    if result.get("status") != "ok" or result.get("engine") != "sash":
        raise DeployError(f"Port {port} does not report a healthy SASH server")
    return result


def require_idle(port: int) -> None:
    result = health(port)
    if result.get("busy") is not False or result.get("cached_turns") != 0:
        raise DeployError("The server has an active session. Stop the client and reset the session before switching.")


def require_free_port(port: int) -> None:
    with socket.socket() as check:
        try:
            check.bind(("127.0.0.1", port))
        except OSError as exc:
            raise DeployError(f"Local port {port} is unavailable; choose --port") from exc


def smoke_frame() -> str:
    def chunk(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))

    width, height = 1280, 720
    rows = (b"\x00" + b"\x32\x43\x50" * 640 + b"\x67\x73\x45" * 640) * height
    data = (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def verify_image(port: int, source: Path) -> None:
    require_idle(port)
    prompt = (source / "server/sash/assets/default_prompt.txt").read_text(encoding="utf-8")
    system = prompt.replace("<thinking_mode>", "Instant").replace("<instruction>", "Observe the frame and wait.")
    try:
        result = local_request(port, "/v1/chat/completions", {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": smoke_frame()}}]},
            ],
            "action_only": True,
            "max_tokens": 128,
        }, timeout=90)
        choices = result.get("choices") or []
        content = choices[0]["message"]["content"] if choices else ""
        if (not isinstance(content, str) or not content.startswith("<|action_start|>")
                or not content.endswith("<|action_end|>") or content.count("<|action_sep|>") != 6):
            raise DeployError("The server did not return a valid action for the test frame")
    except (IndexError, KeyError, TypeError) as exc:
        raise DeployError("Invalid response for the test frame") from exc
    finally:
        reset = local_request(port, "/reset", {})
        if reset.get("status") != "ok" or reset.get("cached_turns") != 0:
            raise DeployError("Could not clear the test inference session")


def start(project: Project, new: Deployment, old: Deployment | None, source: Path, *, verify=False) -> None:
    running = bool(project.containers(running=True))
    if running and old and new != old:
        require_idle(old.port)
    if not running or (old and old.port != new.port):
        require_free_port(new.port)

    wait = "600" if running and old and old != new else "1800"
    flags = ("up", "-d", "--no-build", "--pull", "never", "--wait", "--wait-timeout", wait)
    project.compose(new, "config", "--quiet")
    try:
        project.compose(new, *flags)
        if health(new.port).get("tp_size") != len(new.gpus):
            raise DeployError("SASH did not start with the requested GPU count")
        if verify:
            verify_image(new.port, source)
        project.save(new)
    except (DeployError, OSError, KeyboardInterrupt) as exc:
        try:
            project.compose(new, "logs", "--tail", "60")
        except DeployError as logs_error:
            print(f"Logs unavailable: {logs_error}", file=sys.stderr)
        try:
            if old and running and old != new:
                print(f"Restoring {old.image}", file=sys.stderr)
                project.compose(old, *flags)
                if health(old.port).get("tp_size") != len(old.gpus):
                    raise DeployError("Restored SASH server reported an unexpected GPU count")
            elif old is None:
                project.compose(new, "down")
            elif not running:
                project.compose(new, "stop")
        except DeployError as rollback:
            raise DeployError(f"Start failed: {exc}; recovery failed: {rollback}") from exc
        raise


def report_update(project: Project, *, json_output=False) -> tuple[str, str]:
    active = project.current()
    branch, revision = upstream_head()
    current = active.revision if active else run("git", "-C", str(ROOT), "rev-parse", "HEAD",
                                                   capture=True, timeout=15)
    result = {"branch": branch, "installed": current, "upstream": revision, "different": current != revision}
    if json_output:
        print(json.dumps(result))
    else:
        status = "up to date" if current == revision else "different from installed revision"
        print(f"{branch}: {revision[:12]} ({status}; installed {current[:12]})")
    return branch, revision


def update(project: Project, branch: str, revision: str) -> None:
    with project.lock():
        old = project.current()
        if not old:
            raise DeployError("Run up before applying an update")
        if old.revision == revision:
            return
        if project.containers(running=True):
            require_idle(old.port)
        with tempfile.TemporaryDirectory(prefix="lumine2-update-") as directory:
            source = Path(directory)
            run("git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                "--branch", branch, "--", UPSTREAM, directory, timeout=180,
                env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"})
            if run("git", "-C", directory, "rev-parse", "HEAD", capture=True, timeout=15) != revision:
                raise DeployError("The upstream branch moved during preparation; check again")
            run("git", "-C", directory, "sparse-checkout", "set", "server", timeout=180,
                env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"})
            image = project.prepare(source, revision)
            start(project, replace(old, revision=revision, image=image), old, source, verify=True)


def up(project: Project, args) -> None:
    with project.lock():
        old = project.current()
        if not old and project.containers():
            raise DeployError("This Compose project already exists; choose a different --project")
        port = args.port if args.port is not None else (old.port if old else 8000)
        if not 1 <= port <= 65535:
            raise DeployError("Port must be between 1 and 65535")
        if not project.containers(running=True) or (old and port != old.port):
            require_free_port(port)
        local = str(Path(args.model_dir).resolve()) if args.model_dir else ""
        if not args.model_repo and not args.model_dir and old:
            local = old.model_dir
        if local and args.model_revision:
            raise DeployError("--model-revision requires a model repository")
        repo = args.model_repo or (old.model_repo if old else DEFAULT_MODEL)
        if local:
            check_model_dir(Path(local))
            model_revision = "main"
        elif old and not old.model_dir and repo == old.model_repo and not args.model_revision:
            model_revision = old.model_revision
        else:
            model_revision = model_ref(repo, args.model_revision or "main")
        if old:
            revision, image = old.revision, old.image
        else:
            revision = local_head()
            image = project.prepare(ROOT, revision)
        gpus = select_gpus(inspect_gpus(image), args.gpu or (old.gpus if old else []))
        transport = args.tp2_transport or (old.tp2_transport if old else "auto")
        allow_any = args.tp2_allow_any_pair
        if allow_any is None:
            allow_any = old.tp2_allow_any_pair if old else False
        if len(gpus) == 1 and (args.tp2_transport is not None or args.tp2_allow_any_pair is not None):
            raise DeployError("TP2 options require choosing two GPUs with --gpu")
        for gpu in gpus:
            print(f"GPU: {gpu['name']} ({gpu['uuid']}), {gpu['free_mib']} MiB free", file=sys.stderr)
        if len(gpus) == 1 and gpus[0]["free_mib"] < 16 * 1024 and not project.containers(running=True):
            print("Available GPU memory is below the documented 16 GiB recommendation.", file=sys.stderr)
        new = Deployment(revision, image, [gpu["uuid"] for gpu in gpus], port, local, repo,
                         model_revision, transport, allow_any)
        if not old or new.gpus != old.gpus or not project.containers(running=True):
            print("Checking GPU kernels before loading the model", file=sys.stderr)
            project.compose(new, "run", "--rm", "--no-deps", "-T", "--entrypoint", "python",
                            "server", "-m", "sash.check_install", "--smoke")
        start(project, new, old, ROOT)
        print(f"MODEL_API_URL=http://127.0.0.1:{port}/v1/chat/completions")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default="lumine2")
    parser.add_argument("--state-dir", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor")
    doctor.add_argument("--json", action="store_true")
    launch = commands.add_parser("up")
    model = launch.add_mutually_exclusive_group()
    model.add_argument("--model-dir")
    model.add_argument("--model-repo")
    launch.add_argument("--model-revision")
    launch.add_argument("--gpu", action="append", help="GPU UUID; pass twice for SASH TP=2")
    launch.add_argument("--tp2-transport", choices=("auto", "p2p", "shm"))
    launch.add_argument("--tp2-allow-any-pair", action=argparse.BooleanOptionalAction, default=None)
    launch.add_argument("--port", type=int)
    launch.add_argument("--no-check-updates", action="store_true")
    commands.add_parser("logs")
    commands.add_parser("stop")
    change = commands.add_parser("update")
    action = change.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--apply", action="store_true")
    change.add_argument("--json", action="store_true", help="Machine-readable output for --check")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.project):
        parser.error("--project must be a valid lowercase Docker Compose project name")
    if args.command == "update" and args.apply and args.json:
        parser.error("--json is for update --check")
    directory = args.state_dir or (ROOT / "server/.install-cache/docker" / args.project)
    project = Project(args.project, directory.resolve())
    try:
        if args.command == "update":
            branch, revision = report_update(project, json_output=args.json)
            if args.apply:
                check_docker()
                update(project, branch, revision)
        elif args.command == "up":
            check_docker()
            if not args.no_check_updates:
                try:
                    report_update(project)
                except DeployError as exc:
                    print(f"Update check unavailable: {exc}", file=sys.stderr)
            up(project, args)
        elif args.command == "doctor":
            result = check_docker()
            active = project.current()
            result["gpus"] = inspect_gpus(active.image) if active else "checked on first up"
            if active:
                result["port"] = active.port
                result["revision"] = active.revision
                result["selected_gpus"] = active.gpus
                result["health"] = health(active.port)["status"] if project.containers(running=True) else "stopped"
            if args.json:
                print(json.dumps(result, ensure_ascii=False))
            else:
                print(f"Docker {result['docker_version']} / Compose {result['compose_version']} "
                      f"({result['platform']})")
                if active:
                    for gpu in result["gpus"]:
                        print(f"  {gpu['uuid']}  {gpu['name']}  SM {gpu['compute_capability']}  "
                              f"{gpu['free_mib']} MiB free")
                    print(f"Service: {result['health']} on port {active.port}, revision {active.revision[:12]}")
                else:
                    print("GPU access and the checkpoint will be checked on first up.")
        else:
            active = project.current()
            if not active:
                raise DeployError("No deployment found; run up first")
            if args.command == "logs":
                project.compose(active, "logs", "--follow", "--tail", "100")
            else:
                with project.lock():
                    project.compose(active, "stop")
    except KeyboardInterrupt:
        return 130
    except (DeployError, OSError) as exc:
        if getattr(args, "json", False):
            print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
