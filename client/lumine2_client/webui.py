"""Local control panel: choose the game and its window in a browser, then start and stop the client.

The panel is a page served on 127.0.0.1, on Windows and Linux. It runs the
command-line client as a child process, so a run started here behaves like one
started in a terminal. The client is stopped by closing its standard input,
which works the same on both systems and also stops it if the panel dies.

A run hands keyboard and mouse to the model and sends the screen to the model
server. Every request therefore needs the session token from the page address,
and requests that name another host or origin are refused, so that a website
open in the same browser cannot start one. The token also keeps other users of
the computer out, as long as they cannot see it: opening the browser passes the
address on its command line, which other users may be able to read on a shared
machine. --no-browser avoids that; the address is then only printed.
"""

import argparse
from collections import deque
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from urllib.parse import parse_qs, urlsplit
import webbrowser

from lumine2_client.cli import list_games
from lumine2_client.config import read_config
from lumine2_client.env import platform_modules
from lumine2_client.paths import CLIENT_ROOT

DEFAULT_PORT = 8765
PAGE_PATH = Path(__file__).with_name("webui.html")
STRINGS_PATH = Path(__file__).with_name("webui_strings.json")
LOG_LINES = 1000
MAX_BODY_BYTES = 64 * 1024
STOP_GRACE_SECONDS = 10  # for the client to release its inputs after its input closes
TERMINATE_GRACE_SECONDS = 5
SERVER_CHECK_SECONDS = 3
# The line StepLogger prints for every step: "[<time>] Step: <n>, reasoning=..."
STEP_LINE = re.compile(r"^\[[^\]]+\] Step: (\d+),")
LOG_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
# Browsers that can show a page in a window of its own (--app=URL).
APP_BROWSERS = ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable",
                "brave-browser", "microsoft-edge", "microsoft-edge-stable", "msedge", "chrome")


class PanelError(Exception):
    """A request the panel refuses.

    The page shows a translation looked up by `code` and filled with
    `details`; `message` is the English text for every other caller.
    """

    def __init__(self, code, message, status=HTTPStatus.BAD_REQUEST, **details):
        super().__init__(message)
        self.code, self.status, self.details = code, status, details


def own_process_group():
    """Popen options that keep Ctrl+C in the panel's terminal away from a child.

    The client must be stopped once, through ClientRunner.stop(), and not be
    interrupted a second time while it releases its inputs.
    """
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


class ClientRunner:
    """Runs one client process at a time and keeps the tail of its output."""

    def __init__(self, command=None, cwd=None, *, stop_grace=STOP_GRACE_SECONDS,
                 terminate_grace=TERMINATE_GRACE_SECONDS):
        self._command = list(command or (sys.executable, "-u", "-m", "lumine2_client",
                                         "--stop-on-stdin-close"))
        self._cwd = cwd or CLIENT_ROOT
        self._stop_grace, self._terminate_grace = stop_grace, terminate_grace
        self._lock = threading.Lock()
        self._lines = deque(maxlen=LOG_LINES)  # (index, text)
        self._next_line = 0
        self._process = None
        self._reader = None
        self._stopping = False
        self.run = 0  # counts started runs, so the page can tell them apart
        self.game = None
        self.exit_code = None
        self.steps = 0
        self.message = ""
        self.started_at = self.ended_at = None

    def start(self, arguments, environment, game):
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                raise PanelError("busy", "The client is already running. Stop it first.",
                                 HTTPStatus.CONFLICT)
            # The open pipe on its standard input is what keeps the client running.
            process = subprocess.Popen(
                [*self._command, *arguments], cwd=self._cwd,
                env={**os.environ, **environment,
                     **direct_loopback_environment(environment.get("MODEL_API_URL", ""),
                                                   os.environ),
                     "PYTHONUNBUFFERED": "1"},
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                encoding="utf-8", errors="replace", **own_process_group())
            reader = threading.Thread(target=self._read, args=(process,),
                                      name="client-output", daemon=True)
            try:
                reader.start()
            except BaseException:
                # Nothing would read its output or notice its end: do not leave it running.
                process.kill()
                process.wait()
                process.stdin.close()
                process.stdout.close()
                raise
            self._process, self._stopping, self._reader = process, False, reader
            self.run += 1
            self.game, self.exit_code, self.steps, self.message = game, None, 0, ""
            self.started_at, self.ended_at = time.time(), None
            self._lines.clear()

    def _append(self, text):
        self._lines.append((self._next_line, text))
        self._next_line += 1
        step = STEP_LINE.match(text)
        if step:
            self.steps = int(step.group(1))
        elif text.strip():
            self.message = text.strip()[:300]

    def _read(self, process):
        for line in process.stdout:
            with self._lock:
                if self._process is process:
                    self._append(line.rstrip("\r\n"))
        process.stdout.close()
        code = process.wait()
        with self._lock:
            try:
                process.stdin.close()
            except OSError:
                pass
            if self._process is process:  # not already replaced by a newer run
                self.exit_code, self.ended_at = code, time.time()
                self._lines.append((self._next_line, "The client has stopped." if code == 0 else
                                    f"The client ended with an error (exit code {code})."))
                self._next_line += 1

    def stop(self):
        """Ask the client to stop and release its inputs; force it only if it does not exit."""
        with self._lock:
            process = self._process
            if process is None or process.poll() is not None or self._stopping:
                return
            self._stopping = True
            try:
                process.stdin.close()
            except OSError:
                pass  # the client is already gone
        threading.Thread(target=self._force_stop, args=(process,), daemon=True).start()

    def _force_stop(self, process):
        # Last resort. On Linux the kernel releases every key of the virtual
        # device when the process ends; on Windows a key may stay held.
        for grace, force in ((self._stop_grace, process.terminate),
                             (self._terminate_grace, process.kill)):
            try:
                process.wait(timeout=grace)
                return
            except subprocess.TimeoutExpired:
                force()

    def status(self):
        process = self._process
        if process is None or process.poll() is not None:
            return "idle"
        return "stopping" if self._stopping else "running"

    def snapshot(self, after=0):
        """Status plus the output lines numbered `after` or later."""
        with self._lock:
            lines = [text for index, text in self._lines if index >= after]
            return {"status": self.status(), "run": self.run, "game": self.game,
                    "exit_code": self.exit_code, "steps": self.steps, "message": self.message,
                    "started_at": self.started_at, "ended_at": self.ended_at,
                    "lines": lines, "next_line": self._next_line}

    def close(self):
        self.stop()
        process, reader = self._process, self._reader
        if process is not None:
            try:
                process.wait(timeout=self._stop_grace + self._terminate_grace + 5)
            except subprocess.TimeoutExpired:
                process.kill()
        if reader is not None:
            reader.join(timeout=2)


def model_settings():
    """What the client would use without the panel: environment first, then .env."""
    from lumine2_client.model import client

    client._load_dotenv()
    return {"server_url": client._resolve_api_url().removesuffix("/v1/chat/completions"),
            "model_name": client._getenv("MODEL_NAME", default=client.DEFAULT_MODEL),
            "request_timeout": client._getenv("MODEL_TIMEOUT", default="60"),
            "max_tokens": client._getenv("MODEL_MAX_TOKENS", default="512"),
            "api_key_set": bool(client._getenv("MODEL_API_KEY"))}


def check_server_url(url):
    try:
        parts = urlsplit(url.strip()) if isinstance(url, str) else None
        usable = parts is not None and parts.scheme in ("http", "https") and bool(parts.hostname)
        if usable:
            parts.port  # raises for a port that is not a number in range
    except ValueError:  # also for an unclosed IPv6 bracket
        usable = False
    if not usable:
        raise PanelError("server_url",
                         "The model server address must start with http:// or https://")
    return url.strip()


def health_url(server_url):
    url = server_url.rstrip("/")
    for suffix in ("/chat/completions", "/v1"):
        url = url.removesuffix(suffix)
    return url + "/health"


def is_loopback(url):
    """Whether a URL names this computer: localhost or a loopback address."""
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def direct_loopback_environment(server_url, environment):
    """Proxy exceptions that let the client reach a server on this computer directly.

    A system or environment proxy cannot reach this computer's loopback
    address, and the client's HTTP library only skips it for hosts listed in
    no_proxy. The check below skips it too, so both see the same server.
    """
    if not is_loopback(server_url):
        return {}
    listed = environment.get("no_proxy") or environment.get("NO_PROXY") or ""
    hosts = [host.strip() for host in listed.split(",") if host.strip()]
    for host in ("127.0.0.1", "localhost", "::1", urlsplit(server_url).hostname):
        if host not in hosts:
            hosts.append(host)
    value = ",".join(hosts)
    return {"no_proxy": value, "NO_PROXY": value}


def open_url(address, timeout):
    """Open a URL, without any proxy if it is on this computer."""
    if is_loopback(address):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(address, timeout=timeout)
    return urllib.request.urlopen(address, timeout=timeout)


def check_server(server_url):
    """Ask the model server for its mode.

    The result code is "instant" or "reasoning" for a Lumine 2 server,
    "unreachable" without an answer, and "other" for any other answer.
    """
    address = health_url(check_server_url(server_url))
    try:
        with open_url(address, SERVER_CHECK_SECONDS) as response:
            health = json.loads(response.read(MAX_BODY_BYTES))
    except (OSError, ValueError) as exc:
        reason = str(getattr(exc, "reason", None) or exc)
        return {"ok": False, "code": "unreachable", "address": address, "detail": reason,
                "message": f"No answer from {address}. Is the server started?"}
    if not isinstance(health, dict) or not isinstance(health.get("reasoning"), bool):
        return {"ok": False, "code": "other", "address": address,
                "message": f"{address} answered, but not like a Lumine 2 server."}
    mode = "reasoning" if health["reasoning"] else "instant"
    return {"ok": True, "code": mode, "address": address,
            "message": f"Server is ready ({mode} mode)."}


def platform_name():
    return "windows" if sys.platform == "win32" else "linux"


def read_options():
    """Everything the page needs to fill its form and to show itself in the chosen language."""
    games = list_games()
    config, config_error = {"games": {}}, None
    try:
        config = read_config(None, games)
    except ValueError as exc:
        config_error = str(exc)
    entries = []
    for game in games:
        settings = config["games"].get(game, {})
        entries.append({"name": game,
                        "instruction": settings.get("instruction",
                                                    config.get("default_instruction", "")),
                        "process_name": settings.get("process_name", "")})
    session = None
    if platform_name() == "linux":
        wayland = os.environ.get("WAYLAND_DISPLAY") or os.environ.get("XDG_SESSION_TYPE") == "wayland"
        session = "wayland" if wayland else "x11"
    return {"games": entries, "config_error": config_error, "platform": platform_name(),
            "session": session, "defaults": model_settings(),
            "strings": json.loads(STRINGS_PATH.read_text(encoding="utf-8"))}


def list_windows():
    desktop, _ = platform_modules()
    own = os.getpid()
    return [window for window in desktop.list_windows() if window["pid"] != own]


def _number(settings, name, kind, low, high, *, optional=False):
    value = settings.get(name)
    if optional and value in (None, ""):
        return None
    valid = (not isinstance(value, bool) and isinstance(value, (int, float))
             and math.isfinite(value) and low <= value <= high
             and (kind is float or value == int(value)))
    if not valid:
        raise PanelError("range", f"{name} must be a{' whole' if kind is int else ''} number "
                                  f"from {low} to {high}.", field=name, low=low, high=high)
    return kind(value)


def _text(settings, name, limit=200):
    """An optional single-line setting; None when it is left empty."""
    value = settings.get(name)
    if value in (None, ""):
        return None
    if not isinstance(value, str) or len(value) > limit or "\n" in value or "\r" in value:
        raise PanelError("text", f"{name} is too long or not text.", field=name)
    return value.strip() or None


def client_arguments(settings, games):
    """Translate the page's settings into (arguments, environment) for the client.

    Values are joined to their option with '=', so text that starts with a
    dash cannot be read as another option.
    """
    if not isinstance(settings, dict):
        raise PanelError("request", "Expected a JSON object with the run settings.")
    game = settings.get("game")
    if game not in games:
        raise PanelError("game", "Choose a game from the list.")
    instruction = settings.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        raise PanelError("instruction", "Enter an instruction for the model.")
    arguments = [f"--game={game}", f"--instruction={instruction.strip()}"]

    target = settings.get("target")
    if target == "window":
        window = settings.get("window_id")
        if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
            raise PanelError("window", "Choose the game window from the list.")
        arguments.append(f"--window-id={window}")
    elif target == "process":
        process_name = settings.get("process_name")
        if not isinstance(process_name, str) or not process_name.strip():
            raise PanelError("process", "Enter the name of the game's executable.")
        arguments.append(f"--process-name={process_name.strip()}")
    elif target == "manual":
        arguments.append("--manual-focus")
    else:
        raise PanelError("target", "Choose how the game window is found.")

    arguments += [f"--start-delay={_number(settings, 'start_delay', float, 0, 600)}",
                  f"--max-steps={_number(settings, 'max_steps', int, 0, 10_000_000)}",
                  f"--monitor-index={_number(settings, 'monitor_index', int, 1, 16)}"]
    log_name = _text(settings, "log_name")
    if log_name is not None:
        if not LOG_NAME.match(log_name):
            raise PanelError("log_name", "The log file name may only contain letters, digits, "
                                         "dots, dashes and underscores.")
        if not log_name.endswith(".jsonl"):
            log_name += ".jsonl"
        arguments.append(f"--execution-data-path=execution_data/{log_name}")

    # Settings left empty keep the client's own defaults (environment, then .env).
    environment = {"MODEL_API_URL": check_server_url(settings.get("server_url"))}
    timeout = _number(settings, "request_timeout", float, 1, 3600, optional=True)
    max_tokens = _number(settings, "max_tokens", int, 1, 100_000, optional=True)
    for name, value in (("MODEL_NAME", _text(settings, "model_name")),
                        ("MODEL_API_KEY", _text(settings, "api_key", 1000)),
                        ("MODEL_TIMEOUT", timeout), ("MODEL_MAX_TOKENS", max_tokens)):
        if value is not None:
            environment[name] = str(value)
    return arguments, environment


def command_line(arguments, environment, *, powershell=None):
    """The same run as a terminal command, to be run from the client folder.

    The API key is left out: a command gets pasted into chats and scripts.
    """
    shown = {name: value for name, value in environment.items() if name != "MODEL_API_KEY"}
    if os.name == "nt" if powershell is None else powershell:  # as in the documentation
        def quote(text):
            return "'" + text.replace("'", "''") + "'"

        prefix = "".join(f"$env:{name} = {quote(value)}; " for name, value in shown.items())
        return prefix + " ".join([r".\.venv\Scripts\python.exe", "run.py", *map(quote, arguments)])
    prefix = "".join(f"{name}={shlex.quote(value)} " for name, value in shown.items())
    return prefix + shlex.join(["./.venv/bin/python", "run.py", *arguments])


class PanelServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"  # on Windows this would let two panels share a port

    def __init__(self, port, runner):
        super().__init__(("127.0.0.1", port), PanelHandler)
        self.runner = runner
        self.token = secrets.token_urlsafe(24)
        port = self.server_address[1]
        self.hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        self.origins = {f"http://{host}" for host in self.hosts}
        self.url = f"http://127.0.0.1:{port}/?token={self.token}"


class PanelHandler(BaseHTTPRequestHandler):
    server_version = "Lumine2Panel"

    def log_message(self, *arguments):
        """Requests are not logged: the page polls a few times a second."""

    def do_GET(self):
        self._handle({"/": self._page, "/api/options": self._options, "/api/state": self._state,
                      "/api/windows": self._windows})

    def do_POST(self):
        self._handle({"/api/start": self._start, "/api/stop": self._stop,
                      "/api/check-server": self._check_server, "/api/command": self._command,
                      "/api/quit": self._quit})

    def _handle(self, routes):
        try:
            self._answer(routes)
        except ConnectionError:
            # The browser closed the connection (a closed tab, a reload) before
            # the answer was written. That is no error worth a traceback.
            self.close_connection = True

    def _answer(self, routes):
        url = urlsplit(self.path)
        self.query = parse_qs(url.query)
        try:
            self._authorize(url.path)
            route = routes.get(url.path)
            if route is None:
                raise PanelError("not_found", "Not found.", HTTPStatus.NOT_FOUND)
            route()
        except PanelError as exc:
            self._send_json({"error": str(exc), "code": exc.code, "details": exc.details},
                            exc.status)
        except ConnectionError:
            raise
        except Exception as exc:  # report instead of dropping the connection
            self._send_json({"error": f"{type(exc).__name__}: {exc}", "code": "internal",
                             "details": {}}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _authorize(self, path):
        # A page of another website can make this browser send requests here.
        # It cannot set the Host or Origin headers, and it cannot read the token.
        if self.headers.get("Host") not in self.server.hosts:
            raise PanelError("host", "This address is not the control panel's.",
                             HTTPStatus.FORBIDDEN)
        origin = self.headers.get("Origin")
        if origin is not None and origin not in self.server.origins:
            raise PanelError("origin", "Requests from other sites are refused.",
                             HTTPStatus.FORBIDDEN)
        token = (self.query.get("token", [""])[0] if path == "/"
                 else self.headers.get("X-Lumine-Token", ""))
        if not hmac.compare_digest(token.encode(), self.server.token.encode()):
            raise PanelError("token", "Open the control panel with the address printed in its "
                                      "terminal; it carries this session's access token.",
                             HTTPStatus.FORBIDDEN)

    def _body(self):
        if self.headers.get_content_type() != "application/json":
            raise PanelError("request", "Expected a JSON request.",
                             HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise PanelError("request", "Expected a JSON request.") from None
        if not 0 <= length <= MAX_BODY_BYTES:
            raise PanelError("request", "The request is too large.",
                             HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            raise PanelError("request", "Expected a JSON request.") from None
        if not isinstance(body, dict):
            raise PanelError("request", "Expected a JSON object.")
        return body

    def _send(self, body, content_type, status=HTTPStatus.OK, headers=()):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in headers:
            self.send_header(name, value)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload, status=HTTPStatus.OK):
        self._send(json.dumps(payload).encode(), "application/json", status)

    def _page(self):
        # The page is one file with inline style and script, and loads nothing else.
        policy = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                  "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; "
                  "frame-ancestors 'none'")
        self._send(PAGE_PATH.read_bytes(), "text/html; charset=utf-8",
                   headers=[("Content-Security-Policy", policy)])

    def _options(self):
        self._send_json(read_options())

    def _state(self):
        try:
            after = max(0, int(self.query.get("after", ["0"])[0]))
        except ValueError:
            after = 0
        self._send_json(self.server.runner.snapshot(after))

    def _windows(self):
        try:
            self._send_json({"windows": list_windows()})
        except RuntimeError as exc:
            self._send_json({"windows": [], "error": str(exc)})

    def _start(self):
        settings = self._body()
        arguments, environment = client_arguments(settings, list_games())
        self.server.runner.start(arguments, environment, settings["game"])
        self._send_json(self.server.runner.snapshot())

    def _stop(self):
        self.server.runner.stop()
        self._send_json(self.server.runner.snapshot())

    def _check_server(self):
        self._send_json(check_server(self._body().get("server_url")))

    def _command(self):
        self._send_json({"command": command_line(*client_arguments(self._body(), list_games()))})

    def _quit(self):
        self._send_json({})
        # shutdown() waits for serve_forever(), which is waiting for this request.
        threading.Thread(target=self.server.shutdown, daemon=True).start()


def open_server(port, runner):
    try:
        return PanelServer(port, runner)
    except OSError:
        if not port:
            raise
        print(f"Port {port} is in use; using another free port.", flush=True)
        return PanelServer(0, runner)


def windows_browser_paths(environment):
    """Where Edge and Chrome are installed on Windows, outside PATH."""
    roots = (environment.get(name) for name in ("ProgramFiles(x86)", "ProgramFiles", "LocalAppData"))
    for root in filter(None, roots):
        for relative in (("Microsoft", "Edge", "Application", "msedge.exe"),
                         ("Google", "Chrome", "Application", "chrome.exe")):
            yield Path(root, *relative)


def app_browser():
    """A Chromium-family browser, which can show the panel in a window of its own."""
    for name in APP_BROWSERS:
        path = shutil.which(name)
        if path:
            return path
    if os.name == "nt":
        for candidate in windows_browser_paths(os.environ):
            if candidate.is_file():
                return str(candidate)
    return None


def open_panel(url, *, app_window=True):
    """Show the panel: in a window of its own where possible, else in the default browser.

    Returns "window", "tab", or None if nothing could be opened.
    """
    browser = app_browser() if app_window else None
    if browser:
        try:
            process = subprocess.Popen([browser, f"--app={url}"], stdin=subprocess.DEVNULL,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       **own_process_group())
        except OSError:
            pass
        else:
            # The launcher often exits at once, handing over to a running
            # browser; collect it so that it does not linger as a zombie.
            threading.Thread(target=process.wait, name="panel-browser", daemon=True).start()
            return "window"
    return "tab" if webbrowser.open(url) else None


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Open the Lumine 2 control panel: choose the game and its window, then "
                    "start and stop the client. Press Ctrl+C to close the panel.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help="Local port (default: %(default)s; 0 picks a free one)")
    parser.add_argument("--browser-tab", action="store_true",
                        help="Open the panel in the default browser instead of a window of its own")
    parser.add_argument("--no-browser", action="store_true",
                        help="Print the panel address without opening it")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    try:
        platform_modules()
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")

    runner = ClientRunner()
    server = open_server(args.port, runner)
    # Closing the terminal or ending the session must stop a running client too.
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _interrupt)
    print(f"Control panel: {server.url}", flush=True)
    print("Press Ctrl+C here to close the panel; a running client is stopped first.", flush=True)
    serve(server, open_with=None if args.no_browser else "tab" if args.browser_tab else "window")


def serve(server, *, open_with=None):
    """Answer requests until Ctrl+C or the page's close button, then stop the client."""
    try:
        if open_with and open_panel(server.url, app_window=open_with == "window") is None:
            print("No browser could be opened; open the address above yourself.", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        print("Closing the control panel.", flush=True)
        server.runner.close()
        server.server_close()


if __name__ == "__main__":
    main()
