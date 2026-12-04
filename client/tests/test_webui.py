"""Control panel tests: access checks, settings, translations and the client process.

The client itself is replaced by a small script that reports how it was
started and runs until its standard input closes, which is how the panel stops
the real client on Windows and Linux alike. Rendering the page in a browser is
not covered here, and nothing in this file runs a game.
"""

from contextlib import redirect_stdout
import ctypes
import email
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lumine2_client import cli, config, webui

# Stands in for the client: reports how it was started, then "plays" until its input closes.
FAKE_CLIENT = '''
import json, os, sys, threading, time
names = ("MODEL_API_URL", "MODEL_NAME", "MODEL_API_KEY", "MODEL_TIMEOUT", "MODEL_MAX_TOKENS")
print(json.dumps({"arguments": sys.argv[1:], "cwd": os.getcwd(), "pid": os.getpid(),
                  "environment": {name: os.environ[name] for name in names if name in os.environ},
                  "proxy_exceptions": [os.environ.get("no_proxy"), os.environ.get("NO_PROXY")],
                  "session": os.getsid(0) if hasattr(os, "getsid") else None}), flush=True)
if os.environ.get("FAKE_FAIL"):
    print("RuntimeError: Window 0x2a is not open; select the game window again", flush=True)
    sys.exit(3)
stopped = threading.Event()

def watch():
    sys.stdin.read()  # returns once the panel closes its end
    stopped.set()

if not os.environ.get("FAKE_IGNORE_STOP"):
    threading.Thread(target=watch, daemon=True).start()
quiet = os.environ.get("FAKE_QUIET")
if not quiet:
    print("Model ready; focusing game window 0x2a00007 in 3s.", flush=True)
step = 0
while not stopped.wait(0.02):
    step += 1
    if not quiet:
        print(f"[2026-12-03T01:00:00.000+01:00] Step: {step}, reasoning=False, status=executed, "
              "Thought: , Action: []", flush=True)
if os.environ.get("FAKE_MARKER"):
    open(os.environ["FAKE_MARKER"], "w").close()
print("Stopped. Model-controlled keys and mouse buttons released.", flush=True)
'''

SETTINGS = {"game": "cyberpunk_2077_en", "instruction": "Progress through the main storyline",
            "target": "window", "window_id": 0x2A00007, "process_name": "",
            "server_url": "http://127.0.0.1:8000", "start_delay": 3, "max_steps": 0,
            "monitor_index": 1}
STRINGS = json.loads(webui.STRINGS_PATH.read_text(encoding="utf-8"))
PAGE = webui.PAGE_PATH.read_text(encoding="utf-8")


def wait_for(condition, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError("Condition was not met in time")


class RunnerCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.script = Path(self.tmp.name) / "fake_client.py"
        self.script.write_text(FAKE_CLIENT)
        self.runner = webui.ClientRunner([sys.executable, str(self.script)], cwd=self.tmp.name,
                                         stop_grace=0.4, terminate_grace=0.4)
        self.addCleanup(self.runner.close)

    def started(self):
        """The fake client's report of how it was started."""
        return json.loads(wait_for(lambda: self.runner.snapshot()["lines"])[0])

    def wait_until_idle(self):
        wait_for(lambda: self.runner.snapshot()["exit_code"] is not None)
        return self.runner.snapshot()


class RunnerTests(RunnerCase):
    def test_stop_closes_the_clients_input_and_it_releases_its_inputs(self):
        before = time.time()
        self.runner.start(["--game=demo"], {"MODEL_API_URL": "http://server:8000"}, "demo")
        report = self.started()
        self.assertEqual(report["arguments"], ["--game=demo"])
        self.assertEqual(report["environment"], {"MODEL_API_URL": "http://server:8000"})
        self.assertEqual(os.path.realpath(report["cwd"]), os.path.realpath(self.tmp.name))
        if report["session"] is not None:
            # Its own session: Ctrl+C in the panel's terminal does not reach it as well.
            self.assertNotEqual(report["session"], os.getsid(0))
        running = wait_for(lambda: (state := self.runner.snapshot())["steps"] >= 3 and state)
        self.assertEqual((running["status"], running["game"]), ("running", "demo"))
        # The page shows the client's latest message, not its per-step lines.
        self.assertEqual(running["message"], "Model ready; focusing game window 0x2a00007 in 3s.")
        self.assertGreaterEqual(running["started_at"], before)
        self.assertIsNone(running["ended_at"])
        self.runner.stop()
        self.runner.stop()  # a second request changes nothing
        state = self.wait_until_idle()
        self.assertEqual((state["status"], state["exit_code"]), ("idle", 0))
        self.assertEqual(state["lines"][-2:], [
            "Stopped. Model-controlled keys and mouse buttons released.", "The client has stopped."])
        self.assertEqual(state["message"], "Stopped. Model-controlled keys and mouse buttons released.")
        self.assertGreaterEqual(state["ended_at"], state["started_at"])

    def test_a_local_server_is_exempt_from_proxies_for_the_client_too(self):
        local = "127.0.0.1,localhost,::1"
        for listed, server, expected in (
                ("", "http://127.0.0.1:8000/v1/chat/completions", [local, local]),
                ("corp.example, localhost", "http://[::1]:8000",
                 ["corp.example,localhost,127.0.0.1,::1"] * 2),
                ("corp.example", "http://127.0.0.5:8000",
                 [f"corp.example,{local},127.0.0.5"] * 2),
                # Another machine keeps whatever the operator configured.
                ("corp.example", "http://192.168.1.10:8000", ["corp.example", "CORP.EXAMPLE"])):
            with patch.dict(os.environ, {"no_proxy": listed, "NO_PROXY": listed.upper(),
                                         "FAKE_FAIL": "1"}):
                self.runner.start([], {"MODEL_API_URL": server}, "demo")
                self.wait_until_idle()
            self.assertEqual(self.started()["proxy_exceptions"], expected, server)

    def test_a_client_whose_output_cannot_be_read_is_not_left_running(self):
        started = []
        popen = subprocess.Popen

        def record(*arguments, **options):
            started.append(popen(*arguments, **options))
            return started[-1]

        with patch.object(webui.subprocess, "Popen", record), \
                patch.object(threading.Thread, "start", side_effect=RuntimeError("no threads")):
            with self.assertRaisesRegex(RuntimeError, "no threads"):
                self.runner.start([], {}, "demo")
        self.assertIsNotNone(started[0].returncode)  # killed and reaped
        self.assertTrue(started[0].stdout.closed and started[0].stdin.closed)
        state = self.runner.snapshot()
        self.assertEqual((state["status"], state["run"]), ("idle", 0))
        self.runner.start([], {}, "demo")  # the panel still works afterwards
        self.started()

    def test_only_one_client_runs_at_a_time(self):
        self.runner.start([], {}, "demo")
        with self.assertRaises(webui.PanelError) as refused:
            self.runner.start([], {}, "demo")
        self.assertEqual((refused.exception.status, refused.exception.code), (409, "busy"))

    def test_a_client_that_does_not_stop_is_forced_to(self):
        with patch.dict(os.environ, {"FAKE_IGNORE_STOP": "1"}):
            self.runner.start([], {}, "demo")
        wait_for(lambda: self.runner.snapshot()["steps"] > 2)
        self.runner.stop()
        self.assertEqual(self.runner.snapshot()["status"], "stopping")
        state = self.wait_until_idle()
        self.assertEqual(state["status"], "idle")
        self.assertNotEqual(state["exit_code"], 0)
        self.assertRegex(state["lines"][-1], r"ended with an error \(exit code -?\d+\)")

    def test_a_failed_run_reports_its_exit_code_and_last_message(self):
        with patch.dict(os.environ, {"FAKE_FAIL": "1"}):
            self.runner.start([], {}, "demo")
        state = self.wait_until_idle()
        self.assertEqual(state["exit_code"], 3)
        self.assertEqual(state["lines"][-1], "The client ended with an error (exit code 3).")
        self.assertEqual(state["message"],
                         "RuntimeError: Window 0x2a is not open; select the game window again")

    def test_a_new_run_starts_a_fresh_log_and_lines_are_served_incrementally(self):
        with patch.dict(os.environ, {"FAKE_FAIL": "1"}):
            self.runner.start([], {}, "first")
            first = self.wait_until_idle()
            self.runner.start([], {}, "second")
            second = self.wait_until_idle()
        self.assertEqual((first["run"], second["run"], second["game"]), (1, 2, "second"))
        self.assertEqual(len(second["lines"]), 3)  # only the second run: report, error, outcome
        newer = self.runner.snapshot(after=second["next_line"] - 1)
        self.assertEqual(newer["lines"], second["lines"][-1:])
        self.assertEqual(self.runner.snapshot(after=second["next_line"])["lines"], [])

    @unittest.skipUnless(os.name == "posix", "Checks the process table the POSIX way")
    def test_the_client_stops_by_itself_when_the_panel_dies(self):
        marker = Path(self.tmp.name) / "stopped-by-closed-input"
        panel = Path(self.tmp.name) / "panel.py"
        panel.write_text(f'''
import os, sys, time
sys.path.insert(0, {str(ROOT)!r})
from lumine2_client import webui
runner = webui.ClientRunner([sys.executable, {str(self.script)!r}], cwd={self.tmp.name!r})
runner.start([], {{}}, "demo")
while not runner.snapshot()["lines"]:
    time.sleep(0.02)
os._exit(1)  # no cleanup at all, like a crash or a kill
''')
        environment = {**os.environ, "FAKE_QUIET": "1", "FAKE_MARKER": str(marker),
                       "PYTHONPATH": os.pathsep.join(sys.path)}
        self.assertEqual(subprocess.run([sys.executable, str(panel)], env=environment,
                                        timeout=30).returncode, 1)
        wait_for(marker.exists)


class ClientStopOptionTests(unittest.TestCase):
    def test_the_client_stops_when_its_input_ends(self):
        read_fd, write_fd = os.pipe()
        self.addCleanup(os.close, read_fd)
        stop = threading.Event()
        cli.stop_when_closed(read_fd, stop)
        os.write(write_fd, b"anything written is ignored\n")
        self.assertFalse(stop.wait(0.2))
        os.close(write_fd)
        self.assertTrue(stop.wait(5))

    def test_a_client_that_ends_on_its_own_exits_cleanly_while_its_input_is_still_open(self):
        # With a step limit, or after an error, the client ends before the panel
        # closes its input. The waiting thread must not break interpreter shutdown.
        program = ("import sys, threading, time; from lumine2_client import cli; "
                   "args = cli.parse_args(['--game', 'x', '--stop-on-stdin-close']); "
                   "cli.stop_when_closed(args.stop_descriptor, threading.Event()); "
                   "time.sleep(0.3); print('done')")
        client = subprocess.Popen([sys.executable, "-c", program], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                  env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
        self.addCleanup(client.stdin.close)
        self.addCleanup(client.stdout.close)
        self.addCleanup(client.stderr.close)
        self.assertEqual(client.wait(timeout=30), 0, client.stderr.read())
        self.assertEqual(client.stdout.read().strip(), "done")

    def test_the_option_needs_a_game_because_nobody_can_be_asked(self):
        self.assertTrue(cli.parse_args(["--game", "x", "--stop-on-stdin-close"]).stop_on_stdin_close)
        self.assertFalse(cli.parse_args(["--game", "x"]).stop_on_stdin_close)
        with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            cli.parse_args(["--stop-on-stdin-close"])

    def test_the_panel_starts_the_client_with_that_option(self):
        self.assertEqual(webui.ClientRunner()._command[1:],
                         ["-u", "-m", "lumine2_client", "--stop-on-stdin-close"])


class ArgumentTests(unittest.TestCase):
    """What the panel sends is what the command-line client accepts."""

    def setUp(self):
        self.games = cli.list_games()

    def parse(self, **changes):
        arguments, environment = webui.client_arguments({**SETTINGS, **changes}, self.games)
        args = cli.parse_args(["--stop-on-stdin-close", *arguments])
        config.apply_config(args, self.games)
        return args, environment

    def refused(self, **changes):
        with self.assertRaises(webui.PanelError) as refused:
            webui.client_arguments({**SETTINGS, **changes}, self.games)
        return refused.exception

    def test_a_picked_window_overrides_the_configured_process_name(self):
        args, environment = self.parse()
        self.assertEqual((args.window_id, args.process_name, args.manual_focus),
                         (0x2A00007, None, False))
        self.assertEqual((args.game, args.start_delay, args.max_steps, args.monitor_index),
                         ("cyberpunk_2077_en", 3, 0, 1))
        self.assertIsNone(args.execution_data_path)
        self.assertEqual(environment, {"MODEL_API_URL": "http://127.0.0.1:8000"})

    def test_a_process_name_or_manual_focus_can_be_chosen_instead(self):
        args, _ = self.parse(target="process", process_name=" Game.exe ")
        self.assertEqual((args.window_id, args.process_name), (None, "Game.exe"))
        args, _ = self.parse(target="manual")
        self.assertEqual((args.window_id, args.process_name, args.manual_focus), (None, None, True))

    def test_model_options_and_log_name_are_passed_only_when_set(self):
        args, environment = self.parse(model_name=" Lumine2-EN ", api_key="secret", request_timeout=30,
                                       max_tokens=256, log_name="cyberpunk_run1")
        self.assertEqual(environment, {"MODEL_API_URL": "http://127.0.0.1:8000",
                                       "MODEL_NAME": "Lumine2-EN", "MODEL_API_KEY": "secret",
                                       "MODEL_TIMEOUT": "30.0", "MODEL_MAX_TOKENS": "256"})
        self.assertEqual(args.execution_data_path, Path("execution_data/cyberpunk_run1.jsonl"))
        args, environment = self.parse(model_name="", api_key=None, request_timeout=None,
                                       max_tokens="", log_name="run.jsonl")
        self.assertEqual(list(environment), ["MODEL_API_URL"])  # the client's own defaults apply
        self.assertEqual(args.execution_data_path, Path("execution_data/run.jsonl"))

    def test_the_command_line_takes_one_way_to_find_the_window(self):
        self.assertEqual(cli.parse_args(["--window-id", "0x2a"]).window_id, 42)
        with patch("sys.stderr", io.StringIO()):
            for arguments in (["--window-id", "7", "--process-name", "Game.exe"],
                              ["--manual-focus", "--window-id", "7"],
                              ["--window-id", "window"], ["--window-id", "0"]):
                with self.assertRaises(SystemExit):
                    cli.parse_args(arguments)
        args = cli.parse_args(["--game", "cyberpunk_2077_en"])
        config.apply_config(args, self.games)
        self.assertEqual(args.process_name, "Cyberpunk2077.exe")  # the default is unchanged

    def test_text_that_looks_like_an_option_stays_text(self):
        args, _ = self.parse(instruction="--config=/etc/passwd", target="process",
                             process_name="--manual-focus")
        self.assertEqual(args.instruction, "--config=/etc/passwd")
        self.assertEqual(args.process_name, "--manual-focus")
        self.assertIsNone(args.config)
        self.assertFalse(args.manual_focus)

    def test_incomplete_or_invalid_settings_are_refused_with_a_code_the_page_can_translate(self):
        cases = [({"game": "no_such_game"}, "game"), ({"instruction": "  "}, "instruction"),
                 ({"target": "window", "window_id": None}, "window"),
                 ({"target": "window", "window_id": True}, "window"),
                 ({"target": "process", "process_name": ""}, "process"),
                 ({"target": "elsewhere"}, "target"),
                 ({"start_delay": -1}, "range"), ({"start_delay": "soon"}, "range"),
                 ({"start_delay": None}, "range"), ({"max_steps": 1.5}, "range"),
                 ({"monitor_index": 0}, "range"), ({"request_timeout": 0}, "range"),
                 ({"max_tokens": 0.5}, "range"), ({"server_url": "file:///etc/passwd"}, "server_url"),
                 ({"server_url": None}, "server_url"), ({"model_name": ["x"]}, "text"),
                 ({"model_name": "two\nlines"}, "text"), ({"api_key": "k" * 1001}, "text"),
                 ({"log_name": "../outside"}, "log_name"), ({"log_name": "a/b"}, "log_name"),
                 ({"log_name": "C:\\\\run"}, "log_name"), ({"log_name": ".hidden"}, "log_name")]
        for changes, code in cases:
            with self.subTest(changes=changes):
                error = self.refused(**changes)
                self.assertEqual(error.code, code)
                self.assertIn(f"error.{code}", STRINGS["en"])
        error = self.refused(max_steps=-1)
        self.assertEqual(error.details, {"field": "max_steps", "low": 0, "high": 10_000_000})
        with self.assertRaises(webui.PanelError):
            webui.client_arguments(["--game"], self.games)

    def test_health_address_follows_the_client_rules(self):
        for address in ("http://host:8000", "http://host:8000/", "http://host:8000/v1",
                        "http://host:8000/v1/chat/completions"):
            self.assertEqual(webui.health_url(address), "http://host:8000/health")
        self.assertEqual(webui.health_url("https://host/lumine/v1"), "https://host/lumine/health")

    def test_command_line_reproduces_the_run_without_the_api_key(self):
        settings = {**SETTINGS, "instruction": "Don't stop; find $HOME", "api_key": "secret",
                    "model_name": "Lumine2-EN"}
        arguments, environment = webui.client_arguments(settings, self.games)
        command = webui.command_line(arguments, environment, powershell=False)
        self.assertNotIn("secret", command)
        words = shlex.split(command)
        self.assertEqual(words[:4], ["MODEL_API_URL=http://127.0.0.1:8000", "MODEL_NAME=Lumine2-EN",
                                     "./.venv/bin/python", "run.py"])
        self.assertEqual(words[4:], arguments)
        self.assertEqual(cli.parse_args(words[4:]).instruction, "Don't stop; find $HOME")
        command = webui.command_line(arguments, environment, powershell=True)
        self.assertNotIn("secret", command)
        self.assertTrue(command.startswith("$env:MODEL_API_URL = 'http://127.0.0.1:8000'; "
                                           "$env:MODEL_NAME = 'Lumine2-EN'; "
                                           ".\\.venv\\Scripts\\python.exe run.py '--game="))
        self.assertIn("'--instruction=Don''t stop; find $HOME'", command)  # PowerShell quoting


class LoopbackTests(unittest.TestCase):
    def test_this_computer_is_recognized_in_every_spelling(self):
        for url in ("http://127.0.0.1:8000", "http://localhost:8000/v1", "http://LOCALHOST",
                    "http://[::1]:8000", "http://127.8.9.10", "https://app.localhost:1/x"):
            self.assertTrue(webui.is_loopback(url), url)
        for url in ("http://192.168.1.10:8000", "http://localhost.example", "http://example.com",
                    "http://127.0.0.1.example:8000", "http://[::2]", "http://0.0.0.0:8000",
                    "http://[::1", "not a url", ""):
            self.assertFalse(webui.is_loopback(url), url)

    def test_proxy_exceptions_are_extended_not_replaced(self):
        self.assertEqual(webui.direct_loopback_environment("http://example.com", {}), {})
        self.assertEqual(
            webui.direct_loopback_environment("http://localhost:8000", {"NO_PROXY": "a.example"}),
            {"no_proxy": "a.example,127.0.0.1,localhost,::1",
             "NO_PROXY": "a.example,127.0.0.1,localhost,::1"})
        # The lower-case spelling is the one HTTP libraries read first.
        self.assertEqual(
            webui.direct_loopback_environment(
                "http://127.0.0.1", {"no_proxy": "b.example", "NO_PROXY": "a.example"})["no_proxy"],
            "b.example,127.0.0.1,localhost,::1")


class TranslationTests(unittest.TestCase):
    def test_every_language_has_every_text_with_the_same_placeholders(self):
        english = STRINGS["en"]
        self.assertGreaterEqual(len(STRINGS), 2)
        for code, table in STRINGS.items():
            with self.subTest(language=code):
                self.assertEqual(set(table), set(english))
                self.assertTrue(table["_name"].strip())
                for key, text in table.items():
                    self.assertTrue(text.strip(), key)
                    self.assertEqual(sorted(re.findall(r"\{\w+\}", text)),
                                     sorted(re.findall(r"\{\w+\}", english[key])), key)

    def test_every_text_the_page_asks_for_exists(self):
        english = STRINGS["en"]
        asked = set(re.findall(r'data-i18n(?:-aria)?="([^"]+)"', PAGE))
        script = PAGE[PAGE.index('"use strict"'):]
        asked |= set(re.findall(r'"([a-z]+(?:\.[a-z_]+)+)"', script))
        self.assertGreater(len(asked), 50)
        self.assertEqual(asked - set(english), set())
        # Keys the page builds from a status, a server answer or an error code.
        for status in ("loading", "ready", "running", "stopping", "stopped", "failed", "closed"):
            self.assertIn(f"state.{status}", english)
            if status != "loading":
                self.assertIn(f"state.{status}.detail", english)
        for code in ("instant", "reasoning", "unreachable", "other"):
            self.assertIn(f"server.{code}", english)
        for platform in ("linux", "windows"):
            self.assertIn(f"window.hint.{platform}", english)
        for choice in re.findall(r'data-theme-choice="(\w+)"', PAGE):
            self.assertIn(f"theme.{choice}", english)

    def test_every_text_is_used(self):
        built = ("state.", "server.instant", "server.reasoning", "server.unreachable", "server.other",
                 "error.", "window.hint.", "theme.", "_name")
        unused = [key for key in STRINGS["en"]
                  if not key.startswith(built) and f'"{key}"' not in PAGE]
        self.assertEqual(unused, [])


class HealthHandler(BaseHTTPRequestHandler):
    reply = {"reasoning": False, "force_thinking_steps": -1}

    def log_message(self, *arguments):
        pass

    def do_GET(self):
        body = json.dumps(self.reply).encode()
        self.send_response(200 if self.path == "/health" else 404)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class PanelTests(RunnerCase):
    def setUp(self):
        super().setUp()
        self.server = webui.PanelServer(0, self.runner)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.serve, daemon=True)
        self.thread.start()
        self.addCleanup(self.shut_down)

    def serve(self):
        with redirect_stdout(io.StringIO()):
            webui.serve(self.server)

    def shut_down(self):
        if self.thread.is_alive():
            self.server.shutdown()
            self.thread.join(timeout=10)

    def request(self, path, body=None, *, token=True, headers=None):
        """Return (status, parsed JSON or page text, response headers)."""
        headers = dict(headers or {})
        if token:
            headers.setdefault("X-Lumine-Token", self.server.token)
        data = None
        if body is not None:
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            headers.setdefault("Content-Type", "application/json")
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data,
                                         headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                status, text, reply_headers = response.status, response.read().decode(), response.headers
        except urllib.error.HTTPError as error:
            status, text, reply_headers = error.code, error.read().decode(), error.headers
        if reply_headers.get_content_type() == "application/json":
            return status, json.loads(text), reply_headers
        return status, text, reply_headers

    def test_every_request_needs_the_session_token(self):
        self.assertEqual(self.request("/", token=False)[0], 403)
        self.assertEqual(self.request("/?token=guess", token=False)[0], 403)
        status, reply, _ = self.request("/api/options", token=False)
        self.assertEqual((status, reply["code"]), (403, "token"))
        self.assertIn("access token", reply["error"])
        self.assertEqual(self.request("/api/start", SETTINGS, token=False)[0], 403)
        self.assertEqual(self.request("/api/start", SETTINGS,
                                      headers={"X-Lumine-Token": "guess"})[0], 403)
        # The token in the address opens the page only; the API wants the header.
        self.assertEqual(self.request(f"/api/state?token={self.server.token}", token=False)[0], 403)
        self.assertEqual(self.runner.run, 0)

    def test_requests_for_another_host_or_from_another_site_are_refused(self):
        # DNS rebinding: a foreign name that resolves to 127.0.0.1.
        self.assertEqual(self.request("/api/options", headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(self.request("/api/options",
                                      headers={"Host": f"evil.example:{self.port}"})[0], 403)
        # Cross-site request from a page in the same browser.
        for origin in ("https://evil.example", "null", f"http://evil.example:{self.port}",
                       # Close to the panel's own origin, but not it.
                       f"127.0.0.1:{self.port}", f"localhost:{self.port}",
                       f"https://127.0.0.1:{self.port}", f"http://127.0.0.1:{self.port}/",
                       f"http://127.0.0.1:{self.port}.evil.example", "http://127.0.0.1", ""):
            status, reply, _ = self.request("/api/start", SETTINGS, headers={"Origin": origin})
            self.assertEqual((status, reply["code"]), (403, "origin"), origin)
        self.assertEqual(self.runner.run, 0)
        for host in (f"127.0.0.1:{self.port}", f"localhost:{self.port}"):
            status, _, _ = self.request("/api/state", headers={"Host": host,
                                                               "Origin": f"http://{host}"})
            self.assertEqual(status, 200)

    def test_page_is_self_contained(self):
        status, page, headers = self.request(f"/?token={self.server.token}", token=False)
        self.assertEqual(status, 200)
        self.assertEqual(headers.get_content_type(), "text/html")
        self.assertIn("default-src 'none'", headers["Content-Security-Policy"])
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(page, PAGE)
        self.assertIsNone(re.search(r"""(src|href)\s*=\s*["']?(https?:)?//""", page))
        self.assertNotIn("url(", page)  # no fonts or images fetched from anywhere
        self.assertNotIn("innerHTML", page)  # window titles and output are inserted as text
        # Saved settings never become part of a selector; restore() checks their kind.
        self.assertIsNone(re.search(r"querySelector(All)?\([^)\n]*saved\.", page))
        self.assertIn("TARGETS.includes(stored.target)", page)

    def test_options_offer_games_defaults_and_translations(self):
        environment = {"MODEL_API_URL": "http://10.0.0.5:9000/v1/chat/completions",
                       "MODEL_NAME": "Lumine2-EN", "MODEL_API_KEY": "secret",
                       "WAYLAND_DISPLAY": "wayland-0"}
        with patch.dict(os.environ, environment), patch.object(webui.sys, "platform", "linux"):
            status, options, _ = self.request("/api/options")
        self.assertEqual(status, 200)
        self.assertEqual([game["name"] for game in options["games"]], cli.list_games())
        game = next(game for game in options["games"] if game["name"] == "cyberpunk_2077_en")
        self.assertEqual(game, {"name": "cyberpunk_2077_en", "process_name": "Cyberpunk2077.exe",
                                "instruction": "Progress through the main storyline"})
        self.assertEqual(options["defaults"], {
            "server_url": "http://10.0.0.5:9000", "model_name": "Lumine2-EN",
            "request_timeout": "60", "max_tokens": "512", "api_key_set": True})  # never the key
        self.assertNotIn("secret", json.dumps(options))
        self.assertEqual((options["platform"], options["session"], options["config_error"]),
                         ("linux", "wayland", None))
        self.assertEqual(options["strings"], STRINGS)
        with patch.object(webui.sys, "platform", "win32"):
            options = self.request("/api/options")[1]
        self.assertEqual((options["platform"], options["session"]), ("windows", None))

    def test_a_broken_config_is_reported_on_the_page_instead_of_failing(self):
        with patch.object(webui, "read_config", side_effect=ValueError("config.json is not valid JSON")):
            status, options, _ = self.request("/api/options")
        self.assertEqual(status, 200)
        self.assertEqual(options["config_error"], "config.json is not valid JSON")
        self.assertEqual([game["name"] for game in options["games"]], cli.list_games())

    def test_start_and_stop_through_the_page(self):
        status, state, _ = self.request("/api/start", {**SETTINGS, "api_key": "secret"})
        self.assertEqual((status, state["status"], state["game"]), (200, "running", SETTINGS["game"]))
        report = self.started()
        self.assertEqual(report["arguments"], [
            "--game=cyberpunk_2077_en", "--instruction=Progress through the main storyline",
            f"--window-id={0x2A00007}", "--start-delay=3.0", "--max-steps=0", "--monitor-index=1"])
        self.assertEqual(report["environment"], {"MODEL_API_URL": "http://127.0.0.1:8000",
                                                 "MODEL_API_KEY": "secret"})
        status, reply, _ = self.request("/api/start", SETTINGS)
        self.assertEqual((status, reply["code"]), (409, "busy"))
        seen = wait_for(lambda: (state := self.request("/api/state?after=0")[1])["steps"] and state)
        self.assertEqual(self.request("/api/stop", {})[0], 200)
        self.wait_until_idle()
        final = self.request(f"/api/state?after={seen['next_line']}")[1]
        self.assertEqual((final["status"], final["exit_code"]), ("idle", 0))
        self.assertEqual(final["lines"][-1], "The client has stopped.")
        self.assertNotIn(seen["lines"][0], final["lines"])  # only lines the page has not seen

    def test_invalid_requests_start_nothing(self):
        status, reply, _ = self.request("/api/start", {**SETTINGS, "instruction": ""})
        self.assertEqual((status, reply["code"], reply["error"]),
                         (400, "instruction", "Enter an instruction for the model."))
        status, reply, _ = self.request("/api/start", {**SETTINGS, "monitor_index": 99})
        self.assertEqual((status, reply["code"], reply["details"]),
                         (400, "range", {"field": "monitor_index", "low": 1, "high": 16}))
        self.assertEqual(self.request("/api/start", b"{not json")[0], 400)
        self.assertEqual(self.request("/api/start", b"game=x",
                                      headers={"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.request("/api/start", b"x" * (webui.MAX_BODY_BYTES + 1))[0], 413)
        self.assertEqual(self.request("/api/unknown")[0], 404)
        self.assertEqual(self.runner.run, 0)

    def test_command_is_built_from_the_same_settings_without_starting_anything(self):
        status, reply, _ = self.request("/api/command", {**SETTINGS, "target": "manual"})
        self.assertEqual(status, 200)
        self.assertIn("run.py", reply["command"])
        self.assertIn("--manual-focus", reply["command"])
        self.assertEqual(self.request("/api/command", {**SETTINGS, "game": "x"})[1]["code"], "game")
        self.assertEqual(self.runner.run, 0)

    def test_server_check_tells_a_lumine_server_from_anything_else(self):
        health = ThreadingHTTPServer(("127.0.0.1", 0), HealthHandler)
        threading.Thread(target=health.serve_forever, daemon=True).start()
        self.addCleanup(health.server_close)
        self.addCleanup(health.shutdown)
        address = f"http://127.0.0.1:{health.server_address[1]}"
        reply = self.request("/api/check-server", {"server_url": address + "/v1/chat/completions"})[1]
        self.assertEqual(reply, {"ok": True, "code": "instant", "address": address + "/health",
                                 "message": "Server is ready (instant mode)."})
        with patch.object(HealthHandler, "reply", {"reasoning": True}):
            self.assertEqual(self.request("/api/check-server", {"server_url": address})[1]["code"],
                             "reasoning")
        with patch.object(HealthHandler, "reply", {"status": "ok"}):
            reply = self.request("/api/check-server", {"server_url": address})[1]
        self.assertEqual((reply["ok"], reply["code"]), (False, "other"))
        health.shutdown()
        health.server_close()
        reply = self.request("/api/check-server", {"server_url": address})[1]
        self.assertEqual((reply["ok"], reply["code"]), (False, "unreachable"))
        for address in ("file:///etc/passwd", "127.0.0.1:8000", "http://", "http://:8000",
                        "http://[::1", "http://server:port", "http://server:99999", 5, None):
            status, reply, _ = self.request("/api/check-server", {"server_url": address})
            self.assertEqual((status, reply["code"]), (400, "server_url"), address)
            status, reply, _ = self.request("/api/start", {**SETTINGS, "server_url": address})
            self.assertEqual((status, reply["code"]), (400, "server_url"), address)
        self.assertEqual(self.runner.run, 0)

    def test_a_local_server_is_checked_without_the_system_proxy(self):
        health = ThreadingHTTPServer(("127.0.0.1", 0), HealthHandler)
        threading.Thread(target=health.serve_forever, daemon=True).start()
        self.addCleanup(health.server_close)
        self.addCleanup(health.shutdown)
        port = health.server_address[1]
        # A proxy that cannot be reached: any request sent through it fails.
        proxy = {"http_proxy": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9",
                 "no_proxy": "", "NO_PROXY": ""}
        with patch.dict(os.environ, proxy):
            for host in ("127.0.0.1", "localhost"):
                self.assertTrue(webui.check_server(f"http://{host}:{port}")["ok"], host)
            # Another machine is still asked through the proxy.
            reply = webui.check_server("http://lumine-server.example:8000")
        self.assertEqual((reply["ok"], reply["code"]), (False, "unreachable"))

    def test_a_browser_that_disconnects_mid_answer_is_not_an_error(self):
        class ClosedConnection:
            def write(self, data):
                raise BrokenPipeError(32, "Broken pipe")

        handler = webui.PanelHandler.__new__(webui.PanelHandler)  # no socket behind it
        handler.server, handler.wfile = self.server, ClosedConnection()
        handler.command, handler.path, handler.request_version = "GET", "/api/state", "HTTP/1.1"
        handler.requestline, handler.close_connection = "GET /api/state HTTP/1.1", False
        handler.headers = email.message_from_string(
            f"Host: 127.0.0.1:{self.port}\nX-Lumine-Token: {self.server.token}\n\n")
        handler.do_GET()  # must not raise: socketserver would print a traceback
        self.assertTrue(handler.close_connection)
        handler.path, handler.close_connection = "/api/unknown", False
        handler.do_GET()  # the same while answering with an error
        self.assertTrue(handler.close_connection)

    def test_only_json_objects_are_accepted(self):
        for path in ("/api/start", "/api/command", "/api/check-server"):
            for body in ([1, 2], "text", 5, None):
                status, reply, _ = self.request(path, json.dumps(body).encode())
                self.assertEqual((status, reply["code"]), (400, "request"), (path, body))
        self.assertEqual(self.runner.run, 0)

    def test_window_list_leaves_out_the_panel_and_reports_a_missing_display(self):
        windows = [{"id": 1, "title": "Game", "wm_class": "game", "pid": 4242, "process": "Game.exe"},
                   {"id": 2, "title": "Panel", "wm_class": "", "pid": os.getpid(), "process": "python"}]
        desktop = types.SimpleNamespace(list_windows=lambda: windows)
        with patch.object(webui, "platform_modules", return_value=(desktop, None)):
            self.assertEqual(self.request("/api/windows")[1], {"windows": windows[:1]})
        desktop.list_windows = lambda: (_ for _ in ()).throw(RuntimeError("No X server is reachable"))
        with patch.object(webui, "platform_modules", return_value=(desktop, None)):
            self.assertEqual(self.request("/api/windows")[1],
                             {"windows": [], "error": "No X server is reachable"})

    def test_closing_the_panel_stops_a_running_client_first(self):
        self.request("/api/start", SETTINGS)
        self.started()
        self.assertEqual(self.request("/api/quit", {})[0], 200)
        self.thread.join(timeout=10)
        self.assertFalse(self.thread.is_alive())
        state = self.runner.snapshot()
        self.assertEqual((state["status"], state["exit_code"]), ("idle", 0))
        self.assertIn("Stopped. Model-controlled keys and mouse buttons released.", state["lines"])
        with self.assertRaises(OSError):
            urllib.request.urlopen(f"http://127.0.0.1:{self.port}/", timeout=2)

    def test_a_taken_port_falls_back_to_a_free_one(self):
        with redirect_stdout(io.StringIO()) as output:
            other = webui.open_server(self.port, self.runner)
        self.addCleanup(other.server_close)
        self.assertNotEqual(other.server_address[1], self.port)
        self.assertIn(f"Port {self.port} is in use", output.getvalue())
        self.assertTrue(other.url.startswith(f"http://127.0.0.1:{other.server_address[1]}/?token="))


class OpenPanelTests(unittest.TestCase):
    URL = "http://127.0.0.1:8765/?token=abc"

    def test_a_chromium_browser_shows_the_panel_in_its_own_window(self):
        with patch.object(webui.shutil, "which", lambda name: "/usr/bin/chromium" if name == "chromium" else None), \
                patch.object(webui.subprocess, "Popen") as popen, \
                patch.object(webui.webbrowser, "open") as browser:
            self.assertEqual(webui.open_panel(self.URL), "window")
            # The launcher process is collected when it exits, not left as a zombie.
            wait_for(lambda: popen.return_value.wait.called)
        self.assertEqual(popen.call_args.args[0], ["/usr/bin/chromium", f"--app={self.URL}"])
        browser.assert_not_called()

    def test_the_default_browser_is_the_fallback(self):
        with patch.object(webui, "app_browser", return_value=None), \
                patch.object(webui.webbrowser, "open", return_value=True) as browser:
            self.assertEqual(webui.open_panel(self.URL), "tab")
        browser.assert_called_once_with(self.URL)
        with patch.object(webui, "app_browser", return_value="/usr/bin/chromium"), \
                patch.object(webui.subprocess, "Popen", side_effect=OSError("cannot start")), \
                patch.object(webui.webbrowser, "open", return_value=True):
            self.assertEqual(webui.open_panel(self.URL), "tab")
        with patch.object(webui, "app_browser") as lookup, \
                patch.object(webui.webbrowser, "open", return_value=False):
            self.assertIsNone(webui.open_panel(self.URL, app_window=False))
        lookup.assert_not_called()

    def test_edge_and_chrome_are_looked_up_in_their_windows_folders(self):
        paths = list(webui.windows_browser_paths({"ProgramFiles": "P", "LocalAppData": "L"}))
        self.assertEqual(paths, [Path("P", "Microsoft", "Edge", "Application", "msedge.exe"),
                                 Path("P", "Google", "Chrome", "Application", "chrome.exe"),
                                 Path("L", "Microsoft", "Edge", "Application", "msedge.exe"),
                                 Path("L", "Google", "Chrome", "Application", "chrome.exe")])
        self.assertEqual(list(webui.windows_browser_paths({})), [])


class WindowsWindowListTests(unittest.TestCase):
    """windows_desktop.list_windows against stand-ins for pywin32 (not the real API)."""

    class Win32Error(Exception):
        """Stands in for pywintypes.error."""

    TOOL_WINDOW = 0x80  # WS_EX_TOOLWINDOW

    def desktop(self, windows, cloaked=()):
        """Import windows_desktop over fake windows: hwnd -> (title, visible, pid, ex_style).

        A pid of None makes every call about that window fail, as for one that
        closed while the windows were being listed.
        """
        def field(index):
            def read(hwnd):
                if windows[hwnd][2] is None:
                    raise self.Win32Error(1400, "call", "Invalid window handle.")
                return windows[hwnd][index]
            return read

        def extended_style(hwnd, index):
            self.assertEqual(index, -20)  # GWL_EXSTYLE
            return field(3)(hwnd)

        win32gui = types.SimpleNamespace(
            EnumWindows=lambda callback, extra: [callback(hwnd, extra) for hwnd in windows],
            GetWindowText=field(0), IsWindowVisible=field(1), GetWindowLong=extended_style)
        win32process = types.SimpleNamespace(
            GetWindowThreadProcessId=lambda hwnd: (7, field(2)(hwnd)))
        pywintypes = types.SimpleNamespace(error=self.Win32Error)

        def process(pid):
            import psutil
            if pid != 4242:
                raise psutil.NoSuchProcess(pid)
            return types.SimpleNamespace(name=lambda: "Cyberpunk2077.exe")

        for patcher in (patch.dict(sys.modules, {"win32gui": win32gui, "pywintypes": pywintypes,
                                                 "win32process": win32process}),
                        patch("psutil.Process", process)):
            patcher.start()
            self.addCleanup(patcher.stop)
        from lumine2_client.env import windows_desktop
        patcher = patch.object(windows_desktop, "_cloaked", lambda hwnd: hwnd in cloaked)
        patcher.start()
        self.addCleanup(patcher.stop)
        return windows_desktop

    def test_visible_titled_windows_are_listed_with_their_process(self):
        desktop = self.desktop({0x10: ("Cyberpunk 2077", True, 4242, 0), 0x20: ("", True, 1, 0),
                                0x30: ("Hidden", False, 2, 0),
                                0x40: ("Orphan", True, 999_999_999, 0)})
        self.assertEqual(desktop.list_windows(), [
            {"id": 0x10, "title": "Cyberpunk 2077", "wm_class": "", "pid": 4242,
             "process": "Cyberpunk2077.exe"},
            {"id": 0x40, "title": "Orphan", "wm_class": "", "pid": 999_999_999, "process": ""}])
        self.assertEqual(desktop.window_pid(0x10), 4242)

    def test_cloaked_and_tool_windows_are_left_out(self):
        desktop = self.desktop({0x10: ("Game", True, 4242, 0),
                                0x20: ("Settings", True, 5, 0),  # a suspended Store app
                                0x30: ("Palette", True, 6, self.TOOL_WINDOW | 0x100),
                                0x40: ("On another desktop", True, 7, 0)},
                               cloaked={0x20, 0x40})
        self.assertEqual([window["id"] for window in desktop.list_windows()], [0x10])

    def test_a_window_that_closes_during_the_listing_is_skipped(self):
        desktop = self.desktop({0x10: ("Gone", True, None, 0), 0x20: ("Game", True, 4242, 0)})
        self.assertEqual([window["id"] for window in desktop.list_windows()], [0x20])
        self.assertIsNone(desktop.window_pid(0x10))

    def test_a_window_without_a_process_id_reports_none(self):
        desktop = self.desktop({0x10: ("System", True, 0, 0)})
        self.assertIsNone(desktop.window_pid(0x10))
        self.assertEqual(desktop.list_windows(), [
            {"id": 0x10, "title": "System", "wm_class": "", "pid": None, "process": ""}])

    def test_without_a_compositor_no_window_counts_as_cloaked(self):
        from lumine2_client.env import windows_desktop
        if hasattr(ctypes, "windll"):
            self.skipTest("only meaningful where the DWM API is absent")
        self.assertFalse(windows_desktop._cloaked(0x10))


class EntryPointTests(unittest.TestCase):
    def start_panel(self):
        environment = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "PYTHONUNBUFFERED": "1"}
        panel = subprocess.Popen([sys.executable, str(ROOT / "gui.py"), "--no-browser", "--port", "0"],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 env=environment, cwd=tempfile.gettempdir())
        self.addCleanup(panel.stdout.close)
        self.addCleanup(panel.kill)
        address = panel.stdout.readline().strip()
        self.assertRegex(address, r"^Control panel: http://127\.0\.0\.1:\d+/\?token=[\w-]{20,}$")
        return panel, address.removeprefix("Control panel: ")

    def test_gui_script_serves_the_page_until_its_close_button_is_used(self):
        panel, address = self.start_panel()
        with urllib.request.urlopen(address, timeout=10) as response:
            self.assertIn("Lumine 2 control panel", response.read().decode())
        base, token = address.split("/?token=")
        quit_request = urllib.request.Request(base + "/api/quit", data=b"{}", headers={
            "X-Lumine-Token": token, "Content-Type": "application/json"})
        urllib.request.urlopen(quit_request, timeout=10).close()
        self.assertEqual(panel.wait(timeout=20), 0)
        self.assertIn("Closing the control panel.", panel.stdout.read())

    @unittest.skipUnless(hasattr(signal, "SIGHUP"), "POSIX signals")
    def test_ending_the_session_closes_the_panel_cleanly(self):
        panel, _ = self.start_panel()
        panel.send_signal(signal.SIGHUP)  # the terminal closes
        self.assertEqual(panel.wait(timeout=20), 0)
        self.assertIn("Closing the control panel.", panel.stdout.read())


@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "Requires bash")
class LauncherTests(unittest.TestCase):
    """start-lumine2-gui.sh, copied beside a stand-in for client/.venv."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.client = Path(self.tmp.name) / "client"
        self.client.mkdir()
        shutil.copy(ROOT / "start-lumine2-gui.sh", self.client)

    def launch(self, *arguments, cwd):
        return subprocess.run(["bash", str(self.client / "start-lumine2-gui.sh"), *arguments],
                              cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=30)

    def test_it_starts_the_panel_in_the_client_folder_from_anywhere(self):
        python = self.client / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text('#!/bin/sh\nprintf "%s|" "$(pwd -P)" "$@"\n')
        python.chmod(0o755)
        result = self.launch("--port", "0", "--no-browser", cwd=tempfile.gettempdir())
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        folder, *arguments = result.stdout.split("|")[:-1]
        self.assertEqual(os.path.realpath(folder), os.path.realpath(self.client))
        self.assertEqual(arguments, ["gui.py", "--port", "0", "--no-browser"])

    def test_a_missing_environment_is_explained_without_waiting_for_a_key(self):
        result = self.launch(cwd=self.tmp.name)  # no terminal: nobody could press Enter
        self.assertEqual((result.returncode, result.stdout), (1, ""))
        self.assertIn("Run once: bash client/install.sh", result.stderr)

    def test_the_launcher_sits_beside_the_installer_and_is_documented(self):
        self.assertTrue(os.access(ROOT / "start-lumine2-gui.sh", os.X_OK))
        self.assertFalse((ROOT.parent / "start-lumine2-gui.sh").exists())
        for name in ("README.md", "README.zh-CN.md", "docs/INSTALL.md", "docs/INSTALL.zh-CN.md"):
            self.assertIn("start-lumine2-gui.sh", (ROOT / name).read_text(encoding="utf-8"), name)


if __name__ == "__main__":
    unittest.main()
