"""Linux backend tests: key table, uinput encoding, frame splitting, X11 windows
and the focus logic that Windows and Linux share.

Kernel devices, the desktop portal and GStreamer are replaced by fakes; the X11
tests start a throwaway Xvfb server and are skipped without it. None of this
substitutes for an end-to-end run on a Linux desktop with a game.
"""

import ast
from contextlib import redirect_stdout
import ctypes
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LINUX = sys.platform.startswith("linux")
if LINUX:
    import numpy as np

    from lumine2_client.env import linux_capture, linux_desktop, linux_input, linux_x11, stop_hotkey
    from lumine2_client.model.action_protocol import FORMAT_MAPPING
    try:
        from lumine2_client.env import game_env
    except ImportError:  # gymnasium is not installed
        game_env = None


def event(kind, code, value):
    return struct.pack("llHHi", 0, 0, kind, code, value)


def silence_stdout(test):
    """Keep the client's progress messages out of the test report."""
    redirect = redirect_stdout(io.StringIO())
    redirect.__enter__()
    test.addCleanup(redirect.__exit__, None, None, None)


SYN = event(0, 0, 0) if LINUX else b""


def windows_key_table():
    """Read windows_input.KEYBOARD_MAPPING without importing it (it needs Windows)."""
    source = (ROOT / "lumine2_client/env/windows_input.py").read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "KEYBOARD_MAPPING":
            return {key.value: value for key, value in zip(node.value.keys, node.value.values)}
    raise AssertionError("KEYBOARD_MAPPING not found")


@unittest.skipUnless(LINUX, "Linux backend")
class KeyTableTests(unittest.TestCase):
    def test_key_names_match_the_windows_table(self):
        self.assertEqual(set(linux_input.KEYBOARD_MAPPING), set(windows_key_table()))

    def test_plain_scan_codes_equal_linux_key_codes(self):
        # Linux numbers the main key block like PC scan code set 1, which gives
        # an independent check of most of the table.
        checked = 0
        for name, value in windows_key_table().items():
            if isinstance(value, ast.Constant) and value.value <= 0x58:
                self.assertEqual(linux_input.KEYBOARD_MAPPING[name], value.value, name)
                checked += 1
        self.assertGreater(checked, 70)

    def test_every_protocol_key_and_button_is_supported(self):
        buttons = {"LMB", "RMB", "MMB"}
        for name in set(FORMAT_MAPPING.values()) - buttons:
            self.assertIn(name, linux_input.KEYBOARD_MAPPING)
        self.assertEqual(set(linux_input.MOUSE_BUTTONS), {"left", "middle", "right"})


class FakeKernel:
    """Stands in for /dev/uinput: records ioctls and written events."""

    def __init__(self):
        self.ioctls, self.written, self.closed = [], [], []

    def open(self, path, flags):
        self.path = path
        return 99

    def ioctl(self, fd, request, argument=0):
        self.ioctls.append((request, argument))
        return 0

    def write(self, fd, data):
        self.written.append(data)
        return len(data)

    def close(self, fd):
        self.closed.append(fd)


@unittest.skipUnless(LINUX, "Linux backend")
class UinputTests(unittest.TestCase):
    def setUp(self):
        self.kernel = FakeKernel()
        for target, replacement in (("os.open", self.kernel.open), ("os.write", self.kernel.write),
                                    ("os.close", self.kernel.close),
                                    ("fcntl.ioctl", self.kernel.ioctl)):
            patcher = patch(f"lumine2_client.env.linux_input.{target}", replacement)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(linux_input, "SETTLE_SECONDS", 0)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(linux_input.close_device)

    def test_device_setup_uses_the_kernel_abi(self):
        linux_input.open_device()
        linux_input.open_device()  # idempotent
        requests = [request for request, _ in self.kernel.ioctls]
        self.assertEqual(self.kernel.path, "/dev/uinput")
        self.assertEqual(self.kernel.ioctls[0], (0x40045564, 1))  # UI_SET_EVBIT, EV_KEY
        keys = {argument for request, argument in self.kernel.ioctls if request == 0x40045565}
        self.assertEqual(keys, {*linux_input.KEYBOARD_MAPPING.values(), 0x110, 0x111, 0x112})
        self.assertIn((0x40045564, 2), self.kernel.ioctls)  # EV_REL
        axes = {argument for request, argument in self.kernel.ioctls if request == 0x40045566}
        self.assertEqual(axes, {0, 1, 8})  # REL_X, REL_Y, REL_WHEEL
        setup = dict(self.kernel.ioctls)[0x405C5503]  # UI_DEV_SETUP
        self.assertEqual(len(setup), 92)
        self.assertEqual(setup[8:88].rstrip(b"\0"), b"Lumine2 virtual input")
        self.assertEqual(requests[-1], 0x5501)  # UI_DEV_CREATE comes last, once
        self.assertEqual(requests.count(0x5501), 1)

    def test_events_are_encoded_as_input_events(self):
        self.assertTrue(linux_input.set_key("w", True))
        self.assertTrue(linux_input.set_key("ctrlright", False))
        self.assertTrue(linux_input.set_mouse_button("right", True))
        self.assertTrue(linux_input.move_mouse(-5, 7))
        self.assertTrue(linux_input.move_mouse(3, 0))
        self.assertTrue(linux_input.scroll(-2))
        self.assertEqual(self.kernel.written, [
            event(1, 17, 1) + SYN,
            event(1, 97, 0) + SYN,
            event(1, 0x111, 1) + SYN,
            event(2, 0, -5) + event(2, 1, 7) + SYN,
            event(2, 0, 3) + SYN,
            event(2, 8, -2) + SYN,
        ])

    def test_unknown_key_is_refused_without_an_event(self):
        self.assertFalse(linux_input.set_key("no-such-key", True))
        self.assertEqual(self.kernel.written, [])

    def test_close_destroys_the_device(self):
        linux_input.open_device()
        linux_input.close_device()
        self.assertEqual(self.kernel.ioctls[-1][0], 0x5502)  # UI_DEV_DESTROY
        self.assertEqual(self.kernel.closed, [99])

    def test_missing_permission_explains_the_udev_rule(self):
        with patch("lumine2_client.env.linux_input.os.open", side_effect=PermissionError):
            with self.assertRaisesRegex(RuntimeError, "uaccess"):
                linux_input.open_device()

    def test_stop_chord_combines_keyboards_and_drops_unplugged_ones(self):
        held = {11: {29}, 12: {88}, 13: None}  # fd -> pressed key codes; None is unplugged

        def ioctl(fd, request, bitmap):
            self.assertEqual(request, 0x80604518)  # EVIOCGKEY(96)
            if held[fd] is None:
                raise OSError("No such device")
            for code in held[fd]:
                bitmap[code >> 3] |= 1 << (code & 7)
            return 0

        keyboards = [11, 12, 13]
        with patch("lumine2_client.env.linux_input.fcntl.ioctl", ioctl):
            self.assertTrue(linux_input.stop_chord_pressed(keyboards))
            self.assertEqual(keyboards, [11, 12])
            self.assertEqual(self.kernel.closed, [13])
            held[12] = set()
            self.assertFalse(linux_input.stop_chord_pressed(keyboards))
            held[11] = {97, 88}  # right Ctrl + F12
            self.assertTrue(linux_input.stop_chord_pressed(keyboards))


# A stand-in for gst-launch-1.0: finds the fdsink descriptor and the frame size
# in its arguments, like the real pipeline description, and writes test frames.
FAKE_GST_LAUNCH = '''#!{python}
import os, re, sys, time
arguments = sys.argv[1:]
output = int(next(a for a in arguments[arguments.index("fdsink"):] if a.startswith("fd="))[3:])
width, height = (int(value) for value in re.search(
    r"width=(\\d+),height=(\\d+)", " ".join(arguments)).groups())
for argument in arguments[:arguments.index("fdsink")]:
    if argument.startswith("fd="):
        os.fstat(int(argument[3:]))  # the PipeWire descriptor must be inherited
stride = (width * 3 + 3) & ~3
for index in range(int(os.environ["FAKE_FRAMES"])):
    row = bytes((index * 16 + column) % 256 for column in range(width * 3))
    payload = (row + b"\\xee" * (stride - width * 3)) * height
    os.write(output, payload[:5])  # split writes exercise partial reads
    os.write(output, payload[5:])
if os.environ.get("FAKE_LINGER"):
    time.sleep(60)
sys.stderr.write('ERROR: pipeline could not be constructed: no element "pipewiresrc".\\n')
sys.exit(1)
'''


def expected_frame(index, width, height):
    row = np.array([(index * 16 + column) % 256 for column in range(width * 3)], dtype=np.uint8)
    return np.tile(row.reshape(1, width, 3), (height, 1, 1))


class FrameSink:
    def __init__(self):
        self.frames, self.errors = [], []
        self.arrived = threading.Condition()
        self.closed = threading.Event()

    def store(self, frame):
        with self.arrived:
            self.frames.append(frame.copy())  # the capture reuses its buffer
            self.arrived.notify_all()

    def fail(self, error):
        self.errors.append(error)
        self.closed.set()

    def wait_for(self, count):
        with self.arrived:
            return self.arrived.wait_for(lambda: len(self.frames) >= count, timeout=10)


@unittest.skipUnless(LINUX, "Linux backend")
class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.launcher = Path(self.tmp.name) / "gst-launch-1.0"
        self.launcher.write_text(FAKE_GST_LAUNCH.format(python=sys.executable))
        self.launcher.chmod(0o755)
        self.sink = FrameSink()
        self.stop_event = threading.Event()

    def capture(self, width, height, frames, linger=True, **options):
        environment = {"FAKE_FRAMES": str(frames), "FAKE_LINGER": "1" if linger else ""}
        patcher = patch.dict(os.environ, environment)
        patcher.start()
        self.addCleanup(patcher.stop)
        capture = linux_capture.Capture(
            lambda fd: [str(self.launcher), *linux_capture.pipeline(["testsrc"], width, height, fd)],
            width, height, store_frame=self.sink.store, capture_failed=self.sink.fail,
            capture_closed=self.sink.closed.set, stop_event=self.stop_event, **options)
        self.addCleanup(capture.stop)
        capture.start()
        return capture

    def test_frames_are_split_and_row_padding_is_dropped(self):
        capture = self.capture(width=5, height=3, frames=3)  # 15-byte rows padded to 16
        capture.wait_for_first_frame()
        self.assertTrue(self.sink.wait_for(3))
        for index, frame in enumerate(self.sink.frames):
            self.assertEqual(frame.shape, (3, 5, 3))
            np.testing.assert_array_equal(frame, expected_frame(index, 5, 3))
        capture.stop()
        self.assertTrue(self.sink.closed.is_set())
        self.assertEqual(self.sink.errors, [])

    def test_a_pipeline_that_ends_reports_its_error_output(self):
        self.capture(width=4, height=2, frames=1, linger=False)
        self.assertTrue(self.sink.closed.wait(10))
        self.assertEqual(len(self.sink.frames), 1)
        self.assertIn('no element "pipewiresrc"', str(self.sink.errors[0]))
        self.assertIn("exit code 1", str(self.sink.errors[0]))

    def test_a_pipeline_that_never_starts_fails_before_the_countdown(self):
        capture = self.capture(width=4, height=2, frames=0, linger=False)
        with self.assertRaisesRegex(RuntimeError, 'could not start.*no element "pipewiresrc"'):
            capture.wait_for_first_frame()

    def test_stop_request_interrupts_the_wait_for_a_first_frame(self):
        capture = self.capture(width=4, height=2, frames=0)
        self.stop_event.set()
        with self.assertRaises(KeyboardInterrupt):
            capture.wait_for_first_frame()

    def test_wayland_capture_uses_the_portal_stream_and_closes_it(self):
        read_fd, write_fd = os.pipe()
        self.addCleanup(os.close, write_fd)
        closed = []
        connection = type("Connection", (), {"close": lambda self: closed.append(True)})()
        with patch.dict(os.environ, {"WAYLAND_DISPLAY": "wayland-0", "FAKE_FRAMES": "2",
                                     "FAKE_LINGER": "1"}), \
                patch.object(linux_capture.shutil, "which", return_value=str(self.launcher)), \
                patch.object(linux_capture, "open_portal_stream",
                             return_value=(connection, read_fd, 42, (6, 4))) as portal:
            control = linux_capture.start_capture(
                1, store_frame=self.sink.store, capture_failed=self.sink.fail,
                capture_closed=self.sink.closed.set, stop_event=self.stop_event)
            self.addCleanup(control.stop)
            self.assertTrue(self.sink.wait_for(2))
            portal.assert_called_once_with(self.stop_event)
            np.testing.assert_array_equal(self.sink.frames[1], expected_frame(1, 6, 4))
            with self.assertRaises(OSError):
                os.fstat(read_fd)  # this side's copy of the PipeWire descriptor is closed
            control.stop()
        self.assertEqual(closed, [True])
        self.assertEqual(self.sink.errors, [])

    def test_missing_gstreamer_is_reported(self):
        with patch.object(linux_capture.shutil, "which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "gst-launch-1.0 was not found"):
                linux_capture.start_capture(1, store_frame=None, capture_failed=None,
                                            capture_closed=None, stop_event=self.stop_event)

    def test_pipeline_description(self):
        arguments = linux_capture.pipeline(["pipewiresrc", "fd=7", "path=42"], 1920, 1080, 9)
        self.assertEqual(arguments[:3], ["pipewiresrc", "fd=7", "path=42"])
        self.assertIn("video/x-raw,format=BGR,width=1920,height=1080", arguments)
        self.assertEqual(arguments[-3:], ["fdsink", "fd=9", "sync=false"])
        # Only the newest frame waits, ahead of the costly conversion.
        self.assertLess(arguments.index("leaky=downstream"), arguments.index("videoconvert"))
        self.assertNotIn("videorate", arguments)

    def test_reading_is_paced_so_a_fast_source_is_throttled(self):
        with patch.object(linux_capture, "CAPTURE_FPS", 20):
            self.capture(width=4, height=2, frames=20000)  # written as fast as the pipe allows
            self.assertTrue(self.sink.wait_for(1))
            time.sleep(0.5)
            self.assertLessEqual(len(self.sink.frames), 14)
            self.assertGreaterEqual(len(self.sink.frames), 5)

    def test_portal_replies_are_parsed(self):
        self.assertEqual(linux_capture.request_path(":1.234", "token"),
                         "/org/freedesktop/portal/desktop/request/1_234/token")
        stream = (42, {"size": ("(ii)", (2560, 1440)), "source_type": ("u", 1)})
        self.assertEqual(linux_capture.first_stream({"streams": ("a(ua{sv})", [stream])}),
                         (42, (2560, 1440)))
        self.assertEqual(linux_capture.first_stream({"streams": ("a(ua{sv})", [(7, {})])}),
                         (7, None))
        with self.assertRaisesRegex(RuntimeError, "no screen-capture stream"):
            linux_capture.first_stream({})


# A stand-in for xdg-desktop-portal on a private bus. It answers the ScreenCast
# calls the way the portal specification describes: each method returns a
# request path, and the outcome follows in a Response signal on that path.
FAKE_PORTAL = '''
import json, os, sys
from jeepney import (DBusAddress, HeaderFields, MessageType, new_error, new_method_return,
                     new_signal)
from jeepney.bus_messages import message_bus
from jeepney.io.blocking import open_dbus_connection

log_path, mode = sys.argv[1:3]
connection = open_dbus_connection(bus="SESSION", enable_fds=True)
connection.send_and_get_reply(message_bus.RequestName("org.freedesktop.portal.Desktop"))
read_fd, write_fd = os.pipe()
os.write(write_fd, b"pipewire")
print("ready", flush=True)


def respond(call, code, results):
    sender = call.header.fields[HeaderFields.sender]
    path = "/org/freedesktop/portal/desktop/request/{}/{}".format(
        sender[1:].replace(".", "_"), call.body[-1]["handle_token"][1])
    connection.send(new_method_return(call, "o", (path,)))
    if mode == "silent" and code is None:
        return
    signal = new_signal(DBusAddress(path, interface="org.freedesktop.portal.Request"),
                        "Response", "ua{sv}", (code, results))
    signal.header.fields[HeaderFields.destination] = sender
    connection.send(signal)


while True:
    call = connection.receive()
    if call.header.message_type != MessageType.method_call:
        continue
    member = call.header.fields[HeaderFields.member]
    with open(log_path, "a") as log:
        log.write(json.dumps([member, call.body]) + "\\n")
    if member == "Get":
        if mode == "no-screencast":
            connection.send(new_error(call, "org.freedesktop.DBus.Error.UnknownInterface"))
        else:
            value = {"version": 5, "AvailableCursorModes": 7}[call.body[1]]
            connection.send(new_method_return(call, "v", (("u", value),)))
    elif member == "CreateSession":
        sender = call.header.fields[HeaderFields.sender][1:].replace(".", "_")
        session = "/org/freedesktop/portal/desktop/session/{}/{}".format(
            sender, call.body[0]["session_handle_token"][1])
        respond(call, 0, {"session_handle": ("s", session)})
    elif member == "SelectSources":
        respond(call, 0, {})
    elif member == "Start" and mode == "declined":
        respond(call, 1, {})
    elif member == "Start" and mode == "silent":
        respond(call, None, {})  # the dialog stays open
    elif member == "Start":
        stream = (42, {"size": ("(ii)", (1280, 720)), "source_type": ("u", 1)})
        respond(call, 0, {"streams": ("a(ua{sv})", [stream]), "restore_token": ("s", "token-2")})
    elif member == "OpenPipeWireRemote":
        connection.send(new_method_return(call, "h", (read_fd,)))
    else:
        connection.send(new_error(call, "org.freedesktop.DBus.Error.UnknownMethod"))
'''


@unittest.skipUnless(LINUX and importlib.util.find_spec("jeepney") and shutil.which("dbus-daemon"),
                     "Requires Linux, jeepney and dbus-daemon")
class PortalTests(unittest.TestCase):
    """The ScreenCast handshake against a fake portal on a real, private bus."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.bus = subprocess.Popen(["dbus-daemon", "--session", "--nofork", "--print-address"],
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.addCleanup(self.stop_process, self.bus)
        environment = {"DBUS_SESSION_BUS_ADDRESS": self.bus.stdout.readline().strip(),
                       "XDG_STATE_HOME": str(Path(self.tmp.name) / "state")}
        patcher = patch.dict(os.environ, environment)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.token = Path(self.tmp.name) / "state/lumine2-client/screencast-restore-token"
        self.log = Path(self.tmp.name) / "calls.jsonl"
        self.stop_event = threading.Event()
        silence_stdout(self)

    @staticmethod
    def stop_process(process):
        process.terminate()
        process.wait()
        process.stdout.close()

    def start_portal(self, mode="granted"):
        script = Path(self.tmp.name) / "portal.py"
        script.write_text(FAKE_PORTAL)
        portal = subprocess.Popen([sys.executable, str(script), str(self.log), mode],
                                  stdout=subprocess.PIPE, text=True,
                                  env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
        self.addCleanup(self.stop_process, portal)
        self.assertEqual(portal.stdout.readline().strip(), "ready")

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_handshake_yields_the_stream_and_renews_the_restore_token(self):
        self.start_portal()
        self.token.parent.mkdir(parents=True)
        self.token.write_text("token-1\n")
        connection, pipewire_fd, node_id, size = linux_capture.open_portal_stream(self.stop_event)
        self.addCleanup(connection.close)
        self.addCleanup(os.close, pipewire_fd)
        self.assertEqual((node_id, size), (42, (1280, 720)))
        self.assertEqual(os.read(pipewire_fd, 16), b"pipewire")  # the descriptor was passed
        self.assertEqual(self.token.read_text(), "token-2")
        self.assertEqual(self.token.stat().st_mode & 0o777, 0o600)
        calls = self.calls()
        self.assertEqual([member for member, _ in calls],
                         ["Get", "CreateSession", "Get", "SelectSources", "Start",
                          "OpenPipeWireRemote"])
        session, options = calls[3][1]
        self.assertRegex(session, r"^/org/freedesktop/portal/desktop/session/\w+/lumine2_\d+$")
        self.assertEqual({key: value for key, (_, value) in options.items()
                          if key != "handle_token"},
                         {"types": 1, "multiple": False, "cursor_mode": 2, "persist_mode": 2,
                          "restore_token": "token-1"})
        self.assertEqual(calls[4][1][:2], [session, ""])

    def test_a_declined_dialog_is_reported(self):
        self.start_portal("declined")
        with self.assertRaisesRegex(RuntimeError, "declined"):
            linux_capture.open_portal_stream(self.stop_event)
        self.assertFalse(self.token.exists())

    def test_a_desktop_without_screencast_is_reported(self):
        self.start_portal("no-screencast")
        with self.assertRaisesRegex(RuntimeError, "no ScreenCast portal"):
            linux_capture.open_portal_stream(self.stop_event)

    def test_stop_request_ends_the_wait_for_the_dialog(self):
        self.start_portal("silent")
        threading.Timer(0.3, self.stop_event.set).start()
        started = time.monotonic()
        with self.assertRaises(KeyboardInterrupt):
            linux_capture.open_portal_stream(self.stop_event)
        self.assertLess(time.monotonic() - started, 5)


@unittest.skipUnless(LINUX, "Linux backend")
class ProcessMatchTests(unittest.TestCase):
    def test_wine_and_native_processes(self):
        matches = linux_desktop.process_matches
        wine = ["Z:\\games\\Cyberpunk 2077\\bin\\x64\\Cyberpunk2077.exe", "--launcher-skip"]
        self.assertTrue(matches("Cyberpunk2077.e", wine, "cyberpunk2077.exe"))
        self.assertTrue(matches("Cyberpunk2077.e", None, "cyberpunk2077.exe"))  # cmdline unreadable
        self.assertTrue(matches("GenshinImpact.e", [], "genshinimpact.exe"))
        self.assertTrue(matches("witcher3", ["/games/witcher3/witcher3"], "witcher3"))
        self.assertTrue(matches("wine64-preloader", ["C:\\Game\\Game.exe"], "game.exe"))
        self.assertFalse(matches("steam", ["/usr/bin/steam", "Cyberpunk2077.exe"], "cyberpunk2077.exe"))
        self.assertFalse(matches("fifteen-letters", [], "other-program.exe"))
        self.assertFalse(matches(None, None, "game.exe"))

    def test_window_owner_is_labelled_by_its_executable(self):
        def process(name, cmdline):
            return type("Process", (), {"name": lambda self: name, "cmdline": lambda self: cmdline})()

        owners = {10: process("Cyberpunk2077.e", ["Z:\\games\\bin\\x64\\Cyberpunk2077.exe", "-skip"]),
                  11: process("witcher3", ["/games/witcher3/witcher3"]),
                  12: process("kwin_wayland", [])}
        with patch("psutil.Process", owners.__getitem__):
            self.assertEqual(linux_desktop._process_label(10), "Cyberpunk2077.exe")
            self.assertEqual(linux_desktop._process_label(11), "witcher3")
            self.assertEqual(linux_desktop._process_label(12), "kwin_wayland")
        self.assertEqual(linux_desktop._process_label(None), "")
        self.assertEqual(linux_desktop._process_label(2 ** 22 + 12345), "")  # no such process


@unittest.skipUnless(LINUX, "Linux backend")
class WindowNameFallbackTests(unittest.TestCase):
    """Windows of minimal X11 clients may have no _NET_WM_PID."""

    class Display:
        def __init__(self, windows):
            self.windows = windows

        def client_windows(self):
            return list(self.windows)

        def window_pid(self, window):
            return self.windows[window]["pid"]

        def window_title(self, window):
            return self.windows[window]["title"]

        def window_class(self, window):
            return self.windows[window]["classes"]

    def find(self, display, process_name, processes=()):
        with patch.object(linux_desktop, "_x11", return_value=display), \
                patch("psutil.process_iter", return_value=list(processes)):
            with redirect_stdout(io.StringIO()):
                return linux_desktop.find_game_windows(process_name)

    def test_window_without_pid_matches_its_title(self):
        display = self.Display({11: {"pid": None, "title": "glxgears", "classes": ()}})
        self.assertEqual(self.find(display, "glxgears"), [(None, 11)])

    def test_window_without_pid_matches_wm_class(self):
        display = self.Display({11: {"pid": None, "title": "Some title",
                                     "classes": ("cyberpunk2077.exe", "Cyberpunk2077.exe")}})
        self.assertEqual(self.find(display, "Cyberpunk2077.exe"), [(None, 11)])

    def test_partial_titles_do_not_match(self):
        display = self.Display({11: {"pid": None, "title": "glxgears (2)", "classes": ()}})
        self.assertEqual(self.find(display, "glx"), [])

    def test_a_pid_match_wins_over_the_name_fallback(self):
        display = self.Display({
            11: {"pid": None, "title": "game", "classes": ()},
            12: {"pid": 7, "title": "game", "classes": ()},
        })
        process = type("Process", (), {"pid": 7, "info": {"name": "game", "cmdline": None}})
        self.assertEqual(self.find(display, "game", [process]), [(7, 12)])


class TestServer:
    """A throwaway Xvfb server plus a client connection acting as window manager."""

    def __init__(self):
        read_fd, write_fd = os.pipe()
        self.process = subprocess.Popen(
            ["Xvfb", "-displayfd", str(write_fd), "-screen", "0", "1280x720x24", "-nolisten", "tcp"],
            pass_fds=(write_fd,), stderr=subprocess.DEVNULL)
        os.close(write_fd)
        with os.fdopen(read_fd) as stream:
            self.name = ":" + stream.readline().strip()
        lib = self.lib = linux_x11._xlib()
        lib.XCreateSimpleWindow.restype = ctypes.c_ulong
        lib.XCreateSimpleWindow.argtypes = ([ctypes.c_void_p, ctypes.c_ulong] + [ctypes.c_int] * 2
                                            + [ctypes.c_uint] * 3 + [ctypes.c_ulong] * 2)
        lib.XChangeProperty.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong,
                                        ctypes.c_ulong, ctypes.c_int, ctypes.c_int,
                                        ctypes.c_void_p, ctypes.c_int]
        for name in ("XMapWindow", "XDestroyWindow"):
            getattr(lib, name).argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        lib.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.XSelectInput.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_long]
        lib.XPending.argtypes = [ctypes.c_void_p]
        lib.XNextEvent.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.display = lib.XOpenDisplay(self.name.encode())
        self.root = lib.XDefaultRootWindow(self.display)

    def atom(self, name):
        return self.lib.XInternAtom(self.display, name.encode(), False)

    def window(self, pid=None, title=None):
        window = self.lib.XCreateSimpleWindow(self.display, self.root, 0, 0, 64, 64, 0, 0, 0)
        if pid is not None:
            self.set_numbers(window, "_NET_WM_PID", 6, [pid])
        if title is not None:
            data = title.encode()
            self.lib.XChangeProperty(self.display, window, self.atom("_NET_WM_NAME"),
                                     self.atom("UTF8_STRING"), 8, 0, data, len(data))
        self.lib.XMapWindow(self.display, window)
        self.sync()
        return window

    def set_class(self, window, instance, name):
        data = f"{instance}\0{name}\0".encode()
        self.lib.XChangeProperty(self.display, window, self.atom("WM_CLASS"), 31, 8, 0,  # STRING
                                 data, len(data))
        self.sync()

    def set_numbers(self, window, name, kind, values):
        array = (ctypes.c_ulong * len(values))(*values)
        self.lib.XChangeProperty(self.display, window, self.atom(name), kind, 32, 0,
                                 array, len(values))
        self.sync()

    def manage(self, stacking, active):
        """Publish window-manager state: stacking order (bottom first) and focus."""
        self.set_numbers(self.root, "_NET_CLIENT_LIST_STACKING", 33, stacking)
        self.set_numbers(self.root, "_NET_ACTIVE_WINDOW", 33, [active])

    def sync(self):
        self.lib.XSync(self.display, False)

    def stop(self):
        if self.process.poll() is None:
            self.lib.XCloseDisplay(self.display)
            self.process.terminate()
        self.process.wait()


@unittest.skipUnless(LINUX and shutil.which("Xvfb"), "Requires Linux and Xvfb")
class X11Tests(unittest.TestCase):
    def setUp(self):
        try:
            self.server = TestServer()
        except OSError as exc:  # libX11 is not installed
            self.skipTest(str(exc))
        self.addCleanup(self.server.stop)
        for patcher in (patch.dict(os.environ, {"DISPLAY": self.server.name}),
                        patch.object(linux_desktop, "_display", None),
                        patch.object(linux_desktop, "_display_opened", False)):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop(linux_desktop.ALLOW_UNTRACKED_FOCUS, None)
        self.addCleanup(lambda: linux_desktop._display and linux_desktop._display.close())
        silence_stdout(self)

    def test_foreground_window_is_adopted_with_its_process(self):
        game = self.server.window(pid=4242, title="Cyberpunk 2077 – Spiel")
        self.server.manage([game], active=game)
        self.assertEqual(linux_desktop.foreground_window(), game)
        self.assertEqual(linux_desktop.foreground_game_window(), (game, 4242))
        self.assertEqual(linux_desktop.window_title(game), "Cyberpunk 2077 – Spiel")

    def test_untracked_focus_needs_an_explicit_opt_in(self):
        self.server.manage([], active=0)  # e.g. a native Wayland window has focus
        self.assertIsNone(linux_desktop.foreground_window())
        with self.assertRaisesRegex(RuntimeError, "cannot be tracked"):
            linux_desktop.foreground_game_window()
        with patch.dict(os.environ, {linux_desktop.ALLOW_UNTRACKED_FOCUS: "1"}):
            self.assertEqual(linux_desktop.foreground_game_window(), (None, None))

    def test_game_windows_are_found_by_process_name(self):
        other = self.server.window(pid=10, title="Terminal")
        game = self.server.window(pid=20, title="Game")
        overlay = self.server.window(pid=20, title="Game overlay")
        self.server.manage([game, other, overlay], active=other)
        processes = [
            type("Process", (), {"pid": 10, "info": {"name": "konsole", "cmdline": ["konsole"]}}),
            type("Process", (), {"pid": 20, "info": {"name": "Cyberpunk2077.e", "cmdline": None}}),
        ]
        with patch("psutil.process_iter", return_value=processes):
            found = linux_desktop.find_game_windows("Cyberpunk2077.exe")
            self.assertEqual(found, [(20, overlay), (20, game)])  # topmost first
            self.assertEqual(linux_desktop.find_game_windows("Missing.exe"), [])

    def test_open_windows_are_listed_for_the_picker(self):
        game = self.server.window(pid=20, title="Cyberpunk 2077 (C) 2020")
        other = self.server.window(title="glxgears")  # no _NET_WM_PID
        self.server.window()  # neither title nor class: nothing to show
        self.server.set_class(other, "glxgears", "Glxgears")
        self.server.manage([other, game], active=other)
        labels = {20: "Cyberpunk2077.exe", None: ""}
        with patch.object(linux_desktop, "_process_label", labels.get):
            self.assertEqual(linux_desktop.list_windows(), [
                {"id": game, "title": "Cyberpunk 2077 (C) 2020", "wm_class": "", "pid": 20,
                 "process": "Cyberpunk2077.exe"},
                {"id": other, "title": "glxgears", "wm_class": "Glxgears", "pid": None,
                 "process": ""}])
        self.assertEqual(linux_desktop.window_pid(game), 20)
        self.assertIsNone(linux_desktop.window_pid(other))

    def test_a_closed_window_is_reported_instead_of_ending_the_process(self):
        window = self.server.window(pid=1)
        self.assertTrue(linux_desktop.window_exists(window))
        self.server.lib.XDestroyWindow(self.server.display, window)
        self.server.sync()
        self.assertFalse(linux_desktop.window_exists(window))
        self.assertEqual(linux_desktop.window_title(window), "")

    def test_activation_is_requested_from_the_window_manager(self):
        window = self.server.window(pid=1)
        self.server.lib.XSelectInput(self.server.display, self.server.root, (1 << 19) | (1 << 20))
        self.server.sync()
        self.assertIsNone(linux_desktop.activate_window(window))
        storage = ctypes.create_string_buffer(192)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if self.server.lib.XPending(self.server.display):
                self.server.lib.XNextEvent(self.server.display, storage)
                message = linux_x11._ClientMessage.from_buffer(storage)
                if message.type == 33:  # ClientMessage
                    self.assertEqual(message.window, window)
                    self.assertEqual(message.message_type, self.server.atom("_NET_ACTIVE_WINDOW"))
                    self.assertEqual(list(message.data), [2, 0, 0, 0, 0])  # source: pager
                    return
            else:
                time.sleep(0.01)
        self.fail("The window manager received no activation request")

    def test_stop_chord_is_read_from_the_x_server(self):
        try:
            xtest = ctypes.CDLL("libXtst.so.6")
        except OSError:
            self.skipTest("libXtst is not installed")
        xtest.XTestFakeKeyEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int,
                                            ctypes.c_ulong]

        def key(code, pressed):
            xtest.XTestFakeKeyEvent(self.server.display, code + 8, pressed, 0)
            self.server.sync()

        with patch.object(linux_input, "open_keyboards", return_value=[]):
            pressed, close = linux_desktop.stop_chord_reader()
        self.addCleanup(close)
        self.assertFalse(pressed())
        key(29, True)  # left Ctrl alone
        self.assertFalse(pressed())
        key(88, True)  # + F12
        self.assertTrue(pressed())
        key(29, False)
        key(97, True)  # right Ctrl + F12
        self.assertTrue(pressed())
        key(88, False)
        self.assertFalse(pressed())

    def test_monitor_geometry(self):
        display = linux_x11.open_display()
        self.addCleanup(display.close)
        self.assertEqual(display.monitors(), [(0, 0, 1280, 720)])
        self.assertEqual(linux_capture._x11_monitor(1), (0, 0, 1280, 720))
        with self.assertRaisesRegex(RuntimeError, "out of range"):
            linux_capture._x11_monitor(2)

    def test_a_lost_server_is_an_error_not_an_exit(self):
        if not hasattr(linux_x11._xlib(), "XSetIOErrorExitHandler"):
            self.skipTest("libX11 older than 1.8 exits the process")
        window = self.server.window(pid=1)
        self.assertTrue(linux_desktop.window_exists(window))
        self.server.process.kill()
        self.server.process.wait()
        with self.assertRaisesRegex(RuntimeError, "Lost the connection"):
            linux_desktop.foreground_window()


class FakeDesktop:
    """Window and capture state that tests change to simulate the operator."""

    CAPTURE_BEFORE_COUNTDOWN = True

    def __init__(self):
        self.foreground = 7
        self.windows = {7: "Game", 9: "Terminal"}
        self.game_windows = [(100, 7)]
        self.grant_activation = True
        self.capslock = False
        self.activations = []
        self.inputs_open = self.captures_stopped = 0
        self.store_frame = None

    def open_input(self):
        self.inputs_open += 1

    def close_input(self):
        self.inputs_open -= 1

    def start_capture(self, monitor_index, *, store_frame, capture_failed, capture_closed,
                      stop_event):
        self.store_frame = store_frame
        return self

    def stop(self):
        self.captures_stopped += 1

    def foreground_window(self):
        return self.foreground

    def foreground_game_window(self):
        return self.foreground, 100 if self.foreground else None

    def window_exists(self, window):
        return window in self.windows

    def window_title(self, window):
        return self.windows.get(window, "")

    def window_pid(self, window):
        return 100 if window == 7 else None

    def activate_window(self, window):
        self.activations.append(window)
        if self.grant_activation:
            self.foreground = window
        return None

    def find_game_windows(self, process_name):
        return list(self.game_windows)

    def capslock_on(self):
        return self.capslock


class FakeInputs:
    def __init__(self):
        self.log = []

    def set_key(self, key, pressed):
        self.log.append(("key", key, pressed))
        return True

    def set_mouse_button(self, button, pressed):
        self.log.append(("button", button, pressed))
        return True

    def move_mouse(self, dx, dy):
        self.log.append(("move", dx, dy))
        return True

    def scroll(self, clicks):
        self.log.append(("scroll", clicks))
        return True


@unittest.skipUnless(LINUX and game_env is not None, "Requires Linux and gymnasium")
class GameEnvTests(unittest.TestCase):
    """The capture, focus and input flow shared by the Windows and Linux backends."""

    def setUp(self):
        self.desktop, self.inputs = FakeDesktop(), FakeInputs()
        for name, fake in (("desktop", self.desktop), ("inputs", self.inputs)):
            patcher = patch.object(game_env, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)
        silence_stdout(self)

    def make_env(self, **options):
        env = game_env.GeneralGameEnv(**options)
        self.addCleanup(env.close)
        finished = threading.Event()
        self.addCleanup(finished.set)

        def capture():  # a screen that keeps repainting
            while not finished.wait(0.01):
                self.desktop.store_frame(np.full((4, 6, 3), 9, dtype=np.uint8))

        threading.Thread(target=capture, daemon=True).start()
        return env

    def test_manual_focus_adopts_the_foreground_window_and_sends_inputs(self):
        env = self.make_env()
        frame = env.reset()
        self.assertEqual(frame.shape, (4, 6, 3))
        self.assertEqual((env.game_hwnd, env.game_pid), (7, 100))
        self.inputs.log.clear()
        env.step([((3, -2, 1), ["w", "LMB"]), ((0, 0, 0), ["w"])])
        self.assertCountEqual(self.inputs.log[:2], [("key", "w", True), ("button", "left", True)])
        self.assertEqual(self.inputs.log[2:], [("move", 3, -2), ("scroll", 1),
                                               ("button", "left", False), ("key", "w", False)])
        self.assertEqual(env.active_keys, set())

    def test_process_name_attaches_and_focuses_the_game(self):
        self.desktop.foreground = 9
        env = self.make_env(process_name="Game.exe")
        env.reset()
        self.assertEqual((env.game_hwnd, env.game_pid), (7, 100))
        self.assertEqual(self.desktop.activations, [7])

    def test_window_id_attaches_and_focuses_that_window(self):
        self.desktop.foreground = 9
        self.desktop.game_windows = []  # no process lookup takes place
        env = self.make_env(window_id=7)
        env.reset()
        self.assertEqual((env.game_hwnd, env.game_pid), (7, 100))
        self.assertEqual(self.desktop.activations, [7])
        self.desktop.foreground = 9  # focus tracking works as for any attached window
        threading.Timer(0.2, lambda: setattr(self.desktop, "foreground", 7)).start()
        self.assertTrue(env._assert_game_focus())

    def test_a_window_id_that_is_not_open_is_an_error(self):
        env = self.make_env(window_id=0x2A)
        with self.assertRaisesRegex(RuntimeError, "Window 0x2a is not open"):
            env.reset()
        self.assertEqual(self.desktop.activations, [])

    def test_missing_or_ambiguous_game_windows_are_errors(self):
        env = self.make_env(process_name="Game.exe")
        self.desktop.game_windows = []
        with self.assertRaisesRegex(RuntimeError, "No visible window"):
            env.reset()
        self.desktop.game_windows = [(100, 7), (200, 9)]
        with self.assertRaisesRegex(RuntimeError, "Multiple games"):
            env.reset()

    def test_focus_loss_releases_inputs_and_restores_them_on_return(self):
        env = self.make_env()
        env.reset()
        env.active_keys.add("w")
        self.inputs.log.clear()
        self.desktop.foreground = 9
        threading.Timer(0.2, lambda: setattr(self.desktop, "foreground", 7)).start()
        self.assertTrue(env._assert_game_focus())
        self.assertEqual(self.inputs.log, [("key", "w", False), ("key", "w", True)])
        self.assertEqual(env.active_keys, {"w"})

    def test_a_closed_game_window_stops_input(self):
        env = self.make_env()
        env.reset()
        del self.desktop.windows[7]
        with self.assertRaisesRegex(RuntimeError, "game window has closed"):
            env.step([((0, 0, 0), ["w"])])
        self.assertNotIn(("key", "w", True), self.inputs.log)

    def test_an_untracked_window_skips_focus_checks(self):
        self.desktop.foreground = None  # the Linux backend allowed an untracked window
        env = self.make_env()
        env.reset()
        self.assertIsNone(env.game_hwnd)
        self.desktop.foreground = 9
        self.assertFalse(env._assert_game_focus())
        self.assertFalse(env.refocus_game_window())

    def test_capslock_is_switched_off_at_reset(self):
        self.desktop.capslock = True
        env = self.make_env()
        env.reset()
        self.assertEqual(self.inputs.log[:2], [("key", "capslock", True), ("key", "capslock", False)])

    def test_close_stops_capture_and_closes_the_input_device(self):
        env = self.make_env()
        self.assertEqual(self.desktop.inputs_open, 1)
        env.close()
        self.assertEqual((self.desktop.inputs_open, self.desktop.captures_stopped), (0, 1))


@unittest.skipUnless(LINUX, "Linux backend")
class StopControllerTests(unittest.TestCase):
    def test_hotkey_sets_the_stop_event_and_releases_its_reader(self):
        state = {"pressed": False, "closed": 0}

        class Desktop:
            @staticmethod
            def stop_chord_reader():
                return (lambda: state["pressed"]), (lambda: state.update(closed=state["closed"] + 1))

        with patch.object(stop_hotkey, "platform_modules", return_value=(Desktop, None)):
            with stop_hotkey.StopController() as stop:
                stop.check()
                state["pressed"] = True
                self.assertTrue(stop.event.wait(2))
                with self.assertRaises(KeyboardInterrupt):
                    stop.check()
        self.assertEqual(state["closed"], 1)


if __name__ == "__main__":
    unittest.main()
