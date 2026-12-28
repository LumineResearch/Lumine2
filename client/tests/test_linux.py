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
import re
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

    from lumine2_client.env import (kwin_capture, linux_capture, linux_desktop, linux_input,
                                    linux_x11, stop_hotkey)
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
            return {key.value: value for key, value in zip(node.value.keys, node.value.values, strict=True)}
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
        self.accepts = None  # bytes taken per write; None takes everything

    def open(self, path, flags):
        self.path, self.flags = path, flags
        return 99

    def ioctl(self, fd, request, argument=0):
        self.ioctls.append((request, argument))
        return 0

    def write(self, fd, data):
        data = bytes(data)
        if self.accepts is not None:
            data = data[:self.accepts]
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
        # Write-only and blocking: a non-blocking descriptor could refuse an event.
        self.assertEqual(self.kernel.flags & os.O_ACCMODE, os.O_WRONLY)
        self.assertFalse(self.kernel.flags & os.O_NONBLOCK)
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

    def test_a_short_write_is_continued_until_every_event_is_sent(self):
        self.kernel.accepts = 24  # one input_event per write
        self.assertTrue(linux_input.move_mouse(-5, 7))
        self.assertEqual(self.kernel.written, [event(2, 0, -5), event(2, 1, 7), SYN])

    def test_a_write_that_takes_nothing_is_reported(self):
        self.kernel.accepts = 0
        self.assertFalse(linux_input.set_key("w", True))
        self.assertEqual(len(self.kernel.written), 1)  # no endless retry

    def test_unknown_key_is_refused_without_an_event(self):
        self.assertFalse(linux_input.set_key("no-such-key", True))
        self.assertEqual(self.kernel.written, [])

    def test_close_destroys_the_device(self):
        linux_input.open_device()
        linux_input.close_device()
        self.assertEqual(self.kernel.ioctls[-1][0], 0x5502)  # UI_DEV_DESTROY
        self.assertEqual(self.kernel.closed, [99])

    def test_the_absolute_pointer_is_a_device_of_its_own(self):
        linux_input.open_pointer()
        linux_input.open_pointer()  # idempotent
        requests = [request for request, _ in self.kernel.ioctls]
        self.assertEqual(requests.count(0x5501), 1)  # UI_DEV_CREATE
        self.assertIn((0x40045564, 3), self.kernel.ioctls)  # UI_SET_EVBIT, EV_ABS
        self.assertNotIn((0x40045564, 2), self.kernel.ioctls)  # no EV_REL on this device
        keys = {argument for request, argument in self.kernel.ioctls if request == 0x40045565}
        self.assertEqual(keys, {0x110})  # one button, so libinput adopts it as a pointer
        axes = {argument for request, argument in self.kernel.ioctls if request == 0x40045567}
        self.assertEqual(axes, {0, 1})  # UI_SET_ABSBIT: ABS_X, ABS_Y
        # struct uinput_abs_setup: __u16 code, padding, six __s32 of input_absinfo.
        self.assertEqual(linux_input._ABS_SETUP.format, "Hxxiiiiii")
        self.assertEqual(linux_input._ABS_SETUP.size, 28)
        ranges = [struct.unpack("Hxxiiiiii", argument)
                  for request, argument in self.kernel.ioctls if request == 0x401C5504]
        self.assertEqual([(code, low, high) for code, _, low, high, *_ in ranges],
                         [(0, 0, 65535), (1, 0, 65535)])  # UI_ABS_SETUP
        setup = dict(self.kernel.ioctls)[0x405C5503]
        self.assertEqual(setup[8:88].rstrip(b"\0"), b"Lumine2 virtual pointer")
        linux_input.close_device()
        self.assertEqual(self.kernel.ioctls[-1][0], 0x5502)

    def test_a_placement_spans_every_monitor(self):
        desktop = (0, 0, 9000, 2160)  # two monitors side by side
        self.assertTrue(linux_input.place_pointer(7080, 1080, desktop))
        self.assertTrue(linux_input.place_pointer(-50, 99999, desktop))  # clamped
        self.assertEqual(self.kernel.written, [
            event(3, 0, int(7080.5 * 65536 / 9000)) + event(3, 1, int(1080.5 * 65536 / 2160)) + SYN,
            event(3, 0, 0) + event(3, 1, 65535) + SYN,
        ])
        self.assertFalse(linux_input.place_pointer(1, 1, (0, 0, 0, 0)))

    def placed_pixels(self, size, origin=0):
        """Where libinput puts each pixel of one axis: value * size / (max - min + 1)."""
        pixels = []
        for pixel in range(origin, origin + size):
            del self.kernel.written[:]
            linux_input.place_pointer(pixel, 0, (origin, 0, size, 1080))
            # The first event sets ABS_X, or moves it off a repeated value first.
            values = [struct.unpack_from("llHHi", self.kernel.written[0], offset)[2:]
                      for offset in range(0, len(self.kernel.written[0]), 24)]
            value = [value for kind, code, value in values if (kind, code) == (3, 0)][-1]
            pixels.append(origin + value * size // 65536)
        return pixels

    def test_every_pixel_is_placed_on_itself(self):
        # Scaling over size - 1 put x = 1911 of 1920 at 1911.97, a pixel off
        # for a compositor that rounds; pixel centres survive either rounding.
        for size in (1920, 2560, 3440, 3840, 9000):
            with self.subTest(size=size):
                self.assertEqual(self.placed_pixels(size), list(range(size)))
        self.assertEqual(self.placed_pixels(1920, origin=-1920), list(range(-1920, 0)))

    def test_the_same_spot_twice_still_moves_the_pointer(self):
        # The kernel ignores an absolute value equal to the current one; the
        # pointer may have been moved by the real mouse in between.
        desktop = (0, 0, 1920, 1080)
        linux_input.place_pointer(960, 540, desktop)
        linux_input.place_pointer(960, 540, desktop)
        x, y = int(960.5 * 65536 / 1920), int(540.5 * 65536 / 1080)
        self.assertEqual(self.kernel.written, [
            event(3, 0, x) + event(3, 1, y) + SYN,
            event(3, 0, x - 1) + event(3, 0, x) + event(3, 1, y) + SYN,
        ])

    def test_the_first_placement_on_the_initial_position_moves_the_pointer(self):
        # A new device reports 0 on both axes (UI_ABS_SETUP), so a first
        # placement on that value needs the step off as well.
        desktop = (0, 0, 70000, 70000)
        self.assertTrue(linux_input.place_pointer(0, 0, desktop))
        self.assertEqual(self.kernel.written, [
            event(3, 0, 1) + event(3, 0, 0) + event(3, 1, 0) + SYN,
        ])

    def test_a_placement_that_was_not_sent_is_not_remembered(self):
        desktop = (0, 0, 1920, 1080)
        x, y = int(960.5 * 65536 / 1920), int(540.5 * 65536 / 1080)
        self.kernel.accepts = 0
        self.assertFalse(linux_input.place_pointer(960, 540, desktop))
        self.kernel.accepts = None
        del self.kernel.written[:]
        self.assertTrue(linux_input.place_pointer(960, 540, desktop))
        self.assertTrue(linux_input.place_pointer(960, 540, desktop))
        self.assertEqual(self.kernel.written, [
            event(3, 0, x) + event(3, 1, y) + SYN,  # the device never held this position
            event(3, 0, x - 1) + event(3, 0, x) + event(3, 1, y) + SYN,
        ])

    def test_close_reaches_the_pointer_when_the_first_device_fails(self):
        descriptors = iter((7, 8))

        def failing_destroy(fd, request, argument=0):
            self.kernel.ioctl(fd, request, argument)
            if (fd, request) == (7, 0x5502):  # UI_DEV_DESTROY of the first device
                raise OSError("device is gone")
            return 0

        with patch("lumine2_client.env.linux_input.os.open", lambda path, flags: next(descriptors)), \
                patch("lumine2_client.env.linux_input.fcntl.ioctl", failing_destroy):
            linux_input.open_device()
            linux_input.open_pointer()
            with self.assertRaises(OSError):
                linux_input.close_device()
        self.assertEqual(self.kernel.closed, [7, 8])
        self.assertEqual([request for request, _ in self.kernel.ioctls].count(0x5502), 2)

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

    def capture(self, width, height, frames, linger=True, store_frame=None, **options):
        environment = {"FAKE_FRAMES": str(frames), "FAKE_LINGER": "1" if linger else ""}
        patcher = patch.dict(os.environ, environment)
        patcher.start()
        self.addCleanup(patcher.stop)
        capture = linux_capture.Capture(
            lambda fd: [str(self.launcher),
                        *linux_capture.pipeline(["testsrc"], width, height, fd, keep_aspect=True)],
            width, height, store_frame=store_frame or self.sink.store,
            capture_failed=self.sink.fail, capture_closed=self.sink.closed.set,
            stop_event=self.stop_event, **options)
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

    def test_a_stop_that_races_the_reader_exit_is_an_interrupt(self):
        class LateStop:
            """Unset at the first check, set once the reader has ended."""

            def __init__(self):
                self.checks = 0

            def is_set(self):
                self.checks += 1
                return self.checks > 1

        reader = threading.Thread(target=lambda: None)
        reader.start()
        reader.join()
        capture = linux_capture.Capture(
            lambda fd: [], 4, 2, store_frame=self.sink.store, capture_failed=self.sink.fail,
            capture_closed=self.sink.closed.set, stop_event=LateStop())
        capture._thread = reader  # ended by the stop, without a failure
        with self.assertRaises(KeyboardInterrupt):
            capture.wait_for_first_frame()

    def test_a_reader_that_ends_without_a_failure_is_reported_plainly(self):
        reader = threading.Thread(target=lambda: None)
        reader.start()
        reader.join()
        capture = linux_capture.Capture(
            lambda fd: [], 4, 2, store_frame=self.sink.store, capture_failed=self.sink.fail,
            capture_closed=self.sink.closed.set, stop_event=self.stop_event)
        capture._thread = reader
        with self.assertRaisesRegex(RuntimeError, "stopped before its first frame") as raised:
            capture.wait_for_first_frame()
        self.assertNotIn("None", str(raised.exception))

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
        arguments = linux_capture.pipeline(["pipewiresrc", "fd=7", "path=42"], 1920, 1080, 9,
                                           keep_aspect=True)
        self.assertEqual(arguments[:3], ["pipewiresrc", "fd=7", "path=42"])
        # Borders only keep the picture's shape while the output pixels are square.
        self.assertIn("add-borders=true", arguments)
        self.assertIn("video/x-raw,format=BGR,width=1920,height=1080,pixel-aspect-ratio=1/1",
                      arguments)
        self.assertEqual(arguments[-3:], ["fdsink", "fd=9", "sync=false"])
        # Only the newest frame waits, ahead of the costly conversion.
        self.assertLess(arguments.index("leaky=downstream"), arguments.index("videoconvert"))
        self.assertNotIn("videorate", arguments)

    def test_the_installer_checks_the_elements_the_pipeline_uses(self):
        arguments = linux_capture.pipeline(["SOURCE"], 4, 2, 9, keep_aspect=True)
        elements = {arguments[index + 1] for index, argument in enumerate(arguments)
                    if argument == "!" and not arguments[index + 1].startswith("video/")}
        script = (ROOT / "install.sh").read_text(encoding="utf-8")
        checked = re.search(r'for element in "\$SOURCE_ELEMENT" (.+); do', script).group(1)
        self.assertEqual(set(checked.split()), elements)

    def test_an_exact_size_region_is_copied_without_borders(self):
        arguments = linux_capture.pipeline(["ximagesrc"], 1280, 720, 9, keep_aspect=False)
        self.assertIn("add-borders=false", arguments)
        self.assertIn("video/x-raw,format=BGR,width=1280,height=720", arguments)

    def start_with(self, environment, **patches):
        """Run start_capture() against the fake launcher; return (keep_aspect, size, output)."""
        seen = []
        real_pipeline = linux_capture.pipeline

        def pipeline(source, width, height, output_fd, *, keep_aspect):
            seen.append((keep_aspect, (width, height)))
            return real_pipeline(source, width, height, output_fd, keep_aspect=keep_aspect)

        output = io.StringIO()
        with patch.dict(os.environ, {"FAKE_FRAMES": "1", "FAKE_LINGER": "1", **environment}), \
                patch.object(linux_capture.shutil, "which", return_value=str(self.launcher)), \
                patch.object(linux_capture, "pipeline", pipeline), redirect_stdout(output):
            for name in ("WAYLAND_DISPLAY", "XDG_SESSION_TYPE"):
                if name not in environment:
                    os.environ.pop(name, None)
            patchers = [patch.object(linux_capture, name, value)
                        for name, value in patches.items()]
            for patcher in patchers:
                patcher.start()
            try:
                control = linux_capture.start_capture(
                    1, store_frame=self.sink.store, capture_failed=self.sink.fail,
                    capture_closed=self.sink.closed.set, stop_event=self.stop_event)
                control.stop()
            finally:
                for patcher in patchers:
                    patcher.stop()
        return (*seen[0], output.getvalue())

    def test_an_unknown_monitor_size_is_fitted_not_stretched(self):
        read_fd, write_fd = os.pipe()
        self.addCleanup(os.close, write_fd)
        connection = type("Connection", (), {"close": lambda self: None})()
        keep_aspect, size, output = self.start_with(
            {"WAYLAND_DISPLAY": "wayland-0"}, DEFAULT_SIZE=(16, 9),
            open_portal_stream=lambda stop_event: (connection, read_fd, 42, None))
        self.assertEqual((keep_aspect, size), (True, (16, 9)))
        self.assertIn("did not report the monitor size", output)
        self.assertIn("not stretched", output)

    def test_an_x11_monitor_is_captured_at_its_own_size(self):
        keep_aspect, size, output = self.start_with(
            {"DISPLAY": ":77"}, _x11_monitor=lambda monitor_index: (0, 0, 6, 4))
        self.assertEqual((keep_aspect, size, output), (False, (6, 4), ""))

    def test_the_error_log_is_closed_by_the_reader_even_after_stop_gave_up(self):
        release = threading.Event()

        def store(frame):
            self.sink.store(frame)
            release.wait(10)  # a receiver that is still busy when stop() returns

        capture = self.capture(width=4, height=2, frames=1, store_frame=store)
        self.assertTrue(self.sink.wait_for(1))
        with patch.object(linux_capture, "STOP_SECONDS", 0.05):
            capture.stop()
        self.assertTrue(capture._thread.is_alive())
        self.assertFalse(capture._errors.closed)
        release.set()
        capture._thread.join(10)
        self.assertFalse(capture._thread.is_alive())
        self.assertTrue(capture._errors.closed)

    def test_a_reader_that_cannot_start_leaks_no_descriptor(self):
        before = set(os.listdir("/proc/self/fd"))
        capture = linux_capture.Capture(
            lambda fd: [str(self.launcher),
                        *linux_capture.pipeline(["testsrc"], 4, 2, fd, keep_aspect=True)],
            4, 2, store_frame=self.sink.store, capture_failed=self.sink.fail,
            capture_closed=self.sink.closed.set, stop_event=self.stop_event)
        with patch.dict(os.environ, {"FAKE_FRAMES": "0", "FAKE_LINGER": "1"}), \
                patch.object(linux_capture.threading.Thread, "start",
                             side_effect=RuntimeError("can't start new thread")):
            with self.assertRaisesRegex(RuntimeError, "can't start new thread"):
                capture.start()
        capture.stop()
        self.assertTrue(capture._errors.closed)
        self.assertEqual(set(os.listdir("/proc/self/fd")), before)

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


@unittest.skipUnless(LINUX, "Linux backend")
class FocusIdentityTests(unittest.TestCase):
    """An empty compositor focus proxy must not be adopted as the game."""

    class Display:
        def __init__(self, window, pid=None, title="", classes=()):
            self.window, self.pid, self.title, self.classes = window, pid, title, classes

        def active_window(self):
            return self.window

        def window_pid(self, window):
            return self.pid

        def window_title(self, window):
            return self.title

        def window_class(self, window):
            return self.classes

    def check(self, display):
        with patch.object(linux_desktop, "_x11", return_value=display), \
                patch.dict(os.environ, {linux_desktop.ALLOW_UNTRACKED_FOCUS: "0"}):
            return linux_desktop.foreground_game_window()

    def test_an_empty_focus_proxy_is_not_adopted(self):
        with self.assertRaisesRegex(RuntimeError, "cannot be tracked"):
            self.check(self.Display(0x200000))

    def test_a_window_with_a_title_is_adopted(self):
        self.assertEqual(self.check(self.Display(0x1800002, title="glxgears")),
                         (0x1800002, None))

    def test_the_untracked_opt_in_still_allows_the_proxy(self):
        display = self.Display(0x200000)
        with patch.object(linux_desktop, "_x11", return_value=display), \
                patch.dict(os.environ, {linux_desktop.ALLOW_UNTRACKED_FOCUS: "1"}):
            self.assertEqual(linux_desktop.foreground_game_window(), (None, None))


@unittest.skipUnless(LINUX and shutil.which("gst-launch-1.0"), "Requires Linux and GStreamer")
class GStreamerTests(unittest.TestCase):
    """The real pipeline, fed by a test source instead of a screen."""

    def frame(self, source_size, frame_size, keep_aspect):
        width, height = frame_size
        frames, errors = [], []
        arrived = threading.Event()

        def store(frame):
            frames.append(frame.copy())
            arrived.set()

        source = ["videotestsrc", "pattern=white", "!",
                  "video/x-raw,width={},height={},pixel-aspect-ratio=1/1".format(*source_size)]
        capture = linux_capture.Capture(
            lambda fd: [shutil.which("gst-launch-1.0"), "-q",
                        *linux_capture.pipeline(source, width, height, fd,
                                                keep_aspect=keep_aspect)],
            width, height, store_frame=store, capture_failed=errors.append,
            capture_closed=lambda: None, stop_event=threading.Event())
        self.addCleanup(capture.stop)
        capture.start()
        arrived.wait(20)
        capture.stop()
        if not frames:
            if "no element" in str(errors):
                self.skipTest(f"GStreamer lacks a plugin: {errors[0]}")
            self.fail(f"The pipeline delivered no frame: {errors}")
        return frames[0]

    def test_another_shape_gets_borders_instead_of_a_stretch(self):
        frame = self.frame((320, 200), (320, 180), keep_aspect=True)  # 16:10 into 16:9
        self.assertEqual(frame.shape, (180, 320, 3))
        lit = frame.min(axis=2) > 200
        columns = np.flatnonzero(lit.all(axis=0))
        # 180 rows of a 16:10 picture are 288 columns wide, centred in 320.
        self.assertEqual((columns[0], columns[-1]), (16, 303))
        self.assertTrue((frame[:, :16].max(axis=(0, 2)) < 50).all())
        self.assertTrue((frame[:, 304:].max(axis=(0, 2)) < 50).all())

    def test_the_same_shape_fills_the_frame(self):
        frame = self.frame((640, 360), (320, 180), keep_aspect=True)
        self.assertTrue((frame.min(axis=2) > 200).all())

    def test_an_exact_size_region_is_passed_through(self):
        frame = self.frame((321, 181), (321, 181), keep_aspect=False)  # padded rows
        self.assertEqual(frame.shape, (181, 321, 3))
        self.assertTrue((frame.min(axis=2) > 200).all())


class TestServer:
    """A throwaway Xvfb server plus a client connection acting as window manager."""

    def __init__(self, name=None):
        read_fd, write_fd = os.pipe()
        self.process = subprocess.Popen(
            ["Xvfb", *([name] if name else []), "-displayfd", str(write_fd),
             "-screen", "0", "1280x720x24", "-nolisten", "tcp"],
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
        # Where libX11 can outlive its server, this connection can be closed
        # after the server was killed, too.
        self.survives_loss = hasattr(lib, "XSetIOErrorExitHandler")
        if self.survives_loss:
            lib.XSetIOErrorExitHandler(self.display, linux_x11._on_io_exit, None)

    def atom(self, name):
        return self.lib.XInternAtom(self.display, name.encode(), False)

    def window(self, pid=None, title=None, background=0):
        window = self.lib.XCreateSimpleWindow(self.display, self.root, 0, 0, 64, 64, 0, 0,
                                              background)
        if pid is not None:
            self.set_numbers(window, "_NET_WM_PID", 6, [pid])
        if title is not None:
            data = title.encode()
            self.lib.XChangeProperty(self.display, window, self.atom("_NET_WM_NAME"),
                                     self.atom("UTF8_STRING"), 8, 0, data, len(data))
        self.lib.XMapWindow(self.display, window)
        self.sync()
        return window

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
        running = self.process.poll() is None
        if self.display and (running or self.survives_loss):
            self.lib.XCloseDisplay(self.display)
            linux_x11._lost.discard(self.display)
        self.display = None
        if running:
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
                        patch.object(linux_desktop, "_display_retry_at", 0.0)):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop(linux_desktop.ALLOW_UNTRACKED_FOCUS, None)
        self.addCleanup(linux_desktop.close_display)
        silence_stdout(self)

    def restart_server(self):
        """Kill the X server and start a new one under the same display name."""
        self.server.process.kill()
        self.server.stop()
        self.server = TestServer(self.server.name)
        self.addCleanup(self.server.stop)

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

    @unittest.skipUnless(shutil.which("gst-launch-1.0"), "Requires GStreamer")
    def test_the_x_server_is_captured_at_the_monitor_size(self):
        self.server.window(background=0xFFFFFF)  # 64x64 in the top-left corner
        frames, errors = [], []
        arrived = threading.Event()

        def store(frame):
            frames.append(frame.copy())
            arrived.set()

        with patch.dict(os.environ):
            for name in ("WAYLAND_DISPLAY", "XDG_SESSION_TYPE"):
                os.environ.pop(name, None)
            os.environ["LC_ALL"] = "C"  # untranslated "no element" below
            try:
                control = linux_capture.start_capture(
                    1, store_frame=store, capture_failed=errors.append,
                    capture_closed=lambda: None, stop_event=threading.Event())
            except RuntimeError as exc:
                if "no element" in str(exc):
                    self.skipTest(f"GStreamer lacks a plugin: {exc}")
                raise
            self.addCleanup(control.stop)
            self.assertTrue(arrived.wait(20), errors)
            control.stop()
        frame = frames[-1]
        self.assertEqual(frame.shape, (720, 1280, 3))
        self.assertTrue((frame[8:56, 8:56] > 200).all())  # the window, unscaled
        self.assertTrue((frame[100:340, 100:620] < 50).all())  # the empty root window
        # The pointer rests in the middle of the screen and is part of the picture.
        self.assertTrue((frame[340:380, 620:660] > 50).any())

    def test_a_lost_server_is_an_error_not_an_exit(self):
        if not hasattr(linux_x11._xlib(), "XSetIOErrorExitHandler"):
            self.skipTest("libX11 older than 1.8 exits the process")
        window = self.server.window(pid=1)
        self.assertTrue(linux_desktop.window_exists(window))
        self.server.process.kill()
        self.server.process.wait()
        with self.assertRaisesRegex(RuntimeError, "Lost the connection"):
            linux_desktop.foreground_window()
        # With no server left, focus reads as lost instead of failing again.
        self.assertIsNone(linux_desktop.foreground_window())
        self.assertFalse(linux_desktop.window_exists(window))

    def test_a_lost_connection_is_closed_and_replaced(self):
        if not hasattr(linux_x11._xlib(), "XSetIOErrorExitHandler"):
            self.skipTest("libX11 older than 1.8 exits the process")
        self.assertIsNone(linux_desktop.foreground_window())
        lost = linux_desktop._display
        descriptors = len(os.listdir("/proc/self/fd"))
        self.restart_server()
        with self.assertRaisesRegex(RuntimeError, "Lost the connection"):
            linux_desktop.foreground_window()
        game = self.server.window(pid=7, title="Game")
        self.server.manage([game], active=game)
        self.assertEqual(linux_desktop.foreground_game_window(), (game, 7))
        self.assertIsNot(linux_desktop._display, lost)
        self.assertFalse(lost.connected)
        # The dead connection's socket was closed, not left behind.
        self.assertEqual(len(os.listdir("/proc/self/fd")), descriptors)
        self.assertEqual(linux_x11._lost, set())

    def test_connecting_is_not_retried_on_every_call(self):
        self.server.process.kill()
        self.server.process.wait()
        with patch.object(linux_x11, "open_display", return_value=None) as connect:
            for _ in range(5):
                self.assertIsNone(linux_desktop.foreground_window())
            self.assertEqual(connect.call_count, 1)
            with patch.object(linux_desktop, "_display_retry_at", 0.0):
                self.assertIsNone(linux_desktop.foreground_window())
            self.assertEqual(connect.call_count, 2)

    def test_the_shared_connection_is_closed_and_opened_again_on_demand(self):
        game = self.server.window(pid=7)
        self.server.manage([game], active=game)
        self.assertEqual(linux_desktop.foreground_window(), game)
        display = linux_desktop._display
        linux_desktop.close_display()
        linux_desktop.close_display()  # idempotent
        self.assertIsNone(linux_desktop._display)
        self.assertFalse(display.connected)
        with self.assertRaisesRegex(RuntimeError, "is closed"):
            display.active_window()  # a stale reference fails cleanly
        with self.assertRaisesRegex(RuntimeError, "is closed"):
            display.activate(game)
        self.assertEqual(linux_desktop.foreground_window(), game)
        self.assertIsNot(linux_desktop._display, display)

    def test_the_stop_chord_reader_reconnects_to_a_new_server(self):
        if not hasattr(linux_x11._xlib(), "XSetIOErrorExitHandler"):
            self.skipTest("libX11 older than 1.8 exits the process")
        try:
            xtest = ctypes.CDLL("libXtst.so.6")
        except OSError:
            self.skipTest("libXtst is not installed")
        xtest.XTestFakeKeyEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int,
                                            ctypes.c_ulong]
        with patch.object(linux_input, "open_keyboards", return_value=[]):
            pressed, close = linux_desktop.stop_chord_reader()
        self.addCleanup(close)
        self.assertFalse(pressed())
        self.restart_server()
        with patch.object(linux_desktop, "X11_RETRY_SECONDS", 0):
            self.assertFalse(pressed())  # notices the loss
            for code in (29, 88):  # left Ctrl + F12 on the new server
                xtest.XTestFakeKeyEvent(self.server.display, code + 8, True, 0)
            self.server.sync()
            self.assertTrue(pressed())
            close()
            self.assertFalse(pressed())  # closed for good: no new connection
        self.assertEqual(linux_x11._lost, set())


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
        self.inputs_open = self.captures_stopped = self.displays_closed = 0
        self.store_frame = None

    def open_input(self):
        self.inputs_open += 1

    def close_input(self):
        self.inputs_open -= 1

    def close_display(self):
        self.displays_closed += 1

    def start_capture(self, monitor_index, *, window=None, store_frame, capture_failed,
                      capture_closed, stop_event):
        self.store_frame = store_frame
        self.captured_window = window
        return self

    def set_capture_window(self, window):
        self.captured_window = window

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

    def test_window_id_attaches_to_that_window_without_a_process_lookup(self):
        self.desktop.foreground = 9
        self.desktop.windows[21] = "Second game window"
        self.desktop.game_windows = []  # a process lookup would find nothing
        env = self.make_env(window_id=21)
        env.reset()
        self.assertEqual((env.game_hwnd, env.game_pid), (21, None))
        self.assertEqual(self.desktop.activations, [21])

    def test_a_window_id_that_is_not_open_is_an_error(self):
        env = self.make_env(window_id=0x1234)
        with self.assertRaisesRegex(RuntimeError, "0x1234 is not open"):
            env.reset()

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

    def observing_env(self):
        """An env after reset whose screen holds one frame (value 9) and does not repaint."""
        env = game_env.GeneralGameEnv()
        self.addCleanup(env.close)
        self.desktop.store_frame(np.full((4, 6, 3), 9, dtype=np.uint8))
        env.reset()
        return env

    def test_a_capture_that_takes_frames_on_request_is_asked_before_an_observation(self):
        env = self.observing_env()
        asked = []

        def fresh_frame():
            asked.append(env.frame_num)
            self.desktop.store_frame(np.full((4, 6, 3), 200, dtype=np.uint8))  # the screen now
            return True

        self.desktop.fresh_frame = fresh_frame
        frame, metadata = env.observe()
        self.assertEqual(asked, [1])
        self.assertEqual(int(frame[0, 0, 0]), 200)
        self.assertEqual(metadata["observation_frame_id"], 2)

    def test_an_unanswered_frame_request_leaves_the_newest_frame(self):
        env = self.observing_env()
        self.desktop.fresh_frame = lambda: False
        frame, metadata = env.observe()
        self.assertEqual(int(frame[0, 0, 0]), 9)
        self.assertEqual(metadata["observation_frame_id"], 1)

    def test_a_frame_dated_by_its_capture_shows_that_moment_on_both_clocks(self):
        env = game_env.GeneralGameEnv()
        self.addCleanup(env.close)
        captured, wall_clock = time.monotonic() - 0.5, time.time() - 0.5
        self.desktop.store_frame(np.full((4, 6, 3), 9, dtype=np.uint8), captured_monotonic=captured)
        self.assertEqual(env.frame_captured_monotonic, captured)
        self.assertAlmostEqual(env.frame_captured_at_unix, wall_clock, delta=0.1)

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
        self.assertEqual(self.desktop.displays_closed, 1)

    def test_close_releases_the_display_even_if_the_input_device_fails(self):
        env = self.make_env()
        with patch.object(self.desktop, "close_input", side_effect=OSError("device gone")):
            with self.assertRaisesRegex(OSError, "device gone"):
                env.close()
        self.assertEqual((self.desktop.captures_stopped, self.desktop.displays_closed), (1, 1))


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

    def controller(self, pressed, closed):
        desktop = type("Desktop", (), {
            "stop_chord_reader": staticmethod(lambda: (pressed, lambda: closed.append(True)))})
        patcher = patch.object(stop_hotkey, "platform_modules", return_value=(desktop, None))
        patcher.start()
        self.addCleanup(patcher.stop)
        return stop_hotkey.StopController()

    def test_the_reader_is_released_without_a_hotkey_press(self):
        closed = []
        with self.controller(lambda: False, closed):
            self.assertEqual(closed, [])
        self.assertEqual(closed, [True])

    def test_a_poll_that_outlasts_the_exit_still_releases_the_reader(self):
        polling, release, closed = threading.Event(), threading.Event(), []

        def pressed():
            polling.set()
            release.wait(10)  # e.g. an X server that stopped answering
            return False

        controller = self.controller(pressed, closed)
        with patch.object(stop_hotkey, "JOIN_SECONDS", 0.05):
            with controller:
                self.assertTrue(polling.wait(5))
        self.assertTrue(controller.thread.is_alive())
        self.assertEqual(closed, [])  # never closed under a poll that still runs
        release.set()
        controller.thread.join(10)
        self.assertFalse(controller.thread.is_alive())
        self.assertEqual(closed, [True])

    def test_a_failing_reader_stops_the_run_and_is_released(self):
        closed, reported = [], []

        def pressed():
            raise OSError("keyboard device vanished")

        with patch.object(threading, "excepthook", reported.append):
            with self.controller(pressed, closed) as stop:
                self.assertTrue(stop.event.wait(5))
                with self.assertRaises(KeyboardInterrupt):
                    stop.check()
        self.assertEqual(closed, [True])
        self.assertEqual([report.exc_type for report in reported], [OSError])

    def test_a_watcher_that_cannot_start_releases_the_reader(self):
        closed = []
        controller = self.controller(lambda: False, closed)
        with patch.object(threading.Thread, "start", side_effect=RuntimeError("no threads")):
            with self.assertRaisesRegex(RuntimeError, "no threads"):
                controller.__enter__()
        self.assertEqual(closed, [True])
        controller.__exit__(None, None, None)  # nothing left to wait for


@unittest.skipUnless(LINUX, "Linux backend")
class PointerConfineTests(unittest.TestCase):
    class Display:
        def __init__(self, pointer):
            self.pointer = pointer
            self.warps = []

        def window_geometry(self, window):
            return 100, 100, 200, 200

        def monitors(self):
            return [(1920, 0, 1920, 1080), (0, 0, 1920, 1080)]

        def pointer_position(self):
            return self.pointer

        def warp_pointer(self, x, y):
            self.warps.append((x, y))
            self.pointer = (x, y)

    class Clock:
        """Stands in for the time module; sleeping only moves the clock."""

        def __init__(self):
            self.now, self.slept = 1000.0, 0.0

        def monotonic(self):
            return self.now

        def sleep(self, seconds):
            self.slept += seconds
            self.now += seconds

        @property
        def waits(self):
            """How many placements were waited for until the time limit."""
            return round(self.slept / linux_desktop.POINTER_PLACE_SECONDS)

    def setUp(self):
        # These tests are about X11 sessions unless they say otherwise.
        patcher = patch.object(linux_desktop, "_wayland", return_value=False)
        self.wayland = patcher.start()
        self.addCleanup(patcher.stop)
        for name, value in (("_warp_warning", False), ("_place_wait_at", 0.0),
                            ("_place_failures", 0)):
            patcher = patch.object(linux_desktop, name, value, create=True)
            patcher.start()
            self.addCleanup(patcher.stop)

    def confine(self, pointer, env=None):
        display = self.Display(pointer)
        with patch.object(linux_desktop, "_x11", return_value=display), \
                patch.dict(os.environ, {"POINTER_CONFINE": "", **(env or {})}):
            moved = linux_desktop.confine_pointer(11)
        return moved, display.warps

    def test_a_pointer_inside_the_window_is_left_alone(self):
        moved, warps = self.confine((200, 200))
        self.assertFalse(moved)
        self.assertEqual(warps, [])

    def test_an_outside_pointer_is_clamped_to_the_window(self):
        moved, warps = self.confine((0, 500))
        self.assertTrue(moved)
        self.assertEqual(warps, [(110, 289)])  # two pixels inside the allowed area

    def test_center_moves_the_pointer_even_when_inside(self):
        display = self.Display((200, 200))
        with patch.object(linux_desktop, "_x11", return_value=display):
            self.assertTrue(linux_desktop.center_pointer(11))
        self.assertEqual(display.warps, [(199, 199)])

    def test_the_opt_out_disables_confinement(self):
        moved, warps = self.confine((0, 0), env={"POINTER_CONFINE": "0"})
        self.assertFalse(moved)
        self.assertEqual(warps, [])

    def test_an_ignored_warp_is_not_reported_as_confined(self):
        class IgnoringDisplay(self.Display):
            def warp_pointer(self, x, y):
                self.warps.append((x, y))

        display = IgnoringDisplay((0, 500))
        with patch.object(linux_desktop, "_x11", return_value=display), \
                patch.dict(os.environ, {"POINTER_CONFINE": ""}), \
                redirect_stdout(io.StringIO()):
            self.assertFalse(linux_desktop.confine_pointer(11))
        self.assertEqual(display.warps, [(110, 289)])

    def test_wayland_places_the_pointer_through_the_compositor(self):
        # XWayland ignores XWarpPointer while the pointer is over a Wayland
        # window such as the launcher; the absolute pointer works from anywhere.
        self.wayland.return_value = True
        display = self.Display((3000, 500))  # on the other monitor
        placed = []

        def place_pointer(x, y, desktop):
            placed.append((x, y, desktop))
            display.pointer = (x, y)
            return True

        with patch.object(linux_desktop, "_x11", return_value=display), \
                patch.object(linux_input, "place_pointer", place_pointer), \
                patch.dict(os.environ, {"POINTER_CONFINE": ""}):
            self.assertTrue(linux_desktop.center_pointer(11))
            display.pointer = (3000, 500)  # the model moved it onto the other monitor
            self.assertTrue(linux_desktop.confine_pointer(11))
        self.assertEqual(placed, [(199, 199, (0, 0, 3840, 1080)),
                                  (289, 289, (0, 0, 3840, 1080))])
        self.assertEqual(display.warps, [])

    def test_wayland_falls_back_to_xwarppointer_without_the_device(self):
        self.wayland.return_value = True
        display = self.Display((3000, 500))

        def no_device(x, y, desktop):
            raise RuntimeError("No permission to open /dev/uinput")

        with patch.object(linux_desktop, "_x11", return_value=display), \
                patch.object(linux_input, "place_pointer", no_device):
            self.assertTrue(linux_desktop.center_pointer(11))
        self.assertEqual(display.warps, [(199, 199)])

    def test_a_placement_that_arrives_late_is_waited_for(self):
        self.wayland.return_value = True

        class LateDisplay(self.Display):
            reads = 0

            def pointer_position(self):
                self.reads += 1
                return (199, 199) if self.reads >= 3 else (3000, 500)

        display = LateDisplay((3000, 500))
        with patch.object(linux_desktop, "_x11", return_value=display), \
                patch.object(linux_input, "place_pointer", return_value=True):
            self.assertTrue(linux_desktop.center_pointer(11))
        self.assertEqual(display.reads, 3)

    def wayland_run(self, display, land, calls):
        """Run calls() on Wayland with a fake clock; land(x, y) is the compositor."""
        self.wayland.return_value = True
        clock, placed, output = self.Clock(), [], io.StringIO()

        def place_pointer(x, y, desktop):
            placed.append((x, y))
            land(x, y)
            return True

        with patch.object(linux_desktop, "_x11", return_value=display), \
                patch.object(linux_input, "place_pointer", place_pointer), \
                patch.object(linux_desktop, "time", clock), \
                patch.dict(os.environ, {"POINTER_CONFINE": ""}), redirect_stdout(output):
            result = calls(clock)
        return result, clock, placed, output.getvalue()

    def test_a_placement_a_pixel_off_counts_as_placed(self):
        # Fractional scaling and rounding in the compositor move it by a pixel.
        display = self.Display((3000, 500))

        def land(x, y):
            display.pointer = (x + 1, y - 2)

        moved, clock, placed, output = self.wayland_run(
            display, land, lambda clock: linux_desktop.center_pointer(11))
        self.assertTrue(moved)
        self.assertEqual((clock.slept, output), (0, ""))

        def far(x, y):
            display.pointer = (x + 3, y)

        display.warp_pointer = lambda x, y: None  # the fallback is ignored

        moved, clock, _, _ = self.wayland_run(
            display, far, lambda clock: linux_desktop.center_pointer(11))
        self.assertFalse(moved)

    def test_a_clamped_placement_has_to_land_inside_the_window(self):
        class SmallWindow(self.Display):
            def window_geometry(self, window):
                return 100, 100, 6, 6  # allowed area: 101..104, aimed at 102..103

            def warp_pointer(self, x, y):
                self.warps.append((x, y))  # ignored, like the placement

        display = SmallWindow((3000, 102))

        def overshoot(x, y):
            display.pointer = (x + 1, y)

        moved, _, placed, _ = self.wayland_run(
            display, overshoot, lambda clock: linux_desktop.confine_pointer(11))
        self.assertEqual(placed, [(103, 102)])
        self.assertTrue(moved)  # 104 is a pixel off and still inside

        display.pointer = (3000, 102)

        def outside(x, y):
            display.pointer = (x + 2, y)  # 105: within the tolerance, but outside

        moved, _, _, _ = self.wayland_run(
            display, outside, lambda clock: linux_desktop.confine_pointer(11))
        self.assertFalse(moved)

    def test_an_ignored_placement_does_not_stall_every_slice(self):
        # The action loop confines up to three times per 33 ms slice.
        class IgnoringDisplay(self.Display):
            def warp_pointer(self, x, y):
                self.warps.append((x, y))

        display = IgnoringDisplay((3000, 500))

        def slices(clock):
            for _ in range(300):  # ten seconds of play
                started = clock.now
                for _ in range(3):
                    self.assertFalse(linux_desktop.confine_pointer(11))
                clock.now = max(clock.now, started + 1 / 30)

        _, clock, placed, output = self.wayland_run(display, lambda x, y: None, slices)
        # Waited for at 0 s, 2 s and 6 s; the next retry would be 8 s later.
        self.assertEqual(clock.waits, 3)
        self.assertEqual(len(placed), 900)  # still placed every time, without the wait
        self.assertEqual(len(display.warps), 900)  # and warped as the fallback
        self.assertEqual(output.count("ignored the pointer placement"), 1)

    def test_the_retry_time_grows_up_to_a_limit(self):
        display = self.Display((3000, 500))
        display.warp_pointer = lambda x, y: None
        waits = []

        def calls(clock):
            for _ in range(10):
                clock.now = linux_desktop._place_wait_at
                started = clock.now
                linux_desktop.confine_pointer(11)
                waits.append(round(linux_desktop._place_wait_at - clock.now))
                self.assertAlmostEqual(clock.now - started, 0.25, delta=0.02)

        self.wayland_run(display, lambda x, y: None, calls)
        self.assertEqual(waits, [2, 4, 8, 16, 32, 60, 60, 60, 60, 60])

    def test_one_failed_placement_is_retried_and_forgotten(self):
        display = self.Display((3000, 500))
        display.warp_pointer = lambda x, y: None
        working = []

        def land(x, y):
            if working:
                display.pointer = (x, y)

        def calls(clock):
            self.assertFalse(linux_desktop.confine_pointer(11))  # a hiccup: waited for
            self.assertEqual(clock.waits, 1)
            self.assertFalse(linux_desktop.confine_pointer(11))  # not waited for
            self.assertEqual(clock.waits, 1)
            working.append(True)
            clock.now += linux_desktop.POINTER_RETRY_SECONDS
            self.assertTrue(linux_desktop.confine_pointer(11))
            self.assertEqual(linux_desktop._place_failures, 0)
            # Later failures start over: the next one is waited for again.
            del working[:]
            display.pointer = (3000, 500)
            self.assertFalse(linux_desktop.confine_pointer(11))
            self.assertEqual(clock.waits, 2)
            self.assertAlmostEqual(linux_desktop._place_wait_at - clock.now,
                                   linux_desktop.POINTER_RETRY_SECONDS)

        self.wayland_run(display, land, calls)

    def test_a_placement_still_works_while_it_is_not_waited_for(self):
        # A compositor that only became slow keeps placing the pointer.
        display = self.Display((3000, 500))
        display.warp_pointer = lambda x, y: None
        pending = []

        def calls(clock):
            self.assertFalse(linux_desktop.confine_pointer(11))
            self.assertFalse(linux_desktop.confine_pointer(11))
            display.pointer = pending[-1]  # it arrives after the call
            self.assertFalse(linux_desktop.confine_pointer(11))  # inside: nothing to do
            return clock.waits

        waits, _, placed, _ = self.wayland_run(display, lambda x, y: pending.append((x, y)), calls)
        self.assertEqual((waits, len(placed)), (1, 2))

    def test_the_fallback_warp_does_not_end_the_skipped_wait(self):
        # XWarpPointer works over an XWayland window even where the compositor
        # ignores the absolute pointer; that must not bring the wait back.
        display = self.Display((3000, 500))

        def calls(clock):
            for _ in range(5):
                display.pointer = (3000, 500)
                self.assertTrue(linux_desktop.confine_pointer(11))
            return clock.waits

        waits, _, _, output = self.wayland_run(display, lambda x, y: None, calls)
        self.assertEqual(waits, 1)
        self.assertEqual(display.warps, [(289, 289)] * 5)
        self.assertEqual(output, "")

    def test_opening_the_input_devices_forgets_a_failed_placement(self):
        linux_desktop._place_wait_at, linux_desktop._place_failures = float("inf"), 9
        with patch.object(linux_input, "open_device"), patch.object(linux_input, "open_pointer"):
            linux_desktop.open_input()
        self.assertEqual((linux_desktop._place_wait_at, linux_desktop._place_failures), (0.0, 0))

    def test_the_absolute_pointer_is_only_created_on_wayland(self):
        opened = []
        with patch.object(linux_input, "open_device"), \
                patch.object(linux_input, "open_pointer", lambda: opened.append(True)), \
                patch.dict(os.environ, {"POINTER_CONFINE": ""}):
            linux_desktop.open_input()
            self.wayland.return_value = True
            linux_desktop.open_input()
            with patch.dict(os.environ, {"POINTER_CONFINE": "0"}):
                linux_desktop.open_input()
        self.assertEqual(opened, [True])


@unittest.skipUnless(LINUX, "Linux backend")
class KWinFrameTests(unittest.TestCase):
    # Two pixels per row; each stores blue 10..40, green 50..80, red 90..120.
    BLUE_GREEN_RED = [[[10, 50, 90], [20, 60, 100]], [[30, 70, 110], [40, 80, 120]]]

    @staticmethod
    def reply(image_format, pixels, width=2, height=2, stride=8):
        results = ({"width": ("u", width), "height": ("u", height), "stride": ("u", stride),
                    "format": ("u", image_format)},)
        return kwin_capture._frame_from_reply(results, bytes(pixels))

    def test_word_ordered_formats_are_bgra_in_memory(self):
        # RGB32 / ARGB32 (Premultiplied): 0xAARRGGBB words, B G R A on little-endian CPUs.
        pixels = [byte for row in self.BLUE_GREEN_RED for b, g, r in row for byte in (b, g, r, 255)]
        for image_format in (4, 5, 6):
            with self.subTest(image_format=image_format):
                frame = self.reply(image_format, pixels)
                self.assertEqual(frame.shape, (2, 2, 3))
                self.assertEqual(frame.tolist(), self.BLUE_GREEN_RED)

    def test_byte_ordered_formats_are_rgba_in_memory(self):
        # RGBX8888 / RGBA8888 (Premultiplied) are R G B X on every CPU; KWin
        # answered with RGBX8888 (16) on the Plasma 6 desktop this was tested on.
        pixels = [byte for row in self.BLUE_GREEN_RED for b, g, r in row for byte in (r, g, b, 255)]
        for image_format in (16, 17, 18):
            with self.subTest(image_format=image_format):
                frame = self.reply(image_format, pixels)
                self.assertEqual(frame.tolist(), self.BLUE_GREEN_RED)

    def test_word_ordered_formats_follow_the_cpu_byte_order(self):
        self.assertEqual(kwin_capture._bgr_channels(5, "little"), slice(0, 3))
        self.assertEqual(kwin_capture._bgr_channels(5, "big"), slice(3, 0, -1))
        self.assertEqual(kwin_capture._bgr_channels(16, "big"), slice(2, None, -1))
        argb = np.array([255, 90, 50, 10], dtype=np.uint8)  # A R G B, as big-endian stores it
        self.assertEqual(argb[kwin_capture._bgr_channels(5, "big")].tolist(), [10, 50, 90])
        with patch.object(kwin_capture, "_bgr_channels", lambda image_format: slice(3, 0, -1)):
            frame = self.reply(5, argb.tolist(), width=1, height=1, stride=4)
        self.assertEqual(frame.tolist(), [[[10, 50, 90]]])

    def test_row_padding_is_dropped(self):
        pixels = [10, 50, 90, 255, 0, 0, 0, 0,   # one pixel, then 4 bytes of padding
                  20, 60, 100, 255, 0, 0, 0, 0]
        frame = self.reply(5, pixels, width=1, stride=8)
        self.assertEqual(frame.tolist(), [[[10, 50, 90]], [[20, 60, 100]]])

    def test_any_size_and_row_padding_gives_the_same_contiguous_frame(self):
        # Odd sizes, a stride wider than the row and bytes after the last row.
        rng = np.random.default_rng(7)
        for width, height, padding in ((1, 1, 0), (53, 37, 3), (640, 360, 0), (641, 359, 16)):
            bgr = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
            for image_format in (4, 5, 6, 16, 17, 18):
                with self.subTest(size=(width, height), padding=padding, image_format=image_format):
                    raw = rng.integers(0, 256, (height, width + padding, 4), dtype=np.uint8)
                    raw[:, :width, :3] = bgr if image_format < 16 else bgr[:, :, ::-1]
                    frame = self.reply(image_format, raw.tobytes() + b"\x99" * 5, width=width,
                                       height=height, stride=(width + padding) * 4)
                    self.assertEqual((frame.shape, frame.dtype), ((height, width, 3), np.uint8))
                    self.assertTrue(np.array_equal(frame, bgr))
                    self.assertTrue(frame.flags.c_contiguous)

    def test_an_unsupported_pixel_format_is_rejected(self):
        # 22 is A2RGB30_Premultiplied: 32 bits per pixel, but 10-bit channels.
        for image_format in (22, 26, None):
            with self.subTest(image_format=image_format):
                with self.assertRaisesRegex(RuntimeError, "Unsupported KWin pixel format"):
                    self.reply(image_format, b"\0" * 64)

    def test_a_short_frame_is_rejected(self):
        results = ({"width": ("u", 2), "height": ("u", 2), "stride": ("u", 8),
                    "format": ("u", 16)},)
        with self.assertRaisesRegex(RuntimeError, "short frame"):
            kwin_capture._frame_from_reply(results, b"too short")

    def test_frames_include_the_mouse_cursor(self):
        # Lumine sees the cursor in its Windows and portal frames; menus are
        # unusable without it.
        sent = []

        class Connection:
            def send_and_get_reply(self, message, timeout):
                screen, options, write_fd = message.body
                sent.append((message.header.fields, screen, options))
                os.write(write_fd, bytes([1, 2, 3, 255]))
                return ({"width": ("u", 1), "height": ("u", 1), "stride": ("u", 4),
                         "format": ("u", 5)},)

        with patch.object(kwin_capture, "unwrap_msg", lambda reply: reply):
            frame = kwin_capture._capture_screen(Connection(), "DP-4")
        self.assertEqual(frame[0, 0].tolist(), [1, 2, 3])
        (_, screen, options), = sent
        self.assertEqual(screen, "DP-4")
        self.assertEqual(options, {"include-cursor": ("b", True)})


@unittest.skipUnless(LINUX, "Linux backend")
class KWinScreenTests(unittest.TestCase):
    class Display:
        def __init__(self, geometry, monitors):
            self.geometry, self.monitors = geometry, monitors

        def window_geometry(self, window):
            return self.geometry

        def named_monitors(self):
            return self.monitors

        def close(self):
            pass

    def test_the_monitor_containing_the_window_center_is_selected(self):
        display = self.Display((100, 100, 200, 200), [
            ("DP-3", 0, 0, 100, 100),
            ("DP-4", 100, 0, 300, 300),
        ])
        with patch.object(linux_x11, "open_display", return_value=display):
            self.assertEqual(kwin_capture.screen_for_window(11), "DP-4")

    def test_an_unmapped_window_is_reported(self):
        display = self.Display((0, 0, 10, 10), [("", 100, 100, 50, 50)])
        with patch.object(linux_x11, "open_display", return_value=display):
            with self.assertRaisesRegex(RuntimeError, "No named KWin monitor"):
                kwin_capture.screen_for_window(11)


@unittest.skipUnless(LINUX, "Linux backend")
class KWinCaptureTests(unittest.TestCase):
    class Connection:
        def close(self):
            pass

    def test_frames_are_stored_and_stop_closes_the_control(self):
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        frames, failed, closed = [], [], []
        stop = threading.Event()
        control = kwin_capture.KWinCapture(
            11, store_frame=lambda frame, **when: frames.append(frame), capture_failed=failed.append,
            capture_closed=lambda: closed.append(True), stop_event=stop)
        with patch.object(kwin_capture, "open_dbus_connection",
                          return_value=self.Connection()), \
                patch.object(kwin_capture, "screen_for_window", return_value="DP-4"), \
                patch.object(kwin_capture, "_capture_screen", return_value=frame), \
                patch.dict(os.environ, {"KDE_CAPTURE_FPS": "15"}):
            control.start()
            deadline = time.monotonic() + 5
            while not frames and time.monotonic() < deadline:
                time.sleep(0.02)
            control.stop()
        self.assertTrue(frames)
        self.assertEqual(failed, [])
        self.assertEqual(closed, [True])

    def test_a_window_replaced_during_the_monitor_lookup_gets_its_own_monitor(self):
        frames, failed, captured, looked_up = [], [], [], []
        control = kwin_capture.KWinCapture(
            11, store_frame=lambda frame, **when: frames.append(frame), capture_failed=failed.append,
            capture_closed=lambda: None, stop_event=threading.Event())

        def screen_for_window(window):
            looked_up.append(window)
            if window == 11:
                control.set_window(12)  # e.g. the game window adopted after the countdown
                return "DP-3"
            return "DP-4"

        def capture_screen(connection, screen):
            captured.append(screen)
            return np.zeros((1, 1, 3), dtype=np.uint8)

        with patch.object(kwin_capture, "open_dbus_connection",
                          return_value=self.Connection()), \
                patch.object(kwin_capture, "screen_for_window", screen_for_window), \
                patch.object(kwin_capture, "_capture_screen", capture_screen), \
                patch.dict(os.environ, {"KDE_CAPTURE_FPS": "15"}):
            control.start()
            deadline = time.monotonic() + 5
            while len(captured) < 3 and time.monotonic() < deadline:
                time.sleep(0.02)
            control.stop()
        self.assertEqual(failed, [])
        self.assertEqual(looked_up[:2], [11, 12])
        self.assertEqual(set(looked_up[1:]), {12})
        self.assertGreaterEqual(len(captured), 3)
        self.assertEqual(set(captured), {"DP-4"})

    def run_with_monitors(self, screens, *, frames_wanted):
        """Capture window 11 while screen_for_window answers from `screens` in turn."""
        captured, failed = [], []
        answers = iter(screens)

        def screen_for_window(window):
            answer = next(answers, screens[-1])
            if isinstance(answer, Exception):
                raise answer
            return answer

        def capture_screen(connection, screen):
            captured.append(screen)
            return np.zeros((1, 1, 3), dtype=np.uint8)

        control = kwin_capture.KWinCapture(
            11, store_frame=lambda frame, **when: None, capture_failed=failed.append,
            capture_closed=lambda: None, stop_event=threading.Event())
        with patch.object(kwin_capture, "open_dbus_connection",
                          return_value=self.Connection()), \
                patch.object(kwin_capture, "screen_for_window", screen_for_window), \
                patch.object(kwin_capture, "_capture_screen", capture_screen), \
                patch.object(kwin_capture, "SCREEN_CHECK_SECONDS", 0), \
                patch.dict(os.environ, {"KDE_CAPTURE_FPS": "15"}), \
                redirect_stdout(io.StringIO()) as output:
            control.start()
            deadline = time.monotonic() + 5
            while len(captured) < frames_wanted and time.monotonic() < deadline:
                time.sleep(0.02)
            control.stop()
        return captured, failed, output.getvalue()

    def test_the_capture_follows_a_window_moved_to_another_monitor(self):
        captured, failed, output = self.run_with_monitors(["DP-3", "DP-3", "DP-4"],
                                                          frames_wanted=4)
        self.assertEqual(failed, [])
        self.assertEqual(captured[:3], ["DP-3", "DP-3", "DP-4"])
        self.assertIn("moved to monitor DP-4", output)

    def test_a_failed_recheck_keeps_the_last_monitor(self):
        # A minimized or briefly unmapped window is not a capture failure.
        captured, failed, _ = self.run_with_monitors(
            ["DP-3", RuntimeError("no monitor"), "DP-3"], frames_wanted=3)
        self.assertEqual(failed, [])
        self.assertEqual(captured[:3], ["DP-3", "DP-3", "DP-3"])

    def test_the_first_lookup_failing_is_a_capture_failure(self):
        captured, failed, _ = self.run_with_monitors([RuntimeError("no monitor")],
                                                     frames_wanted=1)
        self.assertEqual(captured, [])
        self.assertEqual([str(exc) for exc in failed], ["no monitor"])

    def running(self, capture_screen, *, fps):
        """Capture window 11 on DP-4; returns the control, the capture time of each stored
        frame and the failures."""
        stored, failed = [], []
        control = kwin_capture.KWinCapture(
            11, store_frame=lambda frame, captured_monotonic=None: stored.append(captured_monotonic),
            capture_failed=failed.append, capture_closed=lambda: None, stop_event=threading.Event())
        for patcher in (patch.object(kwin_capture, "open_dbus_connection", return_value=self.Connection()),
                        patch.object(kwin_capture, "screen_for_window", return_value="DP-4"),
                        patch.object(kwin_capture, "_capture_screen", capture_screen),
                        patch.dict(os.environ, {"KDE_CAPTURE_FPS": str(fps)})):
            patcher.start()
            self.addCleanup(patcher.stop)
        control.start()
        self.addCleanup(control.stop)
        return control, stored, failed

    @staticmethod
    def wait_until(condition, seconds=5):
        deadline = time.monotonic() + seconds
        while not condition() and time.monotonic() < deadline:
            time.sleep(0.005)
        return condition()

    @staticmethod
    def frame():
        return np.zeros((1, 1, 3), dtype=np.uint8)

    def test_a_frame_is_dated_from_the_start_of_its_capture(self):
        # The screen is read when KWin is asked, not when the pixels have arrived.
        began = []

        def capture_screen(connection, screen):
            began.append(time.monotonic())
            time.sleep(0.05)
            return self.frame()

        _, stored, failed = self.running(capture_screen, fps=15)
        self.assertTrue(self.wait_until(lambda: stored))
        self.assertEqual(failed, [])
        self.assertIsNotNone(stored[0])
        self.assertLessEqual(stored[0], began[0])

    def test_a_requested_frame_does_not_wait_for_the_interval(self):
        control, stored, _ = self.running(lambda connection, screen: self.frame(), fps=1)
        self.assertTrue(self.wait_until(lambda: stored))
        asked = time.monotonic()
        self.assertTrue(control.fresh_frame())  # gives up long before the next second
        self.assertGreaterEqual(stored[-1], asked)

    def test_a_capture_begun_before_the_request_does_not_answer_it(self):
        under_way, finish, begun, asked, answered = threading.Event(), threading.Event(), [], [], []
        self.addCleanup(finish.set)

        def capture_screen(connection, screen):
            begun.append(time.monotonic())
            if len(begun) == 2:
                under_way.set()
                finish.wait(5)
            return self.frame()

        control, stored, _ = self.running(capture_screen, fps=15)
        self.assertTrue(under_way.wait(5))

        def ask():
            asked.append(time.monotonic())
            answered.append((control.fresh_frame(timeout=5), stored[-1]))

        thread = threading.Thread(target=ask)
        thread.start()
        time.sleep(0.05)  # the request is waiting while the second screenshot is still taken
        finish.set()
        thread.join(5)
        (arrived, captured), = answered
        self.assertTrue(arrived)
        self.assertGreaterEqual(captured, asked[0])
        self.assertGreater(captured, begun[1])

    def test_a_request_gives_up_when_no_frame_arrives(self):
        hung, taken = threading.Event(), []
        self.addCleanup(hung.set)

        def capture_screen(connection, screen):
            taken.append(screen)
            if len(taken) > 1:
                hung.wait(5)  # after the first frame KWin stops answering
            return self.frame()

        control, stored, _ = self.running(capture_screen, fps=15)
        self.assertTrue(self.wait_until(lambda: stored))
        started = time.monotonic()
        self.assertFalse(control.fresh_frame(timeout=0.05))
        self.assertLess(time.monotonic() - started, 1)

    def test_a_request_returns_at_once_after_the_capture_has_ended(self):
        def capture_screen(connection, screen):
            raise RuntimeError("KWin is gone")

        control, _, failed = self.running(capture_screen, fps=15)
        self.assertTrue(self.wait_until(lambda: failed))
        started = time.monotonic()
        self.assertFalse(control.fresh_frame(timeout=5))
        self.assertLess(time.monotonic() - started, 1)


@unittest.skipUnless(LINUX, "Linux backend")
class CaptureBackendChoiceTests(unittest.TestCase):
    """KDE uses KWin where KWin allows it; everything else keeps the portal or X11 path."""

    class Started:
        def __init__(self, window, **callbacks):
            self.window, self.started = window, False

        def start(self):
            self.started = True

    def choose(self, backend, *, available=True, refusal=None):
        portal = object()
        with patch.dict(os.environ), \
                patch.object(kwin_capture, "available", return_value=available), \
                patch.object(kwin_capture, "refusal", return_value=refusal) as asked, \
                patch.object(kwin_capture, "KWinCapture", self.Started), \
                patch.object(linux_capture, "start_capture", return_value=portal), \
                redirect_stdout(io.StringIO()) as output:
            os.environ.pop("CAPTURE_BACKEND", None)
            if backend is not None:
                os.environ["CAPTURE_BACKEND"] = backend
            control = linux_desktop.start_capture(1, window=11, store_frame=None)
        kind = "portal" if control is portal else "kwin"
        return kind, control, asked.called, output.getvalue()

    def test_kde_uses_kwin_when_kwin_hands_out_frames(self):
        kind, control, _, _ = self.choose(None)
        self.assertEqual((kind, control.window, control.started), ("kwin", 11, True))

    def test_a_kwin_that_refuses_falls_back_to_the_portal(self):
        kind, _, _, output = self.choose(
            "auto", refusal="org.kde.KWin.ScreenShot2.Error.NoAuthorized")
        self.assertEqual(kind, "portal")
        self.assertIn("NoAuthorized", output)
        self.assertIn("portal instead", output)

    def test_other_desktops_and_the_portal_setting_do_not_ask_kwin(self):
        self.assertEqual(self.choose("auto", available=False)[::2], ("portal", False))
        self.assertEqual(self.choose("portal")[::2], ("portal", False))

    def test_an_explicit_kwin_setting_fails_instead_of_falling_back(self):
        with self.assertRaisesRegex(RuntimeError, "NoAuthorized"):
            self.choose("kwin", refusal="org.kde.KWin.ScreenShot2.Error.NoAuthorized")
        with self.assertRaisesRegex(RuntimeError, "needs KDE Plasma"):
            self.choose("kwin", available=False)
        with self.assertRaisesRegex(RuntimeError, "auto, kwin or portal"):
            self.choose("pipewire")

    def test_the_refusal_is_the_error_kwin_answers_with(self):
        class Display:
            def named_monitors(self):
                return [("", 0, 0, 10, 10), ("DP-4", 0, 0, 10, 10)]

            def close(self):
                pass

        class Refused(Exception):
            name = "org.kde.KWin.ScreenShot2.Error.NoAuthorized"

        asked = []

        def capture(connection, screen):
            asked.append(screen)
            if asked == ["DP-4"]:
                raise Refused()

        with patch.object(linux_x11, "open_display", return_value=Display()), \
                patch.object(kwin_capture, "open_dbus_connection",
                             return_value=KWinCaptureTests.Connection()), \
                patch.object(kwin_capture, "_capture_screen", capture):
            self.assertEqual(kwin_capture.refusal(), Refused.name)
            self.assertIsNone(kwin_capture.refusal())
        with patch.object(linux_x11, "open_display", return_value=None):
            self.assertIn("X11/XWayland", kwin_capture.refusal())


if __name__ == "__main__":
    unittest.main()
