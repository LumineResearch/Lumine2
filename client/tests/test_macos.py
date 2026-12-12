"""macOS backend logic with fake pyobjc modules (runs on every platform).

The real ScreenCaptureKit, Quartz and Accessibility calls were exercised on GitHub's
macOS 15 and 26 runners; these tests pin down the logic around them.
"""
import ast
from contextlib import redirect_stdout
import importlib
import importlib.util
import io
from pathlib import Path
import sys
import threading
import types
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

INPUT = "lumine2_client.env.macos_input"
DESKTOP = "lumine2_client.env.macos_desktop"


def windows_key_names():
    """Names of windows_input.KEYBOARD_MAPPING without importing it (it needs Windows)."""
    source = (ROOT / "lumine2_client/env/windows_input.py").read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "KEYBOARD_MAPPING":
            return {key.value for key in node.value.keys}
    raise AssertionError("KEYBOARD_MAPPING not found")


def use_fakes(test, **fakes):
    """Import the macOS modules against fake pyobjc modules for one test.

    A submodule stays reachable as an attribute of its package even after it left
    sys.modules, so the attributes are swapped and restored too; otherwise a later
    import on a real Mac would get the module that was built on the fakes.
    """
    import lumine2_client.env as package
    names = ("macos_input", "macos_desktop")
    saved = {name: getattr(package, name) for name in names if hasattr(package, name)}

    def restore_attributes():
        for name in names:
            if name in saved:
                setattr(package, name, saved[name])
            elif hasattr(package, name):
                delattr(package, name)

    patcher = mock.patch.dict(sys.modules, fakes)
    patcher.start()
    test.addCleanup(restore_attributes)
    test.addCleanup(patcher.stop)  # runs first: sys.modules as before the test
    for name in names:
        sys.modules.pop(f"{package.__name__}.{name}", None)
        if hasattr(package, name):
            delattr(package, name)


class FakeQuartz(types.ModuleType):
    """Records posted events; constants are their own names to keep assertions readable."""

    NAMES = ("kCGEventKeyDown", "kCGEventKeyUp", "kCGEventFlagsChanged", "kCGEventMouseMoved",
             "kCGEventLeftMouseDown", "kCGEventLeftMouseUp", "kCGEventLeftMouseDragged",
             "kCGEventRightMouseDown", "kCGEventRightMouseUp", "kCGEventRightMouseDragged",
             "kCGEventOtherMouseDown", "kCGEventOtherMouseUp", "kCGEventOtherMouseDragged",
             "kCGMouseButtonLeft", "kCGMouseButtonRight", "kCGMouseButtonCenter",
             "kCGHIDEventTap", "kCGEventSourceStateHIDSystemState", "kCGScrollEventUnitLine",
             "kCGMouseEventDeltaX", "kCGMouseEventDeltaY")

    def __init__(self):
        super().__init__("Quartz")
        for name in self.NAMES:
            setattr(self, name, name)
        self.kCGEventFlagMaskAlphaShift = 0x10000
        self.kCGEventFlagMaskShift = 0x20000
        self.kCGEventFlagMaskControl = 0x40000
        self.kCGEventFlagMaskAlternate = 0x80000
        self.kCGEventFlagMaskCommand = 0x100000
        self.kCGWindowListOptionOnScreenOnly = 1 << 0
        self.kCGWindowListOptionIncludingWindow = 1 << 3
        self.kCGWindowListExcludeDesktopElements = 1 << 4
        self.kCVPixelBufferLock_ReadOnly = 1
        self.posted, self.cursor, self.allowed = [], (500.0, 400.0), True
        self.bounds = ((0.0, 0.0), (1920.0, 1080.0))
        self.windows = []

    def CGPreflightPostEventAccess(self): return self.allowed
    def CGRequestPostEventAccess(self): return self.allowed
    def CGEventSourceCreate(self, state): return ("source", state)
    def CGEventCreateKeyboardEvent(self, source, code, down):
        return {"kind": self.kCGEventKeyDown if down else self.kCGEventKeyUp, "code": code, "fields": {}}
    def CGEventCreateMouseEvent(self, source, kind, point, button):
        return {"kind": kind, "point": tuple(point), "button": button, "fields": {}}
    def CGEventCreateScrollWheelEvent(self, source, unit, count, wheel):
        return {"kind": "scroll", "unit": unit, "count": count, "wheel": wheel, "fields": {}}
    def CGEventSetType(self, event, kind): event["kind"] = kind
    def CGEventSetFlags(self, event, flags): event["flags"] = flags
    def CGEventSetIntegerValueField(self, event, field, value): event["fields"][field] = value
    def CGEventPost(self, tap, event): self.posted.append(event)
    def CGWarpMouseCursorPosition(self, point): self.cursor = tuple(point)
    def CGEventCreate(self, source): return {}
    def CGEventGetLocation(self, event): return types.SimpleNamespace(x=self.cursor[0], y=self.cursor[1])
    def CGGetDisplaysWithPoint(self, point, limit, displays, count): return 0, (1,), 1
    def CGDisplayBounds(self, display):
        (x, y), (w, h) = self.bounds
        return types.SimpleNamespace(origin=types.SimpleNamespace(x=x, y=y),
                                     size=types.SimpleNamespace(width=w, height=h))

    def CGWindowListCopyWindowInfo(self, option, window):
        if option & self.kCGWindowListOptionIncludingWindow:
            return [info for info in self.windows if info["kCGWindowNumber"] == window]
        return list(self.windows)

    # A CVPixelBuffer is a dict here: width, height, stride, data, locks.
    def CVPixelBufferLockBaseAddress(self, image, flags): image["locks"] += 1; return 0
    def CVPixelBufferUnlockBaseAddress(self, image, flags): image["locks"] -= 1; return 0
    def CVPixelBufferGetWidth(self, image): return image["width"]
    def CVPixelBufferGetHeight(self, image): return image["height"]
    def CVPixelBufferGetBytesPerRow(self, image): return image["stride"]
    def CVPixelBufferGetBaseAddress(self, image):
        return types.SimpleNamespace(as_buffer=lambda size: memoryview(image["data"])[:size])


class FakeHIServices(types.ModuleType):
    """Accessibility: the focused application and the frontmost attribute."""

    def __init__(self):
        super().__init__("HIServices")
        self.kAXFocusedApplicationAttribute = "AXFocusedApplication"
        self.kAXFrontmostAttribute = "AXFrontmost"
        self.trusted, self.focused_pid, self.set_error = True, 0, 0
        self.set_calls = []

    def AXIsProcessTrusted(self): return self.trusted
    def AXUIElementCreateSystemWide(self): return ("system-wide",)
    def AXUIElementCreateApplication(self, pid): return ("application", pid)
    def AXUIElementCopyAttributeValue(self, element, attribute, value):
        if (element, attribute) == (("system-wide",), "AXFocusedApplication") and self.focused_pid:
            return 0, ("application", self.focused_pid)
        return -25212, None  # kAXErrorNoValue
    def AXUIElementGetPid(self, element, pid): return 0, element[1]
    def AXUIElementSetAttributeValue(self, element, attribute, value):
        self.set_calls.append((element, attribute, value))
        return self.set_error


class FakeCoreMedia(types.ModuleType):
    def __init__(self):
        super().__init__("CoreMedia")

    def CMSampleBufferGetImageBuffer(self, sample): return sample["image"]


class MacInputTests(unittest.TestCase):
    def setUp(self):
        self.quartz = FakeQuartz()
        use_fakes(self, Quartz=self.quartz)
        self.inputs = importlib.import_module(INPUT)

    def test_key_names_match_the_windows_table(self):
        self.assertEqual(set(self.inputs.KEYBOARD_MAPPING), windows_key_names())

    def test_codes_match_apple_virtual_key_codes(self):
        # Spot checks against HIToolbox/Events.h (kVK_*), independent of the table.
        expected = {"a": 0x00, "s": 0x01, "w": 0x0D, "q": 0x0C, "1": 0x12, "0": 0x1D,
                    "space": 0x31, "enter": 0x24, "tab": 0x30, "escape": 0x35,
                    "backspace": 0x33, "shift": 0x38, "ctrl": 0x3B, "alt": 0x3A, "win": 0x37,
                    "f1": 0x7A, "f12": 0x6F, "left": 0x7B, "right": 0x7C, "down": 0x7D, "up": 0x7E}
        for name, code in expected.items():
            self.assertEqual(self.inputs.KEYBOARD_MAPPING[name], code, name)

    def test_missing_accessibility_permission_is_explained(self):
        self.quartz.allowed = False
        with self.assertRaisesRegex(RuntimeError, "Accessibility"):
            self.inputs.open_device()

    def test_unknown_key_is_refused_without_an_event(self):
        self.assertFalse(self.inputs.set_key("nosuchkey", True))
        self.assertEqual(self.quartz.posted, [])

    def test_a_held_modifier_is_a_flags_change_and_flags_later_keys(self):
        for name, pressed in (("shift", True), ("a", True), ("a", False), ("shift", False)):
            self.assertTrue(self.inputs.set_key(name, pressed))
        self.assertEqual([e["kind"] for e in self.quartz.posted],
                         ["kCGEventFlagsChanged", "kCGEventKeyDown", "kCGEventKeyUp", "kCGEventFlagsChanged"])
        self.assertEqual([e["flags"] for e in self.quartz.posted], [0x20000, 0x20000, 0x20000, 0])

    def test_relative_move_carries_the_raw_delta_and_stays_on_the_display(self):
        self.quartz.cursor = (1900.0, 10.0)
        self.inputs.move_mouse(60, -30)
        event = self.quartz.posted[-1]
        self.assertEqual(event["kind"], "kCGEventMouseMoved")
        self.assertEqual(event["point"], (1919.0, 0.0))
        self.assertEqual(event["fields"], {"kCGMouseEventDeltaX": 60, "kCGMouseEventDeltaY": -30})

    def test_no_movement_posts_nothing(self):
        self.inputs.move_mouse(0, 0)
        self.assertEqual(self.quartz.posted, [])

    def test_moving_with_a_held_button_is_a_drag(self):
        self.inputs.set_mouse_button("left", True)
        self.inputs.move_mouse(5, 5)
        self.assertEqual(self.quartz.posted[-1]["kind"], "kCGEventLeftMouseDragged")
        self.inputs.set_mouse_button("left", False)
        self.inputs.move_mouse(5, 5)
        self.assertEqual(self.quartz.posted[-1]["kind"], "kCGEventMouseMoved")

    def test_scroll_posts_line_units(self):
        self.inputs.scroll(-2)
        event = self.quartz.posted[-1]
        self.assertEqual((event["unit"], event["count"], event["wheel"]), ("kCGScrollEventUnitLine", 1, -2))

    def test_close_releases_everything_still_held(self):
        self.inputs.set_key("w", True)
        self.inputs.set_key("ctrl", True)
        self.inputs.set_mouse_button("right", True)
        self.quartz.posted.clear()
        self.inputs.close_device()
        released = {(e["kind"], e.get("code"), e.get("button")) for e in self.quartz.posted}
        self.assertEqual(released, {("kCGEventKeyUp", 0x0D, None),
                                    ("kCGEventFlagsChanged", 0x3B, None),
                                    ("kCGEventRightMouseUp", None, "kCGMouseButtonRight")})
        self.quartz.posted.clear()
        self.inputs.close_device()
        self.assertEqual(self.quartz.posted, [])


class MacDesktopHelperTests(unittest.TestCase):
    def setUp(self):
        use_fakes(self, Quartz=FakeQuartz())
        self.desktop = importlib.import_module(DESKTOP)

    def test_main_display_is_monitor_one_then_left_to_right(self):
        displays = [{"id": 7, "x": -1920, "y": 0}, {"id": 3, "x": 0, "y": 0}, {"id": 9, "x": 1920, "y": 0}]
        self.assertEqual([d["id"] for d in self.desktop.order_displays(displays, main_id=3)], [3, 7, 9])

    def test_front_window_is_the_first_normal_window_of_the_app(self):
        infos = [{"kCGWindowOwnerPID": 5, "kCGWindowLayer": 25, "kCGWindowNumber": 1},
                 {"kCGWindowOwnerPID": 9, "kCGWindowLayer": 0, "kCGWindowNumber": 2},
                 {"kCGWindowOwnerPID": 5, "kCGWindowLayer": 0, "kCGWindowNumber": 3},
                 {"kCGWindowOwnerPID": 5, "kCGWindowLayer": 0, "kCGWindowNumber": 4}]
        self.assertEqual(self.desktop.front_window(infos, 5), 3)
        self.assertEqual(self.desktop.front_window(infos, 42), 0)

    def test_padded_rows_become_a_bgra_frame(self):
        width, height, stride = 3, 2, 16  # 12 bytes of pixels + 4 bytes padding per row
        raw = bytes(range(stride * height))
        frame = self.desktop.frame_from_rows(raw, width, height, stride)
        self.assertEqual(frame.shape, (2, 3, 4))
        self.assertTrue(np.array_equal(frame[1, 0], [16, 17, 18, 19]))

    def test_stop_chord_needs_ctrl_and_f12(self):
        for held, expected in (({0x3B, 0x6F}, True), ({0x3E, 0x6F}, True), ({0x6F}, False), ({0x3B}, False)):
            with self.subTest(held=held):
                self.assertEqual(self.desktop.stop_chord_down(held.__contains__), expected)


class MacFocusTests(unittest.TestCase):
    """Focus is read and set through Accessibility: in a process without a running
    main loop NSWorkspace reports a stale frontmost app, and macOS 15/26 ignore
    NSRunningApplication.activateWithOptions_ from the client (seen on the runners)."""

    def setUp(self):
        self.quartz, self.ax = FakeQuartz(), FakeHIServices()
        use_fakes(self, Quartz=self.quartz, HIServices=self.ax)
        self.desktop = importlib.import_module(DESKTOP)
        # Front to back: another app's window above the game's, as after Finder took the focus.
        self.quartz.windows = [
            {"kCGWindowOwnerPID": 9, "kCGWindowLayer": 0, "kCGWindowNumber": 2, "kCGWindowName": "Other"},
            {"kCGWindowOwnerPID": 5, "kCGWindowLayer": 0, "kCGWindowNumber": 3, "kCGWindowName": "Game"}]

    def test_foreground_is_the_front_window_of_the_focused_app(self):
        self.ax.focused_pid = 5
        self.assertEqual(self.desktop.foreground_game_window(), (3, 5))
        self.assertEqual(self.desktop.foreground_window(), 3)
        self.ax.focused_pid = 9
        self.assertEqual(self.desktop.foreground_window(), 2)

    def test_no_focused_app_is_no_foreground_window(self):
        self.assertEqual(self.desktop.foreground_game_window(), (0, None))

    def test_activation_makes_the_window_owner_frontmost(self):
        self.assertIsNone(self.desktop.activate_window(3))
        self.assertEqual(self.ax.set_calls, [(("application", 5), "AXFrontmost", True)])

    def test_refused_or_closed_activation_is_reported(self):
        self.ax.set_error = -25200  # kAXErrorFailure
        self.assertIsInstance(self.desktop.activate_window(3), RuntimeError)
        self.ax.set_calls.clear()
        self.assertIsInstance(self.desktop.activate_window(99), RuntimeError)
        self.assertEqual(self.ax.set_calls, [])

    def test_focus_tracking_needs_accessibility(self):
        self.ax.trusted = False
        with self.assertRaisesRegex(RuntimeError, "Accessibility"):
            self.desktop.open_input()

    def bind_game(self):
        self.ax.focused_pid = 5
        self.quartz.windows[1]["kCGWindowBounds"] = {"X": 100, "Y": 200, "Width": 640, "Height": 480}
        self.desktop.center_pointer(3)
        return self.desktop.macos_input

    def test_motion_losing_focus_during_construction_never_reaches_quartz_post(self):
        inputs = self.bind_game()
        create = self.quartz.CGEventCreateMouseEvent

        def switch_app(*args):
            event = create(*args)
            self.ax.focused_pid = 9
            return event

        with mock.patch.object(self.quartz, "CGEventCreateMouseEvent", switch_app):
            self.assertTrue(inputs.move_mouse(-10, -5))  # dropped; the next focus check pauses
        self.assertEqual(self.quartz.posted, [])

    def test_rejects_another_window_of_same_app_and_reused_window_id(self):
        inputs = self.bind_game()
        self.quartz.windows.insert(0, {"kCGWindowOwnerPID": 5, "kCGWindowLayer": 0, "kCGWindowNumber": 4})
        self.assertTrue(inputs.scroll(1))
        self.quartz.windows.pop(0)
        self.quartz.windows[1]["kCGWindowOwnerPID"] = self.ax.focused_pid = 7
        self.assertTrue(inputs.move_mouse(1, 1))
        self.assertEqual(self.quartz.posted, [])

    def test_refused_presses_do_not_leak_releases_or_modifier_state(self):
        inputs = self.bind_game()
        self.ax.focused_pid = 0
        for send, key in ((inputs.set_key, "shift"), (inputs.set_mouse_button, "left")):
            self.assertTrue(send(key, True))  # dropped
            send(key, False)  # the action worker releases what it pressed
        inputs.release_all()
        self.assertEqual(self.quartz.posted, [])
        self.ax.focused_pid = 5
        inputs.move_mouse(1, 1)
        self.assertEqual(self.quartz.posted[0]["kind"], "kCGEventMouseMoved")
        self.assertEqual(self.quartz.posted[0]["flags"], 0)

    def test_cleanup_of_unheld_inputs_checks_focus_after_building_the_event(self):
        inputs = self.bind_game()

        def lose_focus(*args):
            self.ax.focused_pid = 9

        with mock.patch.object(self.quartz, "CGEventSetFlags", lose_focus):
            for send, key in ((inputs.set_key, "shift"), (inputs.set_mouse_button, "left")):
                self.ax.focused_pid = 5
                self.assertTrue(send(key, False))
        self.assertEqual(self.quartz.posted, [])

    def test_loss_of_focus_still_releases_held_inputs_and_close_drops_binding(self):
        inputs = self.bind_game()
        inputs.set_key("w", True)
        inputs.set_mouse_button("left", True)
        self.ax.focused_pid = 9
        self.assertTrue(inputs.move_mouse(1, 1))  # dropped
        self.desktop.close_input()
        self.assertEqual([e["kind"] for e in self.quartz.posted],
                         ["kCGEventKeyDown", "kCGEventLeftMouseDown", "kCGEventLeftMouseUp", "kCGEventKeyUp"])
        inputs.open_device()
        self.assertTrue(inputs.move_mouse(1, 1))

    def test_no_warp_if_target_is_missing_or_unfocused(self):
        # Neither ends the run: GeneralGameEnv's first focus check pauses as usual.
        original = self.quartz.cursor
        self.ax.focused_pid = 9
        for window in (0, 99, 3):
            self.desktop.center_pointer(window)
        self.assertEqual(self.quartz.cursor, original)
        # The game window is bound even while unfocused, so nothing reaches the other app.
        self.assertTrue(self.desktop.macos_input.move_mouse(1, 1))
        self.assertEqual(self.quartz.posted, [])
        # Without a window there is nothing to check, as in GeneralGameEnv.
        self.desktop.center_pointer(0)
        self.desktop.macos_input.move_mouse(1, 1)
        self.assertEqual(len(self.quartz.posted), 1)

    def test_a_switch_while_an_event_is_built_pauses_input_instead_of_ending_the_run(self):
        # GeneralGameEnv checks the focus before each event and pauses for up to 10 s
        # when it is gone. A switch that lands after that check, while the event is
        # built, must not reach the other app, and must not end the run either.
        if importlib.util.find_spec("gymnasium") is None:  # game_env needs it
            self.skipTest("gymnasium is not installed")
        inputs = self.bind_game()
        game_env = self.import_game_env(inputs)
        env = game_env.GeneralGameEnv.__new__(game_env.GeneralGameEnv)
        env.running, env.stop_event = True, threading.Event()
        env._executing_realtime, env._focus_wait_seconds = True, 0.0
        env.action_duration, env.active_keys, env.game_hwnd = 0.0, set(), 3

        def wait(seconds):
            if seconds > 0:  # waiting for the focus, not the end of a slice
                self.ax.focused_pid = 5  # the user switches back
        env._wait = wait

        create = self.quartz.CGEventCreateMouseEvent

        def switch_app(*args):
            self.ax.focused_pid = 9
            return create(*args)

        output = io.StringIO()
        with redirect_stdout(output):
            env._execute_one_step(((0, 0, 0), ["w"]))
            with mock.patch.object(self.quartz, "CGEventCreateMouseEvent", switch_app):
                env._execute_one_step(((-10, -5, 0), ["w"]))
            env._execute_one_step(((3, 4, 0), ["w"]))
        moves = [(e["fields"]["kCGMouseEventDeltaX"], e["fields"]["kCGMouseEventDeltaY"])
                 for e in self.quartz.posted if e["kind"] == "kCGEventMouseMoved"]
        self.assertEqual(moves, [(3, 4)])
        self.assertEqual([e["kind"] for e in self.quartz.posted if e["kind"] != "kCGEventMouseMoved"],
                         ["kCGEventKeyDown", "kCGEventKeyUp", "kCGEventKeyDown"])  # W, paused, back
        self.assertIn("Game lost focus; input paused", output.getvalue())
        self.assertIn("Game focus restored", output.getvalue())

    def import_game_env(self, inputs):
        """game_env bound to the fake-backed macOS modules, removed again after the test."""
        import lumine2_client.env as package
        name = "lumine2_client.env.game_env"
        saved_module, saved_attr = sys.modules.pop(name, None), getattr(package, "game_env", None)

        def restore():
            sys.modules.pop(name, None)
            if saved_module is not None:
                sys.modules[name] = saved_module
            if saved_attr is not None:
                setattr(package, "game_env", saved_attr)
            elif hasattr(package, "game_env"):
                delattr(package, "game_env")

        self.addCleanup(restore)
        with mock.patch("lumine2_client.env.platform_modules", return_value=(self.desktop, inputs)):
            return importlib.import_module(name)


class MacCaptureSampleTests(unittest.TestCase):
    """What the ScreenCaptureKit output callback does with a sample buffer."""

    def setUp(self):
        self.quartz = FakeQuartz()
        use_fakes(self, Quartz=self.quartz, CoreMedia=FakeCoreMedia())
        self.desktop = importlib.import_module(DESKTOP)
        self.stored, self.failed = [], []
        self.capture = self.desktop._Capture(lambda frame: self.stored.append(frame.copy()),
                                             self.failed.append, lambda: None, None, 60.0)
        self.image = {"width": 3, "height": 2, "stride": 16, "data": bytes(range(32)), "locks": 0}

    def test_an_idle_sample_without_pixels_stores_nothing(self):
        self.capture.on_sample({"image": None})
        self.assertEqual((self.stored, self.failed), ([], []))

    def test_a_sample_is_stored_as_bgra_once_per_interval(self):
        self.capture.on_sample({"image": self.image})
        self.capture.on_sample({"image": self.image})  # within min_capture_interval
        self.assertEqual(len(self.stored), 1)
        self.assertEqual(self.stored[0].shape, (2, 3, 4))
        self.assertTrue(np.array_equal(self.stored[0][1, 0], [16, 17, 18, 19]))
        self.assertEqual(self.image["locks"], 0)

    def test_a_failing_sample_is_reported_and_unlocked(self):
        error = ValueError("broken frame")
        self.capture.store_frame = mock.Mock(side_effect=error)
        self.capture.on_sample({"image": self.image})
        self.assertEqual(self.failed, [error])
        self.assertEqual(self.image["locks"], 0)


class PlatformDispatchTests(unittest.TestCase):
    def test_macos_gets_the_macos_backend(self):
        use_fakes(self, Quartz=FakeQuartz())
        with mock.patch.object(sys, "platform", "darwin"):
            from lumine2_client import env
            desktop, inputs = env.platform_modules()
        self.assertEqual((desktop.__name__, inputs.__name__), (DESKTOP, INPUT))


if __name__ == "__main__":
    unittest.main()