"""Native Wayland windows (a nested gamescope) tracked through KWin instead of X11."""

import io
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LINUX = sys.platform.startswith("linux")
if LINUX:
    from lumine2_client.env import kwin_capture, kwin_windows, linux_desktop

UUID = "{33203a5c-420f-4ae5-9928-59061f960a07}"
OTHER = "{8c9177f9-95e3-4642-88a9-59d8045f2c9b}"


class FakeTracker:
    def __init__(self, windows, active):
        self.state = kwin_windows.WindowState()
        for uuid, (resource_class, pid, caption) in windows.items():
            self.state.apply("window", (uuid, resource_class, pid, caption, "DP-4", True))
        self.state.apply("active", (active,))
        self.activated = []

    def activate(self, uuid):
        self.activated.append(uuid)
        self.state.apply("active", (uuid,))


class ProxyDisplay:
    """XWayland while a native Wayland window has focus: an empty focus proxy."""

    def __init__(self, window=0x200000, title="", pid=None, classes=()):
        self.window, self.title, self.pid, self.classes = window, title, pid, classes
        self.geometry_asked = False

    def active_window(self):
        return self.window

    def window_pid(self, window):
        return self.pid

    def window_title(self, window):
        return self.title

    def window_class(self, window):
        return self.classes

    def client_windows(self):
        return []

    def window_geometry(self, window):
        self.geometry_asked = True
        raise AssertionError("a KWin handle has no X11 geometry")


@unittest.skipUnless(LINUX, "Linux backend")
class WindowStateTests(unittest.TestCase):
    def test_reports_build_the_window_list_and_the_active_window(self):
        state = kwin_windows.WindowState()
        self.assertTrue(state.apply("window", (UUID, "gamescope", 4242, "Path of Exile 2", "DP-4", True)))
        self.assertTrue(state.apply("active", (UUID,)))
        self.assertEqual(state.active_window(), UUID)
        self.assertEqual(state.get(UUID), {"class": "gamescope", "pid": 4242, "caption": "Path of Exile 2",
                                           "output": "DP-4", "normal": True})
        self.assertTrue(state.apply("removed", (UUID,)))
        self.assertIsNone(state.get(UUID))
        self.assertIsNone(state.active_window())

    def test_an_empty_active_report_means_no_window_and_unknown_calls_are_refused(self):
        state = kwin_windows.WindowState()
        state.apply("active", ("",))
        self.assertIsNone(state.active_window())
        self.assertFalse(state.apply("delete_everything", ()))
        self.assertFalse(state.ready.is_set())
        state.apply("ready", ())
        self.assertTrue(state.ready.is_set())

    def test_handles_are_strings_that_never_equal_x11_windows(self):
        self.assertEqual(kwin_windows.uuid_of(kwin_windows.handle(UUID)), UUID)
        self.assertIsNone(kwin_windows.uuid_of(0x1800002))
        self.assertIsNone(kwin_windows.uuid_of("other"))

    def test_the_script_reports_to_this_connection_only(self):
        source = kwin_windows.SCRIPT % {"service": '":1.42"', "path": '"/p"', "interface": '"i"'}
        self.assertIn('const SERVICE = ":1.42";', source)
        self.assertIn('call("ready", []);', source)


@unittest.skipUnless(LINUX, "Linux backend")
class NativeWaylandFocusTests(unittest.TestCase):
    def setUp(self):
        self.tracker = FakeTracker({UUID: ("gamescope", 4242, "Path of Exile 2"),
                                    OTHER: ("org.kde.konsole", 77, "Konsole")}, UUID)
        self.display = ProxyDisplay()
        patches = [patch.object(linux_desktop, "_x11", return_value=self.display),
                   patch.object(kwin_windows, "tracker", side_effect=lambda start=True: self.tracker),
                   patch.dict(os.environ, {linux_desktop.ALLOW_UNTRACKED_FOCUS: "0"})]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        output = redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)

    def test_a_focused_native_window_is_adopted_through_kwin(self):
        game = kwin_windows.handle(UUID)
        self.assertEqual(linux_desktop.foreground_game_window(), (game, 4242))
        self.assertEqual(linux_desktop.foreground_window(), game)
        self.assertTrue(linux_desktop.window_exists(game))
        self.assertEqual(linux_desktop.window_title(game), "Path of Exile 2")

    def test_switching_to_another_window_is_seen_as_lost_focus(self):
        game = kwin_windows.handle(UUID)
        self.tracker.state.apply("active", (OTHER,))
        self.assertNotEqual(linux_desktop.foreground_window(), game)
        self.tracker.state.apply("active", (UUID,))
        self.display.window, self.display.title = 0x1800002, "Firefox"  # an XWayland app
        self.assertEqual(linux_desktop.foreground_window(), 0x1800002)

    def test_without_a_known_active_window_the_proxy_is_still_refused(self):
        self.tracker.state.apply("active", ("",))
        with self.assertRaisesRegex(RuntimeError, "cannot be tracked"):
            linux_desktop.foreground_game_window()

    def test_a_process_name_finds_the_native_window(self):
        process = type("Process", (), {"pid": 4242, "info": {"name": "gamescope", "cmdline": ["gamescope"]}})
        with patch("psutil.process_iter", return_value=[process]):
            self.assertEqual(linux_desktop.find_game_windows("gamescope"),
                             [(4242, kwin_windows.handle(UUID))])

    def test_a_closed_window_no_longer_exists(self):
        game = kwin_windows.handle(UUID)
        self.tracker.state.apply("removed", (UUID,))
        self.assertFalse(linux_desktop.window_exists(game))
        self.assertEqual(linux_desktop.window_title(game), "")

    def test_activation_goes_through_kwin_and_the_pointer_is_left_alone(self):
        game = kwin_windows.handle(UUID)
        self.tracker.state.apply("active", (OTHER,))
        self.assertIsNone(linux_desktop.activate_window(game))
        self.assertEqual(self.tracker.activated, [UUID])
        self.assertFalse(linux_desktop.confine_pointer(game))
        self.assertFalse(linux_desktop.center_pointer(game))
        self.assertFalse(self.display.geometry_asked)

    def test_the_capture_follows_the_window_monitor_from_kwin(self):
        self.assertEqual(kwin_capture.screen_for_window(kwin_windows.handle(UUID)), "DP-4")
        self.tracker.state.apply("removed", (UUID,))
        with self.assertRaisesRegex(RuntimeError, "no longer known"):
            kwin_capture.screen_for_window(kwin_windows.handle(UUID))


@unittest.skipUnless(LINUX, "Linux backend")
class X11GamesAreUnchangedTests(unittest.TestCase):
    def test_x11_focus_does_not_start_the_kwin_script(self):
        display = ProxyDisplay(window=0x1800002, title="Cyberpunk 2077", pid=99)
        with patch.object(linux_desktop, "_x11", return_value=display), \
                patch.object(kwin_windows, "tracker", side_effect=AssertionError("started")):
            self.assertEqual(linux_desktop.foreground_game_window(), (0x1800002, 99))


if __name__ == "__main__":
    unittest.main()
