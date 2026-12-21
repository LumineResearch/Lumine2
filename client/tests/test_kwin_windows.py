"""Native Wayland windows (a nested gamescope) tracked through KWin instead of X11."""

import io
import os
import sys
import time
import unittest
from collections import deque
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LINUX = sys.platform.startswith("linux")
if LINUX:
    from jeepney import DBusAddress, new_error, new_method_call, new_method_return
    from jeepney.low_level import HeaderFields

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


def report(member, signature=None, body=(), *, path=None, interface=None):
    """A method call as KWin's callDBus sends it to the tracker."""
    address = DBusAddress(path or kwin_windows.PATH, bus_name=":1.42",
                          interface=interface or kwin_windows.INTERFACE)
    return new_method_call(address, member, signature, body)


class FakeBus:
    """One D-Bus connection: scripted incoming calls, recorded requests and replies."""

    unique_name = ":1.42"

    def __init__(self, incoming=(), outcomes=None, when_idle=None, on_run=None):
        self.incoming = deque(incoming)
        self.outcomes = outcomes or {}   # member -> exception to raise, or "error" reply
        self.when_idle, self.on_run = when_idle, on_run
        self.requests, self.sent, self.closed = [], [], False

    def receive(self, timeout=None):
        if self.closed:
            raise ConnectionResetError("closed")
        if not self.incoming:
            if self.when_idle is not None:
                self.when_idle()
            time.sleep(0.002)
            raise TimeoutError
        item = self.incoming.popleft()
        if isinstance(item, BaseException):
            raise item
        return item

    def send(self, message):
        self.sent.append(message)

    def send_and_get_reply(self, message, timeout=None):
        member = message.header.fields[HeaderFields.member]
        self.requests.append((member, message.body, timeout))
        outcome = self.outcomes.get(member)
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome == "error":
            return new_error(message, "org.kde.kwin.Error", "s", ("refused",))
        if member == "loadScript":
            return new_method_return(message, "i", (0,))
        if member == "run" and self.on_run is not None:
            self.on_run()
        return new_method_return(message)

    def close(self):
        self.closed = True

    def members(self):
        return [member for member, _body, _timeout in self.requests]


def error_name(message):
    return message.header.fields.get(HeaderFields.error_name)


@unittest.skipUnless(LINUX, "Linux backend")
class KWinWindowsLifecycleTests(unittest.TestCase):
    """The tracker against a scripted D-Bus: failures must not leak or leave stale focus."""

    GAME = ("ssissb", (UUID, "gamescope", 4242, "Path of Exile 2", "DP-4", True))

    def buses(self, *, outcomes=None, reports=True):
        listen = FakeBus()
        script = [report("window", *self.GAME), report("active", "s", (UUID,)), report("ready")]
        control = FakeBus(outcomes=outcomes,
                          on_run=(lambda: listen.incoming.extend(script)) if reports else None)
        return listen, control

    def start(self, listen, control):
        tracker = kwin_windows.KWinWindows()
        self.addCleanup(tracker.close)
        with patch.object(kwin_windows, "open_dbus_connection", side_effect=[listen, control]):
            return tracker, tracker.start()

    def assert_cleaned_up(self, tracker, listen, control):
        self.assertTrue(listen.closed)
        self.assertTrue(control.closed)
        self.assertFalse(tracker._thread.is_alive())

    def test_start_loads_the_script_and_close_unloads_it(self):
        listen, control = self.buses()
        tracker, started = self.start(listen, control)
        self.assertIs(started, tracker)
        self.assertEqual(tracker.state.active_window(), UUID)
        self.assertEqual(control.members(), ["unloadScript", "loadScript", "run"])
        for member, _body, timeout in control.requests:
            self.assertEqual(timeout, kwin_windows.DBUS_SECONDS, member)
        tracker.close()
        self.assertEqual(control.requests[-1][:2], ("unloadScript", ("lumine2-windows",)))
        self.assert_cleaned_up(tracker, listen, control)

    def test_a_start_that_fails_closes_the_connections_and_unloads_the_script(self):
        cases = {"KWin refuses the script": ({"loadScript": "error"}, True, "refused"),
                 "the script does not run": ({"run": "error"}, True, "run"),
                 "KWin does not answer": ({"loadScript": TimeoutError()}, True, "did not answer"),
                 "nothing is reported": ({}, False, "did not report")}
        for name, (outcomes, reports, message) in cases.items():
            with self.subTest(name), patch.object(kwin_windows, "READY_SECONDS", 0.05):
                listen, control = self.buses(outcomes=outcomes, reports=reports)
                tracker = kwin_windows.KWinWindows()
                with patch.object(kwin_windows, "open_dbus_connection", side_effect=[listen, control]), \
                        self.assertRaisesRegex(RuntimeError, message):
                    tracker.start()
                self.assertEqual(control.requests[-1][:2], ("unloadScript", ("lumine2-windows",)))
                self.assert_cleaned_up(tracker, listen, control)

    def test_a_second_connection_that_cannot_be_opened_closes_the_first(self):
        listen = FakeBus()
        tracker = kwin_windows.KWinWindows()
        with patch.object(kwin_windows, "open_dbus_connection", side_effect=[listen, OSError("no bus")]), \
                self.assertRaises(OSError):
            tracker.start()
        self.assertTrue(listen.closed)
        self.assertIsNone(tracker._thread)

    def serve(self, incoming):
        tracker = kwin_windows.KWinWindows()
        tracker._listen = FakeBus(incoming, when_idle=lambda: setattr(tracker, "_closed", True))
        tracker._serve()
        return tracker, tracker._listen.sent

    def test_a_malformed_report_gets_an_error_reply_and_later_reports_still_count(self):
        tracker, replies = self.serve([
            report("window", "ss", (UUID, "gamescope")),                           # too few values
            report("window", "sssssb", (UUID, "gamescope", "pid", "", "", True)),  # pid is no number
            report("active", "i", (7,)),                                           # id is no string
            report("removed"),                                                     # no id at all
            report("window", *self.GAME),
            report("active", "s", (UUID,))])
        invalid = "org.freedesktop.DBus.Error.InvalidArgs"
        self.assertEqual([error_name(reply) for reply in replies], [invalid] * 4 + [None, None])
        self.assertEqual(tracker.state.active_window(), UUID)
        self.assertEqual(tracker.state.get(UUID)["pid"], 4242)

    def test_calls_for_another_interface_path_or_method_are_refused(self):
        tracker, replies = self.serve([
            report("active", "s", (UUID,), interface="org.example.Other"),
            report("active", "s", (UUID,), path="/org/example/Other"),
            report("delete_everything")])
        unknown = "org.freedesktop.DBus.Error.UnknownMethod"
        self.assertEqual([error_name(reply) for reply in replies], [unknown] * 3)
        self.assertIsNone(tracker.state.active_window())

    def test_a_lost_connection_forgets_the_windows_so_the_focus_check_fails_safe(self):
        tracker = kwin_windows.KWinWindows()
        tracker._listen = FakeBus([report("window", *self.GAME), report("active", "s", (UUID,)),
                                   ConnectionResetError("the session bus went away")])
        tracker._serve()
        self.assertFalse(tracker._closed)
        self.assertIsNone(tracker.state.active_window())
        self.assertEqual(tracker.state.list(), [])
        game = kwin_windows.handle(UUID)
        with patch.object(linux_desktop, "_x11", return_value=ProxyDisplay()), \
                patch.object(kwin_windows, "tracker", side_effect=lambda start=True: tracker):
            self.assertNotEqual(linux_desktop.foreground_window(), game)
            self.assertFalse(linux_desktop.window_exists(game))

    def test_a_reply_that_cannot_be_sent_also_forgets_the_windows(self):
        tracker = kwin_windows.KWinWindows()
        tracker._listen = FakeBus([report("window", *self.GAME), report("active", "s", (UUID,))])
        tracker._listen.send = lambda message: (_ for _ in ()).throw(BrokenPipeError())
        tracker._serve()
        self.assertEqual(tracker.state.list(), [])

    def test_closing_on_purpose_keeps_the_state_and_ends_the_thread(self):
        listen, control = self.buses()
        tracker, _ = self.start(listen, control)
        tracker.close()
        self.assertEqual(tracker.state.active_window(), UUID)
        self.assertFalse(tracker._thread.is_alive())

    def activation(self, outcomes=None):
        tracker = kwin_windows.KWinWindows()
        tracker._control = FakeBus(outcomes=outcomes)
        return tracker, tracker._control

    def test_activation_unloads_its_script_when_the_window_gets_focus(self):
        tracker, control = self.activation()
        tracker.state.apply("active", (UUID,))
        tracker.activate(UUID)
        self.assertEqual(control.members(), ["unloadScript", "loadScript", "run", "unloadScript"])
        self.assertEqual(control.requests[-1][1], ("lumine2-windows-activate",))

    def test_activation_unloads_its_script_when_it_is_interrupted_or_fails(self):
        with patch.object(kwin_windows.time, "sleep", side_effect=KeyboardInterrupt):
            tracker, control = self.activation()
            with self.assertRaises(KeyboardInterrupt):
                tracker.activate(UUID)
            self.assertEqual(control.requests[-1][:2], ("unloadScript", ("lumine2-windows-activate",)))
        tracker, control = self.activation({"run": "error"})
        with self.assertRaisesRegex(RuntimeError, "run"):
            tracker.activate(UUID)
        self.assertEqual(control.requests[-1][:2], ("unloadScript", ("lumine2-windows-activate",)))

    def test_the_script_survives_a_window_without_the_usual_signals(self):
        for signal in ("captionChanged", "outputChanged"):
            self.assertIn(f"try {{ w.{signal}.connect(", kwin_windows.SCRIPT)


@unittest.skipUnless(LINUX, "Linux backend")
class OtherKWinWindowsAreNotGamesTests(unittest.TestCase):
    def test_a_window_that_is_not_a_normal_window_is_neither_adopted_nor_found(self):
        tracker = FakeTracker({}, "")
        tracker.state.apply("window", (UUID, "plasmashell", 4242, "Panel", "DP-4", False))
        tracker.state.apply("active", (UUID,))
        process = type("Process", (), {"pid": 4242, "info": {"name": "plasmashell", "cmdline": ["plasmashell"]}})
        with patch.object(linux_desktop, "_x11", return_value=ProxyDisplay()), \
                patch.object(kwin_windows, "tracker", side_effect=lambda start=True: tracker), \
                patch.dict(os.environ, {linux_desktop.ALLOW_UNTRACKED_FOCUS: "0"}), \
                redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "cannot be tracked"):
                linux_desktop.foreground_game_window()
            with patch("psutil.process_iter", return_value=[process]):
                self.assertEqual(linux_desktop.find_game_windows("plasmashell"), [])


if __name__ == "__main__":
    unittest.main()
