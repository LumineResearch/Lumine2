import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from lumine2_client.cli import parse_args
from lumine2_client.env.mouse_guard import WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE
from lumine2_client.hud import StatusHUD, describe_action, fit_action


class FixedFont:
    getlength = staticmethod(len)


class HUDTests(unittest.TestCase):
    def hud(self):
        with patch("threading.Thread.start"):
            return StatusHUD(None)

    def test_actions(self):
        idle = ((0, 0, 0), [])
        move = ((1, -2, 0), ["w", "a"])
        self.assertEqual(describe_action([]), "等待动作")
        self.assertEqual(describe_action([idle, idle]), "无按键")
        self.assertEqual(describe_action([move, move, idle]), "W+A 鼠标 (1, -2, 0) → ·")

    def test_single_line(self):
        self.assertEqual(fit_action("A\nB", FixedFont, 3), "A B")
        self.assertEqual(fit_action("ABCD", FixedFont, 3), "AB…")
        self.assertEqual(fit_action("AB", FixedFont, 0), "")

    def test_mouse(self):
        hud = self.hud()
        hud.header = (10, 20, 110, 60, 90)
        self.assertFalse(hud.on_mouse(WM_LBUTTONDOWN, 9, 21))
        self.assertTrue(hud.on_mouse(WM_LBUTTONDOWN, 20, 30))
        hud.on_mouse(WM_MOUSEMOVE, -30, 40)
        self.assertEqual(hud.position, (60, 30))
        self.assertTrue(hud.on_mouse(WM_LBUTTONUP, -30, 40))
        self.assertIsNone(hud.drag)
        for x in (80, 100):
            self.assertTrue(hud.on_mouse(WM_LBUTTONDOWN, 100, 30))
            self.assertTrue(hud.on_mouse(WM_LBUTTONUP, x, 30))
            self.assertEqual(hud.toggle.is_set(), x == 100)

    def test_latest_update(self):
        hud = self.hud()
        hud.submit({"thought": "first"})
        for i in range(100):
            hud.submit({"inference_latency_ms": i})
        update = hud._take_update()
        self.assertEqual(update["thought"], "first")
        self.assertEqual(update["inference_latency_ms"], 99)
        self.assertIsNone(hud._pending)

    def test_failure_stops_updates(self):
        with patch.object(StatusHUD, "_window", side_effect=RuntimeError), redirect_stdout(io.StringIO()):
            hud = StatusHUD(None)
            hud.thread.join(timeout=2)
        self.assertTrue(hud.stop.is_set())
        hud.submit({"thought": "ignored"})
        self.assertIsNone(hud._pending)

    def test_platform(self):
        with patch("sys.platform", "linux"), redirect_stderr(io.StringIO()) as errors:
            self.assertFalse(parse_args([]).hud)
            with self.assertRaises(SystemExit):
                parse_args(["--hud"])
            self.assertIn("--hud is supported on Windows only", errors.getvalue())
        with patch("sys.platform", "win32"):
            self.assertTrue(parse_args(["--hud"]).hud)
