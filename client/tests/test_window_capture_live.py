"""Opt-in real WGC integration test. Run in an unlocked interactive Windows session.

LUMINE_LIVE_CAPTURE_TEST=1 enables temporary non-activating test windows.
The test captures only its own windows and sends no keyboard or mouse input.
"""
from contextlib import ExitStack, closing
import os
import sys
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from lumine2_client.env.game_env import GeneralGameEnv


@unittest.skipUnless(sys.platform == "win32" and os.environ.get("LUMINE_LIVE_CAPTURE_TEST") == "1",
                     "opt-in interactive Windows capture test")
class LiveWindowCaptureTests(unittest.TestCase):
    def test_occlusion_resize_and_close(self):
        import win32api
        import win32con
        import win32gui

        ready = threading.Event()
        done = threading.Event()
        windows = []
        errors = []
        blue_rgb = (25, 90, 170)
        red_rgb = (220, 30, 40)
        expected_pixel = blue_rgb[::-1]
        window_bounds = (120, 120, 420, 300)
        GeneralGameEnv._enable_dpi_awareness()

        def create_windows():
            try:
                with ExitStack() as cleanup:
                    instance = win32api.GetModuleHandle(None)
                    for index, rgb in enumerate((blue_rgb, red_rgb)):
                        name = f"LumineCaptureTest-{os.getpid()}-{index}"
                        brush = win32gui.CreateSolidBrush(win32api.RGB(*rgb))
                        window_class = win32gui.WNDCLASS()
                        window_class.hInstance = instance
                        window_class.lpszClassName = name

                        def paint(hwnd, message, wparam, lparam, brush=brush):
                            if message == win32con.WM_PAINT:
                                dc, paint_info = win32gui.BeginPaint(hwnd)
                                try:
                                    win32gui.FillRect(dc, win32gui.GetClientRect(hwnd), brush)
                                finally:
                                    win32gui.EndPaint(hwnd, paint_info)
                                return 0
                            return win32gui.DefWindowProc(hwnd, message, wparam, lparam)

                        window_class.lpfnWndProc = paint
                        window_class.hbrBackground = brush
                        win32gui.RegisterClass(window_class)
                        cleanup.callback(win32gui.UnregisterClass, name, instance)
                        hwnd = win32gui.CreateWindowEx(
                            win32con.WS_EX_NOACTIVATE | win32con.WS_EX_TOOLWINDOW,
                            name, "Lumine capture test", win32con.WS_OVERLAPPEDWINDOW,
                            *window_bounds, 0, 0, instance, None,
                        )
                        cleanup.callback(win32gui.DestroyWindow, hwnd)
                        windows.append(hwnd)
                        if index == 0:
                            show_window(hwnd)
                    ready.set()
                    while not done.wait(0.01):
                        win32gui.PumpWaitingMessages()
            except BaseException as exc:
                errors.append(exc)
                ready.set()

        def show_window(hwnd):
            win32gui.SetWindowPos(
                hwnd, win32con.HWND_TOPMOST, *window_bounds,
                win32con.SWP_NOACTIVATE | win32con.SWP_SHOWWINDOW,
            )
            win32gui.UpdateWindow(hwnd)

        def stop_window_thread():
            done.set()
            thread.join(5)
            self.assertFalse(thread.is_alive(), "Test window thread did not stop")
            if errors:
                raise errors[0]

        def center_pixel(frame):
            height, width = frame.shape[:2]
            return frame[height // 2, width // 2]

        thread = threading.Thread(target=create_windows, daemon=True)
        thread.start()
        try:
            self.assertTrue(ready.wait(5), "Test window creation timed out")
            if errors:
                raise errors[0]
            target, cover = windows

            def attach(env):
                env.game_hwnd = target
                env.game_pid = os.getpid()

            def capture_target():
                with patch.object(GeneralGameEnv, "_attach_game", attach):
                    return GeneralGameEnv(process_name="test-owned-window", capture_window=True)

            with closing(capture_target()) as game:
                first, _ = game._read_observation()
                _, _, width, height = win32gui.GetClientRect(target)
                self.assertEqual(first.shape[:2], (height, width))
                np.testing.assert_array_equal(center_pixel(first), expected_pixel)

                show_window(cover)
                point = win32gui.ClientToScreen(target, (width // 2, height // 2))
                hit_window = win32gui.WindowFromPoint(point)
                self.assertEqual(win32gui.GetAncestor(hit_window, win32con.GA_ROOT), cover,
                                 "Red window must cover the center of the target's client area")

            # Start a fresh capture while the blue target is covered.
            with closing(capture_target()) as game:
                covered, metadata = game._read_observation()
                np.testing.assert_array_equal(center_pixel(covered), expected_pixel)

                # GDI windows may suppress repaint while occluded.
                win32gui.ShowWindow(cover, win32con.SW_HIDE)
                win32gui.SetWindowPos(
                    target, 0, 120, 120, 360, 250,
                    win32con.SWP_NOACTIVATE | win32con.SWP_NOZORDER,
                )
                win32gui.InvalidateRect(target, None, True)
                win32gui.UpdateWindow(target)
                _, _, width, height = win32gui.GetClientRect(target)
                self.assertNotEqual(first.shape[:2], (height, width))
                deadline = time.monotonic() + 5
                while True:
                    frame, metadata = game._read_observation(after_frame_id=metadata["observation_frame_id"])
                    if frame.shape[:2] == (height, width) and np.array_equal(center_pixel(frame), expected_pixel):
                        break
                    self.assertLess(time.monotonic(), deadline, "Resized target did not produce a blue frame")

                stop_window_thread()
                self.assertTrue(game.capture_closed.wait(5))
                with self.assertRaisesRegex(RuntimeError, "capture closed"):
                    game._read_observation()
                print(
                    f"Live WGC passed: client {first.shape[1]}x{first.shape[0]} -> {width}x{height}, "
                    "red occluder excluded"
                )
        finally:
            stop_window_thread()


if __name__ == "__main__":
    unittest.main()
