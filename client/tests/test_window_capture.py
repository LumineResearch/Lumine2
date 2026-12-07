import sys
import unittest
from unittest.mock import patch

import numpy as np

from lumine2_client.cli import parse_args
from lumine2_client.env.game_env import GeneralGameEnv


def attach_test_game(game):
    game.game_hwnd = 732
    game.game_pid = 100


@unittest.skipUnless(sys.platform == "win32", "Windows Graphics Capture")
class WindowCaptureTests(unittest.TestCase):
    def make_game(self, **kwargs):
        with (
            patch.object(GeneralGameEnv, "_attach_game", attach_test_game),
            patch.object(GeneralGameEnv, "_init_capture"),
        ):
            game = GeneralGameEnv(process_name="game.exe", **kwargs)
        self.addCleanup(game.close)
        return game

    def test_target_is_attached_before_capture(self):
        for capture_window in (False, True):
            with (
                self.subTest(capture_window=capture_window),
                patch.object(GeneralGameEnv, "_attach_game", attach_test_game),
                patch("windows_capture.WindowsCapture") as capture,
            ):
                game = GeneralGameEnv(process_name="game.exe", capture_window=capture_window)
                try:
                    options = capture.call_args.kwargs
                    self.assertEqual(options.get("window_hwnd"), 732 if capture_window else None)
                    self.assertEqual(options.get("monitor_index"), None if capture_window else 1)
                finally:
                    game.close()

    def test_client_area_is_cropped_from_window_coordinates(self):
        game = self.make_game(capture_window=True)
        frame = np.arange(120 * 160 * 3, dtype=np.uint8).reshape(120, 160, 3)
        with (
            patch("win32gui.IsWindow", return_value=True),
            patch("win32gui.IsIconic", return_value=False),
            patch("win32gui.GetClientRect", return_value=(0, 0, 150, 90)),
            patch("win32gui.ClientToScreen", return_value=(-495, 130)),
            patch("win32gui.GetWindowRect", return_value=(-508, 92, -332, 228)),
            patch.object(game, "_get_extended_frame_bounds", return_value=(-500, 100, -340, 220)),
        ):
            np.testing.assert_array_equal(game._crop_frame_to_window(frame), frame[30:120, 5:155])
            # The previous-sized frame must be discarded during a resize.
            self.assertIsNone(game._crop_frame_to_window(frame[:110]))

    def test_window_rect_fallback_and_borderless_capture(self):
        game = self.make_game(capture_window=True)
        frame = np.ones((90, 160, 3), dtype=np.uint8)
        with (
            patch("win32gui.IsWindow", return_value=True),
            patch("win32gui.IsIconic", return_value=False),
            patch("win32gui.GetClientRect", return_value=(0, 0, 160, 90)),
            patch("win32gui.ClientToScreen", return_value=(100, 100)),
            patch("win32gui.GetWindowRect", return_value=(100, 100, 260, 190)),
            patch.object(game, "_get_extended_frame_bounds", return_value=None),
        ):
            np.testing.assert_array_equal(game._crop_frame_to_window(frame), frame)

    def test_minimized_frames_are_ignored_and_closed_window_is_reported(self):
        game = self.make_game(capture_window=True)
        frame = np.zeros((90, 160, 3), dtype=np.uint8)
        with patch("win32gui.IsWindow", return_value=True), patch("win32gui.IsIconic", return_value=True):
            self.assertIsNone(game._crop_frame_to_window(frame))
        with patch("win32gui.IsWindow", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "closed"):
                game._crop_frame_to_window(frame)

    def test_resize_wait_releases_inputs_and_reads_a_new_frame(self):
        game = self.make_game(capture_window=True)
        old_frame = np.zeros((90, 160, 3), dtype=np.uint8)
        new_frame = np.ones((100, 180, 3), dtype=np.uint8)
        game._store_frame(old_frame)
        released = []

        def next_frame(_seconds):
            self.assertEqual(released, [True])
            game._store_frame(new_frame)

        with (
            patch.object(game, "_crop_frame_to_window", side_effect=[None, new_frame]) as crop,
            patch.object(game, "_wait", side_effect=next_frame),
        ):
            frame, metadata = game._read_observation(on_stale=lambda: released.append(True))
        np.testing.assert_array_equal(frame, new_frame)
        self.assertEqual(metadata["observation_frame_id"], 2)
        self.assertEqual(crop.call_count, 2)

    def test_cli_rejects_conflicting_capture_options(self):
        args = parse_args(["--game", "genshin_impact_cn", "--capture-window"])
        self.assertTrue(args.capture_window)
        with self.assertRaises(SystemExit):
            parse_args(["--capture-window", "--no-crop-window"])


if __name__ == "__main__":
    unittest.main()
