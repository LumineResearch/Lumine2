from contextlib import contextmanager, redirect_stderr, redirect_stdout
from io import StringIO
import sys
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from lumine2_client import cli
from lumine2_client.env import game_env
from lumine2_client.env.game_env import GeneralGameEnv


def attach_test_game(game):
    game.game_hwnd = 732
    game.game_pid = 100


class WindowCaptureCliTests(unittest.TestCase):
    def test_cli_rejects_conflicting_capture_options(self):
        with patch.object(cli, "sys", SimpleNamespace(platform="win32")):
            args = cli.parse_args(["--game", "genshin_impact_cn", "--capture-window"])
            self.assertTrue(args.capture_window)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                cli.parse_args(["--capture-window", "--no-crop-window"])

    def test_window_id_is_a_valid_direct_capture_target(self):
        with (
            patch.object(cli, "sys", SimpleNamespace(platform="win32")),
            patch("pathlib.Path.mkdir"),
            patch.object(cli, "StopController"),
            patch("lumine2_client.model.client.make_model_client", side_effect=KeyboardInterrupt) as connect,
            redirect_stdout(StringIO()),
        ):
            cli.run_evaluation(None, [
                "--game", "genshin_impact_cn", "--window-id", "0x1234", "--capture-window",
            ])
        connect.assert_called_once()

    def test_non_windows_capture_is_rejected_before_model_connection(self):
        stderr = StringIO()
        with (
            patch("pathlib.Path.mkdir"),
            patch.object(cli, "sys", SimpleNamespace(platform="linux")),
            patch.object(cli, "StopController"),
            patch("lumine2_client.model.client.make_model_client",
                  side_effect=AssertionError("Started model connection on an unsupported platform")) as connect,
            patch("lumine2_client.model.inference.set_target_frame_size", return_value=(1280, 720)),
            redirect_stdout(StringIO()),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as raised,
        ):
            cli.run_evaluation(None, [
                "--game", "genshin_impact_cn", "--process-name", "game.exe", "--capture-window",
            ])
        connect.assert_not_called()
        self.assertEqual(raised.exception.code, 2)
        self.assertRegex(stderr.getvalue(), r"(?im)^.*error:.*--capture-window.*Windows.*$")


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

    def test_window_id_is_bound_before_capture_and_kept_on_reset(self):
        with (
            patch.object(game_env.desktop, "window_exists", return_value=True),
            patch.object(game_env.desktop, "window_title", return_value="game"),
            patch.object(game_env.desktop, "find_game_windows") as lookup,
            patch.object(game_env.desktop, "start_capture") as capture,
            patch.object(game_env.desktop, "capslock_on", return_value=False),
            patch.object(GeneralGameEnv, "refocus_game_window") as focus,
            patch.object(GeneralGameEnv, "_set_key"),
            patch.object(GeneralGameEnv, "_get_obs"),
        ):
            game = GeneralGameEnv(window_id=732, capture_window=True)
            self.addCleanup(game.close)
            self.assertEqual(capture.call_args.kwargs["window_hwnd"], 732)
            with patch.object(game, "_attach_game", side_effect=AssertionError("re-attached")):
                game.reset()
            self.assertEqual(game.game_hwnd, 732)
            lookup.assert_not_called()
            focus.assert_called_once()

    def test_closed_window_id_is_rejected_before_capture(self):
        with (
            patch.object(game_env.desktop, "window_exists", return_value=False),
            patch.object(game_env.desktop, "start_capture") as capture,
            self.assertRaisesRegex(RuntimeError, "0x1234 is not open"),
        ):
            GeneralGameEnv(window_id=0x1234, capture_window=True)
        capture.assert_not_called()

    def test_window_geometry_query_race(self):
        import pywintypes

        game = self.make_game(capture_window=True)
        frame = np.zeros((90, 160, 4), dtype=np.uint8)
        for query in ("GetClientRect", "ClientToScreen", "GetWindowRect"):
            with (
                self.subTest(query=query),
                self.window_geometry(game),
                patch("win32gui." + query, side_effect=pywintypes.error(1400, query, "invalid handle")),
                patch("win32gui.IsWindow", side_effect=[True, True, True, False]),
            ):
                self.assertIsNone(game._crop_frame_to_window(frame))
                with self.assertRaisesRegex(RuntimeError, "selected game window has closed"):
                    game._crop_frame_to_window(frame)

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

    @contextmanager
    def window_geometry(self, game, *, frame_bounds=(100, 100, 280, 200),
                        window_bounds=(92, 92, 288, 208), client_origin=(105, 104), client_size=(170, 80)):
        with (
            patch("win32gui.IsWindow", return_value=True),
            patch("win32gui.IsIconic", return_value=False),
            patch("win32gui.GetClientRect", return_value=(0, 0, *client_size)),
            patch("win32gui.ClientToScreen", return_value=client_origin),
            patch("win32gui.GetWindowRect", return_value=window_bounds),
            patch.object(game, "_get_extended_frame_bounds", return_value=frame_bounds) as get_bounds,
        ):
            yield get_bounds

    def test_client_that_fits_with_one_pixel_dwm_dimension_difference_is_cropped(self):
        game = self.make_game(capture_window=True)
        frame = np.arange(100 * 180 * 3, dtype=np.uint8).reshape(100, 180, 3)

        for right, bottom in ((279, 201), (281, 199)):
            with (
                self.subTest(dwm_size=(right - 100, bottom - 100)),
                self.window_geometry(game, frame_bounds=(100, 100, right, bottom)),
            ):
                cropped = game._crop_frame_to_window(frame)
                self.assertIsNotNone(cropped)
                np.testing.assert_array_equal(cropped, frame[4:84, 5:175])

    def test_client_overhang_of_one_pixel_is_clamped_at_right_and_bottom(self):
        game = self.make_game(capture_window=True)
        frame = np.arange(100 * 180 * 3, dtype=np.uint8).reshape(100, 180, 3)

        for frame_bounds in ((100, 100, 280, 200), (100, 100, 281, 201)):
            with (
                self.subTest(frame_bounds=frame_bounds),
                self.window_geometry(game, frame_bounds=frame_bounds, client_size=(176, 97)),
            ):
                cropped = game._crop_frame_to_window(frame)
                self.assertIsNotNone(cropped)
                np.testing.assert_array_equal(cropped, frame[4:100, 5:180])

    def test_unsafe_or_stale_geometry_discards_frame(self):
        game = self.make_game(capture_window=True)
        frame = np.zeros((100, 180, 3), dtype=np.uint8)
        cases = {
            "DWM width differs by two pixels despite fitting client": {"frame_bounds": (100, 100, 282, 200)},
            "DWM height differs by two pixels despite fitting client": {"frame_bounds": (100, 100, 280, 198)},
            "two pixels beyond right edge": {"client_size": (177, 80)},
            "two pixels beyond bottom edge": {"client_size": (170, 98)},
            "negative client x relative to capture": {"client_origin": (99, 104)},
            "negative client y relative to capture": {"client_origin": (105, 99)},
        }

        for case, geometry in cases.items():
            with self.subTest(case=case), self.window_geometry(game, **geometry):
                self.assertIsNone(game._crop_frame_to_window(frame))

    def test_geometry_wait_reports_dimensions_once_before_valid_frame(self):
        game = self.make_game(capture_window=True)
        first_frame = np.zeros((90, 160, 3), dtype=np.uint8)
        second_frame = np.zeros((91, 162, 3), dtype=np.uint8)
        valid_frame = np.ones((100, 180, 3), dtype=np.uint8)
        waiting_frames = iter((second_frame, valid_frame))
        stdout = StringIO()
        game._store_frame(first_frame)

        with (
            self.window_geometry(game),
            patch.object(game, "_wait", side_effect=lambda _seconds: game._store_frame(next(waiting_frames))),
            redirect_stdout(stdout),
        ):
            frame, metadata = game._read_observation(check_age=False)

        np.testing.assert_array_equal(frame, valid_frame[4:84, 5:175])
        self.assertEqual(metadata["observation_frame_id"], 3)
        diagnostics = [
            line for line in stdout.getvalue().splitlines()
            if "waiting" in line.lower() or ("dwm" in line.lower() and "client" in line.lower())
        ]
        self.assertEqual(len(diagnostics), 1, stdout.getvalue())
        for label, size in (("frame", "160x90"), ("DWM", "180x100"), ("window", "196x116"), ("client", "170x80")):
            self.assertRegex(diagnostics[0], rf"(?i)\b{label}\s*[:=]?\s*{size}\b")

    def test_geometry_dimensions_are_reported_after_an_earlier_wait_reason(self):
        for initial_reason in ("stale", "minimized"):
            with self.subTest(initial_reason=initial_reason):
                game = self.make_game(capture_window=True)
                initial_frame = np.zeros((100, 180, 3), dtype=np.uint8)
                bad_frame = np.zeros((90, 160, 3), dtype=np.uint8)
                valid_frame = np.ones((100, 180, 3), dtype=np.uint8)
                waiting_frames = iter((bad_frame, bad_frame, valid_frame))
                stdout = StringIO()
                released = []

                with (
                    self.window_geometry(game),
                    patch("win32gui.IsIconic", side_effect=[True, False, False, False]
                          if initial_reason == "minimized" else None, return_value=False),
                    patch.object(game_env, "time", wraps=game_env.time) as clock,
                    patch.object(game, "_wait", side_effect=lambda _seconds: game._store_frame(next(waiting_frames))),
                    redirect_stdout(stdout),
                ):
                    clock.monotonic.return_value = 10.0
                    game._store_frame(initial_frame)
                    if initial_reason == "stale":
                        game.frame_captured_monotonic -= game.max_frame_age_seconds + 1
                    frame, metadata = game._read_observation(on_stale=lambda: released.append(True))

                np.testing.assert_array_equal(frame, valid_frame[4:84, 5:175])
                self.assertEqual(metadata["observation_frame_id"], 4)
                self.assertEqual(released, [True])
                diagnostics = [line for line in stdout.getvalue().splitlines() if "DWM=" in line]
                self.assertEqual(len(diagnostics), 1, stdout.getvalue())
                self.assertIn("frame=160x90", diagnostics[0])
                self.assertIn("DWM=180x100", diagnostics[0])

    def test_frame_can_arrive_during_crop_and_observation_keeps_snapshot_metadata(self):
        for first_frame_fits in (True, False):
            with self.subTest(first_frame_fits=first_frame_fits):
                game = self.make_game(capture_window=True)
                first_shape = (100, 180, 3) if first_frame_fits else (90, 160, 3)
                first_frame = np.full(first_shape, 7, dtype=np.uint8)
                new_frame = np.full((100, 180, 3), 9, dtype=np.uint8)

                def read_dwm_bounds(_hwnd):
                    if get_bounds.call_count == 1:
                        capture_callback = Thread(target=game._store_frame, args=(new_frame,), daemon=True)
                        capture_callback.start()
                        self.addCleanup(capture_callback.join, 2)
                        capture_callback.join(2)
                        self.assertFalse(capture_callback.is_alive(), "Frame writer blocked during the DWM query")
                        self.assertEqual(game.frame_num, 2)
                    return get_bounds.return_value

                with (
                    self.window_geometry(game) as get_bounds,
                    patch.object(game_env, "time", wraps=game_env.time) as clock,
                    patch.object(game, "_wait", side_effect=[None, AssertionError("Skipped the already-arrived frame")]),
                ):
                    get_bounds.side_effect = read_dwm_bounds
                    clock.time.side_effect = [100.25, 101.75]
                    clock.monotonic.return_value = 10.0
                    game._store_frame(first_frame)
                    clock.monotonic.return_value = 10.5
                    frame, metadata = game._read_observation(check_age=False)

                expected_frame = first_frame if first_frame_fits else new_frame
                np.testing.assert_array_equal(frame, expected_frame[4:84, 5:175])
                self.assertEqual(metadata["observation_frame_id"], 1 if first_frame_fits else 2)
                self.assertEqual(metadata["observation_captured_at_unix"], 100.25 if first_frame_fits else 101.75)
                self.assertEqual(metadata["observation_age_ms"], 500.0 if first_frame_fits else 0.0)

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


if __name__ == "__main__":
    unittest.main()
