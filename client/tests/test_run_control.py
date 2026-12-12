"""Pause, resume and instruction commands that a launcher sends on standard input."""

from contextlib import redirect_stderr, redirect_stdout
import importlib
import io
import json
import os
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from lumine2_client import cli
from lumine2_client.run import run_loop
from lumine2_client.run_control import InputPaused, RunControl, split_lines

GAME = ["--game", "genshin_impact_cn"]
REPLY = "<|action_start|>0 0 0<|action_sep|>W<|action_end|>"


class CommandTests(unittest.TestCase):
    def test_pause_and_resume_set_the_shared_event(self):
        control = RunControl()
        self.assertIsNone(control.handle("pause"))
        self.assertTrue(control.paused and control.pause_event.is_set())
        control.handle("  RESUME \r")
        self.assertFalse(control.paused)

    def test_an_instruction_is_taken_once_and_an_empty_one_means_the_original(self):
        control = RunControl()
        self.assertIsNone(control.take_instruction())
        self.assertIn("next request", control.handle("instruction  Go down the stairs  "))
        control.handle("instruction 去北边的山洞")  # the newest one wins
        self.assertEqual("去北边的山洞", control.take_instruction())
        self.assertIsNone(control.take_instruction())
        self.assertIn("original", control.handle("instruction"))
        self.assertEqual("", control.take_instruction())

    def test_blank_and_unknown_lines(self):
        control = RunControl()
        self.assertIsNone(control.handle("   "))
        self.assertIn("unknown command", control.handle("jump now"))
        self.assertFalse(control.paused)
        self.assertIsNone(control.take_instruction())

    def test_lines_are_split_across_reads_including_inside_a_character(self):
        lines = []
        feed = split_lines(lines.append)
        data = "pause\r\ninstruction 去北边\nres".encode()
        cut = data.index("北".encode()) + 1  # in the middle of a UTF-8 sequence
        feed(data[:cut])
        feed(data[cut:])
        feed(b"ume\n")
        self.assertEqual(["pause", "instruction 去北边", "resume"], lines)

    def test_an_endless_line_is_dropped(self):
        lines = []
        feed = split_lines(lines.append)
        feed(b"x" * (70 * 1024))
        feed(b"\npause\n")
        self.assertEqual(["", "pause"], lines)

    def test_commands_arrive_through_the_stop_stream_and_closing_still_stops(self):
        read_end, write_end = os.pipe()
        self.addCleanup(os.close, read_end)
        stop, lines = threading.Event(), []
        cli.stop_when_closed(read_end, stop, lines.append)
        os.write(write_end, b"pause\ninstruction Go left\n")
        os.close(write_end)
        self.assertTrue(stop.wait(5))
        self.assertEqual(["pause", "instruction Go left"], lines)

    def test_the_option_needs_the_stop_stream(self):
        with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
            cli.parse_args([*GAME, "--stdin-commands"])
        self.assertIn("needs --stop-on-stdin-close", errors.getvalue())
        args = cli.parse_args([*GAME, "--stop-on-stdin-close", "--stdin-commands"])
        self.assertTrue(args.stdin_commands)
        self.assertFalse(cli.parse_args([*GAME]).stdin_commands)


class StubDesktop:
    def __init__(self):
        self.foreground = 2

    def window_exists(self, hwnd):
        return True

    def foreground_window(self):
        return self.foreground


class EnvironmentPauseTests(unittest.TestCase):
    def environment(self, pause_event):
        game_env = importlib.import_module("lumine2_client.env.game_env")
        env = game_env.GeneralGameEnv.__new__(game_env.GeneralGameEnv)
        env.running, env.stop_event, env.game_hwnd = True, threading.Event(), 1
        env._executing_realtime = False
        env.pause_event = pause_event
        env._wait = lambda seconds: time.sleep(min(seconds, 0.01))
        self.addCleanup(patch.stopall)
        patch.object(game_env, "desktop", StubDesktop()).start()
        return env

    def test_a_pause_ends_the_wait_for_the_games_focus(self):
        pause = threading.Event()
        env = self.environment(pause)
        threading.Timer(0.1, pause.set).start()
        started = time.monotonic()
        with self.assertRaises(InputPaused):
            env._wait_for_game_focus(10)
        self.assertLess(time.monotonic() - started, 5)

    def test_a_pause_ends_a_running_batch_and_nothing_changes_without_one(self):
        pause = threading.Event()
        env = self.environment(pause)
        env._check_realtime_input()
        pause.set()
        with self.assertRaises(InputPaused):
            env._check_realtime_input()
        env.pause_event = None
        env._check_realtime_input()
        self.assertFalse(env._wait_for_game_focus(0.05))


class FakeGame:
    action_duration = 1 / 30

    def __init__(self, control, on_observe=None, on_slice=None):
        self.control = control
        self.on_observe, self.on_slice = on_observe, on_slice
        self.stop_event = threading.Event()
        self.active_keys = set()
        self.observed = 0
        self.no_op_times = []
        self.centered = []

    def center_pointer(self):
        self.centered.append(time.monotonic())

    def _check_stop(self):
        if self.stop_event.is_set():
            raise KeyboardInterrupt

    def _check_realtime_input(self):  # like GeneralGameEnv: a pause ends the batch
        self._check_stop()
        if self.control.paused:
            raise InputPaused

    def _release_keys(self, keys):
        self.active_keys.difference_update(keys)

    def _execute_no_op_action(self):
        self.no_op_times.append(time.monotonic())
        self.active_keys.clear()

    def _wait(self, seconds):
        if self.stop_event.wait(max(0, seconds)):
            raise KeyboardInterrupt

    def reset(self):
        return None

    def observe(self):
        self.observed += 1
        if self.on_observe is not None:
            self.on_observe(self.observed)
        return np.zeros((72, 128, 3), np.uint8), {"observation_frame_id": self.observed}

    def step(self, action, *, keep_inputs=None, on_slice=None, on_batch_complete=None):
        try:
            for number, slice_action in enumerate(action):
                self._check_realtime_input()
                self.active_keys = set(slice_action[1])
                if self.on_slice is not None:
                    self.on_slice(number)
                time.sleep(self.action_duration)
            if on_batch_complete is not None:
                on_batch_complete()
        finally:
            self._execute_no_op_action()


class FakeModel:
    mode = "instant"

    def __init__(self):
        self.calls = []  # (time, system prompt)

    def reset(self):
        pass

    def complete(self, messages, observation_index=None):
        self.calls.append((time.monotonic(), messages[0]["content"]))
        time.sleep(0.01)
        return REPLY


class RunLoopTests(unittest.TestCase):
    def run_loop(self, game, model, control, steps):
        args = SimpleNamespace(instruction="Explore", user_mouse_pause_ms=0, max_steps=steps,
                               handoff_release_keys={"w"}, action_profile=None)
        log = io.StringIO()
        with redirect_stdout(io.StringIO()) as output:
            run_loop(game, model, args, log, system_prompt="SYSTEM Explore", control=control,
                     instruction_prompt=lambda text: f"SYSTEM {text}")
        records = [json.loads(line) for line in log.getvalue().splitlines()]
        return records, output.getvalue()

    def test_no_request_is_sent_while_paused(self):
        control = RunControl()
        moments = {}

        def on_observe(count):
            if count == 3:
                control.handle("pause")
                moments["paused"] = time.monotonic()
                threading.Timer(0.5, resume).start()

        def resume():
            moments["resumed"] = time.monotonic()
            control.handle("resume")

        model = FakeModel()
        game = FakeGame(control, on_observe)
        records, output = self.run_loop(game, model, control, 6)
        self.assertEqual(6, len(model.calls))
        # The third request was already on its way; after it, none until resume.
        during = [at for at, _ in model.calls if moments["paused"] + 0.05 < at < moments["resumed"]]
        self.assertEqual([], during)
        self.assertTrue(any(moments["paused"] < at < moments["resumed"] for at in game.no_op_times))
        # The user may have moved the pointer while paused: it goes back into the game once.
        self.assertEqual(1, len(game.centered))
        self.assertGreater(game.centered[0], moments["resumed"])
        self.assertIn("[Paused by the launcher]", output)
        self.assertIn("[Resumed by the launcher]", output)
        self.assertIn("discarded", {record["action_status"] for record in records})

    def test_a_pause_during_a_batch_stops_it_after_the_current_slice(self):
        control = RunControl()
        paused_once = []

        def on_slice(number):
            if number == 1 and not paused_once:
                paused_once.append(True)
                control.handle("pause")
                threading.Timer(0.3, control.handle, ("resume",)).start()

        game = FakeGame(control, on_slice=on_slice)
        records, _ = self.run_loop(game, FakeModel(), control, 4)
        paused = [record for record in records if record["action_status"] == "paused"]
        self.assertEqual(1, len(paused))
        self.assertNotIn("action_error", paused[0])
        self.assertEqual(set(), game.active_keys)

    def test_a_new_instruction_applies_from_the_next_request(self):
        control = RunControl()

        def on_observe(count):
            if count == 2:
                control.handle("instruction Go down the stairs")
            elif count == 4:
                control.handle("instruction")

        model = FakeModel()
        records, output = self.run_loop(FakeGame(control, on_observe), model, control, 6)
        prompts = [prompt for _, prompt in model.calls]
        self.assertEqual(["SYSTEM Explore"] * 2 + ["SYSTEM Go down the stairs"] * 2
                         + ["SYSTEM Explore"] * 2, prompts)
        self.assertEqual(["Explore"] * 2 + ["Go down the stairs"] * 2 + ["Explore"] * 2,
                         [record["instruction"] for record in sorted(records, key=lambda r: r["step"])])
        self.assertIn("Instruction for the next steps: Go down the stairs", output)

    def test_a_run_paused_before_the_start_waits_for_resume(self):
        control = RunControl()
        control.handle("pause")
        resumed = []
        threading.Timer(0.3, lambda: (resumed.append(time.monotonic()), control.handle("resume"))).start()
        model = FakeModel()
        self.run_loop(FakeGame(control), model, control, 2)
        self.assertGreaterEqual(model.calls[0][0], resumed[0])


if __name__ == "__main__":
    unittest.main()
