"""Pause, resume and instruction commands that a launcher sends on standard input."""

from contextlib import nullcontext, redirect_stderr, redirect_stdout
import importlib
import io
import json
import os
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from lumine2_client import cli
from lumine2_client.env import stop_hotkey
from lumine2_client.run import run_loop
from lumine2_client.run_control import InputPaused, RunControl, split_lines

GAME = ["--game", "genshin_impact_cn"]
REPLY = "<|action_start|>0 0 0<|action_sep|>W<|action_end|>"
OLD_REPLY = "<|action_start|>0 0 0<|action_sep|>A<|action_end|>"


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


class PauseHotkeyTests(unittest.TestCase):
    """Ctrl+F11 pauses and resumes without a launcher."""

    def controller(self, held, on_pause_chord=None, asked=None):
        def pressed(key="f12"):
            if asked is not None:
                asked.append(key)
            return key in held

        desktop = SimpleNamespace(stop_chord_reader=lambda: (pressed, lambda: None))
        patcher = patch.object(stop_hotkey, "platform_modules", return_value=(desktop, None))
        patcher.start()
        self.addCleanup(patcher.stop)
        return stop_hotkey.StopController(on_pause_chord=on_pause_chord)

    def wait_until(self, condition):
        deadline = time.monotonic() + 2
        while not condition() and time.monotonic() < deadline:
            time.sleep(0.005)
        return condition()

    def test_toggle_pause_switches_between_paused_and_running(self):
        control = RunControl()
        control.toggle_pause()
        self.assertTrue(control.paused)
        control.handle("pause")  # a launcher command while paused changes nothing
        self.assertTrue(control.paused)
        control.toggle_pause()
        self.assertFalse(control.paused)

    def test_every_new_pause_has_its_own_generation(self):
        control = RunControl()
        self.assertEqual(0, control.pause_generation)
        control.handle("pause")
        control.handle("pause")  # already paused: the same pause
        self.assertEqual(1, control.pause_generation)
        control.toggle_pause()  # resuming is not a new pause
        self.assertEqual(1, control.pause_generation)
        control.toggle_pause()
        self.assertEqual(2, control.pause_generation)
        control.handle("resume")
        control.handle("pause")
        self.assertEqual(3, control.pause_generation)

    def test_the_chord_toggles_once_per_press_and_does_not_stop_the_run(self):
        held, control, presses = set(), RunControl(), []

        def on_pause_chord():
            presses.append(control.paused)
            control.toggle_pause()

        with self.controller(held, on_pause_chord) as stop:
            held.add("f11")
            self.assertTrue(self.wait_until(lambda: control.paused))
            time.sleep(0.1)  # still held: many polls, one press
            self.assertEqual(presses, [False])
            held.clear()
            time.sleep(0.05)
            held.add("f11")
            self.assertTrue(self.wait_until(lambda: not control.paused))
            self.assertEqual(presses, [False, True])
            self.assertFalse(stop.event.is_set())
            held.add("f12")
            self.assertTrue(stop.event.wait(2))

    def test_only_the_stop_chord_is_read_without_a_pause_handler(self):
        asked = []
        with self.controller(set(), asked=asked):
            self.assertTrue(self.wait_until(lambda: len(asked) >= 3))
        self.assertEqual(set(asked), {"f12"})

    def test_the_hotkey_pauses_a_run_started_without_a_launcher(self):
        with patch.object(cli, "StopController") as controller, \
                patch.object(cli, "RunControl") as run_control, \
                redirect_stdout(io.StringIO()):
            controller.return_value.__enter__.side_effect = KeyboardInterrupt
            with tempfile.TemporaryDirectory() as folder:
                cli.run_evaluation(run_loop, GAME + ["--execution-data-path",
                                                     os.path.join(folder, "run.jsonl")])
        self.assertEqual(controller.call_args.kwargs,
                         {"on_pause_chord": run_control.return_value.toggle_pause})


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

    def test_the_model_cannot_press_the_stop_and_pause_chords(self):
        env = self.environment(None)
        env.game_hwnd, env.active_keys, env.action_duration = None, set(), 0
        env._focus_wait_seconds = 0
        env._wait = lambda seconds: None
        sent = []
        game_env = importlib.import_module("lumine2_client.env.game_env")
        inputs = SimpleNamespace(set_key=lambda key, down: sent.append((key, down)) or True)
        patch.object(game_env, "inputs", inputs).start()
        env._execute_one_step(((0, 0, 0), ["ctrl", "f11", "f12", "w"]))
        self.assertEqual({key for key, down in sent if down}, {"ctrl", "w"})
        env._execute_one_step(((0, 0, 0), ["f11"]))  # without Ctrl it is a normal key
        self.assertIn(("f11", True), sent)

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
        self.stepped = []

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
        self.stepped.append(action)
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

    def __init__(self, hold_first=False):
        self.calls = []  # (time, system prompt)
        # With hold_first, the first reply (OLD_REPLY) waits for release.
        self.hold_first = hold_first
        self.requested, self.release = threading.Event(), threading.Event()

    def reset(self):
        pass

    def complete(self, messages, observation_index=None):
        self.calls.append((time.monotonic(), messages[0]["content"]))
        if self.hold_first and len(self.calls) == 1:
            self.requested.set()
            self.release.wait(10)
            return OLD_REPLY
        time.sleep(0.01)
        return REPLY


class FakeMouseGuard:
    """Stands in for UserMouseGuard: the test decides when the user's mouse pauses the run."""

    def __init__(self):
        self.paused = False

    def __call__(self, pause_seconds=0.0):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def is_paused(self):
        return self.paused


class Output(io.StringIO):
    """The client's printed lines; a test can wait for one of them."""

    def __init__(self):
        super().__init__()
        self.changed = threading.Condition()

    def write(self, text):
        with self.changed:
            written = super().write(text)
            self.changed.notify_all()
        return written

    def wait_for(self, text, count=1):
        with self.changed:
            if not self.changed.wait_for(lambda: self.getvalue().count(text) >= count, 10):
                raise AssertionError(f"{text!r} was not printed {count} time(s)")


class RunLoopTests(unittest.TestCase):
    def run_loop(self, game, model, control, steps, *, script=None, mouse_guard=None):
        """Run the loop to its end. script(output) runs beside it in a second thread
        and steers the run; whatever it raises fails the test after the run has stopped."""
        args = SimpleNamespace(instruction="Explore", user_mouse_pause_ms=0, max_steps=steps,
                               handoff_release_keys={"w"}, action_profile=None)
        log = io.StringIO()
        output = Output()
        failures = []

        def steer():
            try:
                script(output)
            except BaseException as exc:
                failures.append(exc)
                game.stop_event.set()  # end the run instead of waiting forever
                model.release.set()

        steering = threading.Thread(target=steer, daemon=True) if script is not None else None
        guard = (patch("lumine2_client.env.mouse_guard.UserMouseGuard", mouse_guard)
                 if mouse_guard is not None else nullcontext())
        try:
            with redirect_stdout(output), guard:
                if steering is not None:
                    steering.start()
                run_loop(game, model, args, log, system_prompt="SYSTEM Explore", control=control,
                         instruction_prompt=lambda text: f"SYSTEM {text}")
        except KeyboardInterrupt:
            if not failures:
                raise
        finally:
            if steering is not None:
                steering.join(10)
        if failures:
            raise failures[0]
        records = [json.loads(line) for line in log.getvalue().splitlines()]
        return records, output.getvalue()

    def wait_for_idle_rounds(self, game, rounds=3):
        """Let the paused loop go round a few times (each round releases the inputs once)."""
        target = len(game.no_op_times) + rounds
        deadline = time.monotonic() + 10
        while len(game.no_op_times) < target:
            self.assertLess(time.monotonic(), deadline, "the paused loop stopped going round")
            time.sleep(0.005)

    def assert_old_reply_was_discarded(self, game, model, records):
        by_index = {record["observation_index"]: record for record in records}
        self.assertEqual("discarded", by_index[0]["action_status"])
        self.assertNotIn("action_started_elapsed_ms", by_index[0])
        pressed = {key for action in game.stepped for _, keys in action for key in keys}
        self.assertEqual({"w"}, pressed)  # OLD_REPLY's "a" never reached game.step()
        self.assertEqual(len(model.calls) - 1, len(game.stepped))
        self.assertEqual(["executed"] * (len(model.calls) - 1),
                         [by_index[index]["action_status"] for index in range(1, len(model.calls))])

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
        # The pause came while the third frame was awaited: that frame is not sent either.
        during = [at for at, _ in model.calls if moments["paused"] < at < moments["resumed"]]
        self.assertEqual([], during)
        self.assertTrue(any(moments["paused"] < at < moments["resumed"] for at in game.no_op_times))
        # The user may have moved the pointer while paused: it goes back into the game once.
        self.assertEqual(1, len(game.centered))
        self.assertGreater(game.centered[0], moments["resumed"])
        self.assertIn("[Paused] Inputs released", output)
        self.assertIn("[Resumed] Focusing the game", output)
        self.assertIn("discarded", {record["action_status"] for record in records})

    def test_a_reply_requested_before_a_pause_is_discarded_when_it_arrives_after_resume(self):
        control = RunControl()
        model = FakeModel(hold_first=True)
        game = FakeGame(control)
        seen = {}

        def script(output):
            self.assertTrue(model.requested.wait(10))
            control.handle("pause")
            output.wait_for("[Paused] Inputs released")
            control.handle("instruction Go left")  # a new instruction is a new server session
            self.wait_for_idle_rounds(game)
            control.handle("resume")
            output.wait_for("[Resumed] Focusing the game")
            seen["calls_at_resume"] = len(model.calls)
            seen["stepped_at_resume"] = len(game.stepped)
            model.release.set()  # the old reply arrives only now

        records, output = self.run_loop(game, model, control, 3, script=script)
        self.assertEqual({"calls_at_resume": 1, "stepped_at_resume": 0}, seen)
        self.assert_old_reply_was_discarded(game, model, records)
        self.assertEqual(["SYSTEM Explore", "SYSTEM Go left", "SYSTEM Go left"],
                         [prompt for _, prompt in model.calls])
        self.assertIn("Observation 0: requested before a pause", output)

    def test_a_reply_requested_before_a_pause_is_discarded_when_it_arrives_while_paused(self):
        control = RunControl()
        model = FakeModel(hold_first=True)
        game = FakeGame(control)

        def script(output):
            self.assertTrue(model.requested.wait(10))
            control.handle("pause")
            output.wait_for("[Paused] Inputs released")
            model.release.set()
            self.wait_for_idle_rounds(game)
            self.assertEqual([], game.stepped)
            control.handle("resume")

        records, _ = self.run_loop(game, model, control, 3, script=script)
        self.assert_old_reply_was_discarded(game, model, records)

    def test_a_reply_requested_before_a_mouse_takeover_is_discarded_after_it(self):
        control = RunControl()
        model = FakeModel(hold_first=True)
        game = FakeGame(control)
        guard = FakeMouseGuard()

        def script(output):
            self.assertTrue(model.requested.wait(10))
            guard.paused = True
            output.wait_for("[Paused: user mouse takeover")
            guard.paused = False
            output.wait_for("[Resumed] User mouse idle")
            model.release.set()

        records, _ = self.run_loop(game, model, control, 3, script=script, mouse_guard=guard)
        self.assert_old_reply_was_discarded(game, model, records)
        self.assertEqual([], game.centered)  # only a pause by hotkey or launcher recenters

    def test_a_pause_during_the_wait_for_a_frame_sends_no_request_and_keeps_the_pointer(self):
        control = RunControl()
        model = FakeModel()
        seen = {}

        def on_observe(count):
            # The pause arrives while observe() waits for a fresh frame.
            if count == 2:
                control.handle("pause")
            elif count == 3:  # the first frame after the resume, with the pointer still to center
                seen["calls_before"] = len(model.calls)
                control.handle("pause")

        game = FakeGame(control, on_observe)

        def script(output):
            output.wait_for("[Paused] Inputs released")
            self.wait_for_idle_rounds(game)
            seen["calls_in_first_pause"] = len(model.calls)
            control.handle("resume")
            output.wait_for("[Paused] Inputs released", 2)
            self.wait_for_idle_rounds(game)
            seen["calls_in_second_pause"] = len(model.calls)
            seen["centered_in_second_pause"] = len(game.centered)
            control.handle("resume")

        records, _ = self.run_loop(game, model, control, 3, script=script)
        self.assertEqual({"calls_before": 1, "calls_in_first_pause": 1, "calls_in_second_pause": 1,
                          "centered_in_second_pause": 0}, seen)
        self.assertEqual(1, len(game.centered))  # once, with the first frame that is sent again
        self.assertEqual(3, len(model.calls))
        # The action for the frame before the pause was ready but had not started: it is dropped.
        statuses = {record["observation_index"]: record["action_status"] for record in records}
        self.assertEqual({0: "discarded", 1: "executed", 2: "executed"}, statuses)
        self.assertEqual(2, len(game.stepped))

    def test_the_pointer_is_recentered_after_a_mouse_takeover_that_outlasts_the_pause(self):
        control = RunControl()
        model = FakeModel()
        guard = FakeMouseGuard()
        seen = {}

        def on_observe(count):
            if count == 2:
                control.handle("pause")

        game = FakeGame(control, on_observe)

        def script(output):
            output.wait_for("[Paused] Inputs released")
            guard.paused = True  # the user grabs the mouse to click Resume
            control.handle("resume")
            output.wait_for("[Paused: user mouse takeover")
            self.wait_for_idle_rounds(game)
            seen["centered_during_takeover"] = len(game.centered)
            seen["calls_during_takeover"] = len(model.calls)
            seen["cleared"] = time.monotonic()
            guard.paused = False

        _, output = self.run_loop(game, model, control, 3, script=script, mouse_guard=guard)
        self.assertEqual(0, seen["centered_during_takeover"])
        self.assertEqual(1, seen["calls_during_takeover"])
        self.assertEqual(1, len(game.centered))
        self.assertGreater(game.centered[0], seen["cleared"])
        self.assertGreater(model.calls[1][0], game.centered[0])  # centered before the next request
        self.assertEqual(1, output.count("[Resumed] Focusing the game"))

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
