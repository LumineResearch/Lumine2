from concurrent.futures import Future
from threading import Event
import unittest

from lumine2_client.env.action_continuity import ActionContinuity, ContinuitySettings, Observation, action_profile
from lumine2_client.run import _execute_batch


MOVING = [((0, 0, 0), ["w"])] * 6
STOP = [((0, 0, 0), [])] * 6


class Game:
    action_duration = 1 / 30

    def __init__(self):
        self.active_keys = {"w"}
        self.stop_event = Event()
        self.time = 0.20
        self.focus = 1
        self.freshness = None
        self.change_scene = False
        self.stalled = False

    def _release_keys(self, keys):
        self.active_keys.difference_update(keys)

    def continuity_focus(self):
        return self.focus

    def continuity_observation(self, visual_feedback):
        level = 110 if self.stalled else 106 + round(self.time * 20)
        return Observation(round(self.time*100), self.time if self.freshness is None else self.freshness,
                           (255,) * 8 if self.change_scene else (level,) * 8)

    def step(self, action, *, keep_inputs=None, on_slice=None):
        for motion, keys in action:
            self.active_keys = set(keys)
            if on_slice is not None:
                on_slice((motion, keys))
        if keep_inputs is None or not keep_inputs():
            self.active_keys.clear()


class ActionContinuityTests(unittest.TestCase):
    def setUp(self):
        self.game = Game()
        self.adapter = ActionContinuity(ContinuitySettings("adaptive", 250), action_profile({"W": "continuous"}))

    def run_handoff(self, ready_at, *, action=MOVING, reply=MOVING, fail=None, prediction=1.0, ready=False):
        next_reply = Future()
        record = {}
        samples = []

        def advance(_, *, timeout):
            self.game.time += timeout
            samples.append(set(self.game.active_keys))
            if fail:
                fail(next_reply)
            elif self.game.time >= ready_at:
                next_reply.set_result((None, reply, {}))

        if ready:
            next_reply.set_result((None, reply, {}))
        keep = self.adapter.handoff(self.game, action, next_reply, 0, prediction, 1,
                                    Observation(1, .01, (100,) * 8), record,
                                    clock=lambda: self.game.time, wait_for_reply=advance)
        if not keep:
            self.game.active_keys.clear()
        return keep, record, samples

    def test_default_handoff_stops_only_as_before(self):
        next_reply = Future()
        trace = {}
        _execute_batch(self.game, MOVING, trace, {"w"}, next_reply)
        self.assertEqual(set(), self.game.active_keys)
        self.assertNotIn("action_continuity", trace)
        self.assertFalse(next_reply.done())

    def test_ready_low_latency_has_no_grace(self):
        keep, record, waits = self.run_handoff(0.15, ready=True)
        self.assertTrue(keep)
        self.assertEqual([], waits)
        self.assertNotIn("extension", record)

    def test_300_to_1000ms_join_or_stop_at_cap(self):
        for late in (0.30, 0.42, 0.63, 1.00):
            with self.subTest(latency=late):
                self.game = Game()
                keep, record, waits = self.run_handoff(late)
                self.assertLessEqual(record["extension"]["duration_ms"], 250.001)
                self.assertEqual(waits, [{"w"}] * len(waits))
                self.assertEqual(keep, late <= .45)

    def test_jitter_never_replays_unprofiled_discrete_or_relative_events(self):
        for event in (((0, 0, 0), ["w", "LMB"]), ((7, -1, 1), ["w"]), ((0, 0, 0), ["w", "x"])):
            with self.subTest(event=event):
                self.game = Game()
                keep, record, waits = self.run_handoff(.61, action=MOVING[:-1] + [event])
                self.assertFalse(keep)
                self.assertEqual([], waits)
                self.assertEqual("no_continuous_intent", record["reason"])

    def test_explicit_stop_takes_over(self):
        keep, record, _ = self.run_handoff(.33, reply=STOP)
        self.assertFalse(keep)
        self.assertEqual("successor_stopped_or_changed_intent", record["reason"])
        self.assertEqual(set(), self.game.active_keys)

    def test_releases_when_fresh_frames_stop_showing_progress(self):
        self.game.stalled = True
        keep, record, _ = self.run_handoff(.60)
        self.assertFalse(keep)
        self.assertEqual("no_visual_progress", record["reason"])
        self.assertEqual(set(), self.game.active_keys)

    def test_focus_loss_scene_change_stale_capture_cancellation_and_disconnect_release(self):
        cases = {"focus_changed": lambda _: setattr(self.game, "focus", 2),
                 "scene_change": lambda _: setattr(self.game, "change_scene", True),
                 "stale_observation": lambda _: setattr(self.game, "freshness", 0),
                 "operator_stop": lambda _: self.game.stop_event.set(),
                 "inference_unavailable": lambda future: future.cancel()}
        for cause, fail in cases.items():
            with self.subTest(cause=cause):
                self.game = Game()
                keep, record, _ = self.run_handoff(.90, fail=fail)
                self.assertFalse(keep)
                self.assertEqual(cause, record["reason"])
                self.assertEqual(set(), self.game.active_keys)

    def test_unknown_profile_never_continues(self):
        self.adapter = ActionContinuity(ContinuitySettings("adaptive"), {})
        keep, _, waits = self.run_handoff(.41)
        self.assertFalse(keep)
        self.assertEqual([], waits)

    def test_profile_validates_control_semantics(self):
        with self.assertRaises(ValueError):
            action_profile({"LMB": "continuous"})
        with self.assertRaises(ValueError):
            action_profile({"Escape": "pulse", "Esc": "model_timed"})
        with self.assertRaises(ValueError):
            ContinuitySettings.read({"max_extension_ms": True})


if __name__ == "__main__":
    unittest.main()
