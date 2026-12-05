"""Bounded action handoff. The action worker remains the sole input owner."""

from dataclasses import dataclass
from enum import Enum
from concurrent.futures import wait
import math
import time

from lumine2_client.model.action_protocol import canonical_key


class ActionKind(str, Enum):
    CONTINUOUS = "continuous"
    PULSE = "pulse"
    MODEL_TIMED = "model_timed"
    RELATIVE_MOTION = "relative_motion"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ContinuitySettings:
    mode: str = "default"
    max_extension_ms: int = 250
    visual_feedback: bool = True

    @classmethod
    def read(cls, value):
        if not isinstance(value, dict) or value.keys() - {"mode", "max_extension_ms", "visual_feedback"}:
            raise ValueError("expected mode, max_extension_ms and/or visual_feedback")
        settings = cls(**value)
        if settings.mode not in ("default", "adaptive"):
            raise ValueError("mode must be default or adaptive")
        if type(settings.max_extension_ms) is not int or not 0 <= settings.max_extension_ms <= 1000:
            raise ValueError("max_extension_ms must be an integer between 0 and 1000")
        if type(settings.visual_feedback) is not bool:
            raise ValueError("visual_feedback must be boolean")
        return settings


def action_profile(value):
    if not isinstance(value, dict):
        raise ValueError("expected an object mapping keyboard or button names to action semantics")
    result = {}
    for name, semantic in value.items():
        key = canonical_key(name)
        kind = ActionKind(semantic)
        if key in result:
            raise ValueError(f"duplicate control {key!r}")
        if kind == ActionKind.CONTINUOUS and key in {"LMB", "MMB", "RMB"}:
            raise ValueError("mouse buttons cannot be continued")
        result[key] = kind
    return result


@dataclass(frozen=True)
class Observation:
    frame_id: int
    captured_at: float
    signature: tuple = ()
    geometry: tuple = ()


class LatencyEstimate:
    """Use a smoothed duration and a decaying tail without delaying fast replies."""

    def __init__(self):
        self.mean = self.tail = 0.0

    def observe(self, seconds):
        if not math.isfinite(seconds) or not 0 < seconds <= 60:
            return
        self.mean = self.mean * 0.75 + seconds * 0.25 if self.mean else seconds
        self.tail = max(seconds, self.tail * 0.90)

    @property
    def seconds(self):
        return self.mean + 0.5 * (self.tail - self.mean)


class ActionContinuity:
    # A fresh capture is required even with visual movement checks disabled.
    max_frame_age = 0.200

    def __init__(self, settings, profile):
        self.settings = settings
        self.continuous = frozenset(key for key, kind in profile.items() if kind == ActionKind.CONTINUOUS)

    def eligible(self, action, active_keys):
        tail = action[-2:]
        if len(tail) != 2 or any(any(mouse) or set(keys) - self.continuous for mouse, keys in tail):
            return frozenset()
        return self.continuous.intersection(active_keys, *(keys for _, keys in tail))

    def budget_end(self, now, requested_at, prediction):
        return min(now + self.settings.max_extension_ms / 1000, requested_at + prediction)

    @staticmethod
    def _motion(previous, current):
        if not previous.signature or len(previous.signature) != len(current.signature):
            return None
        return sum(abs(a - b) for a, b in zip(previous.signature, current.signature)) / (255 * len(current.signature))

    def invalid_observation(self, now, previous, current, *, require_motion=False):
        if current is None or not 0 <= now - current.captured_at <= self.max_frame_age:
            return "stale_observation"
        if previous is not None and previous.geometry != current.geometry:
            return "scene_change"
        if self.settings.visual_feedback:
            motion = None if previous is None else self._motion(previous, current)
            if motion is None:
                return "missing_visual_feedback"
            if motion >= 0.23:
                return "scene_change"
            if require_motion and (current.frame_id <= previous.frame_id or motion < 0.006):
                return "no_visual_progress"
        return None

    def handoff(self, game, action, successor, requested_at, prediction, focus, observation, record,
                *, clock=time.monotonic, wait_for_reply=wait):
        """Keep only an already held, affirmatively profiled control."""
        eligible = self.eligible(action, game.active_keys)
        game._release_keys(game.active_keys - eligible)
        started = None
        reason = "no_continuous_intent"
        try:
            if not eligible:
                return False
            if successor is None:
                reason = "no_pending_inference"
                return False
            now = clock()
            deadline = self.budget_end(now, requested_at, prediction)
            previous = game.continuity_observation(self.settings.visual_feedback)
            pending = not successor.done()
            reason = self.invalid_observation(now, observation if pending else previous, previous, require_motion=pending)
            if reason:
                return False
            motion_reference = previous
            while True:
                if game.stop_event.is_set():
                    reason = "operator_stop"
                    return False
                if not focus or game.continuity_focus() != focus:
                    reason = "focus_changed"
                    return False
                now = clock()
                if started is not None or not successor.done():
                    current = game.continuity_observation(self.settings.visual_feedback)
                    reason = self.invalid_observation(now, previous, current)
                    if reason:
                        return False
                    if current.frame_id < previous.frame_id:
                        reason = "stale_observation"
                        return False
                    if self.settings.visual_feedback and now - motion_reference.captured_at >= self.max_frame_age:
                        reason = self.invalid_observation(now, motion_reference, current, require_motion=True)
                        if reason:
                            return False
                        motion_reference = current
                    previous = current
                    if now >= deadline:
                        reason = "extension_budget_elapsed"
                        return False
                if successor.done():
                    if successor.cancelled() or successor.exception() is not None:
                        reason = "inference_unavailable"
                        return False
                    _, next_action, next_record = successor.result()
                    keep = eligible.intersection(next_action[0][1]) if next_action and "error" not in next_record else ()
                    game._release_keys(game.active_keys - set(keep))
                    reason = "successor" if keep else "successor_stopped_or_changed_intent"
                    return bool(keep)
                if started is None:
                    started = now
                wait_for_reply((successor,), timeout=min(0.012, deadline - now))
        finally:
            record["reason"] = reason
            if started is not None:
                record["extension"] = {"held_keys": sorted(eligible), "relative_motion": [0, 0, 0],
                                       "started_monotonic": started, "duration_ms": (clock() - started) * 1000}
