"""Pause, resume and instruction changes while the client runs.

Ctrl+F11 pauses the run and resumes it. With --stdin-commands, a launcher sends
commands instead, one per line on standard input:

  pause               release all inputs and send no requests until "resume"
  resume              continue; the game window is focused again first
  instruction TEXT    use TEXT as the task instruction from the next request on
  instruction         go back to the instruction the run started with
"""

import threading

MAX_LINE_BYTES = 64 * 1024


class InputPaused(Exception):
    """Raised inside the game environment when the run is paused.

    It ends a running action batch or a wait for the game's focus early, so
    that the run loop can release every input and wait for "resume".
    """


class RunControl:
    """The state set by the pause hotkey and by launcher commands, read by the
    run loop at every step."""

    def __init__(self):
        # Shared with the game environment, which checks it in its focus waits
        # and between the slices of an action.
        self.pause_event = threading.Event()
        # Counts the pauses. A reply to a request from before the newest pause
        # is stale: the user may have changed the screen in between.
        self.pause_generation = 0
        self._lock = threading.Lock()
        self._instruction = None

    @property
    def paused(self):
        return self.pause_event.is_set()

    def _pause(self):
        if not self.pause_event.is_set():
            self.pause_generation += 1
            self.pause_event.set()

    def toggle_pause(self):
        """Pause, or resume when paused; called for each press of Ctrl+F11."""
        with self._lock:
            if self.pause_event.is_set():
                self.pause_event.clear()
            else:
                self._pause()

    def handle(self, line):
        """Apply one command line. Returns a message to print, or None."""
        command, _, text = line.strip().partition(" ")
        command = command.lower()
        if not command:
            return None
        if command == "pause":
            with self._lock:
                self._pause()
            return None
        if command == "resume":
            with self._lock:
                self.pause_event.clear()
            return None
        if command == "instruction":
            text = text.strip()
            with self._lock:
                self._instruction = text
            if text:
                return "New instruction received; it applies from the next request."
            return "The original instruction applies again from the next request."
        shown = line.strip()
        shown = shown if len(shown) <= 80 else shown[:77] + "..."
        return f"Ignoring unknown command on standard input: {shown!r}"

    def take_instruction(self):
        """The newest instruction sent since the last call ("" for the original), or None."""
        with self._lock:
            text, self._instruction = self._instruction, None
        return text


def split_lines(on_line):
    """Return a feed(chunk) function that calls on_line for each complete UTF-8 line."""
    pending = b""

    def feed(chunk):
        nonlocal pending
        pending += chunk
        *lines, pending = pending.split(b"\n")
        if len(pending) > MAX_LINE_BYTES:
            pending = b""  # not a command line; drop it instead of growing without end
        for raw in lines:
            on_line(raw.decode("utf-8", errors="replace").rstrip("\r"))

    return feed
