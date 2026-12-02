"""Ctrl+F12 stop hotkey and the stop event shared by every worker."""

import queue
import threading

from lumine2_client.env import platform_modules


class StopController:
    def __init__(self):
        self.event = threading.Event()
        self.closed = threading.Event()
        self.thread = None
        self._close_chord_reader = None

    def __enter__(self):
        desktop, _ = platform_modules()
        chord_pressed, self._close_chord_reader = desktop.stop_chord_reader()

        def watch():
            while not self.closed.wait(0.01):
                if chord_pressed():
                    self.event.set()
                    return

        self.thread = threading.Thread(target=watch, name="general-game-stop", daemon=True)
        self.thread.start()
        return self

    def check(self):
        if self.event.is_set():
            raise KeyboardInterrupt

    def wait(self, seconds):
        if self.event.wait(max(0, seconds)):
            raise KeyboardInterrupt

    def call(self, function, *args, **kwargs):
        """Abandon a pending HTTP call on stop; its result cannot execute actions."""
        self.check()
        result = queue.Queue(maxsize=1)

        def request():
            try:
                result.put((True, function(*args, **kwargs)))
            except BaseException as exc:
                result.put((False, exc))

        threading.Thread(target=request, name="general-game-model", daemon=True).start()
        while True:
            self.check()
            try:
                success, value = result.get(timeout=0.02)
            except queue.Empty:
                continue
            self.check()
            if not success:
                raise value
            return value

    def __exit__(self, *_):
        self.closed.set()
        if self.thread:
            self.thread.join(timeout=1)
        if self._close_chord_reader and not (self.thread and self.thread.is_alive()):
            self._close_chord_reader()
            self._close_chord_reader = None
