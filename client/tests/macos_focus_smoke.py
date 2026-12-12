"""Opt-in macOS hardware check. Run with the client Python, outside unittest discovery.

Opens two overlapping AppKit windows, moves the pointer and captures the main
display in memory. No clicks, keys, global event listeners, screenshots on disk
or model server. Keep the mouse still until the windows close.
"""
from contextlib import ExitStack
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import threading
import time
from unittest.mock import patch

import AppKit
import HIServices
import numpy as np
import Quartz

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lumine2_client.env import macos_desktop as desktop, macos_input as inputs

WIDTH, HEIGHT = 480, 320
LEFT, BOTTOM = 100, 90


def fixture(folder, name, marker):
    class Target(AppKit.NSView):
        def acceptsFirstResponder(self):
            return True

        def drawRect_(self, rect):
            AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(1, 0, 1, 1).set()
            AppKit.NSRectFill(self.bounds())

        def mouseMoved_(self, event):
            tag = Quartz.CGEventGetIntegerValueField(event.CGEvent(), Quartz.kCGEventSourceUserData)
            if tag in (marker, marker + 1):
                (folder / f"{name}-{tag}").touch()

    app = AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyRegular)
    window = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
        AppKit.NSMakeRect(LEFT, BOTTOM, WIDTH, HEIGHT), AppKit.NSWindowStyleMaskTitled,
        AppKit.NSBackingStoreBuffered, False)
    window.setTitle_(f"Lumine focus test {name}")
    view = Target.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, WIDTH, HEIGHT))
    window.setContentView_(view)
    window.makeFirstResponder_(view)
    window.setAcceptsMouseMovedEvents_(True)
    window.makeKeyAndOrderFront_(None)
    app.activateIgnoringOtherApps_(True)
    (folder / name).write_text(str(window.windowNumber()))
    app.run()


def wait_for(predicate, message):
    deadline = time.monotonic() + 5
    while not predicate():
        if time.monotonic() >= deadline:
            raise RuntimeError(message)
        time.sleep(0.02)


def close(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def launch(stack, folder, name, marker):
    proc = subprocess.Popen([sys.executable, __file__, str(folder), name, str(marker)])
    stack.callback(close, proc)
    ready = folder / name
    wait_for(lambda: ready.exists() and ready.read_text(), f"Window {name} failed to start")
    return int(ready.read_text()), proc.pid


def activate(target):
    error = desktop.activate_window(target[0])
    if error:
        raise error
    wait_for(lambda: desktop.foreground_game_window() == target, "Could not focus test window")


def check_capture(screen):
    """Count pixels at the configured point resolution even on 2x displays."""
    width, height = map(int, screen.frame().size)
    frames, errors = [], []
    done = threading.Event()

    def store(frame):
        if not frames:
            frames.append(frame.copy())
            done.set()

    stream = desktop.start_capture(1, store_frame=store, capture_failed=errors.append,
                                   capture_closed=done.set)
    try:
        done.wait(5)
    finally:
        stream.stop()
    if errors or not frames or frames[0].shape != (height, width, 4):
        raise RuntimeError(f"Expected {width}x{height} BGRA at {screen.backingScaleFactor()}x: {errors}")
    bgr = frames[0][:, :, :3]
    # Color management can move the green channel of sRGB magenta above 40.
    top = height - BOTTOM - HEIGHT
    patch_bgr = bgr[top + 30:top + 60, LEFT + 30:LEFT + 60]
    b, g, r = color = np.median(patch_bgr, axis=(0, 1)).astype(int)
    if min(b, r) < 210 or g > 75:
        raise RuntimeError(f"Unexpected fixture color {color}")
    area = np.all(np.abs(bgr.astype(np.int16) - color) < 40, axis=2).sum()
    ratio = area / (WIDTH * HEIGHT)
    print(f"{width}x{height} at {screen.backingScaleFactor()}x, BGR {color}, area ratio {ratio:.3f}")
    if not 0.8 <= ratio <= 1.2:
        raise RuntimeError("Unexpected fixture size in captured display")


def run(folder, stack):
    screen = AppKit.NSScreen.screens()[0]
    if not (Quartz.CGPreflightScreenCaptureAccess() and Quartz.CGPreflightPostEventAccess()
            and HIServices.AXIsProcessTrusted()):
        raise RuntimeError("Screen Recording and Accessibility must already be enabled")
    marker = secrets.randbits(30) + 1
    other = launch(stack, folder, "B", marker)
    target = launch(stack, folder, "A", marker)
    time.sleep(0.5)  # let the window opening animation finish
    activate(target)
    desktop.open_input()
    stack.callback(desktop.close_input)
    desktop.center_pointer(target[0])
    time.sleep(0.45)
    check_capture(screen)

    create = Quartz.CGEventCreateMouseEvent

    def tagged_move(*args):
        event = create(*args)
        Quartz.CGEventSetIntegerValueField(event, Quartz.kCGEventSourceUserData, marker)
        return event

    with patch.object(Quartz, "CGEventCreateMouseEvent", tagged_move):
        if desktop.foreground_game_window() != target:
            raise RuntimeError("Test window A lost focus before the control")
        inputs.move_mouse(10, 5)
    wait_for((folder / f"A-{marker}").exists, "Control motion did not reach window A")

    def switch_during_move(*args):
        if desktop.foreground_game_window() != target:
            raise RuntimeError("Test window A lost focus before the switch")
        event = create(*args)
        Quartz.CGEventSetIntegerValueField(event, Quartz.kCGEventSourceUserData, marker + 1)
        activate(other)
        time.sleep(0.15)  # deliberately widen the interval before the global post
        if desktop.foreground_game_window() != other:
            raise RuntimeError("Test window B lost focus during the switch")
        return event

    refused = False
    with patch.object(Quartz, "CGEventCreateMouseEvent", switch_during_move):
        try:
            inputs.move_mouse(-10, -5)
        except RuntimeError as exc:
            if "Input target lost focus" not in str(exc):
                raise
            refused = True
    time.sleep(0.3)
    received = [name for name in ("A", "B") if (folder / f"{name}-{marker + 1}").exists()]
    print(f"Control reached A. Switched motion refused={refused}, recipients={received}")
    if not refused or received or desktop.foreground_game_window() != other:
        raise RuntimeError("Expected the switched motion to be dropped before posting")


if __name__ == "__main__":
    if len(sys.argv) == 4:
        fixture(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
    elif input("Capture main display and test mouse motion between two windows? [y/N] ") == "y":
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            run(Path(tmp), stack)
