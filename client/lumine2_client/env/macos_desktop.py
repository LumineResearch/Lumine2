"""macOS desktop backend: screen capture, windows, focus and key state.

Capture uses ScreenCaptureKit; windows are CGWindowIDs from the window server.
Both need the Screen Recording permission for the terminal app that runs the
client; without it macOS hides window titles and refuses to capture. Focus is
read and set through the Accessibility API, which input needs anyway:
NSWorkspace reports a stale front app in a process without a running main loop,
and macOS 14+ ignores NSRunningApplication activation requests from the client.
pyobjc is imported inside the functions so the pure helpers can be tested anywhere.
"""

import threading
import time

import numpy as np

from lumine2_client.env import macos_input

# The permission prompts must be answered before the start countdown.
CAPTURE_BEFORE_COUNTDOWN = True
MIN_CAPTURE_INTERVAL = 0.008
CALL_TIMEOUT = 10.0
KVK_CONTROL, KVK_RIGHT_CONTROL, KVK_F12 = 0x3B, 0x3E, 0x6F
PIXEL_FORMAT_32BGRA = 0x42475241  # kCVPixelFormatType_32BGRA ('BGRA')
SCREEN_RECORDING_HELP = (
    "Screen Recording is not allowed for this terminal app. Allow it in System Settings > "
    "Privacy & Security > Screen Recording, then quit and reopen the terminal.")
FOCUS_HELP = (
    "Accessibility is not allowed for this terminal app, so the client cannot tell or change "
    "which window is in front. Allow it in System Settings > Privacy & Security > "
    "Accessibility, then quit and reopen the terminal.")


# Pure helpers (tested on every platform) -----------------------------------------------

def order_displays(displays, main_id):
    """Main display first, then left to right and top to bottom (--monitor-index 1..n)."""
    return sorted(displays, key=lambda d: (d["id"] != main_id, d["x"], d["y"]))


def front_window(window_infos, pid):
    """First normal (layer 0) window of `pid` in the window server's front-to-back list."""
    for info in window_infos:
        if info.get("kCGWindowOwnerPID") == pid and info.get("kCGWindowLayer", 1) == 0:
            return int(info["kCGWindowNumber"])
    return 0


def frame_from_rows(buffer, width, height, stride):
    """An HxWx4 BGRA view of pixel rows that may be padded to `stride` bytes."""
    rows = np.frombuffer(buffer, dtype=np.uint8, count=stride * height).reshape(height, stride)
    return rows[:, :width * 4].reshape(height, width, 4)


def stop_chord_down(key_down):
    return bool((key_down(KVK_CONTROL) or key_down(KVK_RIGHT_CONTROL)) and key_down(KVK_F12))


# Window server and focus ---------------------------------------------------------------

def _window_infos(option=None, window=0):
    import Quartz
    if option is None:
        option = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
    return list(Quartz.CGWindowListCopyWindowInfo(option, window) or [])


def _window_info(window):
    import Quartz
    for info in _window_infos(Quartz.kCGWindowListOptionIncludingWindow, int(window)):
        if int(info.get("kCGWindowNumber", 0)) == int(window):
            return info
    return None


def _focused_pid():
    """Pid of the application that has the keyboard focus, or None."""
    import HIServices
    error, application = HIServices.AXUIElementCopyAttributeValue(
        HIServices.AXUIElementCreateSystemWide(), HIServices.kAXFocusedApplicationAttribute, None)
    if error or application is None:
        return None
    error, pid = HIServices.AXUIElementGetPid(application, None)
    return None if error else int(pid)


def open_input():
    macos_input.open_device()
    import HIServices
    if not HIServices.AXIsProcessTrusted():
        raise RuntimeError(FOCUS_HELP)


def close_input():
    macos_input.close_device()


def close_display():
    """Quartz calls hold no connection."""


def foreground_game_window():
    """Adopt the focused app's front window as the game; return (window, pid)."""
    pid = _focused_pid()
    if pid is None:
        return 0, None
    return front_window(_window_infos(), pid), pid


def foreground_window():
    return foreground_game_window()[0]


def window_exists(window):
    return bool(window) and _window_info(window) is not None


def window_title(window):
    info = _window_info(window) if window else None
    if info is None:
        return ""
    return str(info.get("kCGWindowName") or info.get("kCGWindowOwnerName") or "")


def activate_window(window):
    """Ask the window's app to come to the front; return the error if macOS refused."""
    import HIServices
    info = _window_info(window)
    if info is None:
        return RuntimeError(f"window {window:#x} no longer exists")
    application = HIServices.AXUIElementCreateApplication(int(info["kCGWindowOwnerPID"]))
    error = HIServices.AXUIElementSetAttributeValue(
        application, HIServices.kAXFrontmostAttribute, True)
    if error:
        return RuntimeError(f"macOS refused to bring the game to the front (AXError {error})")
    return None


def center_pointer(window):
    """Put the pointer in the game window and bind input to it.

    GeneralGameEnv calls this once the game is chosen. From then on, macos_input
    checks right before each event that this window still has the focus. Without a
    window there is nothing to check, as in GeneralGameEnv's own focus checks.
    """
    import Quartz
    info = _window_info(window) if window else None
    pid = int(info.get("kCGWindowOwnerPID") or 0) if info else 0
    if info is None or not pid:
        macos_input.set_focus_check(None)
        return

    def has_focus():
        # Read the focused PID last, after enumerating the window list.
        return front_window(_window_infos(), pid) == window and _focused_pid() == pid

    macos_input.set_focus_check(has_focus)
    if has_focus():  # otherwise the first focus check pauses with its usual message
        b = info.get("kCGWindowBounds") or {}
        Quartz.CGWarpMouseCursorPosition((b.get("X", 0) + b.get("Width", 0) / 2,
                                          b.get("Y", 0) + b.get("Height", 0) / 2))


def find_game_windows(process_name):
    """Return (pid, window) for the on-screen windows of processes with this name."""
    import psutil
    wanted, pids = process_name.casefold(), set()
    for process in psutil.process_iter(["name"]):
        try:
            if (process.info["name"] or "").casefold() == wanted:
                pids.add(process.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return [(int(info["kCGWindowOwnerPID"]), int(info["kCGWindowNumber"]))
            for info in _window_infos()
            if info.get("kCGWindowOwnerPID") in pids and info.get("kCGWindowLayer", 1) == 0]


def capslock_on():
    import Quartz
    flags = Quartz.CGEventSourceFlagsState(Quartz.kCGEventSourceStateHIDSystemState)
    return bool(flags & Quartz.kCGEventFlagMaskAlphaShift)


def stop_chord_reader():
    """Return (pressed, close) for Ctrl+F12 (Ctrl+Fn+F12 where F12 is a media key)."""
    import Quartz
    state = Quartz.kCGEventSourceStateHIDSystemState

    def pressed():
        return stop_chord_down(lambda code: Quartz.CGEventSourceKeyState(state, code))

    return pressed, lambda: None


# Screen capture ----------------------------------------------------------------------

def start_capture(monitor_index, *, store_frame, capture_failed, capture_closed,
                  stop_event=None, min_capture_interval=MIN_CAPTURE_INTERVAL):
    capture = _Capture(store_frame, capture_failed, capture_closed, stop_event, min_capture_interval)
    capture.start(monitor_index)
    return capture


def _call(start, what, timeout=CALL_TIMEOUT):
    """Run a pyobjc call that answers through a completion handler; return its arguments."""
    done, result = threading.Event(), []

    def handler(*args):
        result.extend(args)
        done.set()

    start(handler)
    if not done.wait(timeout):
        raise RuntimeError(f"{what} did not finish within {timeout:.0f} s")
    return result


_OUTPUT_CLASS = None


def _stream_output_class():
    global _OUTPUT_CLASS
    if _OUTPUT_CLASS is None:
        import objc
        import ScreenCaptureKit
        from Foundation import NSObject

        class LumineStreamOutput(NSObject, protocols=[objc.protocolNamed("SCStreamOutput"),
                                                       objc.protocolNamed("SCStreamDelegate")]):
            def initWithCapture_(self, capture):
                self = objc.super(LumineStreamOutput, self).init()
                if self is None:
                    return None
                self.capture = capture
                return self

            def stream_didOutputSampleBuffer_ofType_(self, stream, sample_buffer, output_type):
                if output_type == ScreenCaptureKit.SCStreamOutputTypeScreen:
                    self.capture.on_sample(sample_buffer)

            def stream_didStopWithError_(self, stream, error):
                self.capture.on_stopped(error)

        _OUTPUT_CLASS = LumineStreamOutput
    return _OUTPUT_CLASS


class _Capture:
    def __init__(self, store_frame, capture_failed, capture_closed, stop_event, min_interval):
        self.store_frame, self.capture_failed = store_frame, capture_failed
        self.capture_closed, self.stop_event = capture_closed, stop_event
        self.min_interval, self.last = min_interval, None
        self.stream = self.output = None
        self.stopped = False

    def start(self, monitor_index):
        import CoreMedia
        import Quartz
        import ScreenCaptureKit as SCK
        if not Quartz.CGPreflightScreenCaptureAccess():
            Quartz.CGRequestScreenCaptureAccess()
            raise RuntimeError(SCREEN_RECORDING_HELP)
        content, error = _call(
            lambda handler: SCK.SCShareableContent
            .getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_(
                True, True, handler),
            "Listing displays")
        if content is None:
            raise RuntimeError(f"ScreenCaptureKit cannot list displays: {error}")
        by_id = {int(d.displayID()): d for d in content.displays()}
        ordered = order_displays([{"id": i, "x": d.frame().origin.x, "y": d.frame().origin.y}
                                  for i, d in by_id.items()], int(Quartz.CGMainDisplayID()))
        if not 1 <= monitor_index <= len(ordered):
            raise RuntimeError(f"--monitor-index {monitor_index} is out of range "
                               f"({len(ordered)} display(s))")
        display = by_id[ordered[monitor_index - 1]["id"]]
        config = SCK.SCStreamConfiguration.alloc().init()
        config.setWidth_(int(display.width()))       # points: Retina screens are not upscaled
        config.setHeight_(int(display.height()))
        config.setPixelFormat_(PIXEL_FORMAT_32BGRA)
        config.setShowsCursor_(True)
        config.setMinimumFrameInterval_(CoreMedia.CMTimeMake(1, 60))
        config.setQueueDepth_(3)
        content_filter = SCK.SCContentFilter.alloc().initWithDisplay_excludingWindows_(display, [])
        self.output = _stream_output_class().alloc().initWithCapture_(self)
        self.stream = SCK.SCStream.alloc().initWithFilter_configuration_delegate_(
            content_filter, config, self.output)
        ok, error = self.stream.addStreamOutput_type_sampleHandlerQueue_error_(
            self.output, SCK.SCStreamOutputTypeScreen, None, None)
        if not ok:
            raise RuntimeError(f"ScreenCaptureKit refused the stream output: {error}")
        (error,) = _call(self.stream.startCaptureWithCompletionHandler_, "Starting screen capture")
        if error is not None:
            raise RuntimeError(f"ScreenCaptureKit did not start: {error}")

    def on_sample(self, sample_buffer):
        if self.stopped or (self.stop_event is not None and self.stop_event.is_set()):
            return
        now = time.monotonic()
        if self.last is not None and now - self.last < self.min_interval:
            return
        try:  # nothing may escape into ScreenCaptureKit's queue: it would end the process
            self._store(sample_buffer, now)
        except Exception as exc:
            self.capture_failed(exc)

    def _store(self, sample_buffer, now):
        import CoreMedia
        import Quartz
        image = CoreMedia.CMSampleBufferGetImageBuffer(sample_buffer)
        if image is None:  # idle samples (nothing changed) carry no pixels
            return
        Quartz.CVPixelBufferLockBaseAddress(image, Quartz.kCVPixelBufferLock_ReadOnly)
        try:
            height, width = Quartz.CVPixelBufferGetHeight(image), Quartz.CVPixelBufferGetWidth(image)
            stride = Quartz.CVPixelBufferGetBytesPerRow(image)
            buffer = Quartz.CVPixelBufferGetBaseAddress(image).as_buffer(stride * height)
            self.last = now
            self.store_frame(frame_from_rows(buffer, width, height, stride))  # copied by the receiver
        finally:
            Quartz.CVPixelBufferUnlockBaseAddress(image, Quartz.kCVPixelBufferLock_ReadOnly)

    def on_stopped(self, error):
        if not self.stopped:
            self.capture_failed(RuntimeError(f"Screen capture stopped: {error}"))

    def stop(self):
        if self.stopped:
            return
        self.stopped = True
        if self.stream is not None:
            try:
                _call(self.stream.stopCaptureWithCompletionHandler_, "Stopping screen capture", timeout=5)
            except RuntimeError:
                pass
        self.capture_closed()
