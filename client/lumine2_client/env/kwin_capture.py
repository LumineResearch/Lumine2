"""KDE Plasma capture through org.kde.KWin.ScreenShot2.

Unlike the xdg-desktop-portal path, KWin's screenshot interface does not show
a screen-sharing dialog. The client captures the monitor that contains the
selected game window, and follows the window to another monitor, so starting a
run needs no manual monitor selection.
This backend is KDE-only; other desktops keep the portal or X11 path.
"""

import os
import sys
import threading
import time

import numpy as np
from jeepney import DBusAddress, Properties, new_method_call
from jeepney.io.blocking import open_dbus_connection
from jeepney.wrappers import unwrap_msg

from lumine2_client.env import kwin_windows, linux_x11

ADDRESS = DBusAddress(
    "/org/kde/KWin/ScreenShot2",
    bus_name="org.kde.KWin",
    interface="org.kde.KWin.ScreenShot2",
)
FIRST_FRAME_SECONDS = 10
DEFAULT_FPS = 8
_MAX_FPS = 15
# How often the capture checks which monitor the game window is on: it can be
# moved (or go fullscreen elsewhere) during a run.
SCREEN_CHECK_SECONDS = 1.0
# How long an observation waits for the frame it asked for before it takes the
# newest one instead. A capture takes about 10 ms; this only bounds a stalled KWin.
FRESH_FRAME_SECONDS = 0.25
CAPTURE_OPTIONS = {"include-cursor": ("b", True)}


def available():
    """Whether this session offers the KWin screenshot interface."""
    cached = getattr(available, "_cached", None)
    if cached is not None:
        return cached
    result = False
    desktop = os.environ.get("XDG_CURRENT_DESKTOP", "").upper()
    if "KDE" in desktop:
        try:
            connection = open_dbus_connection(bus="SESSION", enable_fds=True)
            try:
                unwrap_msg(connection.send_and_get_reply(Properties(ADDRESS).get("Version")))
                result = True
            finally:
                connection.close()
        except Exception:
            result = False
    available._cached = result
    return result


def refusal():
    """Why KWin will not hand this process a frame, or None if it does.

    KWin restricts the screenshot interface to programs it trusts (a desktop
    file that lists the interface, or a session set up to skip the check).
    Whether this process is one of them is only known after asking for a frame.
    """
    try:
        display = linux_x11.open_display()
        if display is None:
            return "the monitors are not reachable through X11/XWayland"
        try:
            screen = next((name for name, *_ in display.named_monitors() if name), None)
        finally:
            display.close()
        if screen is None:
            return "no named monitor was found"
        connection = open_dbus_connection(bus="SESSION", enable_fds=True)
        try:
            _capture_screen(connection, screen)
        finally:
            connection.close()
    except Exception as exc:
        return getattr(exc, "name", None) or str(exc) or type(exc).__name__
    return None


def screen_for_window(window):
    """Name of the monitor whose area contains the window center."""
    uuid = kwin_windows.uuid_of(window)
    if uuid is not None:
        # A native Wayland window: KWin reports its monitor directly.
        tracker = kwin_windows.tracker(start=False)
        info = tracker.state.get(uuid) if tracker is not None else None
        if info is None or not info["output"]:
            raise RuntimeError("The game window is no longer known to KWin")
        return info["output"]
    display = linux_x11.open_display()
    if display is None:
        raise RuntimeError("The game window is not reachable through X11/XWayland")
    try:
        x, y, width, height = display.window_geometry(window)
        monitors = display.named_monitors()
    finally:
        display.close()
    center_x, center_y = x + width // 2, y + height // 2
    for name, monitor_x, monitor_y, monitor_width, monitor_height in monitors:
        if (name and monitor_x <= center_x < monitor_x + monitor_width
                and monitor_y <= center_y < monitor_y + monitor_height):
            return name
    candidates = ", ".join(f"{name or '<unnamed>'} ({mx},{my} {mw}x{mh})"
                           for name, mx, my, mw, mh in monitors)
    raise RuntimeError(
        f"No named KWin monitor contains the game window at ({center_x}, {center_y}); "
        f"reported monitors: {candidates}")


def _bgr_channels(image_format, byteorder=sys.byteorder):
    """Where B, G and R sit in each 4-byte pixel of a QImage format, or None.

    RGB32, ARGB32 and ARGB32_Premultiplied (4, 5, 6) store each pixel as a
    32-bit word 0xAARRGGBB, so their bytes are B, G, R, A on little-endian
    CPUs and A, R, G, B on big-endian ones. RGBX8888, RGBA8888 and
    RGBA8888_Premultiplied (16, 17, 18) are byte-ordered: R, G, B, X/A on
    every CPU. Other formats (64-bit, HDR, 10-bit channels) are not handled.
    """
    if image_format in (4, 5, 6):
        return slice(0, 3) if byteorder == "little" else slice(3, 0, -1)
    if image_format in (16, 17, 18):
        return slice(2, None, -1)
    return None


def _frame_from_reply(results, data):
    """Decode a KWin ScreenShot2 raw reply into a BGR frame."""
    properties = results[0] if isinstance(results, tuple) else results
    width = int(properties.get("width", (None, 0))[1])
    height = int(properties.get("height", (None, 0))[1])
    stride = int(properties.get("stride", (None, width * 4))[1])
    image_format = properties.get("format", (None, None))[1]
    if width <= 0 or height <= 0 or stride < width * 4:
        raise RuntimeError(f"KWin returned an invalid frame: {properties}")
    channels = _bgr_channels(image_format)
    if channels is None or stride % 4:
        raise RuntimeError(
            f"Unsupported KWin pixel format {image_format!r} (stride {stride}); "
            "set CAPTURE_BACKEND=portal")
    if len(data) < stride * height:
        raise RuntimeError(f"KWin returned a short frame: {len(data)} < {stride * height}")
    pixels = np.frombuffer(data, dtype=np.uint8, count=stride * height).reshape(
        (height, stride // 4, 4))[:, :width]
    # Every frame goes through here. cv2.mixChannels copies the three bytes on
    # this thread about five times faster than a strided NumPy copy (2 ms
    # instead of 10 ms for 2560x1440). cv2.cvtColor returns sooner still, but
    # spreads the frame over OpenCV's thread pool, which costs more CPU time
    # than the NumPy copy did.
    import cv2

    blue, green, red = range(4)[channels]
    frame = np.empty((height, width, 3), dtype=np.uint8)
    cv2.mixChannels([pixels], [frame], [blue, 0, green, 1, red, 2])
    return frame


def _capture_screen(connection, screen):
    """Capture one screen through KWin's pipe protocol."""
    read_fd, write_fd = os.pipe()
    chunks, read_error = [], []
    finished = threading.Event()

    def reader():
        try:
            with os.fdopen(read_fd, "rb", buffering=0) as stream:
                while True:
                    chunk = stream.read(1 << 20)
                    if not chunk:
                        break
                    chunks.append(chunk)
        except Exception as exc:  # pragma: no cover - defensive
            read_error.append(exc)
        finally:
            finished.set()

    thread = threading.Thread(target=reader, name="kwin-capture-reader", daemon=True)
    thread.start()
    try:
        # The model was trained on frames that show the mouse cursor (the
        # Windows capture and the portal embed it); without it, the model
        # cannot see where a menu click will land.
        message = new_method_call(ADDRESS, "CaptureScreen", "sa{sv}h",
                                  (screen, CAPTURE_OPTIONS, write_fd))
        results = unwrap_msg(connection.send_and_get_reply(message, timeout=5))
    finally:
        os.close(write_fd)
    if not finished.wait(5):
        raise RuntimeError("KWin did not close the screenshot pipe")
    thread.join(2)
    if read_error:
        raise read_error[0]
    return _frame_from_reply(results, b"".join(chunks))


class KWinCapture:
    """Frame source with the same control surface as linux_capture.Capture."""

    def __init__(self, window=None, *, store_frame, capture_failed, capture_closed,
                 stop_event):
        self._window = window
        self._store_frame = store_frame
        self._capture_failed = capture_failed
        self._capture_closed = capture_closed
        self._stop_event = stop_event
        self._stop = threading.Event()
        self._first_frame = threading.Event()
        self._thread = None
        self._screen = None
        self._lock = threading.Lock()
        self._closed = False
        # Guards the three fields below; wakes the capture loop and fresh_frame().
        self._changed = threading.Condition()
        self._frame_wanted = False
        self._newest_capture = None  # when the capture of the newest stored frame began
        self._ended = False

    def start(self):
        self._thread = threading.Thread(target=self._run, name="kwin-capture", daemon=True)
        self._thread.start()

    def set_window(self, window):
        """Set or replace the game window; the capture follows its monitor."""
        with self._lock:
            self._window = window
            self._screen = None

    def wait_for_first_frame(self, timeout=FIRST_FRAME_SECONDS):
        if not self._first_frame.wait(timeout):
            print("KWin capture has not delivered a frame yet; still waiting.", flush=True)

    def fresh_frame(self, timeout=FRESH_FRAME_SECONDS):
        """Take a frame now and wait until it is stored; False if none arrived in time.

        Between two captures the newest frame is up to one interval old (125 ms
        at the default rate). A screenshot costs the compositor several
        milliseconds of CPU time, so an observation asks for one when it needs it
        instead of the rate being raised for frames that nobody reads.
        """
        asked = time.monotonic()
        with self._changed:
            self._frame_wanted = True
            self._changed.notify_all()
            self._changed.wait_for(
                lambda: self._ended or (self._newest_capture is not None
                                        and self._newest_capture >= asked), timeout)
            return self._newest_capture is not None and self._newest_capture >= asked

    def _run(self):
        connection = None
        try:
            connection = open_dbus_connection(bus="SESSION", enable_fds=True)
            fps = DEFAULT_FPS
            try:
                fps = max(1, min(_MAX_FPS, int(os.environ.get("KDE_CAPTURE_FPS", DEFAULT_FPS))))
            except ValueError:
                pass
            period = 1 / fps
            recheck_at = 0.0
            while not self._stop.is_set() and not self._stop_event.is_set():
                with self._lock:
                    window = self._window
                    screen = self._screen
                if window is None:
                    self._stop.wait(0.2)
                    continue
                try:
                    if screen is None or time.monotonic() >= recheck_at:
                        try:
                            found = screen_for_window(window)
                        except RuntimeError:
                            if screen is None:
                                raise
                            found = screen  # e.g. minimized for a moment: keep its monitor
                        recheck_at = time.monotonic() + SCREEN_CHECK_SECONDS
                        with self._lock:
                            if self._window != window:
                                # set_window() replaced the window during the
                                # lookup: neither cache nor capture the old
                                # window's monitor for the new window.
                                continue
                            self._screen = found
                        if screen is not None and found != screen:
                            print(f"The game window moved to monitor {found}; capturing that one.",
                                  flush=True)
                        screen = found
                    with self._changed:
                        # A request from here on is answered by this capture; one
                        # that arrives while it runs gets the next.
                        self._frame_wanted = False
                    started = time.monotonic()
                    frame = _capture_screen(connection, screen)
                except Exception as exc:
                    if self._stop.is_set() or self._stop_event.is_set():
                        break
                    self._capture_failed(exc)
                    return
                # The frame shows the screen at the time KWin was asked, not at the
                # time its pixels had been read and converted.
                self._store_frame(frame, captured_monotonic=started)
                self._first_frame.set()
                with self._changed:
                    self._newest_capture = started
                    self._changed.notify_all()
                    delay = started + period - time.monotonic()
                    if delay > 0:
                        self._changed.wait_for(
                            lambda: self._frame_wanted or self._stop.is_set(), delay)
        except Exception as exc:
            if not self._stop.is_set() and not self._stop_event.is_set():
                self._capture_failed(exc)
        finally:
            if connection is not None:
                connection.close()
            with self._changed:
                self._ended = True
                self._changed.notify_all()

    def stop(self):
        self._stop.set()
        with self._changed:
            self._changed.notify_all()
        if self._thread is not None:
            self._thread.join(3)
        if not self._closed:
            self._closed = True
            self._capture_closed()
