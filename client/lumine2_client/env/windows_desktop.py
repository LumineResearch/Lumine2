"""Windows desktop backend: capture, window focus and key state."""

import ctypes
import time

# Windows Graphics Capture needs no consent step, so it starts after the countdown.
CAPTURE_BEFORE_COUNTDOWN = False
# Cap background WGC copies at ~125 Hz (frame age <= 8 ms) to avoid redundant full-frame work
# on 240-360 Hz displays.
MIN_CAPTURE_INTERVAL = 0.008


def open_input():
    """SendInput needs no device."""


def close_input():
    pass


def close_display():
    """Win32 window calls hold no connection."""


def start_capture(monitor_index, *, store_frame, capture_failed, capture_closed,
                  stop_event=None, min_capture_interval=MIN_CAPTURE_INTERVAL):
    from windows_capture import WindowsCapture, Frame, InternalCaptureControl
    try:
        capture = WindowsCapture(cursor_capture=True, draw_border=False, monitor_index=monitor_index)
    except Exception:
        capture = WindowsCapture(cursor_capture=True, monitor_index=monitor_index)

    last_capture_monotonic = None

    @capture.event
    def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl):
        nonlocal last_capture_monotonic
        try:
            now = time.monotonic()
            if (min_capture_interval > 0.0
                    and last_capture_monotonic is not None
                    and (now - last_capture_monotonic) < min_capture_interval):
                return
            last_capture_monotonic = now
            # Keep raw BGRA with a single contiguous memcpy instead of full-resolution
            # BGRA->BGR conversion + double copy; alpha is stripped after 720p downscale.
            store_frame(frame.frame_buffer)
        except Exception as exc:
            capture_failed(exc)

    @capture.event
    def on_closed():
        capture_closed()

    return capture.start_free_threaded()


def foreground_window():
    import win32gui
    return win32gui.GetForegroundWindow()


def foreground_game_window():
    """Adopt the foreground window as the game; return (window, pid)."""
    import win32gui
    import win32process
    hwnd = win32gui.GetForegroundWindow()
    _, pid = win32process.GetWindowThreadProcessId(hwnd)
    return hwnd, pid


def window_exists(hwnd):
    import win32gui
    return bool(win32gui.IsWindow(hwnd))


def window_title(hwnd):
    import win32gui
    return win32gui.GetWindowText(hwnd)


def activate_window(hwnd):
    """Request foreground activation; return the error if Windows denied it."""
    import pywintypes
    import win32gui
    if win32gui.IsIconic(hwnd):
        import win32con
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
    try:
        win32gui.SetForegroundWindow(hwnd)
    except pywintypes.error as exc:
        # Windows may deny foreground activation even for a valid HWND.
        return exc
    return None


def find_game_windows(process_name):
    """Return (pid, window) for the visible windows of processes with this name."""
    import psutil
    import win32gui
    import win32process

    processes = {}
    for process in psutil.process_iter(['name']):
        try:
            if (process.info['name'] or '').casefold() == process_name.casefold():
                processes[process.pid] = process
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    windows = []

    def collect(hwnd, _):
        if win32gui.IsWindowVisible(hwnd):
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            if pid in processes:
                windows.append((pid, hwnd))
        return True

    win32gui.EnumWindows(collect, None)
    return windows


def capslock_on():
    return bool(ctypes.windll.user32.GetKeyState(0x14) & 1)


def stop_chord_reader():
    """Return (pressed, close) for Ctrl+F12."""
    get_key_state = ctypes.windll.user32.GetAsyncKeyState

    def pressed():
        return bool(get_key_state(0x11) & 0x8000 and get_key_state(0x7B) & 0x8000)

    return pressed, lambda: None
