"""Windows desktop backend: capture, window focus and key state."""

import ctypes

# Windows Graphics Capture needs no consent step, so it starts after the countdown.
CAPTURE_BEFORE_COUNTDOWN = False


def open_input():
    """SendInput needs no device."""


def close_input():
    pass


def close_display():
    """Win32 window calls hold no connection."""


def start_capture(monitor_index, *, window=None, store_frame, capture_failed, capture_closed,
                  stop_event=None):
    from windows_capture import WindowsCapture, Frame, InternalCaptureControl
    capture = WindowsCapture(cursor_capture=True, monitor_index=monitor_index)

    @capture.event
    def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl):
        try:
            store_frame(frame.convert_to_bgr().frame_buffer)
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


def window_pid(hwnd):
    """The id of the process that owns a window, or None if the window is gone."""
    import pywintypes
    import win32process
    try:
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
    except pywintypes.error:
        return None
    return pid or None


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


_DWMWA_CLOAKED = 14
_GWL_EXSTYLE = -20
_WS_EX_TOOLWINDOW = 0x80


def _cloaked(hwnd):
    """Whether the compositor hides a window that still reports itself visible.

    That is the state of a suspended Store app and of a window on another
    virtual desktop; neither can be brought to the front from here.
    """
    from ctypes import wintypes
    cloaked = wintypes.DWORD(0)
    try:
        get_attribute = ctypes.windll.dwmapi.DwmGetWindowAttribute
        get_attribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        get_attribute.restype = ctypes.c_long  # HRESULT
        result = get_attribute(hwnd, _DWMWA_CLOAKED, ctypes.byref(cloaked),
                               ctypes.sizeof(cloaked))
    except (AttributeError, OSError):
        return False
    return result == 0 and bool(cloaked.value)


def _selectable(hwnd):
    """Whether a top-level window is one an operator could pick as the game."""
    import pywintypes
    import win32gui
    try:
        if not win32gui.IsWindowVisible(hwnd) or not win32gui.GetWindowText(hwnd):
            return False
        # Tool windows (floating palettes, tray helpers) are not on the taskbar.
        if win32gui.GetWindowLong(hwnd, _GWL_EXSTYLE) & _WS_EX_TOOLWINDOW:
            return False
    except pywintypes.error:  # closed while the windows were being listed
        return False
    return not _cloaked(hwnd)


def list_windows():
    """Describe the windows an operator could pick as the game, topmost first.

    Hidden, untitled, cloaked and tool windows are left out.
    """
    import psutil
    import win32gui

    windows = []

    def collect(hwnd, _):
        if _selectable(hwnd):
            pid = window_pid(hwnd)
            try:
                process = psutil.Process(pid).name() if pid else ""
            except (psutil.Error, OSError):
                process = ""
            windows.append({"id": hwnd, "title": win32gui.GetWindowText(hwnd), "wm_class": "",
                            "pid": pid, "process": process})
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
