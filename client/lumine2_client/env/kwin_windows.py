"""Native Wayland windows (such as a nested gamescope) through KWin.

X11 cannot tell which native Wayland window has focus. On KDE Plasma a small
KWin script reports the window list and the active window to this process over
D-Bus. Handles of these windows are strings ("kwin:{uuid}"); X11 windows keep
their integer ids, so a focus check compares handles of either kind.
"""

import json
import os
import tempfile
import threading
import time

from jeepney import DBusAddress, MessageType, new_error, new_method_call, new_method_return
from jeepney.io.blocking import open_dbus_connection
from jeepney.low_level import HeaderFields

PREFIX = "kwin:"
PATH = "/org/lumine2/KWinWindows"
INTERFACE = "org.lumine2.KWinWindows"
SCRIPTING = DBusAddress("/Scripting", bus_name="org.kde.KWin", interface="org.kde.kwin.Scripting")
READY_SECONDS = 3.0
ACTIVATE_SECONDS = 1.0
DBUS_SECONDS = 5.0  # as for a KWin screenshot: an unresponsive KWin must not hang the client
# The calls the script makes, with the number of values each carries.
REPORTS = {"window": 6, "removed": 1, "active": 1, "ready": 0}

# Reports every window, its changes and the active window. callDBus targets this
# process's unique bus name, so no well-known name has to be owned.
SCRIPT = """
const SERVICE = %(service)s;
function call(method, args) {
    callDBus.apply(null, [SERVICE, %(path)s, %(interface)s, method].concat(args));
}
function report(w) {
    if (!w) return;
    call("window", [String(w.internalId), String(w.resourceClass || ""), w.pid || 0,
                    String(w.caption || ""), w.output ? String(w.output.name) : "",
                    w.normalWindow ? true : false]);
}
function watch(w) {
    report(w);
    // One unusual window must not end the script before it reports "ready".
    try { w.captionChanged.connect(function () { report(w); }); } catch (e) {}
    try { w.outputChanged.connect(function () { report(w); }); } catch (e) {}
}
workspace.windowList().forEach(watch);
workspace.windowAdded.connect(watch);
workspace.windowRemoved.connect(function (w) { call("removed", [String(w.internalId)]); });
workspace.windowActivated.connect(function (w) {
    call("active", [w ? String(w.internalId) : ""]);
});
call("active", [workspace.activeWindow ? String(workspace.activeWindow.internalId) : ""]);
call("ready", []);
"""

ACTIVATE_SCRIPT = """
workspace.windowList().forEach(function (w) {
    if (String(w.internalId) === %(uuid)s) workspace.activeWindow = w;
});
"""


def available():
    """Whether this is a KDE Plasma Wayland session (KWin scripting over D-Bus)."""
    desktop = os.environ.get("XDG_CURRENT_DESKTOP", "").upper()
    wayland = bool(os.environ.get("WAYLAND_DISPLAY")) or os.environ.get("XDG_SESSION_TYPE") == "wayland"
    return "KDE" in desktop and wayland


def handle(uuid):
    return PREFIX + uuid


def uuid_of(window):
    """The KWin id of a "kwin:" handle, or None for any other window."""
    if isinstance(window, str) and window.startswith(PREFIX):
        return window[len(PREFIX):]
    return None


class WindowState:
    """What the KWin script has reported so far; fed one D-Bus call at a time."""

    def __init__(self):
        self.windows = {}
        self.active = None
        self.ready = threading.Event()
        self._lock = threading.Lock()

    def apply(self, member, body):
        """Record one report; return False for an unknown or a malformed call."""
        try:
            if len(body) != REPORTS[member] or not all(isinstance(text, str) for text in body[:1]):
                return False
            with self._lock:
                if member == "window":
                    uuid, resource_class, pid, caption, output, normal = body
                    self.windows[uuid] = {"class": str(resource_class), "pid": int(pid) or None,
                                          "caption": str(caption), "output": str(output),
                                          "normal": bool(normal)}
                elif member == "removed":
                    self.windows.pop(body[0], None)
                    if self.active == body[0]:
                        self.active = None
                elif member == "active":
                    self.active = body[0] or None
                else:
                    self.ready.set()
        except (KeyError, TypeError, ValueError):
            return False
        return True

    def clear(self):
        """Forget every window; nothing is in front until KWin reports again."""
        with self._lock:
            self.windows.clear()
            self.active = None

    def get(self, uuid):
        with self._lock:
            info = self.windows.get(uuid)
            return dict(info) if info is not None else None

    def active_window(self):
        with self._lock:
            return self.active

    def list(self):
        with self._lock:
            return [(uuid, dict(info)) for uuid, info in self.windows.items()]


def _load_script(connection, source, plugin):
    """Load and start a KWin script; return its plugin name for unloading."""
    fd, path = tempfile.mkstemp(prefix=plugin + "-", suffix=".js")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            file.write(source)
        reply = connection.send_and_get_reply(
            new_method_call(SCRIPTING, "loadScript", "ss", (path, plugin)), timeout=DBUS_SECONDS)
        if reply.header.message_type == MessageType.error:
            raise RuntimeError(f"KWin refused the script: {reply.body}")
        script_id = reply.body[0]
        if script_id < 0:
            raise RuntimeError(f"KWin could not load the script {plugin}")
        script = DBusAddress(f"/Scripting/Script{script_id}", bus_name="org.kde.KWin",
                             interface="org.kde.kwin.Script")
        reply = connection.send_and_get_reply(new_method_call(script, "run"), timeout=DBUS_SECONDS)
        if reply.header.message_type == MessageType.error:
            raise RuntimeError(f"KWin could not run the script {plugin}: {reply.body}")
    except TimeoutError:
        raise RuntimeError(f"KWin did not answer within {DBUS_SECONDS:g} s") from None
    finally:
        os.unlink(path)
    return plugin


def _unload_script(connection, plugin):
    try:
        connection.send_and_get_reply(new_method_call(SCRIPTING, "unloadScript", "s", (plugin,)),
                                      timeout=DBUS_SECONDS)
    except Exception:  # KWin went away or does not answer; nothing more can be done
        pass


class KWinWindows:
    """The KWin script, the D-Bus connection it reports to, and the reported state."""

    def __init__(self):
        self.state = WindowState()
        # One fixed name: a client that was killed leaves its script loaded, and the
        # next start replaces it instead of adding a second one.
        self._plugin = "lumine2-windows"
        self._listen = None
        self._control = None
        self._thread = None
        self._closed = False

    def start(self):
        try:
            # One connection receives the script's calls on a thread; the other
            # sends requests, so the two never wait on each other's replies.
            self._listen = open_dbus_connection(bus="SESSION")
            self._control = open_dbus_connection(bus="SESSION")
            self._thread = threading.Thread(target=self._serve, name="kwin-windows", daemon=True)
            self._thread.start()
            source = SCRIPT % {"service": json.dumps(self._listen.unique_name),
                               "path": json.dumps(PATH), "interface": json.dumps(INTERFACE)}
            _unload_script(self._control, self._plugin)
            _load_script(self._control, source, self._plugin)
            if not self.state.ready.wait(READY_SECONDS):
                raise RuntimeError("KWin did not report its windows")
        except BaseException:
            # Leave nothing behind: neither a connection nor the thread nor the script.
            self.close()
            raise
        return self

    def _serve(self):
        try:
            while not self._closed:
                try:
                    message = self._listen.receive(timeout=0.5)
                except TimeoutError:
                    continue
                if message.header.message_type == MessageType.method_call:
                    self._listen.send(self._answer(message))
        except Exception:
            pass  # the connection was closed or broke
        finally:
            if not self._closed:
                # No further report can arrive. A window that was last seen in front would
                # count as focused forever, so the focus check gets no window at all.
                self.state.clear()

    def _answer(self, message):
        fields = message.header.fields
        member = fields.get(HeaderFields.member)
        if (fields.get(HeaderFields.path) != PATH or fields.get(HeaderFields.interface) != INTERFACE
                or member not in REPORTS):
            return new_error(message, "org.freedesktop.DBus.Error.UnknownMethod")
        if not self.state.apply(member, message.body):
            return new_error(message, "org.freedesktop.DBus.Error.InvalidArgs")
        return new_method_return(message)

    def activate(self, uuid):
        """Ask KWin to focus the window; the caller polls for the outcome."""
        plugin = f"{self._plugin}-activate"
        _unload_script(self._control, plugin)
        try:
            _load_script(self._control, ACTIVATE_SCRIPT % {"uuid": json.dumps(uuid)}, plugin)
            deadline = time.monotonic() + ACTIVATE_SECONDS
            while self.state.active_window() != uuid and time.monotonic() < deadline:
                time.sleep(0.02)
        finally:
            _unload_script(self._control, plugin)

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._control is not None:
            _unload_script(self._control, self._plugin)
        for connection in (self._control, self._listen):
            try:
                if connection is not None:
                    connection.close()
            except Exception:  # the other connection still has to be closed
                pass
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)


_tracker = None
_failed = False
_lock = threading.Lock()


def tracker(start=True):
    """The shared tracker on KDE Wayland, started on first use; None elsewhere."""
    global _tracker, _failed
    with _lock:
        if _tracker is None and start and not _failed and available():
            try:
                _tracker = KWinWindows().start()
            except Exception as exc:
                _failed = True
                print(f"Native Wayland windows cannot be tracked through KWin: {exc}", flush=True)
        return _tracker


def close():
    """Unload the script; a later tracker() call loads it again."""
    global _tracker, _failed
    with _lock:
        current, _tracker, _failed = _tracker, None, False
    if current is not None:
        current.close()