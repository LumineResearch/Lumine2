"""macOS keyboard and mouse input through Quartz event services (CGEventPost).

Key names match windows_input.KEYBOARD_MAPPING. The codes are macOS virtual key
codes (HIToolbox kVK_*), which, like the Windows scan codes, address physical key
positions. Posting needs the Accessibility permission for the terminal app that
runs the client. Unlike a Linux uinput device, nothing releases held keys when
the process ends, so close_device() releases them.
"""

import threading

import Quartz

ACCESSIBILITY_HELP = (
    "Accessibility is not allowed for this terminal app, so macOS would drop the client's "
    "keyboard and mouse input. Allow it in System Settings > Privacy & Security > "
    "Accessibility, then quit and reopen the terminal.")

KEYBOARD_MAPPING = {
    'escape': 0x35, 'esc': 0x35,
    'f1': 0x7A, 'f2': 0x78, 'f3': 0x63, 'f4': 0x76, 'f5': 0x60, 'f6': 0x61,
    'f7': 0x62, 'f8': 0x64, 'f9': 0x65, 'f10': 0x6D, 'f11': 0x67, 'f12': 0x6F,
    # Apple keyboards have F13-F15 where PC keyboards have Print Screen, Scroll Lock and Pause.
    'printscreen': 0x69, 'prntscrn': 0x69, 'prtsc': 0x69, 'prtscr': 0x69,
    'scrolllock': 0x6B, 'pause': 0x71,
    '`': 0x32, '1': 0x12, '2': 0x13, '3': 0x14, '4': 0x15, '5': 0x17, '6': 0x16,
    '7': 0x1A, '8': 0x1C, '9': 0x19, '0': 0x1D, '-': 0x1B, '=': 0x18,
    'backspace': 0x33,
    'insert': 0x72,  # Help, at the Insert position
    'home': 0x73, 'pageup': 0x74, 'pagedown': 0x79,
    # numpad
    'numlock': 0x47,  # Clear, at the Num Lock position
    'divide': 0x4B, 'multiply': 0x43, 'subtract': 0x4E, 'add': 0x45, 'decimal': 0x41,
    'numpadenter': 0x4C,
    'numpad1': 0x53, 'numpad2': 0x54, 'numpad3': 0x55, 'numpad4': 0x56, 'numpad5': 0x57,
    'numpad6': 0x58, 'numpad7': 0x59, 'numpad8': 0x5B, 'numpad9': 0x5C, 'numpad0': 0x52,
    # end numpad
    'tab': 0x30, 'q': 0x0C, 'w': 0x0D, 'e': 0x0E, 'r': 0x0F, 't': 0x11, 'y': 0x10,
    'u': 0x20, 'i': 0x22, 'o': 0x1F, 'p': 0x23, '[': 0x21, ']': 0x1E, '\\': 0x2A,
    'del': 0x75, 'delete': 0x75, 'end': 0x77, 'capslock': 0x39,
    'a': 0x00, 's': 0x01, 'd': 0x02, 'f': 0x03, 'g': 0x05, 'h': 0x04, 'j': 0x26,
    'k': 0x28, 'l': 0x25, ';': 0x29, "'": 0x27, 'enter': 0x24, 'return': 0x24,
    'shift': 0x38, 'shiftleft': 0x38,
    'z': 0x06, 'x': 0x07, 'c': 0x08, 'v': 0x09, 'b': 0x0B, 'n': 0x2D, 'm': 0x2E,
    ',': 0x2B, '.': 0x2F, '/': 0x2C, 'shiftright': 0x3C,
    'ctrl': 0x3B, 'ctrlleft': 0x3B,
    'win': 0x37, 'winleft': 0x37,  # Command
    'alt': 0x3A, 'altleft': 0x3A,  # Option
    ' ': 0x31, 'space': 0x31,
    'altright': 0x3D, 'winright': 0x36,
    'apps': 0x6E,  # kVK_ContextualMenu
    'ctrlright': 0x3E,
    'up': 0x7E, 'left': 0x7B, 'down': 0x7D, 'right': 0x7C,
}

MODIFIER_FLAGS = {
    0x38: Quartz.kCGEventFlagMaskShift, 0x3C: Quartz.kCGEventFlagMaskShift,
    0x3B: Quartz.kCGEventFlagMaskControl, 0x3E: Quartz.kCGEventFlagMaskControl,
    0x3A: Quartz.kCGEventFlagMaskAlternate, 0x3D: Quartz.kCGEventFlagMaskAlternate,
    0x37: Quartz.kCGEventFlagMaskCommand, 0x36: Quartz.kCGEventFlagMaskCommand,
}

# button: (down, up, dragged, CGMouseButton)
BUTTONS = {
    "left": (Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp,
             Quartz.kCGEventLeftMouseDragged, Quartz.kCGMouseButtonLeft),
    "right": (Quartz.kCGEventRightMouseDown, Quartz.kCGEventRightMouseUp,
              Quartz.kCGEventRightMouseDragged, Quartz.kCGMouseButtonRight),
    "middle": (Quartz.kCGEventOtherMouseDown, Quartz.kCGEventOtherMouseUp,
               Quartz.kCGEventOtherMouseDragged, Quartz.kCGMouseButtonCenter),
}

_lock = threading.RLock()
_source = None
_focus_check = None
_held_keys = set()
_held_buttons = []  # press order; the first held button decides the drag type


def open_device():
    """Check the Accessibility permission (macOS asks once) before the countdown."""
    if not Quartz.CGPreflightPostEventAccess():
        Quartz.CGRequestPostEventAccess()
        raise RuntimeError(ACCESSIBILITY_HELP)
    _event_source()


def set_focus_check(check):
    """Install the active game's focus check for the lifetime of the device."""
    global _focus_check
    with _lock:
        _focus_check = check


def close_device():
    with _lock:
        try:
            release_all()
        finally:
            set_focus_check(None)


def _event_source():
    global _source
    with _lock:
        if _source is None:
            _source = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateHIDSystemState)
        return _source


def _post(event, *, release=False, was_held=False, keys=None):
    """Post the event; False if the game lost the focus, so it was dropped instead.

    GeneralGameEnv checks the focus before each event and pauses while it is gone.
    A switch that lands after its check, while the event is built, is caught here:
    the event is dropped and the next check pauses as usual. Reading the focus and
    posting globally are still two steps, so this narrows the race, no more.
    Releases of held inputs are always posted, even when the focus lookup fails.
    """
    flags = 0
    for code in (_held_keys if keys is None else keys):
        flags |= MODIFIER_FLAGS.get(code, 0)
    Quartz.CGEventSetFlags(event, flags)
    if not (release and was_held) and _focus_check is not None and not _focus_check():
        return False
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
    return True


def _key_event(code, pressed):
    global _held_keys
    event = Quartz.CGEventCreateKeyboardEvent(_event_source(), code, bool(pressed))
    if code in MODIFIER_FLAGS:
        Quartz.CGEventSetType(event, Quartz.kCGEventFlagsChanged)
    keys = _held_keys | {code} if pressed else _held_keys - {code}
    if _post(event, release=not pressed, was_held=code in _held_keys, keys=keys) or not pressed:
        _held_keys = keys  # a dropped press holds nothing
    return True  # also when dropped: the caller's next focus check pauses (see _post)


def _cursor():
    location = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
    return location.x, location.y


def _clamp_to_display(x, y, origin):
    """Keep the point on the display that holds `origin` (the current cursor)."""
    _, displays, count = Quartz.CGGetDisplaysWithPoint(origin, 1, None, None)
    if not count:
        return x, y
    bounds = Quartz.CGDisplayBounds(displays[0])
    left, top = bounds.origin.x, bounds.origin.y
    right, bottom = left + bounds.size.width - 1, top + bounds.size.height - 1
    return min(max(x, left), right), min(max(y, top), bottom)


def set_key(key, pressed):
    """Press or release one key; False for a key name without a macOS code."""
    code = KEYBOARD_MAPPING.get(key)
    if code is None:
        return False
    with _lock:
        return _key_event(code, pressed)


def set_mouse_button(button, pressed):
    down, up, _, number = BUTTONS[button]
    with _lock:
        event = Quartz.CGEventCreateMouseEvent(_event_source(), down if pressed else up, _cursor(), number)
        posted = _post(event, release=not pressed, was_held=button in _held_buttons)
        if pressed and posted and button not in _held_buttons:
            _held_buttons.append(button)
        elif not pressed and button in _held_buttons:
            _held_buttons.remove(button)
        return True  # also when dropped (see _post)


def move_mouse(dx, dy):
    if not dx and not dy:
        return True
    with _lock:
        x, y = _cursor()
        point = _clamp_to_display(x + dx, y + dy, (x, y))
        if _held_buttons:
            _, _, kind, number = BUTTONS[_held_buttons[0]]
        else:
            kind, number = Quartz.kCGEventMouseMoved, Quartz.kCGMouseButtonLeft
        event = Quartz.CGEventCreateMouseEvent(_event_source(), kind, point, number)
        # Games that hide the cursor read these deltas, not the clamped position.
        Quartz.CGEventSetIntegerValueField(event, Quartz.kCGMouseEventDeltaX, int(dx))
        Quartz.CGEventSetIntegerValueField(event, Quartz.kCGMouseEventDeltaY, int(dy))
        _post(event)
        return True  # also when dropped (see _post)


def scroll(clicks):
    # One click is one wheel detent, like WHEEL_DELTA on Windows; positive scrolls up.
    with _lock:
        _post(Quartz.CGEventCreateScrollWheelEvent(
            _event_source(), Quartz.kCGScrollEventUnitLine, 1, int(clicks)))
        return True  # also when dropped (see _post)


def release_all():
    """Release every key and button that this module still holds."""
    with _lock:
        for button in list(_held_buttons):
            set_mouse_button(button, False)
        for code in list(_held_keys):
            _key_event(code, False)
