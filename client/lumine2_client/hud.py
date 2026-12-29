# From Uiverse.io by SteveBloX - https://uiverse.io/SteveBloX/dangerous-warthog-85
# MIT License, Copyright (c) SteveBloX (SteveBloX)
"""Optional Windows status overlay, excluded from Windows Graphics Capture.

Adapted the card's translucent background, blur, rounded border, shadow
and press transform/easing. See client/THIRD_PARTY_HUD.md for the license.
"""

import ctypes
import os
import threading
import time
from ctypes import wintypes


def describe_action(action):
    if not isinstance(action, (list, tuple)) or not action:
        return "等待动作"
    slices = []
    for mouse, keys in action:
        label = "+".join(str(key).upper() for key in keys) or "·"
        if any(mouse):
            label += f" 鼠标 {tuple(mouse)}"
        if not slices or slices[-1] != label:
            slices.append(label)
    return " → ".join(slices) if any(label != "·" for label in slices) else "无按键"


def fit_action(text, font, limit):
    text = " ".join(text.splitlines())
    if font.getlength(text) <= limit:
        return text
    if font.getlength("…") > limit:
        return ""
    low, high = 0, len(text)
    while low + 1 < high:
        mid = (low + high) // 2
        if font.getlength(text[:mid] + "…") <= limit:
            low = mid
        else:
            high = mid
    return text[:low].rstrip() + "…"


class StatusHUD:
    def __init__(self, game):
        self.game = game
        self._lock = threading.Lock()
        self._pending = None
        self._wake = threading.Event()
        self.header = None
        self.drag = None
        self.hide_pressed = False
        self.toggle = threading.Event()
        self.position = None
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, name="lumine-hud", daemon=True)
        self.thread.start()

    def on_mouse(self, message, x, y):
        from .env.mouse_guard import WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE

        header = self.header
        if message == WM_LBUTTONUP and (self.drag or self.hide_pressed):
            if self.hide_pressed and header:
                _, top, right, bottom, button = header
                if button <= x < right and top <= y < bottom:
                    self.toggle.set()
            self.drag = None
            self.hide_pressed = False
            return True
        if message == WM_MOUSEMOVE and self.drag:
            self.position = (x + self.drag[0], y + self.drag[1])
            self._wake.set()
        if message != WM_LBUTTONDOWN or not header:
            return False
        left, top, right, bottom, button = header
        if not (left <= x < right and top <= y < bottom):
            return False
        if x >= button:
            self.hide_pressed = True
        else:
            self.drag = (right - x, top - y)
        return True

    def submit(self, row):
        with self._lock:
            if self.stop.is_set():
                return
            update = {key: row.get(key) for key in (
                "inference_latency_ms", "thought", "action_string", "error")}
            # An action-only response must not erase a thought waiting to be drawn.
            if self._pending and not update["thought"]:
                update["thought"] = self._pending["thought"]
            self._pending = update
            self._wake.set()

    def _take_update(self):
        self._wake.wait(.016)
        with self._lock:
            self._wake.clear()
            update, self._pending = self._pending, None
            return update

    def _stop(self):
        with self._lock:
            self.stop.set()
            self._pending = None
            self._wake.set()

    def close(self):
        self._stop()
        self.thread.join(timeout=2)

    def _run(self):
        try:
            self._window()
        except Exception as exc:
            self.error = exc
            print(f"悬浮状态栏未启用：{exc}", flush=True)
        finally:
            self._stop()
            self.ready.set()

    def _window(self):
        import win32api
        import win32con
        import win32gui

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
        user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
        user32.GetWindowDisplayAffinity.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user32.GetWindowDisplayAffinity.restype = wintypes.BOOL
        user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
        game_hwnd = self.game.game_hwnd or win32gui.GetForegroundWindow()
        user32.GetDpiForWindow.argtypes = [wintypes.HWND]
        dpi = user32.GetDpiForWindow(game_hwnd) or user32.GetDpiForSystem()
        monitor = win32api.MonitorFromWindow(game_hwnd, win32con.MONITOR_DEFAULTTOPRIMARY)
        left, top, right, bottom = win32api.GetMonitorInfo(monitor)["Work"]
        scale = max(dpi / 96, (right - left) / 1920)

        def px(value):
            return round(value * scale)


        from PIL import Image, ImageDraw, ImageFilter, ImageFont

        def load_font(size, *names):
            for name in names:
                try:
                    return ImageFont.truetype(os.path.join(os.environ["WINDIR"], "Fonts", name), px(size))
                except OSError:
                    continue
            return ImageFont.load_default(size=px(size))

        fallback = ("segoeui.ttf", "arial.ttf")
        text_fonts = ("msyh.ttc", "simsun.ttc", "msjh.ttc", "YuGothM.ttc", "malgun.ttf", *fallback)
        title = load_font(22, "seguisb.ttf", *fallback)
        keys = load_font(19, *text_fonts)
        body = load_font(20, *text_fonts)
        padding = px(80)
        margin = px(24)
        width = height = 0
        state = {}
        thought = "等待模型思考…"
        action = "等待动作"
        anchor = right - margin, top + margin

        def lines(text, font, limit):
            result = []
            line = ""
            for char in text:
                if char == "\n" or (line and font.getlength(line + char) > limit):
                    if len(line) > 1 and char in "，。！？、：；）”":
                        result.append(line[:-1])
                        line = line[-1] + char
                        continue
                    result.append(line)
                    line = ""
                if char != "\n":
                    line += char
            return result + [line]

        def layout():
            nonlocal width, height, thoughts
            width = min(px(460), right - left - 2*margin)
            while True:
                inner = width - px(36)
                thoughts = lines(thought, body, inner)
                height = px(64) + len(thoughts) * px(30)
                if height <= min(width * .7, bottom - top - 2*margin) or width >= right - left - 2*margin:
                    return
                width = min(width + px(64), right - left - 2*margin)

        thoughts = []
        layout()

        def backdrop():
            # Read only the part under the card from the existing capture.
            game = self.game
            frame = getattr(game, "frame_buffer", None)
            if frame is not None:
                x = anchor[0] - width - game._monitor_rect[0]
                y = anchor[1] - game._monitor_rect[1]
                if x >= 0 and y >= 0 and x + width <= frame.shape[1] and y + height <= frame.shape[0]:
                    crop = frame[y:y+height, x:x+width, 2::-1].copy()
                    return Image.fromarray(crop).convert("RGBA")
            return Image.new("RGBA", (width, height), (0, 0, 0, 0))

        def render_glass():
            base = backdrop().filter(ImageFilter.GaussianBlur(px(6)))
            glass = Image.alpha_composite(base, Image.new("RGBA", base.size, (244, 247, 250, 166)))
            mask = Image.new("L", base.size)
            ImageDraw.Draw(mask).rounded_rectangle((0, 0, width-1, height-1), px(17), fill=255)
            card = Image.new("RGBA", base.size)
            card.paste(glass, mask=mask)
            ink = ImageDraw.Draw(card)
            ms = state.get("inference_latency_ms")
            label = "— ms" if ms is None else f"{ms:.0f} ms"
            color = "#080e15"
            y = px(25)
            ink.text((px(18), y), label, font=title, fill=color, anchor="lm")
            center = width - px(25)
            radius = px(7)
            for offset in (-radius, radius):
                ink.line((center-radius, y-offset, center+radius, y+offset), fill=color, width=px(2))
            visible_action = fit_action(action, keys, width - px(218))
            ink.text((width-px(54), y), visible_action, font=keys, fill=color, anchor="rm")
            y += px(37)
            for line in thoughts:
                ink.text((px(18), y), line, font=body, fill=color, anchor="lm")
                y += px(30)
            return card, mask

        gdi = ctypes.WinDLL("gdi32", use_last_error=True)
        gdi.CreateBitmap.restype = wintypes.HBITMAP
        gdi.CreateBitmap.argtypes = [ctypes.c_int, ctypes.c_int, wintypes.UINT, wintypes.UINT, ctypes.c_void_p]

        def present(hwnd, card, shadow, transform):
            zoom, angle = transform
            image = shadow.copy()
            image.alpha_composite(card, (padding, padding))
            ImageDraw.Draw(image).rounded_rectangle(
                (padding, padding, padding+width-1, padding+height-1), px(17),
                outline="white", width=px(1))
            if zoom != 1:
                image = image.resize(tuple(round(n*zoom) for n in image.size), Image.Resampling.BILINEAR)
            if angle:
                image = image.rotate(-angle, resample=Image.Resampling.BILINEAR)
            data = image.convert("RGBa").tobytes("raw","BGRa")
            bitmap = gdi.CreateBitmap(*image.size, 1, 32, data)
            if not bitmap:
                raise ctypes.WinError(ctypes.get_last_error())
            dc = win32gui.CreateCompatibleDC(0)
            old = win32gui.SelectObject(dc, bitmap)
            try:
                pos = (anchor[0] - (width + image.width)//2, anchor[1] + (height - image.height)//2)
                win32gui.UpdateLayeredWindow(hwnd, 0, pos, image.size, dc, (0,0), 0, (0,0,255,1), 2)
            finally:
                win32gui.SelectObject(dc, old)
                win32gui.DeleteObject(bitmap)
                win32gui.DeleteDC(dc)

        style = (win32con.WS_EX_TOPMOST | win32con.WS_EX_TOOLWINDOW | win32con.WS_EX_LAYERED
                 | win32con.WS_EX_TRANSPARENT | 0x08000000)
        hwnd = win32gui.CreateWindowEx(style, "Static", "Lumine 2 HUD", win32con.WS_POPUP,
                                      0, 0, width, height, 0, 0, 0, None)
        try:
            affinity = wintypes.DWORD()
            if (not user32.SetWindowDisplayAffinity(hwnd, 0x11)
                    or not user32.GetWindowDisplayAffinity(hwnd, ctypes.byref(affinity))
                    or affinity.value != 0x11):
                raise RuntimeError("系统不支持截图排除")
            current = target = start = (1., 0.)
            started = time.monotonic()
            shadow = None
            hidden = shortcut_down = False
            last_position = None
            moving = False
            card = None
            while not self.stop.is_set():
                win32gui.PumpWaitingMessages()
                update = self._take_update()
                changed = update is not None or card is None
                if update is not None:
                    state.update(update)
                    next_thought = update["thought"] or thought
                    next_action = "推理失败" if update["error"] else describe_action(update["action_string"])
                    action = next_action
                    if next_thought != thought:
                        thought = next_thought
                        if not self.drag:
                            layout()
                shortcut = (user32.GetAsyncKeyState(win32con.VK_CONTROL) &
                            user32.GetAsyncKeyState(win32con.VK_F10) & 0x8000)
                if self.toggle.is_set() or (shortcut and not shortcut_down):
                    self.toggle.clear()
                    hidden = not hidden
                    self.header = None
                    win32gui.ShowWindow(hwnd, win32con.SW_HIDE if hidden else win32con.SW_SHOWNOACTIVATE)
                    changed = True
                shortcut_down = shortcut
                if hidden:
                    continue
                if moving and not self.drag:
                    layout()
                position = self.position
                moved = position != last_position
                if moved:
                    last_position = position
                    anchor = position
                anchor = (max(left+width, min(right, anchor[0])), max(top, min(bottom-height, anchor[1])))
                self.header = (anchor[0]-width, anchor[1], anchor[0], anchor[1]+px(46), anchor[0]-px(45))
                if self.drag and card is not None:
                    if moved:
                        x1, y1, x2, y2 = win32gui.GetWindowRect(hwnd)
                        win32gui.SetWindowPos(hwnd, 0, anchor[0] - (width + x2 - x1)//2,
                                              anchor[1] + (height - y2 + y1)//2, 0, 0,
                                              win32con.SWP_NOSIZE | win32con.SWP_NOACTIVATE |
                                              win32con.SWP_NOZORDER)
                    moving = True
                    continue
                changed = changed or moved or moving
                moving = False
                if changed:
                    card, mask = render_glass()
                    size = (width + 2*padding, height + 2*padding)
                    if shadow is None or shadow.size != size:
                        shadow = Image.new("RGBA", size)
                        shadow.paste((0, 0, 0, 56), (padding+px(12), padding+px(17),
                                     padding+px(12)+width, padding+px(17)+height), mask)
                        shadow = shadow.filter(ImageFilter.GaussianBlur(px(25.5)))
                        shadow.paste((0, 0, 0, 0), (padding, padding, padding+width, padding+height), mask)
                desired = (.95, 1.7) if self.hide_pressed else (1., 0.)
                now = time.monotonic()
                if desired != target:
                    start, target, started = current, desired, now
                if changed or current != target:
                    # CSS ease: invert the time axis of cubic-bezier(.25,.1,.25,1).
                    t = min(1., (now - started) / .5)
                    u = t
                    for _ in range(6):
                        u -= (u**3 - .75*u*u + .75*u - t) / (3*u*u - 1.5*u + .75)
                    ease = .3*u + 2.4*u*u - 1.7*u**3
                    current = target if t == 1 else tuple(a + (b-a)*ease for a,b in zip(start,target))
                    present(hwnd, card, shadow, current)
                if not self.ready.is_set():
                    win32gui.ShowWindow(hwnd, win32con.SW_SHOWNOACTIVATE)
                    self.ready.set()
        finally:
            self.header = None
            win32gui.DestroyWindow(hwnd)
