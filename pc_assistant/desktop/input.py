"""Virtual mouse and keyboard through /dev/uinput (works on Wayland; needs the `input` group).

The pointer is an absolute device whose range is the whole desktop bounding box, so KWin maps
(x, y) straight to desktop coordinates on every monitor (verified on this 3-monitor layout).
Typing uses the US key layout for ASCII; other text goes through the clipboard (Klipper) + Ctrl+V.
"""
from __future__ import annotations

import logging
import subprocess
import threading
import time

from evdev import AbsInfo, UInput
from evdev import ecodes as E

log = logging.getLogger("input")
DEVICE_PREFIX = "pc-assistant"      # the hotkey listener ignores devices with this name

# --- US layout: char -> (key, shift) ---
_US = {}
for c in "abcdefghijklmnopqrstuvwxyz":
    _US[c] = (getattr(E, f"KEY_{c.upper()}"), False)
    _US[c.upper()] = (getattr(E, f"KEY_{c.upper()}"), True)
for i, c in enumerate("1234567890"):
    _US[c] = (getattr(E, f"KEY_{c}"), False)
    _US["!@#$%^&*()"[i]] = (getattr(E, f"KEY_{c}"), True)
for plain, shifted, key in [("-", "_", E.KEY_MINUS), ("=", "+", E.KEY_EQUAL), ("[", "{", E.KEY_LEFTBRACE),
                            ("]", "}", E.KEY_RIGHTBRACE), ("\\", "|", E.KEY_BACKSLASH),
                            (";", ":", E.KEY_SEMICOLON), ("'", '"', E.KEY_APOSTROPHE), ("`", "~", E.KEY_GRAVE),
                            (",", "<", E.KEY_COMMA), (".", ">", E.KEY_DOT), ("/", "?", E.KEY_SLASH)]:
    _US[plain], _US[shifted] = (key, False), (key, True)
_US.update({" ": (E.KEY_SPACE, False), "\n": (E.KEY_ENTER, False), "\t": (E.KEY_TAB, False)})

_ALIASES = {
    "ctrl": "LEFTCTRL", "control": "LEFTCTRL", "shift": "LEFTSHIFT", "alt": "LEFTALT", "altgr": "RIGHTALT",
    "super": "LEFTMETA", "meta": "LEFTMETA", "win": "LEFTMETA", "cmd": "LEFTMETA",
    "enter": "ENTER", "return": "ENTER", "esc": "ESC", "escape": "ESC", "del": "DELETE",
    "backspace": "BACKSPACE", "bksp": "BACKSPACE", "pgup": "PAGEUP", "pgdn": "PAGEDOWN",
    "pageup": "PAGEUP", "pagedown": "PAGEDOWN", "ins": "INSERT", "space": "SPACE", "tab": "TAB",
    "up": "UP", "down": "DOWN", "left": "LEFT", "right": "RIGHT", "home": "HOME", "end": "END",
    "printscreen": "SYSRQ", "print": "SYSRQ", "menu": "COMPOSE", "capslock": "CAPSLOCK",
    "volumeup": "VOLUMEUP", "volumedown": "VOLUMEDOWN", "mute": "MUTE", "playpause": "PLAYPAUSE",
    "nextsong": "NEXTSONG", "previoussong": "PREVIOUSSONG", "plus": "EQUAL", "minus": "MINUS",
}


def parse_combo(combo: str) -> list[int]:
    """'ctrl+shift+t' -> [KEY_LEFTCTRL, KEY_LEFTSHIFT, KEY_T]."""
    keys = []
    for part in combo.replace(" ", "").lower().split("+"):
        if not part:
            continue
        if part in _ALIASES:
            name = _ALIASES[part]
        elif len(part) == 1 and part in _US:
            keys.append(_US[part][0])
            continue
        else:
            name = part.upper()
        code = getattr(E, f"KEY_{name}", None)
        if code is None:
            raise ValueError(f"unknown key {part!r} in {combo!r}")
        keys.append(code)
    if not keys:
        raise ValueError("empty key combo")
    return keys


def clipboard_set(text: str) -> None:
    r = subprocess.run(["qdbus6", "org.kde.klipper", "/klipper", "setClipboardContents", text],
                       capture_output=True, text=True, timeout=5)
    if r.returncode != 0:
        raise RuntimeError(f"could not set the clipboard: {r.stderr.strip()}")


class VirtualInput:
    BUTTONS = {"left": E.BTN_LEFT, "right": E.BTN_RIGHT, "middle": E.BTN_MIDDLE}

    def __init__(self, box: tuple[int, int, int, int], type_delay_ms: int = 6) -> None:
        self.box = tuple(box)
        self.x0, self.y0, self.w, self.h = box
        self.delay = type_delay_ms / 1000
        self._lock = threading.Lock()
        self.ptr = UInput({
            E.EV_KEY: [E.BTN_LEFT, E.BTN_RIGHT, E.BTN_MIDDLE],
            E.EV_ABS: [(E.ABS_X, AbsInfo(0, 0, self.w - 1, 0, 0, 0)),
                       (E.ABS_Y, AbsInfo(0, 0, self.h - 1, 0, 0, 0))],
            E.EV_REL: [E.REL_WHEEL, E.REL_HWHEEL],
        }, name=f"{DEVICE_PREFIX} pointer")
        self.kbd = UInput({E.EV_KEY: [k for k in range(1, 249)]}, name=f"{DEVICE_PREFIX} keyboard")
        time.sleep(0.6)   # let KWin pick up the new devices
        self.pos = (0, 0)
        log.info("virtual pointer/keyboard ready, desktop %dx%d at %d,%d", self.w, self.h, self.x0, self.y0)

    def close(self) -> None:
        self.ptr.close()
        self.kbd.close()

    # --- pointer ---
    def move(self, x: float, y: float) -> None:
        ax = min(max(int(round(x - self.x0)), 0), self.w - 1)
        ay = min(max(int(round(y - self.y0)), 0), self.h - 1)
        with self._lock:
            self.ptr.write(E.EV_ABS, E.ABS_X, ax)
            self.ptr.write(E.EV_ABS, E.ABS_Y, ay)
            self.ptr.syn()
        self.pos = (x, y)
        time.sleep(0.03)

    def _button(self, button: str, down: bool) -> None:
        with self._lock:
            self.ptr.write(E.EV_KEY, self.BUTTONS[button], 1 if down else 0)
            self.ptr.syn()

    def click(self, x: float, y: float, button: str = "left", count: int = 1,
              modifiers: str = "") -> None:
        if button not in self.BUTTONS:
            raise ValueError(f"button must be one of {list(self.BUTTONS)}")
        mods = parse_combo(modifiers) if modifiers else []
        self.move(x, y)
        time.sleep(0.05)
        for k in mods:
            self._key(k, 1)
        for _ in range(max(1, min(count, 3))):
            self._button(button, True)
            time.sleep(0.04)
            self._button(button, False)
            time.sleep(0.06)
        for k in reversed(mods):
            self._key(k, 0)

    def drag(self, x1: float, y1: float, x2: float, y2: float, button: str = "left") -> None:
        self.move(x1, y1)
        time.sleep(0.05)
        self._button(button, True)
        time.sleep(0.08)
        steps = 20
        for i in range(1, steps + 1):
            self.move(x1 + (x2 - x1) * i / steps, y1 + (y2 - y1) * i / steps)
            time.sleep(0.01)
        time.sleep(0.05)
        self._button(button, False)

    def scroll(self, x: float, y: float, dy: int = 0, dx: int = 0) -> None:
        """dy > 0 scrolls down (in notches), dx > 0 scrolls right."""
        self.move(x, y)
        for _ in range(abs(dy)):
            with self._lock:
                self.ptr.write(E.EV_REL, E.REL_WHEEL, -1 if dy > 0 else 1)
                self.ptr.syn()
            time.sleep(0.03)
        for _ in range(abs(dx)):
            with self._lock:
                self.ptr.write(E.EV_REL, E.REL_HWHEEL, 1 if dx > 0 else -1)
                self.ptr.syn()
            time.sleep(0.03)

    # --- keyboard ---
    def _key(self, code: int, value: int) -> None:
        with self._lock:
            self.kbd.write(E.EV_KEY, code, value)
            self.kbd.syn()
        time.sleep(self.delay)

    def press(self, combo: str, repeat: int = 1) -> None:
        keys = parse_combo(combo)
        for _ in range(max(1, min(repeat, 50))):
            for k in keys:
                self._key(k, 1)
            for k in reversed(keys):
                self._key(k, 0)
            time.sleep(0.02)

    def type(self, text: str) -> str:
        """Type text. ASCII is typed key by key; anything else is pasted via the clipboard."""
        if all(c in _US for c in text):
            for c in text:
                code, shift = _US[c]
                if shift:
                    self._key(E.KEY_LEFTSHIFT, 1)
                self._key(code, 1)
                self._key(code, 0)
                if shift:
                    self._key(E.KEY_LEFTSHIFT, 0)
            return "typed"
        clipboard_set(text)
        time.sleep(0.1)
        self.press("ctrl+v")
        return "pasted"
