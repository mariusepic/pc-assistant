"""Global keys read straight from /dev/input (works on Wayland; needs the `input` group).

Left Ctrl + Left Shift held = push-to-talk. Esc = emergency stop while the assistant acts.
The assistant's own virtual keyboard is ignored, so its typing can't trigger either.
"""
from __future__ import annotations

import logging
import os
import select
import time
from typing import Callable

from .desktop.input import DEVICE_PREFIX

log = logging.getLogger("hotkey")


class PTT:
    """Hold Ctrl+Shift (nothing else) for HOLD s -> "start"; release either -> "stop".
    Any other key while held -> "cancel" (it was a shortcut like Ctrl+Shift+T)."""
    HOLD = 0.2

    def __init__(self, ctrl: int, shift: int) -> None:
        self.ctrl, self.shift = ctrl, shift
        self.down: set[int] = set()
        self.since: float | None = None
        self.other = False
        self.active = False

    def key(self, code: int, value: int, now: float) -> str | None:
        if value == 2:                                   # autorepeat
            return None
        if code in (self.ctrl, self.shift):
            if value == 1:
                self.down.add(code)
                if self.down == {self.ctrl, self.shift} and not self.other:
                    self.since = now
                return None
            self.down.discard(code)
            self.since = None
            if not self.down:
                self.other = False
            if self.active:
                self.active = False
                return "stop"
            return None
        if value == 1 and self.down:                     # another key with Ctrl/Shift held
            self.other, self.since = True, None
            if self.active:
                self.active = False
                return "cancel"
        return None

    def tick(self, now: float) -> str | None:
        if self.since is not None and not self.active and now - self.since >= self.HOLD:
            self.since, self.active = None, True
            return "start"
        return None


def listen(on_action: Callable[[str], None], on_warn: Callable[[str], None] = lambda m: None) -> None:
    """Blocking loop (run in a thread). Calls on_action with start/stop/cancel/esc."""
    import evdev
    from evdev import ecodes as E

    ptt = PTT(E.KEY_LEFTCTRL, E.KEY_LEFTSHIFT)
    devs: dict[int, evdev.InputDevice] = {}
    last_scan, warned, said = 0.0, False, False
    while True:
        if time.time() - last_scan > 5:                  # new or replugged keyboards
            last_scan = time.time()
            known = {d.path for d in devs.values()}
            for path in sorted({f"/dev/input/{n}" for n in os.listdir("/dev/input") if n.startswith("event")} - known):
                try:
                    d = evdev.InputDevice(path)
                    keys = d.capabilities().get(E.EV_KEY, [])
                    if d.name.startswith(DEVICE_PREFIX) or not (E.KEY_A in keys and E.KEY_LEFTCTRL in keys):
                        d.close()
                    else:
                        devs[d.fd] = d
                except PermissionError:
                    if not warned:
                        warned = True
                        log.warning("no access to /dev/input (not in the 'input' group yet)")
                        on_warn("No access to the keyboards: log out and back in. Click the tray icon to talk.")
                except OSError:
                    pass
            if devs and not said:
                said = True
                log.info("push-to-talk on %d keyboard(s): %s", len(devs),
                         ", ".join(sorted({d.name for d in devs.values()})))
        if not devs:
            time.sleep(1)
            continue
        r, _, _ = select.select(list(devs), [], [], 0.05)
        acts = []
        for fd in r:
            try:
                evs = list(devs[fd].read())
            except OSError:                              # unplugged
                devs.pop(fd, None)
                continue
            for e in evs:
                if e.type != E.EV_KEY:
                    continue
                if e.code == E.KEY_ESC and e.value == 1:
                    acts.append("esc")
                acts.append(ptt.key(e.code, e.value, time.time()))
        acts.append(ptt.tick(time.time()))
        for a in acts:
            if a:
                on_action(a)
