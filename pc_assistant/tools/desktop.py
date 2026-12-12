"""Screen reading and GUI control tools."""
from __future__ import annotations

import time

from ..desktop import kwin
from ..desktop.screen import format_items
from . import tool

_TARGET = {
    "item": {"type": "integer", "description": "number of an item from the last read_screen"},
    "text": {"type": "string", "description": "visible text to click (used if no item number)"},
    "x": {"type": "integer", "description": "desktop x (used if no item/text)"},
    "y": {"type": "integer", "description": "desktop y"},
}


def _point(ctx, item=None, text=None, x=None, y=None) -> tuple[int, int, str]:
    """Resolve where to act: item number > visible text > raw coordinates."""
    if item is not None:
        it = ctx.screen.item(int(item))
        return it.x, it.y, f"[{it.id}] {it.text!r}"
    if text:
        if not ctx.screen.items or time.time() - ctx.screen.taken > 2:
            ctx.screen.read()
        hits = ctx.screen.find(text)
        if not hits:
            raise LookupError(f"text {text!r} is not on screen; call read_screen and pick an item number")
        it = hits[0]
        extra = f" (first of {len(hits)} matches)" if len(hits) > 1 else ""
        return it.x, it.y, f"[{it.id}] {it.text!r}{extra}"
    if x is not None and y is not None:
        return int(x), int(y), f"({x},{y})"
    raise ValueError("give item, text, or x and y")


def _windows_text() -> str:
    try:
        ws = kwin.windows()
    except Exception as e:  # KWin scripting unavailable: OCR still works
        return f"(window list unavailable: {e})"
    if not ws:
        return "(no windows)"
    lines = []
    for w in ws:
        flags = ("ACTIVE " if w["active"] else "") + ("minimized " if w["minimized"] else "")
        lines.append(f"W{w['n']} {flags}{w['app']}: {w['title'][:80]}  "
                     f"[{w['x']},{w['y']} {w['w']}x{w['h']} on {w['screen']}]")
    return "\n".join(lines)


@tool("read_screen", "Look at the screen: returns the open windows and every piece of visible text as "
      "numbered items with their click point. Call it before clicking, and again after an action to "
      "check the result. Item numbers change on every read.",
      {"monitor": {"type": "string", "description": "'all' (default) or a monitor name like DP-1"}})
def read_screen(ctx, monitor: str = "all") -> str:
    ctx.status("looking")
    items = ctx.screen.read(monitor or "all")
    return f"WINDOWS (top first):\n{_windows_text()}\n\nSCREEN TEXT:\n{format_items(items)}"


@tool("click", "Click an on-screen item (by number from read_screen, or by its visible text, or at x,y).",
      {**_TARGET,
       "button": {"type": "string", "enum": ["left", "right", "middle"]},
       "double": {"type": "boolean", "description": "double-click"},
       "modifiers": {"type": "string", "description": "held keys, e.g. 'ctrl' or 'shift'"}})
def click(ctx, item=None, text=None, x=None, y=None, button="left", double=False, modifiers="") -> str:
    px, py, what = _point(ctx, item, text, x, y)
    ctx.input.click(px, py, button or "left", 2 if double else 1, modifiers or "")
    time.sleep(0.3)
    return f"{'double-' if double else ''}{button or 'left'}-clicked {what} at {px},{py}"


@tool("type_text", "Type text into the focused field (optionally click a field first). "
      "Set enter=true to press Enter after typing.",
      {"text": {"type": "string"}, "item": _TARGET["item"],
       "click_text": {"type": "string", "description": "visible text of the field to click first"},
       "enter": {"type": "boolean"}, "clear": {"type": "boolean", "description": "select all and replace"}},
      ["text"])
def type_text(ctx, text: str, item=None, click_text=None, enter=False, clear=False) -> str:
    if item is not None or click_text:
        px, py, _ = _point(ctx, item, click_text)
        ctx.input.click(px, py)
        time.sleep(0.2)
    if clear:
        ctx.input.press("ctrl+a")
    how = ctx.input.type(text)
    if enter:
        ctx.input.press("enter")
    return f"{how} {len(text)} characters" + (" and pressed Enter" if enter else "")


@tool("press_keys", "Press a key or shortcut, e.g. 'enter', 'esc', 'ctrl+l', 'ctrl+shift+t', 'alt+f4', "
      "'super', 'f5', 'ctrl+w', 'tab', 'down'.",
      {"keys": {"type": "string"}, "repeat": {"type": "integer"}}, ["keys"])
def press_keys(ctx, keys: str, repeat: int = 1) -> str:
    ctx.input.press(keys, int(repeat or 1))
    time.sleep(0.2)
    return f"pressed {keys}" + (f" x{repeat}" if repeat and repeat > 1 else "")


@tool("scroll", "Scroll the area under an item or point (default: last pointer position).",
      {**_TARGET, "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
       "amount": {"type": "integer", "description": "wheel notches, default 5"}}, ["direction"])
def scroll(ctx, direction: str, amount: int = 5, item=None, text=None, x=None, y=None) -> str:
    if item is None and not text and x is None:
        px, py = ctx.input.pos
        what = "at the pointer"
    else:
        px, py, what = _point(ctx, item, text, x, y)
    n = max(1, min(int(amount or 5), 50))
    dy = n if direction == "down" else -n if direction == "up" else 0
    dx = n if direction == "right" else -n if direction == "left" else 0
    ctx.input.scroll(px, py, dy=dy, dx=dx)
    return f"scrolled {direction} {n} {what}"


@tool("drag", "Drag with the left button from one point to another (desktop coordinates).",
      {"x1": {"type": "integer"}, "y1": {"type": "integer"}, "x2": {"type": "integer"}, "y2": {"type": "integer"}},
      ["x1", "y1", "x2", "y2"])
def drag(ctx, x1: int, y1: int, x2: int, y2: int) -> str:
    ctx.input.drag(x1, y1, x2, y2)
    return f"dragged {x1},{y1} -> {x2},{y2}"


@tool("move_mouse", "Move the pointer (e.g. to hover a menu).", {"x": _TARGET["x"], "y": _TARGET["y"],
      "item": _TARGET["item"]})
def move_mouse(ctx, x=None, y=None, item=None) -> str:
    px, py, what = _point(ctx, item, None, x, y)
    ctx.input.move(px, py)
    return f"pointer at {what}"


def _pick_window(title: str | None, number: int | None) -> dict:
    ws = kwin.windows()
    if number is not None:
        for w in ws:
            if w["n"] == int(number):
                return w
    if title:
        t = title.lower()
        hits = [w for w in ws if t in w["title"].lower() or t in (w["app"] or "").lower()]
        if hits:
            return hits[0]
    raise LookupError(f"no window matching {title or number!r}; windows:\n{_windows_text()}")


@tool("window", "Focus, close, minimize, maximize, restore or move/resize a window, chosen by its W number "
      "from read_screen/list_windows or by part of its title or app name.",
      {"action": {"type": "string", "enum": ["focus", "close", "minimize", "maximize", "restore", "move"]},
       "title": {"type": "string"}, "number": {"type": "integer"},
       "x": {"type": "integer"}, "y": {"type": "integer"}, "w": {"type": "integer"}, "h": {"type": "integer"}},
      ["action"])
def window(ctx, action: str, title=None, number=None, x=None, y=None, w=None, h=None) -> str:
    win = _pick_window(title, number)
    geom = {"x": x if x is not None else win["x"], "y": y if y is not None else win["y"],
            "w": w or win["w"], "h": h or win["h"]}
    ok = kwin.window_action(win["id"], action, geom)
    time.sleep(0.3)
    return f"{action} {'done' if ok else 'failed'}: {win['app']} - {win['title'][:60]}"


@tool("list_windows", "List open windows (cheaper than read_screen when you only need windows).")
def list_windows(ctx) -> str:
    return _windows_text()
