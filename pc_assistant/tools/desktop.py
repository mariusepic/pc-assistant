"""Screen reading and GUI control tools.

Kept small on purpose: every schema and screen line is re-read by the model on every step (the
server has no prefix cache), so fewer tools and shorter text make each step faster. Actions end
with a fresh read of the active window (after SCREEN_MARK), so the model rarely needs a separate
read_screen step to check what happened.
"""
from __future__ import annotations

import time

from ..desktop import kwin
from ..desktop.screen import format_items
from . import tool

SCREEN_MARK = "\n--- screen now: "

_ITEM = {"type": "integer", "description": "item number from the last screen read"}
_TEXT = {"type": "string", "description": "visible text (if no item)"}
_INT = {"type": "integer"}


def _point(ctx, item=None, text=None, x=None, y=None) -> tuple[int, int, str]:
    """Resolve where to act: item number > visible text > raw coordinates."""
    if item is not None:
        it = ctx.screen.item(int(item))
        return it.x, it.y, f"[{it.id}] {it.text!r}"
    if text is not None and str(text).strip():
        text = str(text)
        if not ctx.screen.items or time.time() - ctx.screen.taken > 2:
            ctx.screen.read("window")
        hits = ctx.screen.find(text)
        if not hits:
            ctx.screen.read("all")
            hits = ctx.screen.find(text)
        if not hits:
            raise LookupError(f"text {text!r} is not on screen; read the screen and use an item number")
        it = hits[0]
        extra = f" (first of {len(hits)})" if len(hits) > 1 else ""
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
    return "\n".join(f"W{w['n']}{' *' if w['active'] else ''}{' (min)' if w['minimized'] else ''} "
                     f"{w['app']}: {w['title'][:70]} [{w['screen']}]" for w in ws)


def _look(ctx, where: str = "window", icons: bool = False) -> str:
    # icon detection triples the read time (about 3 s -> 6 s), so it only runs on request
    items = ctx.screen.read(where, icons=icons)
    return f"{ctx.screen.region}\n{format_items(items)}"


def observe(ctx, result: str, settle: float = 0.6) -> str:
    """Append a fresh read of the active window to an action's result."""
    if ctx.screen is None or not getattr(ctx.cfg, "observe", True):
        return result
    if not ctx.observe_now:                 # more actions follow in this reply
        time.sleep(0.15)
        return result
    time.sleep(settle)
    ctx.check()
    try:
        return result + SCREEN_MARK + _look(ctx, "window")
    except Exception as e:
        return result + f"{SCREEN_MARK}(could not read: {e})"


@tool("read_screen", "Slow (3 s; 6 s with icons): OCR the screen into numbered text items with click "
      "points, plus the window list (W numbers, * = active). Only for GUI work that no command can do.",
      {"where": {"type": "string", "description": "window (active, default), all, a monitor, or a window title"},
       "icons": {"type": "boolean", "description": "also find buttons that have no text (slower)"}})
def read_screen(ctx, where: str = "window", icons: bool = False) -> str:
    ctx.status("looking")
    shown = _look(ctx, where or "window", bool(icons))
    return f"WINDOWS:\n{_windows_text()}\n\nSCREEN: {shown}"


@tool("click", "Click an item (number, visible text, or x,y). to_x/to_y drags there; button=none just hovers.",
      {"item": _ITEM, "text": _TEXT, "x": _INT, "y": _INT,
       "button": {"type": "string", "enum": ["left", "right", "middle", "none"]},
       "double": {"type": "boolean"}, "modifiers": {"type": "string", "description": "e.g. ctrl"},
       "to_x": _INT, "to_y": _INT})
def click(ctx, item=None, text=None, x=None, y=None, button="left", double=False, modifiers="",
          to_x=None, to_y=None) -> str:
    px, py, what = _point(ctx, item, text, x, y)
    button = button or "left"
    if to_x is not None and to_y is not None:
        ctx.input.drag(px, py, int(to_x), int(to_y))
        return observe(ctx, f"dragged {what} to {to_x},{to_y}")
    if button == "none":
        ctx.input.move(px, py)
        return observe(ctx, f"pointer on {what}", 0.4)
    ctx.input.click(px, py, button, 2 if double else 1, modifiers or "")
    return observe(ctx, f"{'double-' if double else ''}{button}-clicked {what}")


@tool("type_text", "Type into the focused field (or click item/text first). enter=true presses Enter after.",
      {"text": {"type": "string"}, "item": _ITEM, "click_text": _TEXT, "enter": {"type": "boolean"},
       "clear": {"type": "boolean", "description": "replace existing text"}}, ["text"])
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
    return observe(ctx, f"{how} {len(text)} chars" + (" + Enter" if enter else ""))


@tool("press_keys", "Press a key or shortcut: enter, esc, tab, ctrl+l, alt+f4, super, f5, down...",
      {"keys": {"type": "string"}, "repeat": _INT}, ["keys"])
def press_keys(ctx, keys: str, repeat: int = 1) -> str:
    ctx.input.press(keys, int(repeat or 1))
    return observe(ctx, f"pressed {keys}" + (f" x{repeat}" if repeat and repeat > 1 else ""))


@tool("scroll", "Scroll at an item/point (default: the pointer).",
      {"direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
       "amount": {"type": "integer", "description": "notches, default 5"}, "item": _ITEM, "x": _INT, "y": _INT},
      ["direction"])
def scroll(ctx, direction: str, amount: int = 5, item=None, x=None, y=None, text=None) -> str:
    if item is None and not text and x is None:
        px, py = ctx.input.pos
        what = "at the pointer"
    else:
        px, py, what = _point(ctx, item, text, x, y)
    n = max(1, min(int(amount or 5), 50))
    dy = n if direction == "down" else -n if direction == "up" else 0
    dx = n if direction == "right" else -n if direction == "left" else 0
    ctx.input.scroll(px, py, dy=dy, dx=dx)
    return observe(ctx, f"scrolled {direction} {n} {what}", 0.4)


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


@tool("window", "list windows, or focus/close/minimize/maximize/restore/move one (by W number or title/app).",
      {"action": {"type": "string", "enum": ["list", "focus", "close", "minimize", "maximize", "restore", "move"]},
       "number": _INT, "title": {"type": "string"}, "x": _INT, "y": _INT, "w": _INT, "h": _INT},
      ["action"])
def window(ctx, action: str, title=None, number=None, x=None, y=None, w=None, h=None) -> str:
    if action == "list":
        return _windows_text()
    win = _pick_window(title, number)
    geom = {"x": x if x is not None else win["x"], "y": y if y is not None else win["y"],
            "w": w or win["w"], "h": h or win["h"]}
    ok = kwin.window_action(win["id"], action, geom)
    return observe(ctx, f"{action} {'done' if ok else 'failed'}: {win['app']} - {win['title'][:60]}", 0.4)
