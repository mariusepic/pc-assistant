"""Tool registry: each tool is a plain function with a JSON schema the model sees."""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

log = logging.getLogger("tools")


class Stopped(Exception):
    """Raised when the user pressed Esc (emergency stop)."""


@dataclass
class Tool:
    name: str
    description: str
    params: dict
    required: list
    fn: Callable[..., str]

    def schema(self) -> dict:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": {"type": "object", "properties": self.params, "required": self.required}}}


REGISTRY: dict[str, Tool] = {}


def tool(name: str, description: str, params: dict | None = None, required: list | None = None):
    def deco(fn):
        REGISTRY[name] = Tool(name, description, params or {}, required or [], fn)
        return fn
    return deco


@dataclass
class Context:
    """What tools may use. Built once by the app or the CLI."""
    cfg: Any
    screen: Any = None                 # desktop.screen.Screen
    _input: Any = None                 # desktop.input.VirtualInput (created on first use)
    stop: threading.Event = field(default_factory=threading.Event)
    confirm: Callable[[str, str], bool] = lambda cmd, why: True
    status: Callable[[str], None] = lambda s: None
    observe_now: bool = True           # False for all but the last call of a multi-call reply

    @property
    def input(self):
        """The virtual mouse/keyboard, mapped to the current monitor layout. The layout is checked
        on each use (about 15 ms): after a monitor changes mode or position, the old mapping
        would put every click in the wrong place, so the devices are rebuilt."""
        from ..desktop.input import VirtualInput
        from ..desktop.screen import desktop_box, monitors
        box = desktop_box(monitors())
        if self._input is not None and self._input.box != box:
            self._input.close()
            self._input = None
        if self._input is None:
            self._input = VirtualInput(box, self.cfg.type_delay_ms)
        return self._input

    def check(self) -> None:
        if self.stop.is_set():
            raise Stopped()


def schemas() -> list[dict]:
    return [t.schema() for t in REGISTRY.values()]


def call(name: str, args: dict, ctx: Context) -> str:
    t = REGISTRY.get(name)
    if t is None:
        return f"error: unknown tool {name}"
    ctx.check()
    try:
        out = t.fn(ctx, **{k: v for k, v in args.items() if k in t.params})
    except Stopped:
        raise
    except TypeError as e:
        return f"error: bad arguments for {name}: {e}"
    except Exception as e:
        log.exception("tool %s failed", name)
        return f"error: {type(e).__name__}: {e}"
    log.info("tool %s(%s) -> %s", name, json.dumps(args)[:200], str(out)[:160].replace("\n", " | "))
    return str(out)


from . import desktop, system  # noqa: E402,F401  (registers the tools)
