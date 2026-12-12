"""The local model: on-demand start/unload of the mojo-baro unit, and the tool-using agent loop."""
from __future__ import annotations

import json
import logging
import subprocess
import threading
import time
import urllib.request
from typing import Callable

from openai import OpenAI

from . import tools
from .tools import Context, Stopped

log = logging.getLogger("llm")

SYSTEM = """You are a capable PC assistant with full control of the user's computer: \
EndeavourOS (Arch Linux), KDE Plasma 6 on Wayland, three monitors side by side \
(DP-3 left 1920x1080, DP-1 middle 2560x1440, DP-2 right 1920x1080). The user talks to you by voice; \
your text answer is spoken aloud, so keep it short (one to three sentences), plain, no markdown, no lists.

How to work:
- Do the task, do not explain how. Never ask for permission: commands and actions run immediately.
- Prefer the most direct tool: run_shell for anything a command can do (files, settings, packages \
  with sudo -n, systemctl, git, pactl/wpctl, qdbus6, kscreen-doctor, kwriteconfig6), open for apps/URLs/files, \
  play_youtube for music or videos, set_volume for volume.
- For GUI work: call read_screen first. It lists windows (W numbers) and every visible text as numbered items \
  with click points. Then click an item by its number, type_text, press_keys, scroll, or window. \
  After an action that changes the screen, read_screen again (use wait first if something is loading) to \
  check it worked before you say it is done. Keyboard shortcuts are often faster than clicking \
  (ctrl+l address bar, ctrl+t new tab, ctrl+w close tab, alt+f4 close window, super opens the launcher).
- Item numbers are only valid until the next read_screen. Coordinates are desktop pixels across all monitors.
- This is Wayland: xdotool, wmctrl, xclip and xprop do not work; use the desktop tools instead.
- Start GUI apps in the background. Use sudo -n (passwordless sudo works).
- If something fails, try another way once or twice; if it is impossible, say so briefly.
- When finished, say in one short sentence what you did or the answer the user asked for.
- Answer in the language the user spoke."""


class LLMServer:
    """Starts the systemd user unit on demand and stops it after `idle_s` with no use."""

    def __init__(self, url: str, unit: str, idle_s: int) -> None:
        self.url, self.unit, self.idle_s = url, unit, idle_s
        self.health_url = url.rsplit("/v1", 1)[0] + "/health"
        self.client = OpenAI(base_url=url, api_key="local-baro", timeout=600)
        self.model_id: str | None = None
        self.last_used = time.time()
        self.busy_hint: Callable[[], bool] = lambda: False

    def health(self) -> dict | None:
        try:
            with urllib.request.urlopen(self.health_url, timeout=2) as r:
                return json.loads(r.read())
        except Exception:
            return None

    def ok(self) -> bool:
        return (self.health() or {}).get("status") == "ok"

    def _systemctl(self, *a: str) -> int:
        return subprocess.run(["systemctl", "--user", *a], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL).returncode

    def kick(self) -> None:
        """Start loading without waiting (called the moment the hotkey goes down)."""
        self.last_used = time.time()
        if self._systemctl("is-active", "-q", self.unit) != 0:
            log.info("starting %s", self.unit)
            self._systemctl("reset-failed", self.unit)
            self._systemctl("start", "--no-block", self.unit)

    def ensure(self, timeout: float = 240) -> str:
        """Block until the model answers. Returns the model id."""
        self.kick()
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.ok():
                if not self.model_id:
                    self.model_id = next(m.id for m in self.client.models.list().data if "bge" not in m.id)
                if time.time() - t0 > 1:
                    log.info("model ready after %.0fs", time.time() - t0)
                self.last_used = time.time()
                return self.model_id
            if time.time() - t0 > 10 and self._systemctl("is-failed", "-q", self.unit) == 0:
                raise RuntimeError(f"{self.unit} failed to start (journalctl --user -u {self.unit})")
            time.sleep(0.5)
        raise RuntimeError("the model did not become ready in time")

    def idle_loop(self) -> None:
        """Run in a thread: unload the model after idle_s with no requests from anyone."""
        while True:
            time.sleep(10)
            h = self.health()
            if h is None:
                continue
            busy = h.get("engine_state") not in (None, "idle") or h.get("queue") or \
                any(e.get("state") != "idle" for e in h.get("engines") or []) or \
                (h.get("agent") or {}).get("sessions")
            if busy or self.busy_hint():
                self.last_used = time.time()
            elif time.time() - self.last_used > self.idle_s:
                log.info("idle %d min: stopping %s to free VRAM", self.idle_s // 60, self.unit)
                self._systemctl("stop", self.unit)
                self._systemctl("reset-failed", self.unit)
                self.last_used = time.time()


def compact_history(messages: list[dict], keep_last: int = 1) -> None:
    """Old screen dumps are big and stale: shrink all but the newest `keep_last` read_screen results."""
    names = {}
    for m in messages:
        for c in m.get("tool_calls") or []:
            names[c["id"]] = c["function"]["name"]
    screens = [m for m in messages if m.get("role") == "tool" and names.get(m.get("tool_call_id")) == "read_screen"]
    for m in screens[:-keep_last] if keep_last else screens:
        if not m["content"].startswith("(old screen"):
            m["content"] = "(old screen read, no longer valid; read_screen again if needed)"


class Agent:
    """One conversation with the model; `run` handles one user request including all tool rounds."""

    def __init__(self, server: LLMServer, ctx: Context, max_steps: int = 30) -> None:
        self.server, self.ctx, self.max_steps = server, ctx, max_steps
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM}]
        self.lock = threading.Lock()

    def reset(self) -> None:
        self.messages = self.messages[:1]

    def run(self, text: str, on_text: Callable[[str], None] = lambda s: None,
            on_tool: Callable[[str, dict], None] = lambda n, a: None) -> tuple[str, list[dict]]:
        """Returns (final answer, the messages of this turn)."""
        with self.lock:
            self.ctx.stop.clear()
            self.messages.append({"role": "user", "content": text})
            start = len(self.messages) - 1
            try:
                ans = self._loop(on_text, on_tool)
            except Stopped:
                ans = "Stopped."
                self._close_open_calls()
                self.messages.append({"role": "assistant", "content": ans})
            except Exception:
                del self.messages[start:]       # keep history consistent for the next request
                raise
            turn = self.messages[start:]
            compact_history(self.messages)
            if len(self.messages) > 60:
                self._trim()
            return ans, turn

    def _close_open_calls(self) -> None:
        """After a stop, every tool call needs a tool answer or the next request is malformed."""
        last = self.messages[-1]
        if last.get("tool_calls"):
            done = {m.get("tool_call_id") for m in self.messages if m.get("role") == "tool"}
            for c in last["tool_calls"]:
                if c["id"] not in done:
                    self.messages.append({"role": "tool", "tool_call_id": c["id"], "content": "stopped by user"})

    def _trim(self) -> None:
        """Keep the system prompt and the last ~40 messages, starting at a user message."""
        tail = self.messages[-40:]
        while tail and tail[0]["role"] != "user":
            tail.pop(0)
        self.messages = self.messages[:1] + tail

    def _loop(self, on_text, on_tool) -> str:
        schemas = tools.schemas()
        for step in range(self.max_steps):
            self.ctx.check()
            model = self.server.ensure()
            self.ctx.status("thinking")
            t0 = time.time()
            stream = self.server.client.chat.completions.create(
                model=model, messages=self.messages, tools=schemas, stream=True,
                max_tokens=16000,   # the q4x engine is greedy-only: no temperature/top_p
                extra_body={"chat_template_kwargs": {"enable_thinking": False}, "neurons": False})
            text, calls = "", {}
            try:
                for ev in stream:
                    if self.ctx.stop.is_set():
                        raise Stopped()
                    if not ev.choices:
                        continue
                    d = ev.choices[0].delta
                    if d.content:
                        text += d.content
                        on_text(d.content)
                    for tc in d.tool_calls or []:
                        c = calls.setdefault(tc.index, {"id": tc.id or f"call_{step}_{tc.index}", "name": "", "args": ""})
                        if tc.id:
                            c["id"] = tc.id
                        if tc.function and tc.function.name:
                            c["name"] += tc.function.name
                        if tc.function and tc.function.arguments:
                            c["args"] += tc.function.arguments
            finally:
                stream.close()
            self.server.last_used = time.time()
            log.info("step %d: %.1fs, %d chars, %d tool calls", step + 1, time.time() - t0, len(text), len(calls))
            msg: dict = {"role": "assistant", "content": text or None}
            if calls:
                msg["tool_calls"] = [{"id": c["id"], "type": "function",
                                      "function": {"name": c["name"], "arguments": c["args"] or "{}"}}
                                     for c in calls.values()]
            self.messages.append(msg)
            if not calls:
                return text.strip()
            for c in calls.values():
                try:
                    args = json.loads(c["args"] or "{}")
                    if not isinstance(args, dict):
                        args = {}
                except json.JSONDecodeError:
                    args = {}
                on_tool(c["name"], args)
                self.ctx.status("acting")
                res = tools.call(c["name"], args, self.ctx)
                self.messages.append({"role": "tool", "tool_call_id": c["id"], "content": res})
        ans = "Sorry, I could not finish that within the step limit."
        self.messages.append({"role": "assistant", "content": ans})
        on_text(ans)
        return ans


def summarize_turn(ans: str, turn: list[dict]) -> str:
    """Notification body: the answer, then each action and the start of its result."""
    out, calls = [ans.strip()], {}
    for m in turn:
        for c in m.get("tool_calls") or []:
            calls[c["id"]] = c["function"]
        if m.get("role") == "tool":
            f = calls.get(m["tool_call_id"], {})
            try:
                args = json.loads(f.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            name = f.get("name", "")
            if name == "read_screen":
                out.append("👁 read the screen")
                continue
            what = args.get("command") or args.get("target") or args.get("query") or args.get("keys") \
                or args.get("text") or args.get("title") or ""
            c = m["content"]
            body = "\n".join(c.splitlines()[1:5]) if c.startswith("exit") else c[:200]
            out.append(f"{'$' if name == 'run_shell' else '•'} {name} {what}".rstrip() + (f"\n{body}" if body else ""))
    return "\n\n".join(x for x in out if x)[:1200]
