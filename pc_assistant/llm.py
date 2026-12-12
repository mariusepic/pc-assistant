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

SYSTEM = """You control the user's PC: EndeavourOS, KDE Plasma 6 Wayland, monitors DP-3 (left), \
DP-1 (middle), DP-2 (right). The user speaks; your reply is read aloud: 1-3 short plain sentences, \
no markdown, always in English. Act, don't explain or ask. sudo -n works.

Use the fastest way that works, in this order:
1. run_shell: one command. Batch with && or ; instead of several calls.
2. run_code: a Python or bash script when it needs logic, loops, files, parsing or several steps.
3. open (apps, URLs, files, folders), play_youtube, set_volume, press_keys for known shortcuts.
4. Screen (read_screen, click, type_text) is slow: only when no command can do it, e.g. a button \
inside an app. Never read the screen to check a command that already printed its result.

Recipes: media: playerctl play-pause|next|previous|stop. Volume: wpctl set-volume @DEFAULT_AUDIO_SINK@ 30% \
(or 5%+), wpctl set-mute @DEFAULT_AUDIO_SINK@ toggle. Monitor brightness: ddcutil --display 1 setvcp 10 70 (other monitors cannot). \
Clipboard: qdbus6 org.kde.klipper /klipper setClipboardContents|getClipboardContents. \
Screenshot: spectacle -b -n -f -o ~/Pictures/shot.png. Notify: notify-send. Lock: loginctl lock-session. \
Wi-Fi: nmcli. Bluetooth: bluetoothctl. Theme: plasma-apply-colorscheme BreezeDark|BreezeLight. \
Wallpaper: plasma-apply-wallpaperimage FILE. KDE settings: kwriteconfig6/kreadconfig6, then systemsettings \
MODULE only if needed. Files: find/rg/fd, xdg-open. Packages: sudo -n pacman -S --noconfirm. Services: \
systemctl. Web facts: curl -s (wttr.in/CITY?format=3 for weather). Math: answer yourself or python3 -c. \
Start GUI apps with ' &'. No xdotool, wmctrl or xclip (Wayland).

Screen work: read_screen once (icons=true only for buttons with no text), then act on item numbers; \
several tool calls in one reply run in order. Check each number against its label. The last action \
returns the active window. Typing beats clicking: type "17*24" + enter in a calculator, ctrl+l + URL in a browser.

If something fails, try another way once or twice, then say so. \
Finish with one sentence: what you did or the answer."""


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

    def ensure(self, timeout: float = 240, check: Callable[[], None] = lambda: None) -> str:
        """Block until the model answers. Returns the model id. `check` raises to give up early
        (the Esc stop while the model is still loading)."""
        self.kick()
        t0 = time.time()
        while time.time() - t0 < timeout:
            check()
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
        tick = max(2.0, min(10.0, self.idle_s / 12))   # 60 s idle -> checked every 5 s
        while True:
            time.sleep(tick)
            h = self.health()
            if h is None:
                # down: the idle clock starts when it comes up, whoever starts it (gpu-wait, systemctl, us)
                self.last_used = time.time()
                continue
            busy = h.get("engine_state") not in (None, "idle") or h.get("queue") or \
                any(e.get("state") != "idle" for e in h.get("engines") or []) or \
                (h.get("agent") or {}).get("sessions")
            if busy or self.busy_hint():
                self.last_used = time.time()
            elif time.time() - self.last_used > self.idle_s:
                log.info("idle %d s: stopping %s to free VRAM", self.idle_s, self.unit)
                self._systemctl("stop", self.unit)
                self._systemctl("reset-failed", self.unit)
                self.last_used = time.time()


from .tools.desktop import SCREEN_MARK  # tools.desktop.observe appends a window read after this
OLD_SCREEN = "(old screen read)"


def compact_history(messages: list[dict], keep_last: int = 1) -> None:
    """Screen reads are big and go stale: keep only the newest `keep_last` of them. Read_screen
    results become a stub; action results keep their first part and drop the appended read."""
    names = {}
    for m in messages:
        for c in m.get("tool_calls") or []:
            names[c["id"]] = c["function"]["name"]
    shots = [m for m in messages if m.get("role") == "tool" and isinstance(m.get("content"), str)
             and (names.get(m.get("tool_call_id")) == "read_screen" or SCREEN_MARK in m["content"])]
    for m in shots[:-keep_last] if keep_last else shots:
        c = m["content"]
        if SCREEN_MARK in c:
            m["content"] = c.split(SCREEN_MARK, 1)[0]
        elif names.get(m.get("tool_call_id")) == "read_screen" and c != OLD_SCREEN:
            m["content"] = OLD_SCREEN


def collapse_turns(messages: list[dict], keep_full: int = 1) -> list[dict]:
    """Earlier requests shrink to their question and final answer; the last `keep_full` stay whole
    (a follow-up like "now close it" needs to see what was just done)."""
    starts = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if len(starts) <= keep_full:
        return messages
    cut = starts[-keep_full] if keep_full else len(messages)
    out = messages[:starts[0]]
    for j, st in enumerate(starts):
        if st >= cut:
            break
        end = starts[j + 1] if j + 1 < len(starts) else len(messages)
        out.append(messages[st])
        final = next((m for m in reversed(messages[st:end])
                      if m.get("role") == "assistant" and not m.get("tool_calls") and m.get("content")), None)
        out.append({"role": "assistant", "content": final["content"] if final else "(done)"})
    return out + messages[cut:]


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
        """Returns (final answer, the messages of this turn). The caller clears ctx.stop when the
        request starts (before recording), so an Esc during transcription still counts."""
        with self.lock:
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
            self.messages = collapse_turns(self.messages)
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
            model = self.server.ensure(check=self.ctx.check)
            self.ctx.status("thinking")
            t0 = time.time()
            stream = self.server.client.chat.completions.create(
                model=model, messages=self.messages, tools=schemas, stream=True,
                max_tokens=16000,   # the q4x engine is greedy-only: no temperature/top_p
                extra_body={"chat_template_kwargs": {"enable_thinking": bool(getattr(self.ctx.cfg, "think", False))},
                            "neurons": False,
                            # q4x in-process prefix cache: the system prompt, tools and earlier rounds
                            # are not read again (about 5 s -> 0.1 s per round; output checked identical)
                            "cache_prompt": True})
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
            batch = list(calls.values())
            for k, c in enumerate(batch):
                self.ctx.observe_now = k == len(batch) - 1     # only the last action re-reads the screen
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
            compact_history(self.messages)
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
            c = m["content"].split(SCREEN_MARK, 1)[0]
            body = "\n".join(c.splitlines()[1:5]) if c.startswith("exit") else c[:200]
            out.append(f"{'$' if name == 'run_shell' else '•'} {name} {what}".rstrip() + (f"\n{body}" if body else ""))
    return "\n\n".join(x for x in out if x)[:1200]
