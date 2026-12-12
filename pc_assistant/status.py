"""Live status for the panel widget (plasmoid/): one small JSON file in the runtime dir.

The widget polls it twice a second, so writes are atomic (tmp + rename) and cheap. Fields:
  ts       wall clock of the last write; the worker loop refreshes it every 10 s, and the
           widget shows "not running" when it is older than 30 s
  state    idle / listening / working / acting / loading / speaking / error / starting
  label    human text for the state
  heard    what speech-to-text understood for the current request ("" until known)
  lang     language Whisper detected
  step     the tool call running now, e.g. "run_shell: playerctl play-pause"
  answer   the final answer of the current request
  history  the last 8 requests, newest first: {t, heard, answer, secs}
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

PATH = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")) / "pc-assistant" / "state.json"


class Status:
    def __init__(self, path: Path = PATH, keep: int = 8) -> None:
        self.path, self.keep = path, keep
        self.lock = threading.Lock()
        self.d: dict = {"state": "starting", "label": "", "heard": "", "lang": "", "step": "",
                        "answer": "", "history": []}
        self._t0 = 0.0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write()

    def _write(self) -> None:
        self.d["ts"] = time.time()
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.d, ensure_ascii=False))
        os.replace(tmp, self.path)

    def update(self, **kw) -> None:
        with self.lock:
            self.d.update(kw)
            try:
                self._write()
            except OSError:
                pass                        # the widget is optional; never break the assistant

    def beat(self, every: float = 10.0) -> None:
        """Heartbeat from the worker loop: refresh ts so the widget knows the worker is alive."""
        if time.time() - self.d.get("ts", 0) >= every:
            self.update()

    def state(self, state: str, label: str) -> None:
        self.update(state=state, label=label)

    def heard(self, text: str, lang: str) -> None:
        """A new request starts: show what was understood, clear the last step and answer."""
        self._t0 = time.time()
        self.update(heard=text, lang=lang, step="", answer="")

    def step(self, text: str) -> None:
        self.update(step=text[:160])

    def answer(self, text: str) -> None:
        with self.lock:
            h = [{"t": time.strftime("%H:%M"), "heard": self.d.get("heard", ""), "answer": text[:400],
                  "secs": round(time.time() - self._t0, 1) if self._t0 else None}]
            self.d["history"] = (h + self.d.get("history", []))[: self.keep]
            self.d.update(answer=text[:400], step="")
            try:
                self._write()
            except OSError:
                pass
