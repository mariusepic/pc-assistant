"""Tray service: hold Left Ctrl+Shift to talk; the assistant listens, acts on the PC and answers aloud.

Run:  python -m pc_assistant.app      (started at login by ~/.config/autostart/pc-assistant.desktop)
"""
from __future__ import annotations

import logging
import os
import queue
import signal
import sys
import threading
import time

from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QColor, QIcon, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from . import hotkey
from . import log as logsetup
from .audio import Recorder, STT
from .status import Status
from .config import Config
from .desktop.screen import Screen
from .llm import Agent, LLMServer, summarize_turn
from .tools import Context

log = logging.getLogger("app")

COLORS = {"starting": "#8e24aa", "loading": "#8e24aa", "idle": "#757575", "listening": "#e53935",
          "working": "#fb8c00", "acting": "#f4511e", "speaking": "#1e88e5", "error": "#6a1b9a"}
LABEL = {"starting": "Starting…", "loading": "Loading Qwen4…", "idle": "Idle — hold Ctrl+Shift to talk",
         "listening": "Listening…", "working": "Thinking…", "acting": "Using the PC — Esc stops",
         "speaking": "Speaking…", "error": "Error"}
YES = {"yes", "yeah", "yep", "sure", "ok", "okay", "do it", "go", "go ahead", "da", "confirm"}


class Bus(QObject):
    state = pyqtSignal(str)
    tip = pyqtSignal(str)
    note = pyqtSignal(str, str)
    talk = pyqtSignal()


class Assistant:
    """Everything except the Qt widgets: audio, model, tools and the worker thread."""

    def __init__(self, cfg: Config, bus: Bus) -> None:
        self.cfg, self.bus = cfg, bus
        self.state = "starting"
        self.last = ""
        self.events: queue.Queue[str] = queue.Queue()
        self.handsfree = threading.Event()
        self.ptt_on = threading.Event()
        self.rec = Recorder()
        self.stt = None
        self.spk = None
        self.server = LLMServer(cfg.llm_url, cfg.llm_unit, cfg.llm_idle_s)
        self.server.busy_hint = lambda: self.state in ("listening", "working", "acting", "loading")
        self.ctx = Context(cfg=cfg, screen=Screen(cfg.ocr_min_score, cfg.screen_max_items, cfg.icons),
                           confirm=self.voice_confirm, status=self._tool_status)
        self.agent = Agent(self.server, self.ctx, cfg.max_steps)
        self.status = Status()               # live state for the panel widget
        self.status.state("starting", LABEL["starting"])

    # --- state ---
    def set_state(self, s: str) -> None:
        if s != self.state:
            self.state = s
            log.info("state: %s", s)
            if hasattr(self, "status"):
                self.status.state(s, LABEL.get(s, s))
            self.bus.state.emit(s)

    def _on_tool(self, name: str, args: dict) -> None:
        log.info("tool: %s %s", name, str(args)[:160])
        main = next((str(v) for k, v in (args or {}).items() if k in
                     ("command", "code", "target", "text", "keys", "query", "item", "where", "action")), "")
        self.status.step(f"{name}: {main}" if main else name)

    def _tool_status(self, s: str) -> None:
        self.set_state("acting" if s in ("acting", "looking") else "working")

    # --- startup ---
    def load(self) -> None:
        try:
            self.stt = STT(self.cfg.whisper_model, self.cfg.whisper_threads, self.cfg.language,
                           self.cfg.stt_backend, self.cfg.llm_url)
            if self.cfg.tts:
                from .tts import Speaker
                self.spk = Speaker(self.cfg.voices_dir, self.cfg.tts_speed, self.cfg.language)
        except Exception as e:
            log.exception("startup failed")
            self.bus.note.emit("PC Assistant failed to start", str(e)[:200])
            self.set_state("error")
            return
        threading.Thread(target=self.ctx.screen.warm, daemon=True, name="vision-warmup").start()
        log.info("ready (the model loads on first use; auto=%s)", self.cfg.auto)
        self.set_state("idle")
        worker = threading.current_thread()

        def heartbeat() -> None:            # stops if the worker thread dies: the widget then shows "off"
            while worker.is_alive():
                self.status.beat()
                time.sleep(5)
        threading.Thread(target=heartbeat, daemon=True, name="status-heartbeat").start()
        self.worker()

    # --- input triggers ---
    def trigger(self) -> None:
        """Tray click / SIGUSR1: toggle listening."""
        s = self.state
        if s == "listening":
            self.rec.stop.set()
        elif s == "speaking":
            self.spk and self.spk.stop()
            self.events.put("talk")
        elif s in ("idle", "error"):
            threading.Thread(target=self.server.kick, daemon=True).start()
            self.events.put("talk")
        elif s in ("working", "acting", "loading"):
            self.abort()

    def abort(self) -> None:
        """Emergency stop: end the current task and silence speech."""
        log.info("stop requested")
        self.ctx.stop.set()
        self.rec.cancel.set()
        if self.spk:
            self.spk.stop()

    def on_key(self, a: str) -> None:
        if a == "esc":
            if self.state == "listening":
                self.ptt_on.clear()
                self.rec.cancel.set()
            elif self.state in ("working", "acting", "loading", "speaking"):
                self.abort()
                if self.state == "speaking":
                    self.set_state("idle")
            return
        log.info("ptt: %s", a)
        if a == "start":
            threading.Thread(target=self.server.kick, daemon=True).start()
            if self.state in ("idle", "speaking", "error"):
                self.rec.reset()
                self.ptt_on.set()
                self.events.put("ptt")
        elif self.ptt_on.is_set():
            self.ptt_on.clear()
            (self.rec.cancel if a == "cancel" else self.rec.stop).set()

    # --- voice confirmation (only when auto = false) ---
    def voice_confirm(self, command: str, reason: str) -> bool:
        if not self.spk or not self.stt:
            return False
        self.spk.say(f"Should I run: {reason or command}? Say yes or no.")
        self.spk.wait()
        self.rec.reset()
        audio = self.rec.record(start_timeout=6.0, silence_s=0.8, max_s=5.0)
        if audio is None:
            return False
        text, _ = self.stt.transcribe(audio)
        said = text.lower().strip(" .!?,")
        log.info("confirm: %r", said)
        return said in YES or said.split(" ")[0] in YES

    # --- main loop ---
    def worker(self) -> None:
        while True:
            try:
                ev = self.events.get(timeout=0.2)
            except queue.Empty:
                ev = None
                if self.state == "speaking" and not (self.spk and self.spk.busy):
                    self.set_state("idle")
                if self.handsfree.is_set() and self.state == "idle":
                    ev = "talk"
            if ev == "reset":
                self.agent.reset()
                continue
            if ev not in ("talk", "ptt"):
                continue
            if ev == "ptt" and not self.ptt_on.is_set() and not self.rec.stop.is_set():
                continue                    # keys already released and cancelled
            try:
                self.handle(ev)
            except Exception as e:          # one bad request must never kill the worker thread
                log.exception("request handling failed")
                self.bus.note.emit("Assistant error", str(e)[:200])
                self.set_state("idle")

    def handle(self, ev: str) -> None:
        self.ctx.stop.clear()               # a new request: forget the last Esc
        if self.spk:
            self.spk.stop()
        self.set_state("listening")
        if ev == "ptt":
            audio = self.rec.record(ptt=True)
        else:
            audio = self.rec.record(start_timeout=30.0 if self.handsfree.is_set() else 8.0)
        if audio is None:
            self.set_state("idle")
            return
        self.set_state("working")
        text, lang = self.stt.transcribe(audio)
        if len(text) < 2:
            self.status.heard("(nothing understood)", lang or "")
            self.set_state("idle")
            return
        self.status.heard(text, lang or "")
        if self.ctx.stop.is_set():          # Esc while transcribing
            self.status.answer("Stopped.")
            self.set_state("idle")
            return
        if self.spk and lang in self.spk.voices:
            self.spk.lang = lang
        log.info("you: %s", text)
        if not self.server.ok():
            self.set_state("loading")
            self.bus.tip.emit(f"You: {text}\n(loading Qwen4…)")
        t0 = time.time()
        try:
            ans, turn = self.agent.run(
                text,
                on_text=lambda d: self.spk.feed(d) if self.spk else None,
                on_tool=self._on_tool)
        except Exception as e:
            log.exception("request failed")
            self.status.answer(f"Error: {str(e)[:200]}")
            self.bus.note.emit("Assistant error", str(e)[:200])
            self.set_state("error")
            time.sleep(2)
            self.set_state("idle")
            return
        if self.spk:
            if ans == "Stopped.":
                self.spk.say("Stopped.")
            self.spk.flush()
        log.info("answer (%.1fs): %s", time.time() - t0, ans[:300])
        self.status.answer(ans)
        self.bus.tip.emit(f"You: {text}\nAssistant: {ans[:300]}")
        self.bus.note.emit(f"🗣 {text[:80]}", summarize_turn(ans, turn))
        self.set_state("speaking" if self.spk and self.spk.busy else "idle")


def make_icon(state: str, handsfree: bool) -> QIcon:
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(COLORS[state]))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(4, 4, 56, 56)
    p.setBrush(QColor("white"))
    if state == "acting":                        # cursor arrow = controlling the PC
        from PyQt6.QtCore import QPointF
        from PyQt6.QtGui import QPolygonF
        p.drawPolygon(QPolygonF([QPointF(22, 12), QPointF(22, 50), QPointF(32, 40), QPointF(38, 53),
                                 QPointF(44, 50), QPointF(38, 38), QPointF(50, 38)]))
    else:                                        # microphone
        p.drawRoundedRect(24, 12, 16, 26, 8, 8)
        p.setPen(QPen(QColor("white"), 4))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawArc(16, 18, 32, 28, 180 * 16, 180 * 16)
        p.drawLine(32, 46, 32, 53)
    if handsfree:                                # green ring = hands-free on
        p.setPen(QPen(QColor("#43a047"), 5))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(3, 3, 58, 58)
    p.end()
    return QIcon(pm)


def main() -> None:
    cfg = Config.load()
    logsetup.setup(os.environ.get("PCA_LOG", "INFO"))
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("PC Assistant")
    app.setDesktopFileName("pc-assistant")
    bus = Bus()
    a = Assistant(cfg, bus)

    tray = QSystemTrayIcon(make_icon("starting", False))
    tray.setToolTip("PC Assistant: starting…")
    menu = QMenu()
    status_act = QAction("Starting…"); status_act.setEnabled(False)
    talk_act = QAction("Talk (or hold Ctrl+Shift)")
    stop_act = QAction("Stop (Esc)")
    hf_act = QAction("Hands-free (always listening)"); hf_act.setCheckable(True)
    reset_act = QAction("New conversation")
    quit_act = QAction("Quit")
    for act in (status_act, None, talk_act, stop_act, hf_act, reset_act, None, quit_act):
        menu.addSeparator() if act is None else menu.addAction(act)
    tray.setContextMenu(menu)
    tray.show()

    def on_state(s: str) -> None:
        tray.setIcon(make_icon(s, a.handsfree.is_set()))
        status_act.setText(LABEL[s])
        tray.setToolTip(f"PC Assistant: {LABEL[s]}" + (" (hands-free)" if a.handsfree.is_set() else "")
                        + (f"\n\n{a.last}" if a.last else ""))

    def on_tip(t: str) -> None:
        a.last = t
        on_state(a.state)

    def on_hf(checked: bool) -> None:
        a.handsfree.set() if checked else a.handsfree.clear()
        if not checked and a.state == "listening":
            a.rec.stop.set()
        on_state(a.state)

    def on_stop() -> None:
        a.abort()
        if a.state == "speaking":
            a.set_state("idle")

    def on_quit() -> None:
        tray.hide()
        os._exit(0)                     # skip onnxruntime/PortAudio teardown abort

    bus.state.connect(on_state)
    bus.tip.connect(on_tip)
    bus.note.connect(lambda t, b: tray.showMessage(t, b, make_icon(a.state, False), 8000))
    bus.talk.connect(a.trigger)
    talk_act.triggered.connect(a.trigger)
    stop_act.triggered.connect(on_stop)
    hf_act.toggled.connect(on_hf)
    reset_act.triggered.connect(lambda: a.events.put("reset"))
    quit_act.triggered.connect(on_quit)
    tray.activated.connect(lambda r: a.trigger() if r == QSystemTrayIcon.ActivationReason.Trigger else None)

    signal.signal(signal.SIGUSR1, lambda *_: QTimer.singleShot(0, a.trigger))
    signal.signal(signal.SIGUSR2, lambda *_: QTimer.singleShot(0, a.abort))   # pc-assistant-stop / widget
    signal.signal(signal.SIGTERM, lambda *_: on_quit())
    tick = QTimer(); tick.start(200); tick.timeout.connect(lambda: None)   # lets Python see signals

    threading.Thread(target=a.load, daemon=True, name="worker").start()
    threading.Thread(target=hotkey.listen, args=(a.on_key, lambda m: bus.note.emit("Push-to-talk is off", m)),
                     daemon=True, name="hotkey").start()
    threading.Thread(target=a.server.idle_loop, daemon=True, name="llm-idle").start()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
