#!/usr/bin/env python3
"""Background voice assistant with a tray icon and a global Left Ctrl + Left Shift hotkey.

Push-to-talk: hold Left Ctrl + Left Shift, speak, release to send.
  Holding them while she speaks interrupts her. Ctrl+Shift+<key> shortcuts are ignored.
Tray: left click = same as the hotkey; menu = hands-free, stop, reset, quit.
Fallback trigger without the hotkey: `pc-assistant-talk` (sends SIGUSR1); bind it in KDE Shortcuts.
Hands-free mode: keeps listening; every sentence you say is sent (no hotkey needed).
"""
import json, os, queue, re, select, signal, subprocess, sys, threading, time

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from openai import OpenAI
from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap, QPen
from PyQt6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import assistant as A  # noqa: E402

COLORS = {"loading": "#8e24aa", "idle": "#9e9e9e", "listening": "#e53935",
          "working": "#fb8c00", "speaking": "#1e88e5", "error": "#6a1b9a"}
LABEL = {"loading": "Loading Qwen4…", "idle": "Idle — hold Ctrl+Shift to talk", "listening": "Listening…",
         "working": "Working…", "speaking": "Speaking…", "error": "Error"}


class Bus(QObject):
    state = pyqtSignal(str)
    note = pyqtSignal(str, str)      # title, body -> desktop notification
    tip = pyqtSignal(str)


bus = None
events = queue.Queue()              # "talk"
stop_rec = threading.Event()        # ends the current recording early (send it)
cancel_rec = threading.Event()      # ends it and throws it away
PTT_ON = threading.Event()          # push-to-talk keys are held
AUTO = os.environ.get("PCA_AUTO", "1") != "0"   # run commands without asking (PCA_AUTO=0 to confirm by voice)
handsfree = threading.Event()
STATE = {"now": "loading", "last": ""}


def set_state(s):
    if STATE["now"] != s:
        print(f"state: {s}", flush=True)
    STATE["now"] = s
    bus.state.emit(s)


# ---------- audio in with early stop ----------

def record(max_s=30.0, silence_s=1.0, start_timeout=8.0, ptt=False):
    """ptt=True: record until the keys are released (stop_rec), no silence cut-off."""
    q = queue.Queue()
    blk = int(A.RATE * 0.03)
    if not ptt:
        stop_rec.clear(); cancel_rec.clear()
    with sd.InputStream(samplerate=A.RATE, channels=1, dtype="float32", blocksize=blk,
                        callback=lambda d, *_: q.put(d.copy())):
        floor = np.median([np.sqrt(np.mean(q.get() ** 2)) for _ in range(10)])
        thresh = max(floor * 3.0, 0.004)
        chunks, spoke, quiet, t0 = [], False, 0.0, time.time()
        while True:
            d = q.get()
            chunks.append(d)
            if np.sqrt(np.mean(d ** 2)) > thresh:
                spoke, quiet = True, 0.0
            elif spoke:
                quiet += 0.03
            el = time.time() - t0
            if stop_rec.is_set() or cancel_rec.is_set():
                break
            if ptt:
                if el > 120:
                    break
                continue
            if (spoke and quiet >= silence_s) or el > max_s or (not spoke and el > start_timeout):
                break
    if cancel_rec.is_set():
        return None
    audio = np.concatenate(chunks).flatten()
    if ptt:   # keys held = you were talking; Whisper's VAD drops pure silence
        return audio if len(audio) >= A.RATE * 0.3 and np.abs(audio).max() > 0.002 else None
    return audio if spoke else None


def voice_confirm(command, reason):
    """Spoken yes/no. No keyboard here: silence means no."""
    spk = A.VOICE["speaker"]
    what = command if len(command) <= 40 else (reason or "this command")
    bus.note.emit("Confirm command", f"{command}\nSay yes or no.")
    if spk:
        set_state("speaking")
        spk.say(f"Should I run {what}? Say yes or no.")
        spk.wait()
    set_state("listening")
    audio = record(start_timeout=6.0)
    set_state("working")
    if audio is None:
        if spk:
            spk.say("I heard nothing, so I cancelled it.")
        return False
    heard, _ = A.transcribe(A.VOICE["stt"], audio, A.VOICE["lang"])
    h = heard.lower().strip(" .!?,")
    ok = any(re.search(rf"\b{re.escape(w)}\b", h) for w in A.YES) and \
        not re.search(r"\b(no|nope|don't|stop|cancel|nu)\b", h)
    print(f"confirm {command!r}: heard {heard!r} -> {ok}", flush=True)
    if spk:
        spk.say("Okay." if ok else "Cancelled.")
    return ok


A.confirm = voice_confirm   # tool_run_shell looks this up at call time


# ---------- Qwen4 on demand: start on use, stop after IDLE_S unused ----------

LLM_UNIT = "baro-qwen4.service"
IDLE_S = int(os.environ.get("PCA_LLM_IDLE", "600"))
HEALTH = A.BASE_URL.rsplit("/v1", 1)[0] + "/health"
LLM = {"last_used": time.time(), "model_id": None}


def llm_health():
    import urllib.request
    try:
        with urllib.request.urlopen(HEALTH, timeout=2) as r:
            return json.loads(r.read())
    except Exception:
        return None


def llm_kick():
    """Start the Qwen4 unit without waiting (called the moment the hotkey is pressed)."""
    LLM["last_used"] = time.time()
    if subprocess.run(["systemctl", "--user", "is-active", "-q", LLM_UNIT]).returncode != 0:
        print("llm: starting Qwen4", flush=True)
        subprocess.run(["systemctl", "--user", "reset-failed", LLM_UNIT], stderr=subprocess.DEVNULL)
        subprocess.run(["systemctl", "--user", "start", "--no-block", LLM_UNIT])


def llm_ready(client, timeout=240):
    """Make sure Qwen4 answers; start it if needed. Returns the model id or raises."""
    llm_kick()
    t0 = time.time()
    while time.time() - t0 < timeout:
        h = llm_health()
        if h and h.get("status") == "ok":
            if not LLM["model_id"]:
                LLM["model_id"] = next(m.id for m in client.models.list().data if "bge" not in m.id)
            LLM["last_used"] = time.time()
            if time.time() - t0 > 1:
                print(f"llm: ready after {time.time()-t0:.0f}s", flush=True)
            return LLM["model_id"]
        if time.time() - t0 > 10 and \
                subprocess.run(["systemctl", "--user", "is-failed", "-q", LLM_UNIT]).returncode == 0:
            raise RuntimeError("baro-qwen4 failed to start (journalctl --user -u baro-qwen4)")
        time.sleep(0.5)
    raise RuntimeError("Qwen4 did not become ready in time")


def llm_idle_thread():
    """Unload Qwen4 from the GPU after IDLE_S with no requests (ours or anyone else's)."""
    while True:
        time.sleep(10)
        h = llm_health()
        if h is None:
            continue
        busy = h.get("engine_state") not in (None, "idle") or h.get("queue") or \
            any(e.get("state") != "idle" for e in h.get("engines") or []) or \
            (h.get("agent") or {}).get("sessions")
        if busy or STATE["now"] in ("listening", "working"):
            LLM["last_used"] = time.time()
        elif time.time() - LLM["last_used"] > IDLE_S:
            print(f"llm: idle {IDLE_S // 60} min, stopping Qwen4 to free VRAM", flush=True)
            subprocess.run(["systemctl", "--user", "stop", LLM_UNIT])
            subprocess.run(["systemctl", "--user", "reset-failed", LLM_UNIT], stderr=subprocess.DEVNULL)
            LLM["last_used"] = time.time()


# ---------- worker: listen -> think -> speak ----------

def worker(client):
    stt, spk = A.VOICE["stt"], A.VOICE["speaker"]
    messages = [{"role": "system", "content": A.SYSTEM}]
    while True:
        try:
            ev = events.get(timeout=0.2)
        except queue.Empty:
            ev = None
            if spk and spk.pending == 0 and STATE["now"] == "speaking":
                set_state("idle")
            if handsfree.is_set() and STATE["now"] == "idle":
                ev = "talk"            # hands-free: listen again once quiet
        if ev == "reset":
            messages = messages[:1]
            continue
        if ev not in ("talk", "ptt"):
            continue
        if ev == "ptt" and not PTT_ON.is_set() and not stop_rec.is_set():
            continue                    # keys already released and cancelled

        if spk:
            spk.stop()
        set_state("listening")
        audio = record(ptt=True) if ev == "ptt" else \
            record(start_timeout=30.0 if handsfree.is_set() else 8.0)
        if audio is None:
            set_state("idle")
            continue
        set_state("working")
        text, lang = A.transcribe(stt, audio, A.VOICE["lang"])
        if len(text) < 2:
            set_state("idle")
            continue
        if spk and lang in spk.voices:
            spk.lang = lang
        print(f"you: {text}", flush=True)
        messages.append({"role": "user", "content": text})
        start = len(messages)
        try:
            if not (llm_health() or {}).get("status") == "ok":
                set_state("loading")
                bus.tip.emit(f"You: {text}\n(loading Qwen4…)")
            model_id = llm_ready(client)
            set_state("working")
            ans = A.chat(client, model_id, messages, auto=AUTO, speaker=spk)
            LLM["last_used"] = time.time()
        except Exception as e:
            print(f"LLM error: {e}", flush=True)
            messages.pop()
            bus.note.emit("Assistant error", str(e)[:200])
            set_state("error")
            time.sleep(2)
            set_state("idle")
            continue
        print(f"\n", flush=True)
        bus.tip.emit(f"You: {text}\nAssistant: {ans[:300]}")
        bus.note.emit(f"🗣 {text[:80]}", results(ans, messages[start:]))
        if len(messages) > 41:          # keep the context small and fast
            messages = messages[:1] + messages[-30:]
        set_state("speaking" if spk and spk.pending else "idle")


def results(ans, turn):
    """Notification body: the answer, then each command run and the start of its output."""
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
            what = args.get("command") or args.get("target") or args.get("query") or f.get("name", "")
            body = "\n".join(m["content"].splitlines()[1:6]) if m["content"].startswith("exit") else m["content"][:300]
            out.append(f"$ {what}\n{body}".strip())
    return "\n\n".join(x for x in out if x)[:1200]


def trigger():
    """Hotkey / tray click."""
    s = STATE["now"]
    if s == "listening":
        stop_rec.set()
    elif s == "speaking":
        A.VOICE["speaker"].stop()
        events.put("talk")
    elif s == "idle" or s == "error":
        threading.Thread(target=llm_kick, daemon=True).start()
        events.put("talk")
    # working/loading: ignore


# ---------- global hotkey: Left Ctrl + Left Shift (evdev) ----------

class PTT:
    """Push-to-talk on Left Ctrl + Left Shift.
    Hold both (nothing else) for HOLD s -> "start"; release either -> "stop" (send).
    Any other key while held -> "cancel" (it was a shortcut like Ctrl+Shift+T)."""
    HOLD = 0.2

    def __init__(self, ctrl, shift):
        self.ctrl, self.shift = ctrl, shift
        self.down, self.since, self.other, self.active = set(), None, False, False

    def key(self, code, value, now):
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

    def tick(self, now):
        if self.since is not None and not self.active and now - self.since >= self.HOLD:
            self.since, self.active = None, True
            return "start"
        return None


def hotkey_thread():
    import evdev
    from evdev import ecodes as E
    ptt = PTT(E.KEY_LEFTCTRL, E.KEY_LEFTSHIFT)
    devs, last_scan, warned = {}, 0.0, False
    while True:
        if time.time() - last_scan > 5:         # pick up new / replugged keyboards
            last_scan = time.time()
            known = {d.path for d in devs.values()}
            for path in sorted(set(f"/dev/input/{n}" for n in os.listdir("/dev/input")
                                   if n.startswith("event")) - known):
                try:
                    d = evdev.InputDevice(path)
                    keys = d.capabilities().get(E.EV_KEY, [])
                    if E.KEY_A in keys and E.KEY_LEFTCTRL in keys:
                        devs[d.fd] = d
                    else:
                        d.close()
                except PermissionError:
                    if not warned:
                        warned = True
                        print("hotkey: no access to /dev/input (user not in 'input' group yet; "
                              "log out and in). Use the tray icon meanwhile.", flush=True)
                        bus.note.emit("Ctrl+Shift push-to-talk is off",
                                      "No access to the keyboards yet: log out and back in. "
                                      "Click the tray icon to talk meanwhile.")
                except OSError:
                    pass
            if devs and not getattr(hotkey_thread, "said", False):
                hotkey_thread.said = True
                print(f"hotkey: push-to-talk on {len(devs)} keyboard(s): "
                      + ", ".join(sorted({d.name for d in devs.values()})), flush=True)
        if not devs:
            time.sleep(1)
            continue
        r, _, _ = select.select(list(devs), [], [], 0.05)
        acts = []
        for fd in r:
            try:
                evs = list(devs[fd].read())
            except OSError:                      # unplugged
                devs.pop(fd, None)
                continue
            for e in evs:
                if e.type == E.EV_KEY:
                    acts.append(ptt.key(e.code, e.value, time.time()))
        acts.append(ptt.tick(time.time()))
        for a in acts:
            if a:
                ptt_action(a)


def ptt_action(a):
    print(f"ptt: {a}", flush=True)
    if a == "start":
        threading.Thread(target=llm_kick, daemon=True).start()
        if STATE["now"] in ("idle", "speaking", "error"):
            stop_rec.clear(); cancel_rec.clear()
            PTT_ON.set()
            events.put("ptt")
    elif PTT_ON.is_set():
        PTT_ON.clear()
        (cancel_rec if a == "cancel" else stop_rec).set()


def trigger_from_thread():
    bus_trigger.fire.emit()


class Trigger(QObject):
    fire = pyqtSignal()


bus_trigger = None


# ---------- tray ----------

def make_icon(state):
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    c = QColor(COLORS[state])
    p.setBrush(c)
    p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(4, 4, 56, 56)
    # microphone glyph
    p.setBrush(QColor("white"))
    p.drawRoundedRect(24, 12, 16, 26, 8, 8)
    pen = QPen(QColor("white"), 4)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawArc(16, 18, 32, 28, 180 * 16, 180 * 16)
    p.drawLine(32, 46, 32, 53)
    if handsfree.is_set():                       # green ring = hands-free on
        p.setPen(QPen(QColor("#43a047"), 5))
        p.drawEllipse(3, 3, 58, 58)
    p.end()
    return QIcon(pm)


def main():
    global bus, bus_trigger
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("PC Assistant")
    app.setDesktopFileName("pc-assistant")
    bus, bus_trigger = Bus(), Trigger()

    tray = QSystemTrayIcon(make_icon("loading"))
    tray.setToolTip("PC Assistant: loading…")
    menu = QMenu()
    status_act = QAction("Loading…"); status_act.setEnabled(False)
    talk_act = QAction("Talk (or hold Ctrl+Shift)")
    hf_act = QAction("Hands-free (always listening)"); hf_act.setCheckable(True)
    stop_act = QAction("Stop speaking")
    reset_act = QAction("New conversation")
    quit_act = QAction("Quit")
    for a in (status_act, None, talk_act, hf_act, stop_act, reset_act, None, quit_act):
        menu.addSeparator() if a is None else menu.addAction(a)
    tray.setContextMenu(menu)
    tray.show()

    def on_state(s):
        tray.setIcon(make_icon(s))
        status_act.setText(LABEL[s])
        tray.setToolTip(f"PC Assistant: {LABEL[s]}" + (" (hands-free)" if handsfree.is_set() else "")
                        + (f"\n\n{STATE['last']}" if STATE["last"] else ""))

    def on_tip(t):
        STATE["last"] = t
        on_state(STATE["now"])

    def on_hf(checked):
        handsfree.set() if checked else handsfree.clear()
        if not checked and STATE["now"] == "listening":
            stop_rec.set()
        on_state(STATE["now"])

    def on_stop():
        sp = A.VOICE["speaker"]
        if sp:
            sp.stop()
        if STATE["now"] == "speaking":
            set_state("idle")

    def on_quit():
        tray.hide()
        os._exit(0)                     # skip onnxruntime/PortAudio teardown abort

    bus.state.connect(on_state)
    bus.tip.connect(on_tip)
    bus.note.connect(lambda t, b: tray.showMessage(t, b, make_icon(STATE["now"]), 6000))
    bus_trigger.fire.connect(trigger)
    talk_act.triggered.connect(trigger)
    hf_act.toggled.connect(on_hf)
    stop_act.triggered.connect(on_stop)
    reset_act.triggered.connect(lambda: events.put("reset"))
    quit_act.triggered.connect(on_quit)
    tray.activated.connect(lambda r: trigger() if r == QSystemTrayIcon.ActivationReason.Trigger else None)

    # SIGUSR1 = talk (pc-assistant-talk), SIGTERM = quit; the timer lets Python see signals
    signal.signal(signal.SIGUSR1, lambda *_: QTimer.singleShot(0, trigger))
    signal.signal(signal.SIGTERM, lambda *_: on_quit())
    tick = QTimer(); tick.start(200); tick.timeout.connect(lambda: None)

    def load():
        client = OpenAI(base_url=A.BASE_URL, api_key="local-baro", timeout=600)
        stt = WhisperModel(os.environ.get("WHISPER_MODEL", "small"), device="cpu",
                           compute_type="int8", cpu_threads=8)
        spk = None if os.environ.get("PCA_QUIET") else A.Speaker(float(os.environ.get("PCA_SPEED", "1.0")))
        lang = os.environ.get("PCA_LANG") or None
        if spk:
            spk.lang = lang or "en"
        A.VOICE.update(stt=stt, speaker=spk, lang=lang)
        print("ready (Qwen4 loads on first use)", flush=True)
        set_state("idle")
        worker(client)

    threading.Thread(target=load, daemon=True).start()
    threading.Thread(target=hotkey_thread, daemon=True).start()
    threading.Thread(target=llm_idle_thread, daemon=True).start()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
