"""Regressions for the review fixes: stoppable shell, Esc during transcription and model load,
the OCR recognition cache, and gap-free speech queueing."""
import threading
import time
import types

import numpy as np
import pytest

from pc_assistant.tools import Context, Stopped
from pc_assistant.tools.system import sh


def test_sh_timeout_kills_the_whole_group(tmp_path):
    marker = tmp_path / "child-alive"
    t = time.time()
    out = sh(f"(sleep 3; touch {marker}) & sleep 30", timeout=1)
    assert out.startswith("exit timeout") and time.time() - t < 4
    time.sleep(3.5)
    assert not marker.exists(), "background child survived the timeout"


def test_sh_stops_on_esc():
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()
    t = time.time()
    with pytest.raises(Stopped):
        sh("sleep 30", timeout=60, stop=stop)
    assert time.time() - t < 2


def test_sh_survives_binary_output():
    assert sh("printf '\\xff\\xfeok'").startswith("exit 0")


def test_ensure_gives_up_on_esc(monkeypatch):
    from pc_assistant.llm import LLMServer
    srv = LLMServer("http://127.0.0.1:9/v1", "no-such-unit", 60)
    monkeypatch.setattr(srv, "kick", lambda: None)
    monkeypatch.setattr(srv, "ok", lambda: False)
    monkeypatch.setattr(srv, "_systemctl", lambda *a: 1)
    ctx = Context(cfg=None)
    ctx.stop.set()
    with pytest.raises(Stopped):
        srv.ensure(timeout=5, check=ctx.check)


def test_esc_during_transcription_skips_the_model():
    from tests.test_app_flow import make_app
    called = []
    a = make_app(lambda *x, **k: called.append(1))
    def stt(audio):
        a.ctx.stop.set()                    # Esc pressed while Whisper runs
        return "open firefox", "en"
    a.stt = types.SimpleNamespace(transcribe=stt)
    a.handle("ptt")
    assert not called and a.states[-1] == "idle"


def test_ocr_cache_returns_identical_results():
    from PIL import Image, ImageDraw, ImageFont
    from pc_assistant.desktop.screen import Screen
    img = Image.new("RGB", (900, 300), "white")
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=28)
    for i, w in enumerate(["File Edit View", "Settings Help", "Open the door"]):
        d.text((30, 30 + 80 * i), w, fill="black", font=font)
    a = np.asarray(img)
    s = Screen()
    ref, _ = s._engine()(a, use_cls=False)
    first = [r for r in s.ocr(a) if r[2] >= 0.5]
    h = s._read.hits
    second = [r for r in s.ocr(a) if r[2] >= 0.5]
    assert [r[1] for r in first] == [r[1] for r in ref] and first == second
    assert s._read.hits > h                 # the second read came from the cache
    assert "Settings Help" in [r[1] for r in first]


def test_speech_synthesizes_ahead_while_playing(monkeypatch):
    """The second sentence is synthesized while the first plays; pending ends at 0."""
    from pc_assistant import tts
    events = []
    class Voice:
        config = types.SimpleNamespace(sample_rate=22050)
        def synthesize(self, text, cfg):
            events.append(("synth", text))
            return [types.SimpleNamespace(audio_int16_array=np.zeros(10, np.int16))]
    monkeypatch.setattr(tts.sd, "play", lambda a, r: events.append(("play-start", None)))
    monkeypatch.setattr(tts.sd, "wait", lambda: time.sleep(0.2))
    sp = object.__new__(tts.Speaker)
    sp.voices, sp.cfg, sp.lang = {"en": Voice()}, None, "en"
    import queue
    sp._q, sp._play, sp._gen, sp._lock, sp.pending, sp.buf = queue.Queue(), queue.Queue(), 0, threading.Lock(), 0, ""
    threading.Thread(target=sp._synth, daemon=True).start()
    threading.Thread(target=sp._player, daemon=True).start()
    sp.say("One sentence.")
    sp.say("Two sentences.")
    time.sleep(0.1)                         # first one is playing now
    assert ("synth", "Two sentences.") in events
    sp.wait()
    assert sp.pending == 0
