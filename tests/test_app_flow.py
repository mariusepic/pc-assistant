"""App.handle with fakes: the full listen -> transcribe -> answer -> speak path, no Qt, no model.
Regression: Speaker.busy is a property; calling it killed the worker thread after every answer."""
import types

import numpy as np

from pc_assistant import app as appmod


class FakeSpeaker:
    voices = {"english": "x"}
    lang = "english"
    def __init__(self): self.spoken = []
    @property
    def busy(self) -> bool: return bool(self.spoken)
    def stop(self): pass
    def feed(self, d): self.spoken.append(d)
    def say(self, t): self.spoken.append(t)
    def flush(self): pass


def make_app(agent_run):
    a = object.__new__(appmod.Assistant)
    a.states = []
    a.set_state = a.states.append
    a.spk = FakeSpeaker()
    a.rec = types.SimpleNamespace(record=lambda **k: np.zeros(16000, np.float32))
    a.stt = types.SimpleNamespace(transcribe=lambda audio: ("tell me a poem", "english"))
    a.server = types.SimpleNamespace(ok=lambda: True)
    a.agent = types.SimpleNamespace(run=agent_run)
    sig = types.SimpleNamespace(emit=lambda *x: None)
    a.bus = types.SimpleNamespace(tip=sig, note=sig)
    return a


def test_answer_ends_in_speaking_state():
    def run(text, on_text, on_tool):
        on_text("Roses are red.")
        return "Roses are red.", []
    a = make_app(run)
    a.handle("ptt")
    assert a.states[-1] == "speaking"
    assert a.spk.spoken == ["Roses are red."]


def test_agent_error_returns_to_idle():
    def run(text, on_text, on_tool):
        raise RuntimeError("server gone")
    a = make_app(run)
    a.handle("ptt")
    assert a.states[-1] == "idle"
