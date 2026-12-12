"""App.handle with fakes: the full listen -> transcribe -> answer -> speak path, no Qt, no model.
Regression: Speaker.busy is a property; calling it killed the worker thread after every answer."""
import json
import tempfile
import types
from pathlib import Path

import numpy as np

from pc_assistant import app as appmod
from pc_assistant.status import Status

STATUS_PATH = Path(tempfile.mkdtemp()) / "state.json"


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
    from pc_assistant.tools import Context
    a.ctx = Context(cfg=types.SimpleNamespace(auto=True))
    sig = types.SimpleNamespace(emit=lambda *x: None)
    a.bus = types.SimpleNamespace(tip=sig, note=sig)
    a.status = Status(STATUS_PATH)
    return a


def test_answer_ends_in_speaking_state():
    def run(text, on_text, on_tool):
        on_text("Roses are red.")
        return "Roses are red.", []
    a = make_app(run)
    a.handle("ptt")
    assert a.states[-1] == "speaking"
    assert a.spk.spoken == ["Roses are red."]
    st = json.loads(STATUS_PATH.read_text())          # what the panel widget shows
    assert st["heard"] == "tell me a poem" and st["answer"] == "Roses are red."
    assert st["history"][0]["heard"] == "tell me a poem"


def test_agent_error_returns_to_idle():
    def run(text, on_text, on_tool):
        raise RuntimeError("server gone")
    a = make_app(run)
    a.handle("ptt")
    assert a.states[-1] == "idle"


def test_run_code_runs_python_and_bash():
    from pc_assistant.tools import Context
    from pc_assistant.tools.system import run_code
    ctx = Context(cfg=types.SimpleNamespace(auto=True), screen=None)
    assert run_code(ctx, "print(6*7)") == "exit 0\n42"
    assert run_code(ctx, "echo hi; exit 3", language="bash") == "exit 3\nhi"
