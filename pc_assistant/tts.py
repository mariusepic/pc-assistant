"""Piper text-to-speech: sentences are spoken in a background thread as they stream in."""
from __future__ import annotations

import logging
import queue
import re
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd

log = logging.getLogger("tts")
VOICE_FOR = {"en": "en_US-lessac-medium", "ro": "ro_RO-mihai-medium"}
_SENTENCE_END = re.compile(r"[.!?;\n]\s")


def clean_for_speech(t: str) -> str:
    t = re.sub(r"```.*?```", " ", t, flags=re.S)       # never read code blocks aloud
    t = re.sub(r"`([^`]*)`", r"\1", t)
    t = re.sub(r"https?://\S+", "link", t)
    return re.sub(r"[*_#>|~]+", " ", t).strip()


class Speaker:
    def __init__(self, voices_dir: str, speed: float = 1.0, language: str = "") -> None:
        from piper_tts import PiperVoice, SynthesisConfig
        d = Path(voices_dir)
        wanted = {language: VOICE_FOR[language]} if language in VOICE_FOR else VOICE_FOR
        self.voices = {k: PiperVoice.load(str(d / f"{v}.onnx"))
                       for k, v in wanted.items() if (d / f"{v}.onnx").exists()}
        if not self.voices:
            raise RuntimeError(f"no Piper voices in {d}")
        self.cfg = SynthesisConfig(length_scale=1.0 / speed)
        self.lang = language or "en"
        self._q: queue.Queue = queue.Queue()        # sentences to synthesize
        self._play: queue.Queue = queue.Queue()     # synthesized audio, played in order
        self._gen = 0          # bumps on stop(): queued sentences of an old answer are dropped
        self._lock = threading.Lock()
        self.pending = 0
        self.buf = ""
        threading.Thread(target=self._synth, daemon=True, name="tts-synth").start()
        threading.Thread(target=self._player, daemon=True, name="tts-play").start()

    def _done(self) -> None:
        with self._lock:
            self.pending -= 1

    def _synth(self) -> None:
        """Synthesize the next sentence while the current one plays: no gap between sentences."""
        while True:
            gen, lang, text = self._q.get()
            audio, rate = None, 0
            try:
                if gen == self._gen:
                    v = self.voices.get(lang) or next(iter(self.voices.values()))
                    chunks = [c.audio_int16_array for c in v.synthesize(text, self.cfg)]
                    if chunks:
                        audio, rate = np.concatenate(chunks), v.config.sample_rate
            except Exception:
                log.exception("speech synthesis failed")
            self._play.put((gen, audio, rate))         # always, so pending is counted down once

    def _player(self) -> None:
        while True:
            gen, audio, rate = self._play.get()
            try:
                if gen == self._gen and audio is not None:
                    sd.play(audio, rate)
                    sd.wait()
            except Exception:
                log.exception("speech playback failed")
            finally:
                self._done()

    def say(self, text: str) -> None:
        t = clean_for_speech(text)
        if t:
            with self._lock:
                self.pending += 1
            self._q.put((self._gen, self.lang, t))

    def feed(self, delta: str) -> None:
        """Add streamed text; speak each finished sentence at once (skip tiny pieces like '1. ')."""
        self.buf += delta
        while True:
            m = next((m for m in _SENTENCE_END.finditer(self.buf)
                      if m.end() >= 12 or "\n" in m.group()), None)
            if not m:
                break
            self.say(self.buf[:m.end()])
            self.buf = self.buf[m.end():]

    def flush(self) -> None:
        self.say(self.buf)
        self.buf = ""

    def stop(self) -> None:
        self._gen += 1
        self.buf = ""
        sd.stop()

    @property
    def busy(self) -> bool:
        return self.pending > 0

    def wait(self) -> None:
        while self.pending > 0:
            time.sleep(0.05)
