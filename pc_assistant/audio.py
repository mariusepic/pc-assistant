"""Microphone recording (silence-stop or push-to-talk) and Whisper transcription.

Transcription goes to mojo-baro's POST /v1/audio/transcriptions when that route works (its
whisper-server sidecar, BARO_WHISPER_BIN/MODEL, must be installed), else to faster-whisper on the
CPU. stt_backend: "auto" (baro, fall back to local), "baro" or "local".
"""
from __future__ import annotations

import logging
import queue
import threading
import time

import numpy as np
import sounddevice as sd

from .native import audio_level

RATE = 16000
log = logging.getLogger("audio")


class Recorder:
    def __init__(self) -> None:
        self.stop = threading.Event()     # end now and keep the audio
        self.cancel = threading.Event()   # end now and drop it

    def reset(self) -> None:
        self.stop.clear()
        self.cancel.clear()

    def record(self, *, ptt: bool = False, max_s: float = 30.0, silence_s: float = 1.0,
               start_timeout: float = 8.0) -> np.ndarray | None:
        """ptt=True: record until stop/cancel (no silence cut-off, 120 s cap).
        Otherwise stop after `silence_s` of quiet following speech."""
        if not ptt:
            self.reset()
        q: queue.Queue = queue.Queue()
        blk = int(RATE * 0.03)
        with sd.InputStream(samplerate=RATE, channels=1, dtype="float32", blocksize=blk,
                            callback=lambda d, *_: q.put(d.copy())):
            def block() -> np.ndarray:
                try:
                    return q.get(timeout=2.0)
                except queue.Empty:         # device gone or PipeWire restarted: don't hang the worker
                    raise RuntimeError("the microphone stopped sending audio") from None
            first = [block() for _ in range(10)]
            floor = float(np.median([audio_level(b)[1] for b in first]))
            thresh = max(floor * 3.0, 0.004)
            chunks, spoke, quiet, t0 = list(first), False, 0.0, time.time()
            while True:
                d = block()
                chunks.append(d)
                if audio_level(d)[1] > thresh:
                    spoke, quiet = True, 0.0
                elif spoke:
                    quiet += 0.03
                el = time.time() - t0
                if self.stop.is_set() or self.cancel.is_set():
                    break
                if ptt:
                    if el > 120:
                        break
                    continue
                if (spoke and quiet >= silence_s) or el > max_s or (not spoke and el > start_timeout):
                    break
        if self.cancel.is_set():
            return None
        audio = np.concatenate(chunks).flatten()
        if ptt:   # keys held = the user was talking; Whisper's VAD removes silence
            return audio if len(audio) >= RATE * 0.3 and audio_level(audio)[0] > 0.002 else None
        return audio if spoke else None


def wav_bytes(audio: np.ndarray) -> bytes:
    import io
    import wave
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm)
    return buf.getvalue()


class BaroSTT:
    """Speech to text through mojo-baro's OpenAI-style /v1/audio/transcriptions route."""

    def __init__(self, url: str, language: str = "") -> None:
        from openai import OpenAI
        self.client = OpenAI(base_url=url, api_key="local-baro", timeout=45, max_retries=0)
        self.language = language or None
        self.down_until = 0.0

    def usable(self) -> bool:
        return time.time() >= self.down_until

    def transcribe(self, audio: np.ndarray) -> tuple[str, str]:
        try:
            r = self.client.audio.transcriptions.create(
                model="whisper", file=("speech.wav", wav_bytes(audio), "audio/wav"),
                response_format="verbose_json", language=self.language or "auto")   # baro defaults to "en"
        except Exception as e:
            # Qwen4 is started on demand, so a refused connection or a 503 while it loads is normal:
            # use local Whisper for now and try again soon. A missing route or sidecar backs off longer.
            code = getattr(e, "status_code", None)
            self.down_until = time.time() + (600 if code in (404, 501) else 20)
            raise
        text = (getattr(r, "text", "") or "").strip()
        return text, getattr(r, "language", None) or self.language or ""


class STT:
    """faster-whisper on the CPU, optionally behind mojo-baro (see the module docstring)."""

    def __init__(self, model: str = "small", threads: int = 8, language: str = "",
                 backend: str = "auto", baro_url: str = "") -> None:
        self.backend = backend
        self.baro = BaroSTT(baro_url, language) if backend in ("auto", "baro") and baro_url else None
        self.model = None
        self.language = language or None
        if backend != "baro":
            from faster_whisper import WhisperModel
            t = time.time()
            # CPU int8 keeps the GPU for the LLM.
            self.model = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=threads)
            log.info("whisper-%s loaded in %.1fs", model, time.time() - t)

    def transcribe(self, audio: np.ndarray) -> tuple[str, str]:
        if self.baro and self.baro.usable():
            try:
                t = time.time()
                out = self.baro.transcribe(audio)
                log.info("stt via mojo-baro in %.1fs", time.time() - t)
                return out
            except Exception as e:
                if self.model is None:
                    raise
                log.info("mojo-baro transcription unavailable (%s); using local whisper for now",
                         str(e)[:120])
        segs, info = self.model.transcribe(audio, language=self.language, beam_size=1,
                                           vad_filter=True, condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segs).strip(), info.language
