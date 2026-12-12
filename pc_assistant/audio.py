"""Microphone recording (silence-stop or push-to-talk) and Whisper transcription."""
from __future__ import annotations

import logging
import queue
import threading
import time

import numpy as np
import sounddevice as sd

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
            first = [q.get() for _ in range(10)]
            floor = float(np.median([np.sqrt(np.mean(b ** 2)) for b in first]))
            thresh = max(floor * 3.0, 0.004)
            chunks, spoke, quiet, t0 = list(first), False, 0.0, time.time()
            while True:
                d = q.get()
                chunks.append(d)
                if np.sqrt(np.mean(d ** 2)) > thresh:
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
            return audio if len(audio) >= RATE * 0.3 and np.abs(audio).max() > 0.002 else None
        return audio if spoke else None


class STT:
    def __init__(self, model: str = "small", threads: int = 8, language: str = "") -> None:
        from faster_whisper import WhisperModel
        t = time.time()
        # CPU int8 keeps the GPU for the LLM.
        self.model = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=threads)
        self.language = language or None
        log.info("whisper-%s loaded in %.1fs", model, time.time() - t)

    def transcribe(self, audio: np.ndarray) -> tuple[str, str]:
        segs, info = self.model.transcribe(audio, language=self.language, beam_size=1,
                                           vad_filter=True, condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segs).strip(), info.language
