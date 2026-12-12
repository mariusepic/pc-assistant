"""Settings: defaults < ~/.config/pc-assistant/config.toml < environment (PCA_*)."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

CONFIG_PATH = Path(os.environ.get("PCA_CONFIG", "~/.config/pc-assistant/config.toml")).expanduser()
PROJECT_DIR = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    # LLM (mojo-baro, OpenAI API)
    llm_url: str = "http://127.0.0.1:8080/v1"
    llm_unit: str = "baro-qwen4.service"     # systemd --user unit started on demand
    think: bool = False                       # Qwen thinking: smarter GUI steps, slower
    llm_idle_s: int = 60                      # free the GPU (Qwen4 + Whisper) after this long unused
    max_steps: int = 30                       # tool rounds per request
    auto: bool = True                         # run commands without asking
    # speech in
    whisper_model: str = "small"
    whisper_threads: int = 8
    stt_backend: str = "auto"                 # auto (mojo-baro, else local), baro, local
    language: str = "en"                      # speech-to-text language; "" = detect (also sets the voice)
    # speech out
    tts: bool = True
    tts_speed: float = 1.0
    voices_dir: str = str(PROJECT_DIR / "voices")
    # desktop control
    ocr_min_score: float = 0.5
    screen_max_items: int = 250
    icons: bool = True                        # OmniParser icon detection + captions (if installed)
    observe: bool = True                      # actions return a read of the active window
    type_delay_ms: int = 6

    @classmethod
    def load(cls) -> "Config":
        cfg = cls()
        if CONFIG_PATH.exists():
            data = tomllib.loads(CONFIG_PATH.read_text())
            for f in fields(cls):
                if f.name in data:
                    setattr(cfg, f.name, type(getattr(cfg, f.name))(data[f.name]))
        for f in fields(cls):
            env = os.environ.get(f"PCA_{f.name.upper()}")
            if env is not None:
                cur = getattr(cfg, f.name)
                val = env.lower() in ("1", "true", "yes", "on") if isinstance(cur, bool) else type(cur)(env)
                setattr(cfg, f.name, val)
        # backwards-compatible names used by the first version
        if os.environ.get("PCA_LLM_IDLE"):
            cfg.llm_idle_s = int(os.environ["PCA_LLM_IDLE"])
        if os.environ.get("WHISPER_MODEL"):
            cfg.whisper_model = os.environ["WHISPER_MODEL"]
        return cfg

    def dump(self) -> str:
        out = []
        for f in fields(self):
            v = getattr(self, f.name)
            out.append(f"{f.name} = " + (str(v).lower() if isinstance(v, bool) else
                                          repr(v) if isinstance(v, str) else str(v)))
        return "\n".join(out) + "\n"
