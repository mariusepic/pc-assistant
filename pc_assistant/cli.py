"""Terminal mode.

  pc-assistant                      talk by voice (Enter to start each turn)
  pc-assistant --text               type instead of talking
  pc-assistant -c "open firefox"    run one request and exit
  pc-assistant --tool read_screen   call one tool directly (no model), e.g. --tool click '{"text":"File"}'
  pc-assistant --config             print the effective settings
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys

from . import log as logsetup
from . import tools
from .config import Config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--command", help="run one request and exit")
    ap.add_argument("--text", action="store_true", help="keyboard input, no microphone")
    ap.add_argument("--quiet", action="store_true", help="no voice answers")
    ap.add_argument("--confirm", action="store_true", help="ask before running shell commands")
    ap.add_argument("--tool", nargs="+", metavar=("NAME", "JSON"), help="call one tool directly")
    ap.add_argument("--config", action="store_true", help="print settings and exit")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()

    cfg = Config.load()
    if a.confirm:
        cfg.auto = False
    if a.quiet:
        cfg.tts = False
    logsetup.setup("DEBUG" if a.verbose else os.environ.get("PCA_LOG", "WARNING"))
    if a.config:
        print(cfg.dump())
        return

    from .desktop.screen import Screen
    ctx = tools.Context(cfg=cfg, screen=Screen(cfg.ocr_min_score, cfg.screen_max_items, cfg.icons),
                        confirm=lambda cmd, why: input(f"run `{cmd}`? [y/N] ").strip().lower() in ("y", "yes"))

    if a.tool:
        args = json.loads(a.tool[1]) if len(a.tool) > 1 else {}
        print(tools.call(a.tool[0], args, ctx), flush=True)
        os._exit(0)

    from .llm import Agent, LLMServer
    server = LLMServer(cfg.llm_url, cfg.llm_unit, cfg.llm_idle_s)
    agent = Agent(server, ctx, cfg.max_steps)
    spk = None
    if cfg.tts:
        from .tts import Speaker
        spk = Speaker(cfg.voices_dir, cfg.tts_speed)
        spk.lang = cfg.language or "en"

    def ask(text: str) -> None:
        def on_text(d: str) -> None:
            print(d, end="", flush=True)
            spk and spk.feed(d)
        print("🤖 ", end="", flush=True)
        try:
            agent.run(text, on_text=on_text,
                      on_tool=lambda n, args: print(f"\n  🔧 {n} {json.dumps(args)[:160]}", flush=True))
        except KeyboardInterrupt:
            ctx.stop.set()
        print()
        if spk:
            spk.flush()
            spk.wait()

    if a.command:
        ask(a.command)
        os._exit(0)

    rec = stt = None
    if not a.text:
        from .audio import Recorder, STT
        rec, stt = Recorder(), STT(cfg.whisper_model, cfg.whisper_threads, cfg.language,
                                         cfg.stt_backend, cfg.llm_url)
    print("Ctrl+C or 'exit' to quit." + ("" if a.text else " Press Enter, then speak."))
    try:
        while True:
            if a.text:
                text = input("you> ").strip()
            else:
                input("[Enter to talk] ")
                print("listening…", flush=True)
                audio = rec.record()
                if audio is None:
                    continue
                text, lang = stt.transcribe(audio)
                if spk and lang in spk.voices:
                    spk.lang = lang
                print(f"you> {text}")
            if text.lower() in ("exit", "quit"):
                break
            if text:
                ask(text)
    except (KeyboardInterrupt, EOFError):
        print()
    if spk:
        spk.wait()
    logging.shutdown()
    os._exit(0)


if __name__ == "__main__":
    main()
