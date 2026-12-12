# PC Assistant 0.4

A voice assistant that can use your PC: it listens (Whisper), thinks (local Qwen4 on mojo-baro),
sees the screen (screenshot, OCR and the KWin window list), acts (virtual mouse and keyboard, shell)
and answers aloud (Piper). Everything runs locally.

## Use
- **Hold Left Ctrl + Left Shift**, speak, release. Other ways to start it: click the tray icon, or run `pc-assistant-talk`.
- **Esc** stops whatever it is doing (transcribing, loading the model, running a shell command or script,
  acting, thinking or speaking); a stopped command's child processes are killed too. The tray menu also has a **Stop** item.
- Tray icon colours: grey idle, red listening, orange thinking, orange-red with an arrow = controlling the PC,
  blue speaking, purple loading the model or error. A green ring means hands-free mode.
- **Panel widget** (`plasmoid/`): shows live what it heard, the step it is running, and its answer;
  click it for the last 8 requests with their times, and Talk/Stop buttons. Middle-click starts listening.
- A notification lists what it did (commands, clicks, keys) and their results.
- Qwen4 starts on the first request (about 10 s) and unloads after 1 minute unused (Whisper on the GPU goes with it); the next push-to-talk loads it again.

How it works a task, fastest first: one shell command, then a generated Python/bash script
(`run_code`), then apps/URLs/shortcuts, and the screen (OCR, mouse, keyboard) only when nothing else
can do it. A simple command request takes about 3-6 s; reading the screen adds about 3 s per read
(6 s with icon detection, which the model asks for only when a button has no text). The system
prompt, tools and earlier rounds stay in mojo-baro's prompt cache, so each round re-reads only new text.

Example requests: "open Firefox and go to github.com", "what's on my right screen?",
"close the calculator", "type my address into this field", "turn the volume to 30",
"play lofi on YouTube", "how much disk space is left?".

## Terminal
```
pc-assistant                    # voice, press Enter for each turn
pc-assistant --text             # type requests instead
pc-assistant -c "open kcalc"    # run one request and exit
pc-assistant --tool read_screen # call a tool directly, no model
pc-assistant --tool click '{"text":"File"}'
pc-assistant --config           # show the settings in effect
```

## Layout
```
pc_assistant/
  app.py        tray service: states, push-to-talk, Esc stop (also SIGUSR2), notifications
  status.py     live state file for the panel widget: $XDG_RUNTIME_DIR/pc-assistant/state.json
  cli.py        terminal mode and the direct tool runner
  config.py     settings: ~/.config/pc-assistant/config.toml, then PCA_<NAME> environment variables
  llm.py        on-demand start and unload of the model, the agent loop, shrinking old screen reads
  audio.py      microphone recording; Whisper on mojo-baro (/v1/audio/transcriptions), local faster-whisper fallback
  native.py     Mojo fast paths (image resize, YOLO decode, NMS, audio level) with numpy fallbacks
  tts.py        Piper voice, spoken sentence by sentence
  hotkey.py     reads the keyboards with evdev; ignores its own virtual keyboard
  desktop/
    screen.py   active window (or monitor/all) -> RapidOCR + icons -> numbered items that keep their numbers;
                recognised text boxes are cached, so re-reading a window that barely changed takes ~0.6 s
    vision.py   OmniParser v2 ONNX: icon detector + Florence-2 captions (cached, time-budgeted)
    kwin.py     KWin scripts: list, focus, close, move and maximise windows; read the cursor position
    input.py    uinput virtual pointer (absolute, spans all monitors) and keyboard; Klipper paste for non-ASCII text
  tools/        tools the model can call (registry, system tools, desktop tools)
plasmoid/       Plasma 6 panel widget (org.pcassistant.status)
native/         pca_native.mojo + build.sh -> pc_assistant/_pca_native.so (optional, Mojo 1.2)
tests/          pytest: push-to-talk keys, key parsing, OCR item handling, agent helpers
legacy/         the old single-file version
```

## Settings (`~/.config/pc-assistant/config.toml`)
`llm_idle_s` (60: stop Qwen4, and with it the Whisper GPU server, after 60 s unused), `max_steps` (30), `auto` (true = run without asking), `whisper_model` ("small"),
`language` ("en"; "" = detect), `tts`, `tts_speed`, `ocr_min_score` (0.5), `screen_max_items` (250), `type_delay_ms` (6),
`stt_backend` ("auto" = mojo-baro first, then local; "baro"; "local"), `icons` (true = detect and caption icons),
`observe` (true = every action returns a fresh read of the active window), `think` (false; Qwen thinking, slower).

## Service
- Started at login by `~/.config/autostart/pc-assistant.desktop`, which runs `pc-assistant-start`
  and then `systemctl --user restart pc-assistant`. The unit runs `python -m pc_assistant.app` inside `newgrp input`.
- Logs: `journalctl --user -u pc-assistant -f`.
- Tests: `uv run pytest`.

## Limits
- It sees the screen as text: OCR plus short icon captions from a small CPU model, not as an image.
  Qwen4 has no vision projector, and a vision LLM does not fit in VRAM next to it.
- Reading the active window takes about 4–6 s on the CPU (the whole 3-monitor desktop about 30 s).
  An agent step takes about 4–8 s. Click-by-click GUI work is the weakest part: Qwen4-A3B often picks the
  wrong button, so typing and shortcuts are preferred.
- Speech goes to mojo-baro's `/v1/audio/transcriptions` (about 0.2 s warm on the GPU) when a whisper.cpp `whisper-server` and model are
  installed (`BARO_WHISPER_BIN`, `BARO_WHISPER_MODEL`); otherwise local faster-whisper is used.
- `auto = true` runs every command and click without asking. Press Esc to stop it.

## Install
Needs: Arch/KDE Plasma 6 on Wayland, `uv`, `spectacle`, `kscreen-doctor`, `qdbus6`, an OpenAI-compatible
local model server (mojo-baro serving Qwen4 here), and the user in the `input` group (keyboard + /dev/uinput).
```
uv sync
native/build.sh           # optional: Mojo fast paths (needs Mojo 1.2; numpy is used without it)
# optional icon vision: OmniParser v2 ONNX in ~/Models/OmniParser-onnx (or PCA_VISION_DIR):
#   icon_detect/onnx/model.onnx, icon_caption/onnx/{vision_encoder,embed_tokens,encoder_model,decoder_model_merged}.onnx
deploy/get-voices.sh      # Piper voices (~120 MB)
deploy/install.sh         # launchers, systemd user unit, login autostart, panel widget package
pc-assistant-start
```
