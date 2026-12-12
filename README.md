# PC Assistant 0.2

A voice assistant that can use your PC: it listens (Whisper), thinks (local Qwen4 on mojo-baro),
sees the screen (screenshot, OCR and the KWin window list), acts (virtual mouse and keyboard, shell)
and answers aloud (Piper). Everything runs locally.

## Use
- **Hold Left Ctrl + Left Shift**, speak, release. Other ways to start it: click the tray icon, or run `pc-assistant-talk`.
- **Esc** stops whatever it is doing (acting, thinking or speaking). The tray menu also has a **Stop** item.
- Tray icon colours: grey idle, red listening, orange thinking, orange-red with an arrow = controlling the PC,
  blue speaking, purple loading the model or error. A green ring means hands-free mode.
- A notification lists what it did (commands, clicks, keys) and their results.
- Qwen4 starts on the first request (about 10 s) and unloads after 10 minutes unused.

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
  app.py        tray service: states, push-to-talk, Esc stop, notifications
  cli.py        terminal mode and the direct tool runner
  config.py     settings: ~/.config/pc-assistant/config.toml, then PCA_<NAME> environment variables
  llm.py        on-demand start and unload of the model, the agent loop, shrinking old screen reads
  audio.py      microphone recording and Whisper
  tts.py        Piper voice, spoken sentence by sentence
  hotkey.py     reads the keyboards with evdev; ignores its own virtual keyboard
  desktop/
    screen.py   monitor layout, spectacle screenshot, RapidOCR -> numbered items with click points
    kwin.py     KWin scripts: list, focus, close, move and maximise windows; read the cursor position
    input.py    uinput virtual pointer (absolute, spans all monitors) and keyboard; Klipper paste for non-ASCII text
  tools/        tools the model can call (registry, system tools, desktop tools)
tests/          pytest: push-to-talk keys, key parsing, OCR item handling, agent helpers
legacy/         the old single-file version
```

## Settings (`~/.config/pc-assistant/config.toml`)
`llm_idle_s` (600), `max_steps` (30), `auto` (true = run without asking), `whisper_model` ("small"),
`language` ("" = detect), `tts`, `tts_speed`, `ocr_min_score` (0.5), `screen_max_items` (250), `type_delay_ms` (6).

## Service
- Started at login by `~/.config/autostart/pc-assistant.desktop`, which runs `pc-assistant-start`
  and then `systemctl --user restart pc-assistant`. The unit runs `python -m pc_assistant.app` inside `newgrp input`.
- Logs: `journalctl --user -u pc-assistant -f`.
- Tests: `uv run pytest`.

## Limits
- It sees the screen through text (OCR) and the window list, not as an image. Icons that have no text label
  can't be clicked by name; the model uses shortcuts, coordinates or shell commands for those.
  A true vision model does not fit in VRAM next to Qwen4.
- Reading the whole screen takes about 2.5–3 s on the CPU. A multi-step GUI task takes minutes, not seconds.
- `auto = true` runs every command and click without asking. Press Esc to stop it.

## Install
Needs: Arch/KDE Plasma 6 on Wayland, `uv`, `spectacle`, `kscreen-doctor`, `qdbus6`, an OpenAI-compatible
local model server (mojo-baro serving Qwen4 here), and the user in the `input` group (keyboard + /dev/uinput).
```
uv sync
deploy/get-voices.sh      # Piper voices (~120 MB)
deploy/install.sh         # launchers, systemd user unit, login autostart
pc-assistant-start
```
