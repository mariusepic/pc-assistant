"""pc-assistant: a local voice assistant that can see and use the desktop.

Speech in (faster-whisper, CPU) -> Qwen4 on mojo-baro (GPU, loaded on demand) -> tools
(shell, apps, screen OCR, virtual mouse and keyboard, KWin windows) -> Piper voice.
"""
__version__ = "0.2.0"
