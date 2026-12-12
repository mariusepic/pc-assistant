"""Shell, apps, volume, status, YouTube."""
from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path

from . import tool

READ_ONLY = ("uptime", "free", "df", "ls", "cat ", "date", "whoami", "uname", "lsblk", "sensors",
             "systemctl --user status", "systemctl status", "ps ", "ip a", "ip addr", "nproc",
             "wpctl status", "pactl info", "journalctl", "rocm-smi", "pacman -Q", "which ", "head ", "tail ")


def sh(cmd: str, timeout: int = 60) -> str:
    # Output to a temp file, not a pipe: "app &" children keep a pipe open and would hang us.
    with tempfile.TemporaryFile("w+") as f:
        try:
            p = subprocess.run(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                               text=True, timeout=timeout, start_new_session=True)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
        f.seek(0)
        out = f.read().strip()
    return f"exit {rc}\n{out[-4000:]}"


@tool("run_shell", "Run a bash command; returns exit code and output.",
      {"command": {"type": "string"}, "timeout": {"type": "integer", "description": "seconds, default 60"}},
      ["command"])
def run_shell(ctx, command: str, reason: str = "", timeout: int = 60) -> str:
    safe = command.strip().startswith(READ_ONLY) and not any(c in command for c in (";", "&&", "|", ">", "`", "$("))
    if not (ctx.cfg.auto or safe) and not ctx.confirm(command, reason):
        return "the user declined this command"
    return sh(command, timeout=max(1, min(int(timeout or 60), 600)))


SCRIPTS = Path(tempfile.gettempdir()) / "pc-assistant-scripts"


@tool("run_code", "Write and run a Python 3 or bash script for multi-step work (loops, files, parsing, "
      "math, D-Bus, web APIs). Prints are returned. Python has the standard library; use subprocess for commands.",
      {"language": {"type": "string", "enum": ["python", "bash"]}, "code": {"type": "string"},
       "timeout": {"type": "integer", "description": "seconds, default 120"}},
      ["code"])
def run_code(ctx, code: str, language: str = "python", timeout: int = 120) -> str:
    if not ctx.cfg.auto and not ctx.confirm(f"run this {language} script", code[:200]):
        return "the user declined this script"
    SCRIPTS.mkdir(exist_ok=True)
    lang = "bash" if (language or "").lower() in ("bash", "sh", "shell") else "python"
    f = SCRIPTS / f"{time.strftime('%Y%m%d-%H%M%S')}.{'sh' if lang == 'bash' else 'py'}"
    f.write_text(code)                     # kept for a while so a bad script can be looked at later
    cmd = f"bash {f}" if lang == "bash" else f"/usr/bin/python3 -I {f}"
    return sh(cmd, timeout=max(1, min(int(timeout or 120), 600)))


@tool("open", "Open a URL, file or folder, or start an app by command (firefox, dolphin, konsole...).",
      {"target": {"type": "string"}}, ["target"])
def open_(ctx, target: str) -> str:
    import os
    t = os.path.expanduser(target)
    is_path = os.path.exists(t)
    cmd = ["xdg-open", t] if (is_path or "://" in t or t.startswith("www.")) else ["setsid", "-f", *t.split()]
    if t.startswith("www."):
        cmd = ["xdg-open", "https://" + t]
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    time.sleep(1.5)
    return f"opened {target}"


@tool("set_volume", "Set speaker volume % (0-150) and/or mute.",
      {"percent": {"type": "integer"}, "mute": {"type": "boolean"}})
def set_volume(ctx, percent: int | None = None, mute: bool | None = None) -> str:
    if mute is not None:
        sh(f"wpctl set-mute @DEFAULT_AUDIO_SINK@ {1 if mute else 0}")
    if percent is not None:
        sh(f"wpctl set-volume -l 1.5 @DEFAULT_AUDIO_SINK@ {max(0, min(150, int(percent)))}%")
    return sh("wpctl get-volume @DEFAULT_AUDIO_SINK@")


@tool("system_status", "CPU load, RAM, disk, GPU load/temp/VRAM, uptime.")
def system_status(ctx) -> str:
    gpu = sh("cat /sys/class/drm/card*/device/gpu_busy_percent 2>/dev/null | head -1; "
             "cat /sys/class/drm/card*/device/hwmon/hwmon*/temp1_input 2>/dev/null | head -1; "
             "cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | sort -n | tail -1")
    return "\n".join([sh("uptime"), sh("free -h"), sh("df -h / /home"),
                      "gpu busy% / temp (milli-C) / vram bytes:\n" + gpu])


@tool("play_youtube", "Search YouTube and play the Nth result in the browser.",
      {"query": {"type": "string"}, "result": {"type": "integer", "description": "default 1"}},
      ["query"])
def play_youtube(ctx, query: str, result: int = 1) -> str:
    import yt_dlp
    n = max(1, min(int(result or 1), 10))
    with yt_dlp.YoutubeDL({"quiet": True, "extract_flat": True, "skip_download": True}) as y:
        info = y.extract_info(f"ytsearch{n}:{query}", download=False)
    entries = info.get("entries") or []
    if len(entries) < n:
        return f"no YouTube result for {query!r}"
    e = entries[n - 1]
    url = f"https://www.youtube.com/watch?v={e['id']}"
    subprocess.Popen(["xdg-open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    return f"playing: {e.get('title')} ({e.get('channel') or e.get('uploader') or ''}) {url}"


@tool("wait", "Wait for something to load, then return the active window.",
      {"seconds": {"type": "number"}}, ["seconds"])
def wait(ctx, seconds: float) -> str:
    end = time.time() + max(0.1, min(float(seconds), 30))
    while time.time() < end:
        ctx.check()
        time.sleep(0.1)
    from .desktop import observe
    return observe(ctx, f"waited {seconds}s", 0)
