"""Shell, apps, volume, status, YouTube."""
from __future__ import annotations

import subprocess
import tempfile
import time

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


@tool("run_shell", "Run a bash command and return its output. Prefer this over GUI clicking when a "
      "command can do the job. Start GUI apps in the background (append ' &').",
      {"command": {"type": "string"}, "reason": {"type": "string", "description": "one line: why"},
       "timeout": {"type": "integer", "description": "seconds, default 60"}}, ["command"])
def run_shell(ctx, command: str, reason: str = "", timeout: int = 60) -> str:
    safe = command.strip().startswith(READ_ONLY) and not any(c in command for c in (";", "&&", "|", ">", "`", "$("))
    if not (ctx.cfg.auto or safe) and not ctx.confirm(command, reason):
        return "the user declined this command"
    return sh(command, timeout=max(1, min(int(timeout or 60), 600)))


@tool("open", "Open a URL, file or folder with its default app, or launch an app by command name "
      "(e.g. 'https://github.com', '~/Documents', 'firefox', 'dolphin', 'konsole', 'systemsettings').",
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


@tool("set_volume", "Set the speaker volume in percent (0-150) and/or mute or unmute.",
      {"percent": {"type": "integer"}, "mute": {"type": "boolean"}})
def set_volume(ctx, percent: int | None = None, mute: bool | None = None) -> str:
    if mute is not None:
        sh(f"wpctl set-mute @DEFAULT_AUDIO_SINK@ {1 if mute else 0}")
    if percent is not None:
        sh(f"wpctl set-volume -l 1.5 @DEFAULT_AUDIO_SINK@ {max(0, min(150, int(percent)))}%")
    return sh("wpctl get-volume @DEFAULT_AUDIO_SINK@")


@tool("system_status", "CPU load, RAM, disk, GPU busy/temperature/VRAM, uptime.")
def system_status(ctx) -> str:
    gpu = sh("cat /sys/class/drm/card*/device/gpu_busy_percent 2>/dev/null | head -1; "
             "cat /sys/class/drm/card*/device/hwmon/hwmon*/temp1_input 2>/dev/null | head -1; "
             "cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | sort -n | tail -1")
    return "\n".join([sh("uptime"), sh("free -h"), sh("df -h / /home"),
                      "gpu busy% / temp (milli-C) / vram bytes:\n" + gpu])


@tool("play_youtube", "Search YouTube and open the Nth matching video in the browser; it starts playing.",
      {"query": {"type": "string"}, "result": {"type": "integer", "description": "1 = first (default)"}},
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


@tool("wait", "Wait a few seconds (for a page or app to load) before reading the screen again.",
      {"seconds": {"type": "number"}}, ["seconds"])
def wait(ctx, seconds: float) -> str:
    end = time.time() + max(0.1, min(float(seconds), 30))
    while time.time() < end:
        ctx.check()
        time.sleep(0.1)
    return f"waited {seconds}s"
