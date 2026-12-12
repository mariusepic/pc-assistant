#!/usr/bin/env python3
"""Voice PC assistant: speak -> faster-whisper (CPU) -> Qwen4 on mojo-baro (:8080) -> tools.

Press Enter, talk, stop talking (auto-stops on silence). Type text instead if you like.
"""
import argparse, json, os, queue, re, subprocess, sys, threading, time
from pathlib import Path

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from openai import OpenAI

RATE = 16000
VOICE = {"stt": None, "speaker": None, "lang": None}   # set in main(); used for spoken confirmation
YES = ("yes", "yeah", "yep", "sure", "ok", "okay", "do it", "go ahead", "confirm", "da", "sigur", "fa-o")
BASE_URL = os.environ.get("BARO_URL", "http://127.0.0.1:8080/v1")

SYSTEM = """You are a voice assistant running on the user's Linux PC (EndeavourOS, KDE Plasma Wayland,
PipeWire, i7-14700, RX 7900 XT, 32 GB RAM). Input comes from speech-to-text and may have errors; guess the
intent. Answer short and plain (1-3 sentences) unless asked for detail. Use the tools to act on or inspect
the PC. Prefer read-only commands. Never run destructive commands (rm -rf, dd, mkfs, chmod -R, sudo) unless
the user explicitly asked for exactly that.
This is Wayland: xdotool, wmctrl and other X11 tools cannot see or click windows, so do not use them; you
cannot click on the screen. To open a site use the open tool; to play a video use play_youtube. Start GUI apps
in the background (e.g. "firefox &" or the open tool). If something cannot be done, say so in one sentence
instead of trying many workarounds."""

TOOLS = [
    {"type": "function", "function": {
        "name": "run_shell",
        "description": "Run a bash command on the PC and return stdout/stderr (truncated). The user confirms each command.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"},
            "reason": {"type": "string", "description": "One line: why"}},
            "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "open",
        "description": "Open a URL, file, folder or launch an app (e.g. 'firefox', 'dolphin', 'https://...').",
        "parameters": {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]}}},
    {"type": "function", "function": {
        "name": "set_volume",
        "description": "Set the default speaker volume in percent (0-150), or mute/unmute.",
        "parameters": {"type": "object", "properties": {
            "percent": {"type": "integer"}, "mute": {"type": "boolean"}}}}},
    {"type": "function", "function": {
        "name": "play_youtube",
        "description": "Search YouTube and open the first (or Nth) matching video in the browser; it starts playing.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to search for, e.g. 'lofi hip hop' or 'latest MrBeast video'"},
            "result": {"type": "integer", "description": "Which search result, 1 = first (default)"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "system_status",
        "description": "CPU load, RAM, disk, GPU usage/temperature, uptime.",
        "parameters": {"type": "object", "properties": {}}}},
]

# Commands that run without asking (read-only). Everything else asks y/N.
SAFE_PREFIX = ("uptime", "free", "df", "ls", "cat /proc", "date", "whoami", "uname", "lsblk", "sensors",
               "systemctl --user status", "systemctl status", "ps ", "ip a", "ip addr", "nproc", "wpctl status",
               "pactl info", "journalctl", "rocm-smi", "pacman -Q", "which ")


def sh(cmd, timeout=30):
    # A temp file instead of a pipe: "app &" children keep a pipe open and would hang us.
    import tempfile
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


def tool_run_shell(command, reason="", auto=False):
    safe = command.strip().startswith(SAFE_PREFIX) and not any(c in command for c in (";", "&&", "|", ">", "`", "$("))
    if not (safe or auto):
        print(f"\n  ⚠ run: {command}\n    ({reason})")
        if not confirm(command, reason):
            return "user denied the command"
    print(f"  $ {command}")
    return sh(command)


def confirm(command, reason):
    """Ask by voice and listen for yes/no. Falls back to the keyboard if no mic or nothing heard."""
    stt, spk = VOICE["stt"], VOICE["speaker"]
    if stt is not None:
        what = command if len(command) <= 40 else (reason or "this command")
        if spk:
            spk.say(f"Should I run {what}? Say yes or no.")
            spk.wait()
        print("    say yes / no …")
        audio = record(start_timeout=6.0)
        if audio is not None:
            heard, _ = transcribe(stt, audio, VOICE["lang"])
            h = heard.lower().strip(" .!?,")
            ok = any(re.search(rf"\b{re.escape(w)}\b", h) for w in YES) and not re.search(r"\b(no|nope|don't|stop|cancel|nu)\b", h)
            print(f"    🗣  {heard!r} → {'yes' if ok else 'no'}")
            if spk:
                spk.say("Okay." if ok else "Cancelled.")
            return ok
        print("    (heard nothing)")
    return input("    allow? [y/N] ").strip().lower() == "y"


def tool_open(target):
    subprocess.Popen(["xdg-open", target] if ("/" in target or ":" in target or "." in target)
                     else ["setsid", "-f", target], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return f"opened {target}"


def tool_set_volume(percent=None, mute=None):
    out = []
    if mute is not None:
        out.append(sh(f"wpctl set-mute @DEFAULT_AUDIO_SINK@ {1 if mute else 0}"))
    if percent is not None:
        out.append(sh(f"wpctl set-volume -l 1.5 @DEFAULT_AUDIO_SINK@ {max(0, min(150, percent))}%"))
    return "\n".join(out) + "\n" + sh("wpctl get-volume @DEFAULT_AUDIO_SINK@")


def tool_play_youtube(query, result=1):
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


def tool_system_status():
    gpu = sh("cat /sys/class/drm/card*/device/gpu_busy_percent 2>/dev/null | head -1; "
             "cat /sys/class/drm/card*/device/hwmon/hwmon*/temp1_input 2>/dev/null | head -1; "
             "cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | head -1")
    return "\n".join([sh("uptime"), sh("free -h"), sh("df -h / /home | tail -n +1"),
                      "gpu busy% / temp(m°C) / vram bytes:\n" + gpu])


def call_tool(name, args, auto):
    try:
        if name == "run_shell":
            return tool_run_shell(args.get("command", ""), args.get("reason", ""), auto)
        if name == "open":
            return tool_open(args["target"])
        if name == "set_volume":
            return tool_set_volume(args.get("percent"), args.get("mute"))
        if name == "play_youtube":
            return tool_play_youtube(args.get("query", ""), args.get("result", 1))
        if name == "system_status":
            return tool_system_status()
        return f"unknown tool {name}"
    except Exception as e:
        return f"error: {e}"


# ---------- speech in ----------

def record(max_s=30.0, silence_s=1.0, start_timeout=8.0):
    """Record until `silence_s` of quiet after speech. Returns float32 mono 16 kHz."""
    q = queue.Queue()
    blk = int(RATE * 0.03)
    with sd.InputStream(samplerate=RATE, channels=1, dtype="float32", blocksize=blk,
                        callback=lambda d, *_: q.put(d.copy())):
        # calibrate noise floor for 0.3 s
        floor = np.median([np.sqrt(np.mean(q.get() ** 2)) for _ in range(10)])
        thresh = max(floor * 3.0, 0.004)
        chunks, spoke, quiet, t0 = [], False, 0.0, time.time()
        print("  🎙 listening…", end="", flush=True)
        while True:
            d = q.get()
            chunks.append(d)
            loud = np.sqrt(np.mean(d ** 2)) > thresh
            if loud:
                spoke, quiet = True, 0.0
            elif spoke:
                quiet += 0.03
            el = time.time() - t0
            if (spoke and quiet >= silence_s) or el > max_s or (not spoke and el > start_timeout):
                break
    print("\r" + " " * 20 + "\r", end="")
    return np.concatenate(chunks).flatten() if spoke else None


def transcribe(model, audio, lang):
    segs, info = model.transcribe(audio, language=lang, beam_size=1, vad_filter=True,
                                  condition_on_previous_text=False)
    return " ".join(s.text.strip() for s in segs).strip(), info.language


# ---------- speech out (Piper) ----------

VOICES = Path(__file__).parent / "voices"
VOICE_FOR = {"en": "en_US-lessac-medium", "ro": "ro_RO-mihai-medium"}


class Speaker:
    """Speaks sentences in a background thread as they stream in. stop() cuts it off."""

    def __init__(self, speed=1.0):
        from piper_tts import PiperVoice, SynthesisConfig
        self.voices = {k: PiperVoice.load(str(VOICES / f"{v}.onnx"))
                       for k, v in VOICE_FOR.items() if (VOICES / f"{v}.onnx").exists()}
        self.cfg = SynthesisConfig(length_scale=1.0 / speed)
        self.lang = "en"
        self.q = queue.Queue()
        self.gen = 0          # bumps on stop(); stale sentences are dropped
        self.buf = ""
        self.pending = 0
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            gen, lang, text = self.q.get()
            try:
                if gen != self.gen:
                    continue
                v = self.voices.get(lang) or self.voices["en"]
                audio = [c.audio_int16_array for c in v.synthesize(text, self.cfg)]
                if gen != self.gen or not audio:
                    continue
                sd.play(np.concatenate(audio), v.config.sample_rate)
                sd.wait()
            finally:
                self.pending -= 1

    @staticmethod
    def _clean(t):
        t = re.sub(r"```.*?```", " ", t, flags=re.S)           # never read code blocks aloud
        t = re.sub(r"`([^`]*)`", r"\1", t)
        t = re.sub(r"https?://\S+", "link", t)
        return re.sub(r"[*_#>|~]+", " ", t).strip()

    def say(self, text):
        t = self._clean(text)
        if t:
            self.pending += 1
            self.q.put((self.gen, self.lang, t))

    def feed(self, delta):
        """Add streamed text; speak every finished sentence right away."""
        self.buf += delta
        while True:
            # sentence end followed by space; skip tiny pieces like "1. " or "e.g. "
            m = next((m for m in re.finditer(r"[.!?;\n]\s", self.buf)
                      if m.end() >= 12 or "\n" in m.group()), None)
            if not m:
                break
            self.say(self.buf[:m.end()])
            self.buf = self.buf[m.end():]

    def flush(self):
        self.say(self.buf)
        self.buf = ""

    def stop(self):
        self.gen += 1
        self.buf = ""
        sd.stop()

    def wait(self):
        while self.pending > 0:
            time.sleep(0.05)


# ---------- LLM ----------

def chat(client, model_id, messages, auto, speaker=None):
    """Stream one assistant turn; run tools and loop until a plain answer."""
    for _round in range(8):
        t0 = time.time()
        stream = client.chat.completions.create(
            model=model_id, messages=messages, tools=TOOLS, stream=True,
            max_tokens=16000,  # q4x engine is greedy-only: no temperature/top_p
            extra_body={"chat_template_kwargs": {"enable_thinking": False}, "neurons": False})
        text, calls, first = "", {}, None
        for ev in stream:
            if not ev.choices:
                continue
            d = ev.choices[0].delta
            if d.content:
                if first is None:
                    first = time.time() - t0
                    print("🤖 ", end="")
                text += d.content
                print(d.content, end="", flush=True)
                if speaker:
                    speaker.feed(d.content)
            for tc in d.tool_calls or []:
                c = calls.setdefault(tc.index, {"id": tc.id or f"call_{tc.index}", "name": "", "args": ""})
                if tc.id:
                    c["id"] = tc.id
                if tc.function and tc.function.name:
                    c["name"] += tc.function.name
                if tc.function and tc.function.arguments:
                    c["args"] += tc.function.arguments
        if speaker:
            speaker.flush()
        if text:
            print(f"   \033[2m[{first:.1f}s to first token, {time.time()-t0:.1f}s total]\033[0m")
        msg = {"role": "assistant", "content": text or None}
        if calls:
            msg["tool_calls"] = [{"id": c["id"], "type": "function",
                                  "function": {"name": c["name"], "arguments": c["args"] or "{}"}}
                                 for c in calls.values()]
        messages.append(msg)
        if not calls:
            return text
        for c in calls.values():
            try:
                args = json.loads(c["args"] or "{}")
            except json.JSONDecodeError:
                args = {}
            print(f"  🔧 {c['name']}({json.dumps(args)})")
            res = call_tool(c["name"], args, auto)
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": res})
    msg = "Sorry, I could not finish that."
    print("🤖 " + msg)
    if speaker:
        speaker.say(msg)
    messages.append({"role": "assistant", "content": msg})
    return msg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--whisper", default=os.environ.get("WHISPER_MODEL", "small"),
                    help="tiny/base/small/medium/large-v3/distil-large-v3 (default small)")
    ap.add_argument("--lang", default=None, help="force language, e.g. en or ro (default: auto)")
    ap.add_argument("--quiet", action="store_true", help="no voice answers (text only)")
    ap.add_argument("--speed", type=float, default=1.0, help="voice speed, e.g. 1.2 (default 1.0)")
    ap.add_argument("--auto", action="store_true", default=True, help="run commands without asking (default on)")
    ap.add_argument("--confirm", dest="auto", action="store_false", help="ask before commands that change things")
    ap.add_argument("--text", action="store_true", help="keyboard only, no microphone")
    a = ap.parse_args()

    client = OpenAI(base_url=BASE_URL, api_key="local-baro")
    try:
        model_id = next(m.id for m in client.models.list().data if "bge" not in m.id)
    except Exception as e:
        sys.exit(f"mojo-baro not reachable at {BASE_URL}: {e}\n  systemctl --user status baro-qwen4")
    print(f"LLM: {model_id}")

    stt = None
    if not a.text:
        t = time.time()
        # CPU int8 keeps the GPU free for Qwen4 (one GPU job, no VRAM fight).
        stt = WhisperModel(a.whisper, device="cpu", compute_type="int8", cpu_threads=8)
        print(f"STT: whisper-{a.whisper} on CPU ({time.time()-t:.1f}s load)")

    speaker = None
    if not a.quiet:
        speaker = Speaker(a.speed)
        speaker.lang = a.lang or "en"
        print(f"TTS: piper ({', '.join(speaker.voices)})")
    VOICE.update(stt=stt, speaker=speaker, lang=a.lang)

    messages = [{"role": "system", "content": SYSTEM}]
    print("\nEnter = talk · type text + Enter = send text · /reset · /quit\n")
    while True:
        try:
            line = input("› ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if line in ("/quit", "/q", "exit"):
            break
        if line == "/reset":
            messages = messages[:1]
            print("  (history cleared)")
            continue
        if speaker:
            speaker.stop()              # Enter interrupts speech (and keeps it out of the mic)
        if not line:
            if stt is None:
                continue
            audio = record()
            if audio is None:
                print("  (heard nothing)")
                continue
            t = time.time()
            line, lang = transcribe(stt, audio, a.lang)
            if speaker and lang in speaker.voices:
                speaker.lang = lang     # answer in the voice of the language you spoke
            print(f"🗣  {line}   \033[2m[stt {time.time()-t:.1f}s]\033[0m")
            if not line:
                continue
        messages.append({"role": "user", "content": line})
        try:
            chat(client, model_id, messages, a.auto, speaker)
        except KeyboardInterrupt:
            if speaker:
                speaker.stop()
            print("\n  (stopped)")
            continue
        except Exception as e:
            print(f"  LLM error: {e}")
            messages.pop()
            continue
    if speaker:
        speaker.wait()      # let the last answer finish
    sys.stdout.flush()
    os._exit(0)             # skip native teardown (onnxruntime/PortAudio threads abort otherwise)


if __name__ == "__main__":
    main()
