"""Run small KWin scripts over D-Bus and read their result back from the journal.

KWin has no plain "list windows" D-Bus call on Wayland; a loaded script can see every
window. The script prints one marked JSON line, which KWin writes to the user journal.
"""
from __future__ import annotations

import json
import logging
import subprocess
import tempfile
import time
import uuid

log = logging.getLogger("kwin")
QDBUS = "qdbus6"


def _qdbus(*args: str) -> str:
    return subprocess.run([QDBUS, "org.kde.KWin", "/Scripting", *args],
                          capture_output=True, text=True, timeout=10).stdout.strip()


def run(js_body: str, timeout: float = 3.0):
    """Run JS in KWin. The body must assign the answer to `result`. Returns it (JSON-decoded)."""
    token = "PCA_" + uuid.uuid4().hex[:12]
    js = f"var result = null;\n{js_body}\nprint('{token} ' + JSON.stringify(result));\n"
    since = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - 1))
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
        f.write(js)
        path = f.name
    try:
        _qdbus("org.kde.kwin.Scripting.loadScript", path, token)
        _qdbus("org.kde.kwin.Scripting.start")
        t0 = time.time()
        while time.time() - t0 < timeout:
            out = subprocess.run(["journalctl", "--user", "--since", since, "-o", "cat", "--no-pager",
                                  "-g", token], capture_output=True, text=True).stdout
            for line in out.splitlines():
                if line.startswith(token + " "):
                    return json.loads(line[len(token) + 1:])
            time.sleep(0.05)
        raise TimeoutError("KWin script gave no answer")
    finally:
        _qdbus("org.kde.kwin.Scripting.unloadScript", token)
        try:
            import os
            os.unlink(path)
        except OSError:
            pass


_FIND = """
function find(id) {
  var ws = workspace.windowList();
  for (var i = 0; i < ws.length; i++) if (String(ws[i].internalId) == %s) return ws[i];
  return null;
}
"""


def windows() -> list[dict]:
    """Normal (taskbar) windows, top of the stacking order first."""
    ws = run("""
var out = [];
var ws = workspace.stackingOrder;
var act = workspace.activeWindow;
for (var i = ws.length - 1; i >= 0; i--) {
  var w = ws[i];
  if (!w.normalWindow || w.skipTaskbar) continue;
  var g = w.frameGeometry;
  out.push({id: String(w.internalId), title: w.caption, app: w.resourceClass,
            x: Math.round(g.x), y: Math.round(g.y), w: Math.round(g.width), h: Math.round(g.height), minimized: w.minimized,
            active: act !== null && w === act, screen: w.output ? w.output.name : ""});
}
result = out;
""")
    for i, w in enumerate(ws, 1):
        w["n"] = i
    return ws


def active() -> dict | None:
    """The focused normal window, or None (desktop, panel, nothing focused)."""
    return next((w for w in windows() if w["active"] and not w["minimized"]), None)


def window_action(win_id: str, action: str, geom: dict | None = None) -> bool:
    acts = {
        "focus": "w.minimized = false; workspace.activeWindow = w;",
        "close": "w.closeWindow();",
        "minimize": "w.minimized = true;",
        "maximize": "w.setMaximize(true, true); workspace.activeWindow = w;",
        "restore": "w.setMaximize(false, false); w.minimized = false; workspace.activeWindow = w;",
        "move": "w.frameGeometry = {x: %d, y: %d, width: %d, height: %d};" % (
            (geom or {}).get("x", 0), (geom or {}).get("y", 0),
            (geom or {}).get("w", 800), (geom or {}).get("h", 600)),
    }
    if action not in acts:
        raise ValueError(f"unknown window action {action}")
    return bool(run(_FIND % json.dumps(win_id) +
                    f"var w = find({json.dumps(win_id)}); if (w) {{ {acts[action]} result = true; }} else result = false;"))


def cursor() -> tuple[int, int]:
    p = run("result = [workspace.cursorPos.x, workspace.cursorPos.y];")
    return int(p[0]), int(p[1])
