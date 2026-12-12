"""Screenshots (spectacle) and OCR (RapidOCR) -> numbered on-screen text items with click points."""
from __future__ import annotations

import json
import logging
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("screen")


@dataclass
class Monitor:
    name: str
    x: int
    y: int
    w: int
    h: int

    def contains(self, x: float, y: float) -> bool:
        return self.x <= x < self.x + self.w and self.y <= y < self.y + self.h


@dataclass
class Item:
    id: int
    text: str
    x: int        # click point (centre), global desktop coordinates
    y: int
    box: tuple[int, int, int, int]   # left, top, right, bottom
    monitor: str


def monitors() -> list[Monitor]:
    d = json.loads(subprocess.run(["kscreen-doctor", "-j"], capture_output=True, text=True,
                                  timeout=10).stdout)
    out = []
    for o in d["outputs"]:
        if not o.get("enabled"):
            continue
        size = o.get("size") or next(m["size"] for m in o["modes"] if m["id"] == o["currentModeId"])
        out.append(Monitor(o["name"], o["pos"]["x"], o["pos"]["y"], size["width"], size["height"]))
    return sorted(out, key=lambda m: (m.x, m.y))


def desktop_box(mons: list[Monitor]) -> tuple[int, int, int, int]:
    """Bounding box of all monitors: x0, y0, width, height."""
    x0, y0 = min(m.x for m in mons), min(m.y for m in mons)
    return x0, y0, max(m.x + m.w for m in mons) - x0, max(m.y + m.h for m in mons) - y0


def capture():
    """Full-desktop screenshot as a PIL image in desktop coordinates (scaled if HiDPI)."""
    from PIL import Image
    mons = monitors()
    x0, y0, W, H = desktop_box(mons)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "s.png"
        subprocess.run(["spectacle", "-b", "-n", "-f", "-o", str(p)], capture_output=True, timeout=20)
        if not p.exists():
            raise RuntimeError("spectacle did not write a screenshot")
        img = Image.open(p).convert("RGB")
        img.load()
    if img.size != (W, H):                      # physical pixels -> logical desktop pixels
        img = img.resize((W, H))
    return img, mons, (x0, y0)


class Screen:
    """Keeps the last OCR result so tools can click an item by its number."""

    def __init__(self, min_score: float = 0.5, max_items: int = 250) -> None:
        self.min_score, self.max_items = min_score, max_items
        self.items: list[Item] = []
        self.taken = 0.0
        self._ocr = None
        self._lock = threading.Lock()

    def _engine(self):
        if self._ocr is None:
            from rapidocr_onnxruntime import RapidOCR
            self._ocr = RapidOCR()
        return self._ocr

    def read(self, which: str = "all") -> list[Item]:
        """OCR the desktop (or one monitor by name). Item ids restart at 1 on each read."""
        import numpy as np
        with self._lock:
            t = time.time()
            img, mons, (x0, y0) = capture()
            if which not in ("", "all"):
                sel = [m for m in mons if m.name.lower() == which.lower()]
                if not sel:
                    raise ValueError(f"no monitor {which!r}; have {[m.name for m in mons]}")
                mons = sel
            raw = []
            for m in mons:
                crop = img.crop((m.x - x0, m.y - y0, m.x - x0 + m.w, m.y - y0 + m.h))
                res, _ = self._engine()(np.asarray(crop))
                for box, text, score in res or []:
                    if float(score) < self.min_score or not text.strip():
                        continue
                    xs, ys = [p[0] for p in box], [p[1] for p in box]
                    l, tp, r, b = int(min(xs)) + m.x, int(min(ys)) + m.y, int(max(xs)) + m.x, int(max(ys)) + m.y
                    raw.append((m.name, (l, tp, r, b), text.strip()))
            order = {m.name: i for i, m in enumerate(mons)}
            raw.sort(key=lambda r: (order[r[0]], r[1][1] // 12, r[1][0]))
            self.items = [Item(i, text, (b[0] + b[2]) // 2, (b[1] + b[3]) // 2, b, mon)
                          for i, (mon, b, text) in enumerate(raw[: self.max_items], 1)]
            self.taken = time.time()
            log.info("ocr: %d items in %.1fs", len(self.items), time.time() - t)
            return self.items

    def item(self, n: int) -> Item:
        for it in self.items:
            if it.id == n:
                return it
        raise KeyError(f"no item {n} on the last screen read; read the screen again")

    def find(self, text: str) -> list[Item]:
        t = text.lower().strip()
        exact = [i for i in self.items if i.text.lower() == t]
        return exact or [i for i in self.items if t in i.text.lower()]


def format_items(items: list[Item]) -> str:
    """Compact text for the model: one line per item, grouped by monitor."""
    out, cur = [], None
    for it in items:
        if it.monitor != cur:
            cur = it.monitor
            out.append(f"-- monitor {cur} --")
        out.append(f"[{it.id}] {it.text}  @{it.x},{it.y}")
    return "\n".join(out) if out else "(no text found on screen)"
