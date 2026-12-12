"""Screenshots (spectacle) + OCR (RapidOCR) + icon vision (OmniParser) -> numbered on-screen items.

Items are text lines and, when the vision models are installed, icons/buttons without text
(captioned, e.g. "icon: settings"). By default only the active window is read: that is what the
user works in, it is several times faster to OCR, and it keeps the model's prompt short.
"""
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
    kind: str = "text"               # "text" or "icon"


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


_OPS = set("+-−×÷=%.,√²±()/*")


def _plain(text: str) -> bool:
    """Reject recognizer noise: the default RapidOCR model is Chinese, and on a glyph-less
    button it guesses CJK characters or lone punctuation."""
    if not text or any(0x3000 <= ord(ch) <= 0x9fff or 0xff00 <= ord(ch) <= 0xffef for ch in text):
        return False
    return all(ch.isalnum() or ch in _OPS or ch == " " for ch in text)


class CachedOCR:
    """RapidOCR with a recognition cache. Text detection runs on the whole image (about 0.3 s), but
    recognition, about 85% of the time, runs only on text boxes whose pixels were not seen before. After
    a click or a keypress most of a window is unchanged, so a re-read costs a fraction of the first
    one; scrolled text is found again by its pixels wherever it moved. The direction classifier is
    skipped: screen text is never upside down, and it cost about 0.8 s per read.

    Uses RapidOCR 1.4 internals (preprocess, auto_text_det, get_crop_img_list, text_rec); if they
    change, it falls back to the normal call."""

    def __init__(self, engine, size: int = 8192) -> None:
        import collections
        self.engine, self.size = engine, size
        self.cache: collections.OrderedDict[bytes, tuple[str, float]] = collections.OrderedDict()
        self.hits = self.misses = 0

    def __call__(self, img):
        import hashlib
        e = self.engine
        try:
            raw_h, raw_w = img.shape[:2]
            im, ratio_h, ratio_w = e.preprocess(img)
            op = {"preprocess": {"ratio_h": ratio_h, "ratio_w": ratio_w}}
            im, op = e.maybe_add_letterbox(im, op)
            boxes, _ = e.auto_text_det(im)
            if boxes is None:
                return []
            crops = e.get_crop_img_list(im, boxes)
            pts = e._get_origin_points(boxes, op, raw_h, raw_w)
        except AttributeError:                       # another RapidOCR version
            res, _ = e(img, use_cls=False)
            return res or []
        keys = [hashlib.blake2b(c.tobytes(), digest_size=16, person=str(c.shape).encode()[:16]).digest()
                for c in crops]
        todo = [i for i, k in enumerate(keys) if k not in self.cache]
        if todo:
            rec, _ = e.text_rec([crops[i] for i in todo])
            for i, (text, score) in zip(todo, rec):
                self.cache[keys[i]] = (str(text), float(score))
        for k in keys:
            self.cache.move_to_end(k)
        while len(self.cache) > self.size:
            self.cache.popitem(last=False)
        self.hits += len(keys) - len(todo)
        self.misses += len(todo)
        return [(pts[i].tolist(), *self.cache[k]) for i, k in enumerate(keys)]


class Screen:
    """Keeps the last read so tools can click an item by its number."""

    def __init__(self, min_score: float = 0.5, max_items: int = 250, icons: bool = True) -> None:
        self.min_score, self.max_items = min_score, max_items
        self.items: list[Item] = []
        self.region = ""
        self.taken = 0.0
        self._ocr = None
        self._read = None                      # CachedOCR over self._ocr
        self._vision = None
        self.use_icons = icons
        self._lock = threading.Lock()

    def _engine(self):
        if self._ocr is None:
            from rapidocr_onnxruntime import RapidOCR
            self._ocr = RapidOCR()
            self._read = CachedOCR(self._ocr)
        return self._ocr

    def ocr(self, img):
        """Detected text as [(4 corner points, text, score)], recognition cached by pixels."""
        self._engine()
        return self._read(img)

    def vision(self):
        """The icon detector/captioner, or None if its models are not installed."""
        if self._vision is None and self.use_icons:
            from .vision import Vision
            self._vision = Vision() if Vision.available() else False
        return self._vision or None

    def warm(self) -> None:
        """Load OCR and vision models ahead of the first request (call from a thread)."""
        import numpy as np
        self._engine()(np.zeros((32, 32, 3), np.uint8))
        v = self.vision()
        if v:
            v.load()

    def _label(self, crop) -> str | None:
        """Text on a small button that OCR's detector missed: recognise its middle part only
        (the border otherwise reads as a character)."""
        h, w = crop.shape[:2]
        if w < 16 or h < 16 or w > 400 or h > 200:
            return None
        inner = crop[int(h * 0.3):h - int(h * 0.3), int(w * 0.3):w - int(w * 0.3)]
        try:
            res, _ = self._engine()(inner, use_det=False, use_cls=False, use_rec=True)
        except Exception:
            return None
        if not res:
            return None
        text, score = str(res[0][0]).strip(), float(res[0][1])
        return text if score >= 0.55 and len(text) <= 12 and _plain(text) else None

    def _regions(self, which: str, mons: list[Monitor]) -> tuple[list[tuple[str, int, int, int, int]], str]:
        """(monitor, x, y, w, h) desktop rectangles to read, and a label for the model."""
        w = (which or "window").lower()
        if w == "window":
            from . import kwin
            try:
                act = kwin.active()
            except Exception:
                act = None
            if act and act["w"] > 0 and act["h"] > 0:
                m = next((m for m in mons if m.name == act["screen"]), None) or \
                    next((m for m in mons if m.contains(act["x"] + act["w"] / 2, act["y"] + act["h"] / 2)), mons[0])
                x1, y1 = max(act["x"], m.x), max(act["y"], m.y)
                x2, y2 = min(act["x"] + act["w"], m.x + m.w), min(act["y"] + act["h"], m.y + m.h)
                if x2 > x1 and y2 > y1:
                    return [(m.name, x1, y1, x2 - x1, y2 - y1)], f'window "{act["title"][:60]}" ({act["app"]})'
            w = "all"                      # nothing focused: fall back to the whole desktop
        if w == "all":
            return [(m.name, m.x, m.y, m.w, m.h) for m in mons], "all monitors"
        sel = [m for m in mons if m.name.lower() == w]
        if not sel:                        # a window by title or app name
            from . import kwin
            try:
                hit = next((x for x in kwin.windows() if not x["minimized"] and
                            (w in x["title"].lower() or w in (x["app"] or "").lower())), None)
            except Exception:
                hit = None
            if hit:
                m = next((m for m in mons if m.name == hit["screen"]), mons[0])
                x1, y1 = max(hit["x"], m.x), max(hit["y"], m.y)
                x2, y2 = min(hit["x"] + hit["w"], m.x + m.w), min(hit["y"] + hit["h"], m.y + m.h)
                if x2 > x1 and y2 > y1:
                    return [(m.name, x1, y1, x2 - x1, y2 - y1)], f'window "{hit["title"][:60]}" ({hit["app"]})'
            raise ValueError(f"no monitor or window {which!r}; use window, all, a monitor "
                             f"({', '.join(m.name for m in mons)}) or a window title")
        return [(m.name, m.x, m.y, m.w, m.h) for m in sel], f"monitor {sel[0].name}"

    def read(self, which: str = "window", icons: bool = False) -> list[Item]:
        """Read the active window ("window"), every monitor ("all") or one monitor by name.
        Item ids restart at 1 on each read."""
        import numpy as np
        with self._lock:
            t = time.time()
            self._engine()
            h0, m0 = self._read.hits, self._read.misses
            img, mons, (x0, y0) = capture()
            prev_region = self.region
            regions, self.region = self._regions(which, mons)
            vis = self.vision() if icons else None
            raw, t_ocr, t_vis = [], 0.0, 0.0
            for name, rx, ry, rw, rh in regions:
                crop = np.asarray(img.crop((rx - x0, ry - y0, rx - x0 + rw, ry - y0 + rh)))
                t1 = time.time()
                res = self.ocr(crop)
                texts, words = [], []
                for box, text, score in res or []:
                    if float(score) < self.min_score or not text.strip():
                        continue
                    xs, ys = [p[0] for p in box], [p[1] for p in box]
                    texts.append((int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))))
                    words.append(text.strip())
                t_ocr += time.time() - t1
                fixes: dict[int, str] = {}
                if vis:
                    t1 = time.time()
                    try:
                        short = {j for j, w in enumerate(words) if len(w) <= 2}
                        for (l, tp, r, b), label, kind in vis.icons(crop, texts, self._label,
                                                                     short=short, fixes=fixes):
                            raw.append((name, (l + rx, tp + ry, r + rx, b + ry), label, kind))
                    except Exception as e:          # vision is an extra; OCR alone still works
                        log.warning("icon vision failed: %s", e)
                    t_vis += time.time() - t1
                for j, ((l, tp, r, b), w) in enumerate(zip(texts, words)):
                    fix = fixes.get(j)
                    raw.append((name, (l + rx, tp + ry, r + rx, b + ry),
                                fix if fix and len(fix) == len(w) else w, "text"))
            order = {r[0]: i for i, r in enumerate(regions)}
            raw.sort(key=lambda r: (order[r[0]], r[1][1] // 12, r[1][0]))
            items = [Item(0, text, (b[0] + b[2]) // 2, (b[1] + b[3]) // 2, b, mon, kind)
                     for mon, b, text, kind in raw[: self.max_items]]
            same = self.region == prev_region and time.time() - self.taken < 600
            self.items = number_items(items, self.items if same else [])
            self.taken = time.time()
            log.info("read %s: %d items in %.1fs (ocr %.1fs, icons %.1fs, %d/%d text boxes cached)",
                     self.region, len(self.items), time.time() - t, t_ocr, t_vis, self._read.hits - h0,
                     self._read.hits - h0 + self._read.misses - m0)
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


def number_items(items: list[Item], prev: list[Item], near: int = 14) -> list[Item]:
    """Give items ids. An item where one was on the previous read of the same place (centre
    within `near` px) keeps that id even if its label changed (a hovered button can read as
    text once and as an icon the next time), so numbers the model saw stay valid after an action
    changes part of the window. Same-text matches win; new items get fresh ids above the old ones."""
    used: set[int] = set()
    nxt = max((p.id for p in prev), default=0) + 1
    def dist(p, it):
        return abs(p.x - it.x) + abs(p.y - it.y)
    for exact in (True, False):
        for it in items:
            if it.id:
                continue
            cands = [p for p in prev if p.id not in used and abs(p.x - it.x) <= near
                     and abs(p.y - it.y) <= near and (not exact or p.text == it.text)]
            if cands:
                p = min(cands, key=lambda p: dist(p, it))
                it.id = p.id
                used.add(it.id)
                if it.kind == "icon" and p.kind == "text":   # hover/pressed look: keep the real label
                    it.text, it.kind = p.text, p.kind
    for it in items:
        if it.id == 0:
            it.id = nxt
            nxt += 1
    return items


def format_items(items: list[Item]) -> str:
    """Compact text for the model: one line per item, grouped by monitor."""
    out, cur = [], None
    multi = len({it.monitor for it in items}) > 1
    for it in items:
        if multi and it.monitor != cur:
            cur = it.monitor
            out.append(f"-- {cur} --")
        label = (f"icon: {it.text}" if it.text else "icon") if it.kind == "icon" else it.text
        out.append(f"[{it.id}] {label} @{it.x},{it.y}")
    return "\n".join(out) if out else "(nothing found on screen)"
